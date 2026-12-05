import json
from pathlib import Path

import pytest

import wsp_quant.screen_preflight as preflight
from wsp_quant.screen_preflight import HEADROOM_BYTES, screen_continuation_storage_preflight


def _make_resume_checkpoint(
    root: Path,
    condition: str,
    *,
    artifact_size: int,
) -> tuple[Path, Path]:
    root.mkdir()
    session_id = f"pilot-{condition}-r1-31415"
    packed = condition != "bf16"
    suffix = ".gguf" if condition == "gguf_q8_0" else ".safetensors"
    if not packed:
        suffix = ".npz"
    artifact = root / "editor_checkpoint_artifacts" / session_id / f"round-0010.current{suffix}"
    artifact.parent.mkdir(parents=True)
    with artifact.open("wb") as handle:
        handle.truncate(artifact_size)
    checkpoint = root / "editor_checkpoints" / session_id / "round-0010.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_text(
        json.dumps(
            {
                "condition": condition,
                "phase": "pilot",
                "replicate": 1,
                "run_id": 31415,
                "round_target": 10,
                "session_id": session_id,
                "resumable_editor": True,
                "artifact": {
                    "kind": "reloadable_packed" if packed else "reloadable_bf16",
                    "current": {"path": artifact.relative_to(root).as_posix()},
                },
            }
        ),
        encoding="utf-8",
    )
    return checkpoint, artifact


def _snapshots(
    monkeypatch: pytest.MonkeyPatch,
    *,
    run_free: int,
    temp_free: int,
    same_device: bool = False,
) -> None:
    calls = 0

    def snapshot(path: Path) -> dict[str, int | str]:
        nonlocal calls
        calls += 1
        is_run = calls == 1
        return {
            "path": str(path),
            "device_id": 7 if is_run or same_device else 8,
            "total_bytes": 10**12,
            "used_bytes": 0,
            "free_bytes": run_free if is_run else temp_free,
        }

    monkeypatch.setattr(preflight, "_filesystem_snapshot", snapshot)


def test_packed_formula_uses_actual_resume_artifact_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_size = 101
    root = tmp_path / "run"
    checkpoint, artifact = _make_resume_checkpoint(
        root,
        "gptq_int4",
        artifact_size=source_size,
    )
    run_required = 3 * source_size + HEADROOM_BYTES
    temp_required = source_size + HEADROOM_BYTES
    _snapshots(monkeypatch, run_free=run_required, temp_free=temp_required)

    before = {
        path.relative_to(root): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }
    report = screen_continuation_storage_preflight(
        root,
        "gptq_int4",
        resume_checkpoint=checkpoint,
    )
    after = {
        path.relative_to(root): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }

    assert report["passed"] is True
    assert report["source_artifact"] == str(artifact.resolve())
    assert report["source_artifact_bytes"] == source_size
    assert report["filesystems"]["run"]["required_bytes"] == run_required
    assert report["filesystems"]["system_temp"]["required_bytes"] == temp_required
    assert before == after


def test_bf16_uses_small_fixed_run_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_size = 17
    root = tmp_path / "run"
    _make_resume_checkpoint(root, "bf16", artifact_size=source_size)
    _snapshots(
        monkeypatch,
        run_free=HEADROOM_BYTES,
        temp_free=HEADROOM_BYTES + source_size,
    )

    report = screen_continuation_storage_preflight(root, "bf16")

    assert report["passed"] is True
    assert report["packed_condition"] is False
    assert report["filesystems"]["run"]["required_bytes"] == HEADROOM_BYTES
    assert report["filesystems"]["system_temp"]["required_bytes"] == (HEADROOM_BYTES + source_size)


def test_capacity_failure_is_structured_and_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source_size = 211
    root = tmp_path / "run"
    _make_resume_checkpoint(root, "awq_int4", artifact_size=source_size)
    run_required = 3 * source_size + HEADROOM_BYTES
    _snapshots(
        monkeypatch,
        run_free=run_required - 1,
        temp_free=HEADROOM_BYTES + source_size,
    )

    assert preflight.main([str(root), "awq_int4"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "fail"
    assert report["blockers"] == [
        {
            "code": "insufficient_run_filesystem_space",
            "deficit_bytes": 1,
            "free_bytes": run_required - 1,
            "required_bytes": run_required,
        }
    ]


def test_shared_filesystem_requires_sum_of_both_floors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_size = 307
    root = tmp_path / "run"
    _make_resume_checkpoint(root, "gguf_q8_0", artifact_size=source_size)
    run_required = 3 * source_size + HEADROOM_BYTES
    temp_required = source_size + HEADROOM_BYTES
    _snapshots(
        monkeypatch,
        run_free=run_required,
        temp_free=run_required,
        same_device=True,
    )

    report = screen_continuation_storage_preflight(root, "gguf_q8_0")

    assert report["filesystems"]["run"]["passed"] is True
    assert report["filesystems"]["system_temp"]["passed"] is True
    assert report["filesystems"]["same_device"] is True
    assert report["passed"] is False
    assert report["filesystems"]["shared_capacity_check"]["required_bytes"] == (
        run_required + temp_required
    )
    assert report["blockers"][0]["code"] == "insufficient_shared_filesystem_space"


def test_invalid_condition_fails_before_filesystem_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(_path: Path) -> dict[str, int | str]:
        raise AssertionError("invalid condition must fail before disk measurement")

    monkeypatch.setattr(preflight, "_filesystem_snapshot", forbidden)
    report = screen_continuation_storage_preflight(tmp_path, "gguf_q6_k")

    assert report["passed"] is False
    assert report["blockers"][0]["code"] == "invalid_preflight_input"
    assert "bf16, gguf_q8_0, awq_int4, gptq_int4, gptq_int8" in (report["blockers"][0]["message"])


def test_rejects_checkpoint_artifact_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "run"
    checkpoint, artifact = _make_resume_checkpoint(root, "gptq_int8", artifact_size=23)
    real_artifact = artifact.with_name("real.safetensors")
    artifact.rename(real_artifact)
    artifact.symlink_to(real_artifact.name)
    _snapshots(monkeypatch, run_free=10**12, temp_free=10**12)

    report = screen_continuation_storage_preflight(
        root,
        "gptq_int8",
        resume_checkpoint=checkpoint,
    )

    assert report["passed"] is False
    assert "must not traverse a symlink" in report["blockers"][0]["message"]


def test_rejects_noncanonical_checkpoint_path_even_with_matching_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "run"
    checkpoint, _artifact = _make_resume_checkpoint(
        root,
        "gptq_int4",
        artifact_size=29,
    )
    shadow = root / "shadow-round-0010.json"
    shadow.write_bytes(checkpoint.read_bytes())
    _snapshots(monkeypatch, run_free=10**12, temp_free=10**12)

    report = screen_continuation_storage_preflight(
        root,
        "gptq_int4",
        resume_checkpoint=shadow,
    )

    assert report["passed"] is False
    assert "exact registered pilot round-10 path" in report["blockers"][0]["message"]
