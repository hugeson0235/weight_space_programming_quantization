from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

import wsp_quant.editor_attempt_archive as attempt_archive
import wsp_quant.production as production
import wsp_quant.session as session_module
from wsp_quant.cli import build_parser
from wsp_quant.config import canonical_sha256
from wsp_quant.experiment import RunStage, StudyRun

ROOT = Path(__file__).resolve().parents[1]
SESSION = "pilot-gguf_q8_0-r1-31415"
CONTINUATION_SESSION = "screen-gguf_q8_0-r1-31415"
BF16_SESSION = "pilot-bf16-r1-31415"
CHECKPOINT_ID = "a" * 64
CONTINUATION_CHECKPOINT_ID = "d" * 64
REASON = "Preterminal editor failure; restart from pristine round zero."
CONTINUATION_REASON = "Preterminal continuation failure after round 10."


def _run(tmp_path: Path) -> StudyRun:
    return StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )


def _write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    path.write_bytes(raw)
    path.chmod(0o600)


def _audit(run: StudyRun, version: int, source: Path) -> dict[str, object]:
    source_raw = source.read_bytes()
    work = run.root / "editor_work" / SESSION
    return {
        "source_path": str(source),
        "destination_path": str(work / f"model.wsp-v{version:04d}.gguf"),
        "source_size": len(source_raw),
        "destination_size": len(source_raw),
        "source_sha256": hashlib.sha256(source_raw).hexdigest(),
        "destination_sha256": f"{version}" * 64,
        "patches": [
            {
                "offset": 1,
                "end": 3,
                "length": 2,
                "label": "fixture",
                "before_sha256": "b" * 64,
                "after_sha256": "c" * 64,
                "changed_bytes": 1,
            }
        ],
        "same_size": True,
        "unchanged_outside_ranges": True,
        "committed_at": "2026-11-27T00:00:00+00:00",
        "metadata": {"adapter": "GGUFAdapter"},
        "changed_bytes": 1,
    }


def _checkpoint(run: StudyRun) -> dict[str, object]:
    artifact_path = run.root / "editor_checkpoint_artifacts" / SESSION / "round-0000.current.gguf"
    artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    return {
        "checkpoint_id": CHECKPOINT_ID,
        "session_id": SESSION,
        "trajectory_id": "gguf_q8_0-r1-31415",
        "phase": "pilot",
        "condition": "gguf_q8_0",
        "replicate": 1,
        "run_id": 31415,
        "round_start": 0,
        "round_target": 0,
        "incremental_rounds": 0,
        "parent": None,
        "response_id": None,
        "resumable_editor": False,
        "api": {
            "continuation": None,
            "cumulative": {"requests": 0, "tool_rounds": 0, "cost_usd": "0"},
            "segment": {
                "requests": 0,
                "tool_rounds": 0,
                "cost_usd": "0",
                "transcript": [],
            },
        },
        "tool_audit": {
            "analysis_calls": 0,
            "commits": 0,
            "probe_rounds": 0,
            "probe_sequences": 0,
            "unique_logical_weights": 0,
        },
        "artifact": {
            "schema_version": 1,
            "kind": "reloadable_packed",
            "format": "gguf",
            "condition_id": "gguf_q8_0",
            "codec_id": "fixture-codec",
            "source_sha256": artifact_sha256,
            "store_token": artifact_sha256,
            "version_number": 0,
            "undo": None,
            "current": {
                "path": str(artifact_path.relative_to(run.root)),
                "sha256": artifact_sha256,
            },
        },
        "evaluation_binding": {"record_path": f"checkpoint_evaluations/{CHECKPOINT_ID}.json"},
    }


def _fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[StudyRun, dict[str, object]]:
    run = _run(tmp_path)
    source_artifact = run.root / "artifacts" / "gguf_q8_0" / "source.gguf"
    _write(source_artifact, b"pristine-q8-artifact")
    checkpoint_path = run.root / "editor_checkpoints" / SESSION / "round-0000.json"
    _write(checkpoint_path, b'{"fixture":"round-zero"}\n')
    checkpoint_artifact = (
        run.root / "editor_checkpoint_artifacts" / SESSION / "round-0000.current.gguf"
    )
    checkpoint_artifact.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.link(source_artifact, checkpoint_artifact)
    work = run.root / "editor_work" / SESSION
    first = json.dumps(_audit(run, 1, source_artifact), sort_keys=True).encode() + b"\n"
    second = json.dumps(_audit(run, 2, source_artifact), sort_keys=True).encode() + b"\n"
    _write(work / "commit-v0001.audit.json", first)
    _write(work / "commit-v0002.audit.json", second)
    bf16 = run.root / "editor_sessions" / f"{BF16_SESSION}.json"
    _write(bf16, b'{"completed":"bf16"}\n')
    _write(
        run.root / "editor_checkpoints" / BF16_SESSION / "round-0010.json",
        b'{"completed":"bf16-checkpoint"}\n',
    )
    _write(
        run.root / "editor_checkpoint_artifacts" / BF16_SESSION / "round-0010.npz",
        b"bf16-checkpoint-artifact",
    )
    _write(
        run.root / "editor_work" / BF16_SESSION / "session.audit.json",
        b'{"completed":"bf16-work"}\n',
    )
    checkpoint = _checkpoint(run)
    plan = SimpleNamespace(
        session_id=SESSION,
        phase="pilot",
        condition="gguf_q8_0",
        replicate=1,
        run_id=31415,
        rounds=10,
        required_measurement_rounds=(0, 10),
    )
    monkeypatch.setattr(attempt_archive, "_assert_run_integrity", lambda unused: None)
    monkeypatch.setattr(attempt_archive, "_planned_session", lambda *unused: plan)
    monkeypatch.setattr(
        attempt_archive,
        "_load_checkpoint_record",
        lambda *unused: checkpoint,
    )
    monkeypatch.setattr(
        attempt_archive,
        "BudgetManager",
        lambda: SimpleNamespace(snapshot=lambda: SimpleNamespace(active_reservations=0)),
    )
    monkeypatch.setitem(
        attempt_archive._PHASE_STAGE,
        "pilot",
        RunStage.PREREGISTERED,
    )
    return run, checkpoint


def _add_surviving_v2_and_v3_audit(run: StudyRun) -> bytes:
    work = run.root / "editor_work" / SESSION
    source = run.root / "artifacts" / "gguf_q8_0" / "source.gguf"
    derived = b"derived-v2-artifact!"
    assert len(derived) == source.stat().st_size
    destination = work / "model.wsp-v0002.gguf"

    second = _audit(run, 2, source)
    second["destination_sha256"] = hashlib.sha256(derived).hexdigest()
    _write(
        work / "commit-v0002.audit.json",
        json.dumps(second, sort_keys=True).encode() + b"\n",
    )
    _write(destination, derived)
    third = _audit(run, 3, destination)
    _write(
        work / "commit-v0003.audit.json",
        json.dumps(third, sort_keys=True).encode() + b"\n",
    )
    return derived


def _bound_audit(source: Path, destination: Path, destination_raw: bytes) -> dict[str, object]:
    source_raw = source.read_bytes()
    assert len(destination_raw) == len(source_raw)
    return {
        "source_path": str(source),
        "destination_path": str(destination),
        "source_size": len(source_raw),
        "destination_size": len(destination_raw),
        "source_sha256": hashlib.sha256(source_raw).hexdigest(),
        "destination_sha256": hashlib.sha256(destination_raw).hexdigest(),
        "patches": [
            {
                "offset": 1,
                "end": 3,
                "length": 2,
                "label": "continuation-fixture",
                "before_sha256": "b" * 64,
                "after_sha256": "c" * 64,
                "changed_bytes": 1,
            }
        ],
        "same_size": True,
        "unchanged_outside_ranges": True,
        "committed_at": "2026-11-29T00:00:00+00:00",
        "metadata": {"adapter": "GGUFAdapter"},
        "changed_bytes": 1,
    }


def _continuation_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    empty_current_checkpoint_directories: bool = False,
) -> tuple[StudyRun, dict[str, object], Path, Path]:
    run = _run(tmp_path)
    source_artifact = run.root / "artifacts" / "gguf_q8_0" / "source.gguf"
    source_raw = b"canonical-parent-v2"
    _write(source_artifact, source_raw)

    parent_checkpoint_path = run.root / "editor_checkpoints" / SESSION / "round-0010.json"
    _write(parent_checkpoint_path, b'{"fixture":"canonical-parent-r10"}\n')
    parent_artifact_path = (
        run.root / "editor_checkpoint_artifacts" / SESSION / "round-0010.current.gguf"
    )
    parent_artifact_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    parent_artifact_path.parent.chmod(0o700)
    os.link(source_artifact, parent_artifact_path)
    parent_sha256 = hashlib.sha256(source_raw).hexdigest()
    checkpoint: dict[str, object] = {
        "checkpoint_id": CONTINUATION_CHECKPOINT_ID,
        "session_id": SESSION,
        "trajectory_id": "gguf_q8_0-r1-31415",
        "phase": "pilot",
        "condition": "gguf_q8_0",
        "replicate": 1,
        "run_id": 31415,
        "round_start": 0,
        "round_target": 10,
        "incremental_rounds": 10,
        "response_id": "resp_fixture_parent",
        "resumable_editor": True,
        "artifact": {
            "schema_version": 1,
            "kind": "reloadable_packed",
            "format": "gguf",
            "condition_id": "gguf_q8_0",
            "codec_id": "fixture-codec",
            "source_sha256": parent_sha256,
            "store_token": parent_sha256,
            "version_number": 2,
            "undo": None,
            "current": {
                "path": str(parent_artifact_path.relative_to(run.root)),
                "sha256": parent_sha256,
            },
        },
    }

    work = run.root / "editor_work" / CONTINUATION_SESSION
    v3_path = work / "model.wsp-v0003.gguf"
    v4_path = work / "model.wsp-v0004.gguf"
    v3_raw = b"continuation-edit-3"
    v4_raw = b"continuation-edit-4"
    assert len(v3_raw) == len(v4_raw) == len(source_raw)
    _write(v3_path, v3_raw)
    _write(v4_path, v4_raw)
    _write(
        work / "commit-v0003.audit.json",
        json.dumps(_bound_audit(source_artifact, v3_path, v3_raw), sort_keys=True).encode() + b"\n",
    )
    _write(
        work / "commit-v0004.audit.json",
        json.dumps(_bound_audit(v3_path, v4_path, v4_raw), sort_keys=True).encode() + b"\n",
    )

    if empty_current_checkpoint_directories:
        for directory in (
            run.root / "editor_checkpoints" / CONTINUATION_SESSION,
            run.root / "editor_checkpoint_artifacts" / CONTINUATION_SESSION,
        ):
            directory.mkdir(parents=True, mode=0o700)
            directory.chmod(0o700)

    plan = SimpleNamespace(
        session_id=CONTINUATION_SESSION,
        trajectory_id="gguf_q8_0-r1-31415",
        phase="screen",
        condition="gguf_q8_0",
        replicate=1,
        run_id=31415,
        start_round=10,
        rounds=25,
        continuation_session_id=SESSION,
        required_measurement_rounds=(25,),
    )
    monkeypatch.setattr(attempt_archive, "_assert_run_integrity", lambda unused: None)
    monkeypatch.setattr(attempt_archive, "_planned_session", lambda *unused: plan)
    monkeypatch.setattr(
        attempt_archive,
        "_load_checkpoint_record",
        lambda unused_run, path: (
            checkpoint
            if Path(path) == parent_checkpoint_path
            else (_ for _ in ()).throw(AssertionError(f"unexpected checkpoint: {path}"))
        ),
    )
    monkeypatch.setattr(
        attempt_archive,
        "BudgetManager",
        lambda: SimpleNamespace(snapshot=lambda: SimpleNamespace(active_reservations=0)),
    )
    monkeypatch.setitem(
        attempt_archive._PHASE_STAGE,
        "screen",
        RunStage.PREREGISTERED,
    )
    return run, checkpoint, parent_checkpoint_path, parent_artifact_path


@pytest.mark.parametrize("empty_current_checkpoint_directories", [False, True])
def test_archives_incomplete_continuation_from_canonical_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    empty_current_checkpoint_directories: bool,
) -> None:
    run, checkpoint, parent_checkpoint_path, parent_artifact_path = _continuation_fixture(
        tmp_path,
        monkeypatch,
        empty_current_checkpoint_directories=empty_current_checkpoint_directories,
    )
    parent_before = {
        parent_checkpoint_path: (
            parent_checkpoint_path.stat().st_ino,
            hashlib.sha256(parent_checkpoint_path.read_bytes()).hexdigest(),
        ),
        parent_artifact_path: (
            parent_artifact_path.stat().st_ino,
            hashlib.sha256(parent_artifact_path.read_bytes()).hexdigest(),
        ),
    }

    preview = attempt_archive.archive_incomplete_editor_attempt(
        run,
        CONTINUATION_SESSION,
        reason=CONTINUATION_REASON,
    )

    assert preview["start_round"] == 10
    assert preview["target_round"] == 25
    assert preview["continuation_session_id"] == SESSION
    assert preview["checkpoint_id"] == checkpoint["checkpoint_id"]
    assert preview["checkpoint_anchor"]["role"] == "canonical_continuation_parent"
    assert preview["checkpoint_anchor"]["record_path"] == str(
        parent_checkpoint_path.relative_to(run.root)
    )
    assert preview["work_chain"]["anchor_artifact_version"] == 2
    assert preview["work_chain"]["commit_versions"] == [3, 4]
    assert preview["work_chain"]["surviving_versions"] == [3, 4]
    assert len(preview["files"]) == 4
    expected_present = {f"editor_work/{CONTINUATION_SESSION}"}
    if empty_current_checkpoint_directories:
        expected_present.update(
            {
                f"editor_checkpoints/{CONTINUATION_SESSION}",
                f"editor_checkpoint_artifacts/{CONTINUATION_SESSION}",
            }
        )
    assert set(preview["source_directories_present"]) == expected_present
    assert (
        set(preview["source_directories_absent"])
        == {f"{category}/{CONTINUATION_SESSION}" for category in attempt_archive._SOURCE_CATEGORIES}
        - expected_present
    )

    result = attempt_archive.archive_incomplete_editor_attempt(
        run,
        CONTINUATION_SESSION,
        reason=CONTINUATION_REASON,
        execute=True,
    )

    for path, identity in parent_before.items():
        assert path.is_file()
        assert (path.stat().st_ino, hashlib.sha256(path.read_bytes()).hexdigest()) == identity
    attempt = run.root / result["archive_root"]
    archived_work = attempt / "editor_work" / CONTINUATION_SESSION
    assert {path.name for path in archived_work.iterdir()} == {
        "commit-v0003.audit.json",
        "commit-v0004.audit.json",
        "model.wsp-v0003.gguf",
        "model.wsp-v0004.gguf",
    }
    for category in attempt_archive._SOURCE_CATEGORIES:
        assert not (run.root / category / CONTINUATION_SESSION).exists()
    for category in attempt_archive._SOURCE_CATEGORIES[:2]:
        archived = attempt / category / CONTINUATION_SESSION
        assert archived.is_dir() is empty_current_checkpoint_directories
    assert attempt_archive.validate_editor_attempt_archives(run) == {
        "archive_count": 1,
        "archived_file_count": 4,
    }


def test_rejects_continuation_work_not_anchored_at_parent_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint, _parent_checkpoint, _parent_artifact = _continuation_fixture(
        tmp_path,
        monkeypatch,
    )
    (run.root / "editor_work" / CONTINUATION_SESSION / "commit-v0003.audit.json").unlink()

    with pytest.raises(
        attempt_archive.EditorAttemptArchiveError,
        match="sequence contains a gap",
    ):
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            CONTINUATION_SESSION,
            reason=CONTINUATION_REASON,
        )


def test_archive_validator_detects_changed_continuation_parent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint, parent_checkpoint_path, _parent_artifact = _continuation_fixture(
        tmp_path, monkeypatch
    )
    attempt_archive.archive_incomplete_editor_attempt(
        run,
        CONTINUATION_SESSION,
        reason=CONTINUATION_REASON,
        execute=True,
    )
    _write(parent_checkpoint_path, b'{"fixture":"tampered-parent-r10"}\n')

    with pytest.raises(
        attempt_archive.EditorAttemptArchiveError,
        match="Continuation parent anchor changed",
    ):
        attempt_archive.validate_editor_attempt_archives(run)


def _archive_empty_second_continuation_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[StudyRun, Path, dict[str, object]]:
    run, _checkpoint, _parent_checkpoint, _parent_artifact = _continuation_fixture(
        tmp_path,
        monkeypatch,
    )
    attempt_archive.archive_incomplete_editor_attempt(
        run,
        CONTINUATION_SESSION,
        reason=CONTINUATION_REASON,
        execute=True,
    )
    work = run.root / "editor_work" / CONTINUATION_SESSION
    work.mkdir(parents=True, mode=0o700)
    work.chmod(0o700)

    preview = dict(
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            CONTINUATION_SESSION,
            reason="Retry failed before its first local commit.",
        )
    )
    result = dict(
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            CONTINUATION_SESSION,
            reason="Retry failed before its first local commit.",
            execute=True,
        )
    )
    return run, run.root / str(result["archive_root"]), preview


def test_archives_empty_continuation_work_as_second_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, attempt, preview = _archive_empty_second_continuation_attempt(
        tmp_path,
        monkeypatch,
    )

    assert preview["attempt_number"] == 2
    assert preview["files"] == []
    assert preview["files_sha256"] == canonical_sha256([])
    assert preview["work_chain"]["commit_versions"] == []
    assert preview["work_chain"]["commit_audits"] == []
    assert preview["work_chain"]["surviving_versions"] == []
    assert preview["source_directories_present"] == [f"editor_work/{CONTINUATION_SESSION}"]
    assert preview["source_directories_absent"] == [
        f"editor_checkpoints/{CONTINUATION_SESSION}",
        f"editor_checkpoint_artifacts/{CONTINUATION_SESSION}",
    ]

    archived_work = attempt / "editor_work" / CONTINUATION_SESSION
    assert archived_work.is_dir()
    assert list(archived_work.iterdir()) == []
    assert not (run.root / "editor_work" / CONTINUATION_SESSION).exists()
    manifest = json.loads((attempt / "manifest.json").read_text())
    event = json.loads((run.root / StudyRun.EVENT_FILE).read_text().splitlines()[-1])["payload"]
    assert manifest["files"] == []
    assert manifest["files_sha256"] == canonical_sha256([])
    assert event["files_sha256"] == canonical_sha256([])
    assert event["archived_file_count"] == 0
    assert event["source_directories_present"] == manifest["source_directories_present"]
    assert event["source_directories_absent"] == manifest["source_directories_absent"]
    assert attempt_archive.validate_editor_attempt_archives(run) == {
        "archive_count": 2,
        "archived_file_count": 4,
    }


def test_empty_inventory_requires_work_only_directory_layout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint, _parent_checkpoint, _parent_artifact = _continuation_fixture(
        tmp_path,
        monkeypatch,
    )
    attempt_archive.archive_incomplete_editor_attempt(
        run,
        CONTINUATION_SESSION,
        reason=CONTINUATION_REASON,
        execute=True,
    )
    for category in attempt_archive._SOURCE_CATEGORIES:
        directory = run.root / category / CONTINUATION_SESSION
        directory.mkdir(parents=True, mode=0o700)
        directory.chmod(0o700)

    with pytest.raises(
        attempt_archive.EditorAttemptArchiveError,
        match="contains no partial files",
    ):
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            CONTINUATION_SESSION,
            reason="Retry failed before its first local commit.",
        )


@pytest.mark.parametrize(
    "tamper",
    ["missing-directory", "extra-directory", "extra-file", "manifest"],
)
def test_empty_continuation_archive_rejects_layout_or_record_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
) -> None:
    run, attempt, _preview = _archive_empty_second_continuation_attempt(
        tmp_path,
        monkeypatch,
    )
    archived_work = attempt / "editor_work" / CONTINUATION_SESSION
    if tamper == "missing-directory":
        archived_work.rmdir()
        message = "directory layout changed"
    elif tamper == "extra-directory":
        extra = archived_work / "unexpected"
        extra.mkdir(mode=0o700)
        message = "directory layout changed"
    elif tamper == "extra-file":
        _write(archived_work / "unexpected.json", b"{}\n")
        message = "unknown files"
    else:
        manifest_path = attempt / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["source_directories_absent"] = []
        _write(manifest_path, json.dumps(manifest, sort_keys=True).encode() + b"\n")
        message = "identity is invalid"

    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match=message):
        attempt_archive.validate_editor_attempt_archives(run)


def _tree_identity(root: Path) -> dict[str, tuple[int, str | None]]:
    result = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_file():
            result[relative] = (
                stat.S_IMODE(path.stat().st_mode),
                hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        else:
            result[relative] = (stat.S_IMODE(path.stat().st_mode), None)
    return result


def test_dry_run_is_read_only_and_execute_moves_only_the_named_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    before = _tree_identity(run.root)
    q8_source = run.root / "artifacts" / "gguf_q8_0" / "source.gguf"
    q8_source_identity = (
        q8_source.stat().st_ino,
        q8_source.stat().st_nlink,
        q8_source.stat().st_size,
        hashlib.sha256(q8_source.read_bytes()).hexdigest(),
    )
    bf16_paths = (
        run.root / "editor_sessions" / f"{BF16_SESSION}.json",
        run.root / "editor_checkpoints" / BF16_SESSION,
        run.root / "editor_checkpoint_artifacts" / BF16_SESSION,
        run.root / "editor_work" / BF16_SESSION,
    )
    bf16_before = {
        str(path): _tree_identity(path) if path.is_dir() else path.read_bytes()
        for path in bf16_paths
    }

    preview = attempt_archive.archive_incomplete_editor_attempt(
        run,
        SESSION,
        reason=REASON,
    )

    assert _tree_identity(run.root) == before
    assert preview["eligible"] is True
    assert preview["executed"] is False
    assert preview["attempt_number"] == 1
    assert len(preview["files"]) == 4
    result = attempt_archive.archive_incomplete_editor_attempt(
        run,
        SESSION,
        reason=REASON,
        execute=True,
    )

    attempt = run.root / "aborted_editor_attempts" / SESSION / "attempt-1"
    assert result["executed"] is True
    assert (attempt / "intent.json").is_file()
    assert (attempt / "manifest.json").is_file()
    assert (attempt / "editor_checkpoints" / SESSION / "round-0000.json").is_file()
    assert (attempt / "editor_checkpoint_artifacts" / SESSION / "round-0000.current.gguf").is_file()
    for category in attempt_archive._SOURCE_CATEGORIES:
        assert not (run.root / category / SESSION).exists()
    assert (
        q8_source.stat().st_ino,
        q8_source.stat().st_nlink,
        q8_source.stat().st_size,
        hashlib.sha256(q8_source.read_bytes()).hexdigest(),
    ) == q8_source_identity
    for path in bf16_paths:
        observed = _tree_identity(path) if path.is_dir() else path.read_bytes()
        assert observed == bf16_before[str(path)]
    assert attempt_archive.validate_editor_attempt_archives(run) == {
        "archive_count": 1,
        "archived_file_count": 4,
    }
    event = json.loads((run.root / StudyRun.EVENT_FILE).read_text().splitlines()[-1])
    assert event["event_type"] == "incomplete_editor_attempt_archived"
    assert event["payload"]["reason"] == REASON
    assert event["payload"]["archive_operation_editor_api_calls"] == 0
    assert event["payload"]["archive_operation_inference_requests"] == 0


def test_event_failure_rolls_back_every_move_and_new_archive_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    source_before = {
        category: _tree_identity(run.root / category / SESSION)
        for category in attempt_archive._SOURCE_CATEGORIES
    }

    def fail_event(*unused: object, **unused_keywords: object) -> str:
        raise RuntimeError("event append failed")

    monkeypatch.setattr(StudyRun, "_append_event", fail_event)
    with pytest.raises(RuntimeError, match="event append failed"):
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            SESSION,
            reason=REASON,
            execute=True,
        )

    for category, identity in source_before.items():
        assert _tree_identity(run.root / category / SESSION) == identity
    assert not (run.root / "aborted_editor_attempts").exists()


@pytest.mark.parametrize("terminal_kind", ["session", "round10", "evaluation"])
def test_rejects_terminal_or_evaluated_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal_kind: str,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    if terminal_kind == "session":
        _write(run.root / "editor_sessions" / f"{SESSION}.json", b"{}\n")
    elif terminal_kind == "round10":
        _write(
            run.root / "editor_checkpoints" / SESSION / "round-0010.json",
            b"{}\n",
        )
    else:
        _write(
            run.root / "checkpoint_evaluations" / f"{CHECKPOINT_ID}.json",
            b"{}\n",
        )

    with pytest.raises(attempt_archive.EditorAttemptArchiveError):
        attempt_archive.archive_incomplete_editor_attempt(run, SESSION, reason=REASON)


def test_rejects_unknown_work_file_symlink_surviving_artifact_and_secret_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    work = run.root / "editor_work" / SESSION
    _write(work / "unexpected.txt", b"unsafe")
    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match="Unexpected file"):
        attempt_archive.archive_incomplete_editor_attempt(run, SESSION, reason=REASON)
    (work / "unexpected.txt").unlink()

    (work / "unsafe-link").symlink_to(work / "commit-v0001.audit.json")
    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match="regular files"):
        attempt_archive.archive_incomplete_editor_attempt(run, SESSION, reason=REASON)
    (work / "unsafe-link").unlink()

    _write(work / "model.wsp-v0001.gguf", b"derived")
    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match="differs"):
        attempt_archive.archive_incomplete_editor_attempt(run, SESSION, reason=REASON)
    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match="API secret"):
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            SESSION,
            reason="failure sk-proj-this-is-a-secret-token",
        )


def test_archives_exact_audit_bound_derived_source_chain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    derived = _add_surviving_v2_and_v3_audit(run)

    preview = attempt_archive.archive_incomplete_editor_attempt(
        run,
        SESSION,
        reason=REASON,
    )

    assert preview["executed"] is False
    assert len(preview["files"]) == 6
    assert any(
        record["source_path"].endswith("model.wsp-v0002.gguf")
        and record["sha256"] == hashlib.sha256(derived).hexdigest()
        for record in preview["files"]
    )

    result = attempt_archive.archive_incomplete_editor_attempt(
        run,
        SESSION,
        reason=REASON,
        execute=True,
    )
    archived = run.root / result["archive_root"] / "editor_work" / SESSION / "model.wsp-v0002.gguf"
    assert archived.read_bytes() == derived
    assert not (run.root / "editor_work" / SESSION).exists()
    assert attempt_archive.validate_editor_attempt_archives(run) == {
        "archive_count": 1,
        "archived_file_count": 6,
    }


@pytest.mark.parametrize("kind", ["unbound-version", "unbound-path", "mismatched"])
def test_rejects_unbound_or_mismatched_surviving_derived_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    work = run.root / "editor_work" / SESSION
    if kind == "unbound-version":
        _write(work / "model.wsp-v0003.gguf", b"x" * 20)
        message = "not bound"
    elif kind == "unbound-path":
        _write(work / "other.wsp-v0002.gguf", b"x" * 20)
        message = "not bound"
    else:
        _write(work / "model.wsp-v0002.gguf", b"x" * 20)
        message = "differs"

    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match=message):
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            SESSION,
            reason=REASON,
        )


def test_rejects_derived_source_not_bound_to_prior_audit_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    _add_surviving_v2_and_v3_audit(run)
    third_path = run.root / "editor_work" / SESSION / "commit-v0003.audit.json"
    third = json.loads(third_path.read_text())
    third["source_sha256"] = "f" * 64
    _write(third_path, json.dumps(third, sort_keys=True).encode() + b"\n")

    with pytest.raises(
        attempt_archive.EditorAttemptArchiveError,
        match="not bound to a prior destination",
    ):
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            SESSION,
            reason=REASON,
        )


def test_rejects_symlinked_source_ancestor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    work_root = run.root / "editor_work"
    external = tmp_path / "external-editor-work"
    work_root.rename(external)
    work_root.symlink_to(external, target_is_directory=True)

    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match="symlinks"):
        attempt_archive.archive_incomplete_editor_attempt(run, SESSION, reason=REASON)


def test_rejects_missing_audit_destination_with_parent_traversal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    audit_path = run.root / "editor_work" / SESSION / "commit-v0001.audit.json"
    payload = json.loads(audit_path.read_text())
    payload["destination_path"] = str(
        run.root / "editor_work" / "missing" / ".." / ".." / "escaped.gguf"
    )
    _write(audit_path, json.dumps(payload, sort_keys=True).encode() + b"\n")

    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match="unsafe"):
        attempt_archive.archive_incomplete_editor_attempt(run, SESSION, reason=REASON)


def test_rejects_active_budget_reservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        attempt_archive,
        "BudgetManager",
        lambda: SimpleNamespace(snapshot=lambda: SimpleNamespace(active_reservations=1)),
    )

    with pytest.raises(
        attempt_archive.EditorAttemptArchiveError,
        match="active reservations",
    ):
        attempt_archive.archive_incomplete_editor_attempt(run, SESSION, reason=REASON)


def test_concurrent_extra_file_is_detected_before_event_and_rolled_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    original_rename = attempt_archive.os.rename
    injected = False

    def racing_rename(source: Path, destination: Path) -> None:
        nonlocal injected
        original_rename(source, destination)
        if not injected and Path(source) == run.root / "editor_checkpoints" / SESSION:
            injected = True
            _write(
                run.root / "editor_work" / SESSION / "concurrently-added.txt",
                b"raced",
            )

    monkeypatch.setattr(attempt_archive.os, "rename", racing_rename)
    with pytest.raises(
        attempt_archive.EditorAttemptArchiveError,
        match="inventory changed",
    ):
        attempt_archive.archive_incomplete_editor_attempt(
            run,
            SESSION,
            reason=REASON,
            execute=True,
        )

    assert (run.root / "editor_work" / SESSION / "concurrently-added.txt").read_bytes() == b"raced"
    assert not (run.root / "aborted_editor_attempts").exists()
    assert not any(
        json.loads(line).get("event_type") == "incomplete_editor_attempt_archived"
        for line in (run.root / StudyRun.EVENT_FILE).read_text().splitlines()
    )


def test_archive_waits_for_run_lock_before_inspecting_editor_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    holder_ready = threading.Event()
    release_holder = threading.Event()
    prepare_entered = threading.Event()
    original_prepare = attempt_archive._prepare_attempt

    def signal_prepare(*args: object, **kwargs: object):
        prepare_entered.set()
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(attempt_archive, "_prepare_attempt", signal_prepare)

    def hold_editor_lock() -> None:
        with run._locked():
            holder_ready.set()
            assert release_holder.wait(5)

    holder = threading.Thread(target=hold_editor_lock)
    holder.start()
    assert holder_ready.wait(5)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            attempt_archive.archive_incomplete_editor_attempt,
            run,
            SESSION,
            reason=REASON,
        )
        assert not prepare_entered.wait(0.1)
        _write(run.root / "editor_sessions" / f"{SESSION}.json", b"{}\n")
        release_holder.set()
        with pytest.raises(
            attempt_archive.EditorAttemptArchiveError,
            match="Terminal session",
        ):
            future.result(timeout=5)
    holder.join(timeout=5)
    assert not holder.is_alive()


def test_paid_session_wrapper_holds_same_run_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    observed: list[bool] = []

    def fake_session(*unused: object, **unused_kwargs: object):
        import fcntl

        with (run.root / StudyRun.LOCK_FILE).open("a+") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                observed.append(True)
            else:
                observed.append(False)
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return SimpleNamespace(), run.root / "unused.json"

    monkeypatch.setattr(session_module, "_run_editor_session", fake_session)
    factory = SimpleNamespace(toolbox=SimpleNamespace(probes=None), cleanup=None)
    session_module.run_editor_session(
        run,
        factory,
        phase="pilot",
        condition="gguf_q8_0",
        replicate=1,
    )
    assert observed == [True]


def test_archive_validator_detects_archived_file_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _checkpoint_payload = _fixture(tmp_path, monkeypatch)
    attempt_archive.archive_incomplete_editor_attempt(
        run,
        SESSION,
        reason=REASON,
        execute=True,
    )
    path = (
        run.root
        / "aborted_editor_attempts"
        / SESSION
        / "attempt-1"
        / "editor_work"
        / SESSION
        / "commit-v0001.audit.json"
    )
    path.write_bytes(path.read_bytes() + b"tamper")
    path.chmod(0o600)

    with pytest.raises(attempt_archive.EditorAttemptArchiveError, match="changed"):
        attempt_archive.validate_editor_attempt_archives(run)


def test_production_integrity_calls_archive_validator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    calls: list[StudyRun] = []
    monkeypatch.setattr(
        attempt_archive,
        "validate_editor_attempt_archives",
        calls.append,
    )
    production._assert_run_integrity(run)
    assert calls == [run]


def test_cli_is_dry_run_by_default_and_requires_reason() -> None:
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "archive-incomplete-editor-attempt",
            "run",
            SESSION,
            "--reason",
            REASON,
        ]
    )
    assert parsed.execute is False
    assert parsed.func.__name__ == "command_archive_incomplete_editor_attempt"
