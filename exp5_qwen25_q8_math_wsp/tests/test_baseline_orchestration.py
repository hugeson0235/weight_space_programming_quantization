from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import wsp_quant.baseline_orchestration as orchestration
from wsp_quant.cli import main
from wsp_quant.config import canonical_sha256
from wsp_quant.experiment import RunStage, StudyRun
from wsp_quant.production import BASELINE_CONDITIONS

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path: Path) -> StudyRun:
    return StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )


def _completeness(
    *,
    completed: tuple[str, ...] = (),
    progress: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    missing = [condition for condition in BASELINE_CONDITIONS if condition not in completed]
    return {
        "complete": not missing,
        "expected_total": len(BASELINE_CONDITIONS),
        "validated_total": len(completed),
        "missing_total": len(missing),
        "validated_conditions": list(completed),
        "missing_conditions": missing,
        "active_progress_total": len(progress or []),
        "progress": list(progress or []),
    }


def _progress(condition: str, completed_items: int) -> dict[str, Any]:
    return {
        "condition": condition,
        "status": "in_progress",
        "completed_items": completed_items,
        "total_items": 2048,
        "remaining_items": 2048 - completed_items,
        "completion_fraction": completed_items / 2048,
        "artifact_id": condition,
        "artifact_sha256": "1" * 64,
        "runtime_id": "2" * 64,
        "journal_id": "3" * 64,
        "chain_tip_sha256": "4" * 64,
    }


def _matrix_status(completed: set[str]) -> dict[str, Any]:
    rows = []
    for ordinal, condition in enumerate(BASELINE_CONDITIONS, start=1):
        is_complete = condition in completed
        rows.append(
            {
                "ordinal": ordinal,
                "condition": condition,
                "status": "completed" if is_complete else "pending",
                "completed_items": 2048 if is_complete else 0,
                "total_items": 2048,
                "remaining_items": 0 if is_complete else 2048,
                "runtime_id": None,
                "journal_id": None,
                "baseline_sha256": "a" * 64 if is_complete else None,
            }
        )
    next_condition = next(
        (condition for condition in BASELINE_CONDITIONS if condition not in completed),
        None,
    )
    return {
        "schema_version": 1,
        "run": "/fixture/run",
        "stage": "artifacts_verified",
        "condition_order": list(BASELINE_CONDITIONS),
        "complete": next_condition is None,
        "completed_total": len(completed),
        "remaining_total": len(BASELINE_CONDITIONS) - len(completed),
        "next_condition": next_condition,
        "conditions": rows,
        "final_data_opened": False,
        "editor_api_calls": 0,
    }


def test_status_is_read_only_ordered_and_combines_completed_with_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    baseline_root = run.root / "baselines"
    baseline_root.mkdir()
    completed_path = baseline_root / "bf16.json"
    completed_path.write_text("{}\n", encoding="utf-8")
    completed_path.chmod(0o600)
    monkeypatch.setattr(
        orchestration,
        "visible_baseline_completeness",
        lambda unused: _completeness(
            completed=("bf16",),
            progress=[_progress("gguf_q2_k", 46)],
        ),
    )
    before = {
        path.relative_to(run.root).as_posix(): (path.stat().st_mode, path.stat().st_mtime_ns)
        for path in run.root.rglob("*")
    }

    status = orchestration.visible_baseline_matrix_status(run)

    after = {
        path.relative_to(run.root).as_posix(): (path.stat().st_mode, path.stat().st_mtime_ns)
        for path in run.root.rglob("*")
    }
    assert before == after
    assert status["condition_order"] == list(BASELINE_CONDITIONS)
    assert status["next_condition"] == "gguf_q2_k"
    assert status["completed_total"] == 1
    assert status["editor_api_calls"] == 0
    assert status["conditions"][0]["status"] == "completed"
    assert status["conditions"][1]["status"] == "in_progress"
    assert status["conditions"][1]["completed_items"] == 46


def test_status_cli_is_read_only_and_continuation_requires_execute(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_path = tmp_path / "cli-run"
    assert main(["init", str(run_path)]) == 0
    capsys.readouterr()

    assert main(["visible-baseline-status", str(run_path)]) == 0
    status_output = capsys.readouterr()
    assert '"completed_total": 0' in status_output.out
    assert '"editor_api_calls": 0' in status_output.out
    assert status_output.err == ""

    assert main(["visible-baselines", str(run_path), "--continue"]) == 1
    denied = capsys.readouterr()
    assert denied.out == ""
    assert "without --execute" in denied.err


def test_status_rejects_non_owner_only_completed_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    baseline_root = run.root / "baselines"
    baseline_root.mkdir()
    path = baseline_root / "bf16.json"
    path.write_text("{}\n", encoding="utf-8")
    path.chmod(0o640)
    monkeypatch.setattr(
        orchestration,
        "visible_baseline_completeness",
        lambda unused: _completeness(completed=("bf16",)),
    )

    with pytest.raises(orchestration.BaselineOrchestrationError, match="owner-only"):
        orchestration.visible_baseline_matrix_status(run)


def test_continue_runs_one_condition_at_a_time_in_registered_order_and_inherits_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = {"gguf_q2_k", "gguf_q3_k_m"}
    completed = set(BASELINE_CONDITIONS).difference(missing)
    events: list[dict[str, Any]] = []
    calls: list[tuple[str, ...]] = []
    preflight_calls: list[dict[str, Any]] = []
    monkeypatch.setenv("WSP_TEST_CALLER_RUNTIME", "isolated-cuda-runtime")
    monkeypatch.setattr(
        orchestration,
        "visible_baseline_matrix_status",
        lambda unused: _matrix_status(completed),
    )

    def preflight(unused_run: object, status: dict[str, Any]) -> dict[str, Any]:
        preflight_calls.append(status)
        return {
            "conditions_checked": 2,
            "runtime_journals_checked": 0,
            "model_loads": 0,
            "editor_api_calls": 0,
        }

    monkeypatch.setattr(orchestration, "_preflight_visible_baseline_matrix", preflight)

    def runner(unused_run: object, *, conditions: tuple[str, ...]):
        assert os.environ["WSP_TEST_CALLER_RUNTIME"] == "isolated-cuda-runtime"
        assert len(conditions) == 1
        calls.append(conditions)
        completed.add(conditions[0])
        return ({"condition": conditions[0]},)

    final = orchestration.continue_visible_baseline_matrix(
        object(),
        event_sink=events.append,
        runner=runner,
    )

    assert len(preflight_calls) == 1
    assert calls == [("gguf_q2_k",), ("gguf_q3_k_m",)]
    assert [event["condition"] for event in events if event["event"] == "condition_start"] == [
        "gguf_q2_k",
        "gguf_q3_k_m",
    ]
    assert [event["condition"] for event in events if event["event"] == "condition_complete"] == [
        "gguf_q2_k",
        "gguf_q3_k_m",
    ]
    assert final["complete"] is True
    assert final["editor_api_calls"] == 0


def test_continue_fails_before_preflight_or_execution_on_invalid_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = {"preflight": False, "runner": False}

    def invalid_status(unused: object):
        raise orchestration.BaselineOrchestrationError("invalid journal")

    def preflight(unused_run: object, unused_status: object):
        called["preflight"] = True

    def runner(unused_run: object, *, conditions: tuple[str, ...]):
        called["runner"] = True
        return ()

    monkeypatch.setattr(orchestration, "visible_baseline_matrix_status", invalid_status)
    monkeypatch.setattr(orchestration, "_preflight_visible_baseline_matrix", preflight)

    with pytest.raises(orchestration.BaselineOrchestrationError, match="invalid journal"):
        orchestration.continue_visible_baseline_matrix(object(), runner=runner)
    assert called == {"preflight": False, "runner": False}


def test_preflight_rejects_runtime_mismatch_before_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completed = set(BASELINE_CONDITIONS).difference({"gguf_q2_k"})
    status = _matrix_status(completed)
    q2 = status["conditions"][1]
    q2["status"] = "in_progress"
    q2["completed_items"] = 46
    q2["remaining_items"] = 2002
    q2["runtime_id"] = "2" * 64
    run = SimpleNamespace(stage=RunStage.ARTIFACTS_VERIFIED)
    backend = SimpleNamespace(close=lambda: None)
    artifact = SimpleNamespace(artifact_id="gguf_q2_k")
    monkeypatch.setattr(orchestration, "_assert_run_integrity", lambda unused: None)
    monkeypatch.setattr(
        orchestration,
        "load_visible_probe_data",
        lambda unused: SimpleNamespace(cases=(None,) * 2048),
    )
    monkeypatch.setattr(orchestration, "verified_artifact", lambda unused, condition: artifact)
    monkeypatch.setattr(orchestration, "_preflight_runtime", lambda condition: None)
    monkeypatch.setattr(
        orchestration,
        "_build_baseline_backend",
        lambda *args: (backend, None),
    )
    current_runtime = {"backend": "cuda", "condition": "gguf_q2_k"}
    assert canonical_sha256(current_runtime) != q2["runtime_id"]
    monkeypatch.setattr(
        orchestration,
        "_runtime_metadata",
        lambda unused_backend, condition: current_runtime,
    )

    with pytest.raises(orchestration.BaselineOrchestrationError, match="does not match"):
        orchestration._preflight_visible_baseline_matrix(run, status)  # type: ignore[arg-type]
