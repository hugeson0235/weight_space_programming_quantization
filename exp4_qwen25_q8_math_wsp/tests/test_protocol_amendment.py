from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

import pytest

import wsp_quant.experiment as experiment_module
from wsp_quant.config import canonical_json
from wsp_quant.experiment import ExperimentError, RunStage, StudyRun
from wsp_quant.protocol_amendment import main as amendment_main
from wsp_quant.session import EditorFactoryResult, SessionError, run_editor_session

ROOT = Path(__file__).resolve().parents[1]


def _legacy_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    advance_artifacts: bool = True,
) -> StudyRun:
    """Create the exact legacy root schema without using a migration path."""

    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    state = dict(run.state)
    state.pop("final_source_selection_rule")
    state.pop("protocol_amendments")
    (run.root / StudyRun.STATE_FILE).write_text(canonical_json(state) + "\n", encoding="utf-8")

    event_path = run.root / StudyRun.EVENT_FILE
    root_event = json.loads(event_path.read_text(encoding="utf-8"))
    root_event["payload"].pop("final_source_selection_rule")
    root_event.pop("event_sha256")
    root_event["event_sha256"] = hashlib.sha256(canonical_json(root_event).encode()).hexdigest()
    event_path.write_text(canonical_json(root_event) + "\n", encoding="utf-8")
    event_path.chmod(0o600)
    run.root.chmod(0o700)
    if advance_artifacts:
        monkeypatch.setattr(
            StudyRun,
            "_artifact_evidence",
            lambda unused: {
                "verified_artifacts": 11,
                "checksum_record_sha256": "a" * 64,
            },
        )
        run.advance(
            RunStage.ARTIFACTS_VERIFIED,
            run.derive_transition_evidence(RunStage.ARTIFACTS_VERIFIED),
        )
    return run


def test_legacy_root_remains_readable_but_rule_is_not_silently_injected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _legacy_run(tmp_path, monkeypatch)
    before_state = (run.root / StudyRun.STATE_FILE).read_bytes()
    before_events = (run.root / StudyRun.EVENT_FILE).read_bytes()

    run.verify_event_chain()

    assert "final_source_selection_rule" not in run.state
    assert (run.root / StudyRun.STATE_FILE).read_bytes() == before_state
    assert (run.root / StudyRun.EVENT_FILE).read_bytes() == before_events
    with pytest.raises(ExperimentError, match="explicit pre-editor"):
        run.require_final_source_selection_rule()


def test_dry_run_is_read_only_and_reports_hashed_prerequisites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _legacy_run(tmp_path, monkeypatch)
    before_state = (run.root / StudyRun.STATE_FILE).read_bytes()
    before_events = (run.root / StudyRun.EVENT_FILE).read_bytes()

    report = run.amend_final_source_selection_rule()

    assert report["status"] == "eligible"
    assert report["eligible"] is True
    assert report["executed"] is False
    assert report["prerequisite_evidence"]["stage"] == "artifacts_verified"
    assert report["prerequisite_evidence"]["editor_api_calls"] == 0
    assert all(
        count == 0 for count in report["prerequisite_evidence"]["protected_output_entries"].values()
    )
    assert len(report["prerequisite_evidence_sha256"]) == 64
    assert len(report["event_payload_sha256"]) == 64
    assert (run.root / StudyRun.STATE_FILE).read_bytes() == before_state
    assert (run.root / StudyRun.EVENT_FILE).read_bytes() == before_events


def test_execute_appends_amendment_preserves_root_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _legacy_run(tmp_path, monkeypatch)
    original_root_line = (
        (run.root / StudyRun.EVENT_FILE).read_text(encoding="utf-8").splitlines()[0]
    )

    applied = run.amend_final_source_selection_rule(execute=True)

    assert applied["status"] == "applied"
    assert applied["executed"] is True
    assert len(applied["event_sha256"]) == 64
    assert (
        run.state["final_source_selection_rule"]
        == "lowest_preregistered_replicate_then_run_id_then_trajectory_id/v1"
    )
    assert len(run.state["protocol_amendments"]) == 1
    assert (run.root / StudyRun.EVENT_FILE).read_text(encoding="utf-8").splitlines()[0] == (
        original_root_line
    )
    run.verify_event_chain()
    run.require_final_source_selection_rule()

    before_state = (run.root / StudyRun.STATE_FILE).read_bytes()
    before_events = (run.root / StudyRun.EVENT_FILE).read_bytes()
    repeated = run.amend_final_source_selection_rule(execute=True)
    assert repeated["status"] == "already_active"
    assert repeated["source"] == "hash_chained_amendment"
    assert (run.root / StudyRun.STATE_FILE).read_bytes() == before_state
    assert (run.root / StudyRun.EVENT_FILE).read_bytes() == before_events


def test_editor_baseline_transition_and_freeze_fail_before_amendment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _legacy_run(tmp_path, monkeypatch)
    with pytest.raises(ExperimentError, match="before leaving artifacts_verified"):
        run.advance(RunStage.BASELINES_COMPLETE, StudyRun.seal_evidence({}))

    with pytest.raises(SessionError, match="active source-rule"):
        run_editor_session(
            run,
            EditorFactoryResult(toolbox=None, quantization={}, baseline_metrics={}),  # type: ignore[arg-type]
            phase="pilot",
            condition="bf16",
            replicate=1,
        )

    monkeypatch.setattr(
        StudyRun,
        "stage",
        property(lambda unused_self: RunStage.CONFIRM_COMPLETE),
    )
    with pytest.raises(ExperimentError, match="explicit pre-editor"):
        run.record_frozen_patches([])


def test_amendment_fails_closed_after_editor_or_checkpoint_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _legacy_run(tmp_path, monkeypatch)
    session_root = run.root / "editor_sessions"
    session_root.mkdir()
    (session_root / "unexpected.json").write_text("{}\n", encoding="utf-8")
    before_events = (run.root / StudyRun.EVENT_FILE).read_bytes()

    report = run.amend_final_source_selection_rule()

    assert report["eligible"] is False
    assert report["prerequisite_evidence"]["editor_api_calls"] > 0
    assert any("editor_sessions" in blocker for blocker in report["blockers"])
    with pytest.raises(ExperimentError, match="prerequisites failed"):
        run.amend_final_source_selection_rule(execute=True)
    assert (run.root / StudyRun.EVENT_FILE).read_bytes() == before_events


def test_amendment_requires_artifacts_verified_and_owner_only_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preregistered = _legacy_run(tmp_path / "early", monkeypatch, advance_artifacts=False)
    early = preregistered.amend_final_source_selection_rule()
    assert early["eligible"] is False
    assert "stage is not artifacts_verified" in early["blockers"]

    run = _legacy_run(tmp_path / "permissions", monkeypatch)
    state_path = run.root / StudyRun.STATE_FILE
    state_path.chmod(0o640)
    report = run.amend_final_source_selection_rule()
    assert report["eligible"] is False
    assert report["prerequisite_evidence"]["owner_only_paths"]["state"] is False
    state_path.chmod(0o600)


def test_failed_state_publication_rolls_back_uncommitted_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _legacy_run(tmp_path, monkeypatch)
    before_state = (run.root / StudyRun.STATE_FILE).read_bytes()
    before_events = (run.root / StudyRun.EVENT_FILE).read_bytes()

    def fail_state(unused_path, unused_value):
        raise OSError("injected state publication failure")

    monkeypatch.setattr(experiment_module, "_atomic_json", fail_state)
    with pytest.raises(OSError, match="injected"):
        run.amend_final_source_selection_rule(execute=True)

    assert (run.root / StudyRun.STATE_FILE).read_bytes() == before_state
    assert (run.root / StudyRun.EVENT_FILE).read_bytes() == before_events


def test_dedicated_module_requires_execute_for_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _legacy_run(tmp_path, monkeypatch)
    assert amendment_main([str(run.root)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "eligible"
    assert "final_source_selection_rule" not in run.state

    assert amendment_main([str(run.root), "--execute"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "applied"
    run.verify_event_chain()


def test_new_run_is_already_active_without_amendment_event(
    tmp_path: Path,
) -> None:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    result = run.amend_final_source_selection_rule(execute=True)

    assert result["status"] == "already_active"
    assert result["source"] == "creation_preregistration"
    assert len((run.root / StudyRun.EVENT_FILE).read_text(encoding="utf-8").splitlines()) == 1
    assert stat.S_IMODE(run.root.stat().st_mode) == 0o700
