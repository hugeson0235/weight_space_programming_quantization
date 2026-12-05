from __future__ import annotations

import json
from pathlib import Path

import pytest

import wsp_quant.experiment as experiment_module
from wsp_quant.budget import BudgetManager, BudgetPhase, TokenUsage
from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.experiment import ExperimentError, RunStage, StudyRun
from wsp_quant.screen_amendment import main as screen_amendment_main
from wsp_quant.session import SessionError, _assert_deferred_evaluation_ready

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("bf16", "gguf_q8_0", "awq_int4", "gptq_int4", "gptq_int8")
PILOT_EVIDENCE = {
    "completed_sessions": 5,
    "session_manifest_sha256": "1" * 64,
    "checkpoint_evaluations": 10,
    "cumulative_checkpoint_evaluations": 10,
    "checkpoint_horizon_counts": {"0": 5, "10": 5, "25": 0, "50": 0},
    "checkpoint_manifest_sha256": "2" * 64,
}


def _write_owner_file(path: Path, payload: object, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    path.chmod(mode)


def _screen_ready_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudyRun:
    ledger = tmp_path / "budget" / "openai-budget.jsonl"
    BudgetManager(ledger).snapshot()
    monkeypatch.setattr(experiment_module, "DEFAULT_LEDGER_PATH", ledger)

    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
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
    monkeypatch.setattr(
        StudyRun,
        "_baseline_evidence",
        lambda unused: {
            "conditions": ["fixture"],
            "final_data_opened": False,
            "results_sha256": "b" * 64,
        },
    )
    run.advance(
        RunStage.BASELINES_COMPLETE,
        run.derive_transition_evidence(RunStage.BASELINES_COMPLETE),
    )

    baseline_root = run.root / "baselines"
    gate_root = run.root / "native_editability_gates"
    baseline_root.mkdir(mode=0o700)
    gate_root.mkdir(mode=0o700)
    for condition in CONDITIONS:
        _write_owner_file(baseline_root / f"{condition}.json", {"condition": condition})
        gate = {
            "gate": (
                {"status": "not_applicable", "editor_eligible": False}
                if condition == "bf16"
                else {"status": "pass", "editor_eligible": True}
            )
        }
        _write_owner_file(gate_root / f"{condition}.json", gate)
    run.amend_pilot_execution_policy(execute=True)

    for plan in run.session_plan("pilot"):
        references: list[dict[str, object]] = []
        for round_target in plan.required_measurement_rounds:
            checkpoint_id = canonical_sha256({"session_id": plan.session_id, "round": round_target})
            checkpoint_relative = (
                f"editor_checkpoints/{plan.session_id}/round-{round_target:04d}.json"
            )
            checkpoint_path = run.root / checkpoint_relative
            _write_owner_file(
                checkpoint_path,
                {
                    "session_id": plan.session_id,
                    "round_target": round_target,
                    "checkpoint_id": checkpoint_id,
                },
            )
            _write_owner_file(
                run.root / "checkpoint_evaluations" / f"{checkpoint_id}.json",
                {
                    "session_id": plan.session_id,
                    "round_target": round_target,
                    "checkpoint_id": checkpoint_id,
                },
                mode=0o400,
            )
            references.append(
                {
                    "round_target": round_target,
                    "checkpoint_id": checkpoint_id,
                    "path": checkpoint_relative,
                    "sha256": file_sha256(checkpoint_path),
                    "evaluation": None,
                }
            )
        _write_owner_file(
            run.root / "editor_sessions" / f"{plan.session_id}.json",
            {"session_id": plan.session_id, "checkpoints": references},
        )

    original = StudyRun._editor_phase_evidence

    def fixture_editor_evidence(self: StudyRun, phase: str):
        if phase == "pilot":
            return dict(PILOT_EVIDENCE)
        return original(self, phase)

    monkeypatch.setattr(StudyRun, "_editor_phase_evidence", fixture_editor_evidence)
    run.advance(
        RunStage.PILOT_COMPLETE,
        run.derive_transition_evidence(RunStage.PILOT_COMPLETE),
    )
    return run


def test_screen_amendment_is_read_only_hash_chained_and_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _screen_ready_run(tmp_path, monkeypatch)
    state_before = (run.root / StudyRun.STATE_FILE).read_bytes()
    events_before = (run.root / StudyRun.EVENT_FILE).read_bytes()
    ledger = Path(experiment_module.DEFAULT_LEDGER_PATH)
    ledger_before = ledger.read_bytes()
    anchor_before = ledger.with_name(ledger.name + ".anchor.json").read_bytes()

    report = run.amend_screen_execution_policy()

    assert report["status"] == "eligible"
    assert report["eligible"] is True
    assert report["policy"] == {
        "schema_version": 1,
        "phase": "screen",
        "conditions": list(CONDITIONS),
        "replicates": 1,
        "continues_from": "pilot",
        "continuation_start_round": 10,
        "target_round": 25,
        "checkpoint_rounds": [25],
        "evaluation_timing": "after_all_terminal_checkpoints",
        "planned_cumulative_editor_cost_usd": "11.25",
        "planned_incremental_editor_cost_usd": "7.50",
    }
    assert report["prerequisite_evidence"]["budget_ledger"]["screen_event_count"] == 0
    assert len(report["prerequisite_evidence"]["pilot_evidence_files"]) == 25
    assert (run.root / StudyRun.STATE_FILE).read_bytes() == state_before
    assert (run.root / StudyRun.EVENT_FILE).read_bytes() == events_before
    assert ledger.read_bytes() == ledger_before
    assert ledger.with_name(ledger.name + ".anchor.json").read_bytes() == anchor_before

    applied = run.amend_screen_execution_policy(execute=True)

    assert applied["status"] == "applied"
    run.verify_event_chain()
    assert run.defers_checkpoint_evaluation("pilot") is True
    assert run.defers_checkpoint_evaluation("screen") is True
    plans = run.session_plan("screen")
    assert [plan.condition for plan in plans] == list(CONDITIONS)
    assert all(plan.replicate == 1 and plan.run_id == 31415 for plan in plans)
    assert all(plan.rounds == 25 and plan.start_round == 10 for plan in plans)
    assert all(plan.incremental_rounds == 15 for plan in plans)
    assert all(plan.required_measurement_rounds == (25,) for plan in plans)
    assert all(plan.continuation_session_id == f"pilot-{plan.condition}-r1-31415" for plan in plans)
    assert run.amend_screen_execution_policy(execute=True)["status"] == "already_active"


def test_screen_amendment_cli_requires_execute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _screen_ready_run(tmp_path, monkeypatch)

    assert screen_amendment_main([str(run.root)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "eligible"
    assert run.screen_execution_policy() is None

    assert screen_amendment_main([str(run.root), "--execute"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "applied"
    assert run.screen_execution_policy() is not None


@pytest.mark.parametrize("prior_activity", ["output", "screen_budget"])
def test_screen_amendment_rejects_prior_screen_activity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prior_activity: str,
) -> None:
    run = _screen_ready_run(tmp_path, monkeypatch)
    if prior_activity == "output":
        _write_owner_file(
            run.root / "editor_sessions" / "screen-bf16-r1-31415.json",
            {"unexpected": True},
        )
    else:
        manager = BudgetManager(experiment_module.DEFAULT_LEDGER_PATH)
        reservation = manager.preflight(BudgetPhase.SCREEN, TokenUsage(10, output_tokens=1))
        manager.postcharge(
            reservation,
            TokenUsage(10, output_tokens=1),
            response_id="resp_prior_screen",
        )

    report = run.amend_screen_execution_policy()

    assert report["eligible"] is False
    assert any("screen" in blocker for blocker in report["blockers"])
    with pytest.raises(ExperimentError, match="Screen amendment prerequisites failed"):
        run.amend_screen_execution_policy(execute=True)


def test_screen_amendment_detects_pilot_evidence_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _screen_ready_run(tmp_path, monkeypatch)
    run.amend_screen_execution_policy(execute=True)
    manifest = run.state["screen_execution_amendment"]
    assert manifest["event_sha256"]
    first_evaluation = next(
        path for path in (run.root / "checkpoint_evaluations").iterdir() if path.is_file()
    )
    first_evaluation.chmod(0o600)
    first_evaluation.write_text('{"tampered":true}\n', encoding="utf-8")
    first_evaluation.chmod(0o400)

    with pytest.raises(ExperimentError, match="Pilot evidence files changed"):
        run.verify_event_chain()


def test_screen_phase_evidence_requires_exact_amended_session_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _screen_ready_run(tmp_path, monkeypatch)
    run.amend_screen_execution_policy(execute=True)
    monkeypatch.setattr(
        StudyRun,
        "_checkpoint_measurement_evidence_through",
        lambda unused, phase: {
            "checkpoint_evaluations": 5,
            "cumulative_checkpoint_evaluations": 15,
            "checkpoint_horizon_counts": {"0": 5, "10": 5, "25": 5, "50": 0},
            "checkpoint_manifest_sha256": "3" * 64,
        },
    )
    for plan in run.session_plan("screen"):
        _write_owner_file(
            run.root / "editor_sessions" / f"{plan.session_id}.json",
            {
                "study_id": run.config.study_id,
                "session_id": plan.session_id,
                "phase": "screen",
                "condition": plan.condition,
                "replicate": plan.replicate,
                "run_id": plan.run_id,
                "rounds": plan.rounds,
                "start_round": plan.start_round,
                "incremental_rounds": plan.incremental_rounds,
                "continuation_session_id": plan.continuation_session_id,
                "required_measurement_rounds": list(plan.required_measurement_rounds),
                "config_fingerprint": run.config.fingerprint,
                "response_id": f"resp_{plan.condition}",
                "tool_audit": {},
            },
        )

    evidence = run._editor_phase_evidence("screen")
    assert evidence["completed_sessions"] == 5
    assert evidence["checkpoint_evaluations"] == 5

    _write_owner_file(
        run.root / "editor_sessions" / "screen-gguf_q2_k-r1-31415.json",
        {"unexpected": True},
    )
    with pytest.raises(ExperimentError, match="Unexpected or missing screen"):
        run._editor_phase_evidence("screen")


def test_round25_evaluation_is_blocked_until_every_screen_terminal_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _screen_ready_run(tmp_path, monkeypatch)
    run.amend_screen_execution_policy(execute=True)

    with pytest.raises(SessionError, match="all terminal screen outputs"):
        _assert_deferred_evaluation_ready(run, "screen")
