from __future__ import annotations

import json
from pathlib import Path

import pytest

from wsp_quant.experiment import RunStage, StudyRun
from wsp_quant.pilot_amendment import main as pilot_amendment_main

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("bf16", "gguf_q8_0", "awq_int4", "gptq_int4", "gptq_int8")


def _pilot_ready_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudyRun:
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
        (baseline_root / f"{condition}.json").write_text(
            json.dumps({"condition": condition}) + "\n", encoding="utf-8"
        )
        gate = {
            "gate": (
                {"status": "not_applicable", "editor_eligible": False}
                if condition == "bf16"
                else {"status": "pass", "editor_eligible": True}
            )
        }
        (gate_root / f"{condition}.json").write_text(
            json.dumps(gate) + "\n", encoding="utf-8"
        )
    return run


def test_pilot_amendment_is_read_only_then_hash_chained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _pilot_ready_run(tmp_path, monkeypatch)
    before_state = (run.root / StudyRun.STATE_FILE).read_bytes()
    before_events = (run.root / StudyRun.EVENT_FILE).read_bytes()

    report = run.amend_pilot_execution_policy()

    assert report["eligible"] is True
    assert report["status"] == "eligible"
    assert report["policy"]["conditions"] == list(CONDITIONS)
    assert report["policy"]["checkpoint_rounds"] == [0, 10]
    assert report["policy"]["evaluation_timing"] == "after_all_terminal_checkpoints"
    assert report["policy"]["planned_editor_cost_usd"] == "3.75"
    assert (run.root / StudyRun.STATE_FILE).read_bytes() == before_state
    assert (run.root / StudyRun.EVENT_FILE).read_bytes() == before_events

    applied = run.amend_pilot_execution_policy(execute=True)

    assert applied["status"] == "applied"
    run.verify_event_chain()
    assert run.defers_checkpoint_evaluation("pilot") is True
    assert run.defers_checkpoint_evaluation("screen") is False
    plans = run.session_plan("pilot")
    assert [plan.condition for plan in plans] == list(CONDITIONS)
    assert all(plan.replicate == 1 for plan in plans)
    assert all(plan.rounds == 10 for plan in plans)
    assert all(plan.required_measurement_rounds == (0, 10) for plan in plans)


def test_pilot_amendment_cli_requires_execute_for_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _pilot_ready_run(tmp_path, monkeypatch)

    assert pilot_amendment_main([str(run.root)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "eligible"
    assert run.pilot_execution_policy() is None

    assert pilot_amendment_main([str(run.root), "--execute"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "applied"
    assert run.pilot_execution_policy() is not None
