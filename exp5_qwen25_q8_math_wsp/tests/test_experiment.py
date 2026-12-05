import hashlib
import json
from pathlib import Path

import pytest

from tests.final_lineage_support import materialize_lineage_patches
from wsp_quant.artifacts import ARTIFACT_MANIFESTS
from wsp_quant.config import ConfigError
from wsp_quant.experiment import Candidate, ExperimentError, RunStage, StudyRun

ROOT = Path(__file__).resolve().parents[1]


def make_run(tmp_path: Path) -> StudyRun:
    return StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )


def evidence(target: RunStage) -> dict[str, object]:
    body: dict[str, object]
    if target is RunStage.ARTIFACTS_VERIFIED:
        body = {"verified_artifacts": 11, "checksum_record_sha256": "a" * 64}
    elif target is RunStage.BASELINES_COMPLETE:
        body = {
            "conditions": [
                "bf16",
                "gguf_q2_k",
                "gguf_q3_k_m",
                "gguf_q4_k_m",
                "gguf_q5_k_m",
                "gguf_q6_k",
                "gguf_q8_0",
                "gguf_fp16",
                "awq_int4",
                "gptq_int4",
                "gptq_int8",
            ],
            "final_data_opened": False,
            "results_sha256": "b" * 64,
        }
    elif target is RunStage.PILOT_COMPLETE:
        body = {"completed_sessions": 10, "session_manifest_sha256": "c" * 64}
    elif target is RunStage.SCREEN_COMPLETE:
        body = {"completed_sessions": 30, "session_manifest_sha256": "d" * 64}
    elif target is RunStage.CONFIRM_COMPLETE:
        body = {"completed_sessions": 9, "session_manifest_sha256": "e" * 64}
    elif target is RunStage.PATCHES_FROZEN:
        body = {"patch_manifest_sha256": "f" * 64}
    else:
        body = {"gsm8k_items": 1319, "ifeval_prompts": 541, "results_sha256": "1" * 64}
    return dict(StudyRun.seal_evidence(body))


def materialize_sessions(run: StudyRun, phase: str) -> None:
    root = run.root / "editor_sessions"
    root.mkdir(exist_ok=True)
    for plan in run.session_plan(phase):
        payload = {
            "study_id": run.config.study_id,
            "session_id": plan.session_id,
            "phase": phase,
            "condition": plan.condition,
            "replicate": plan.replicate,
            "run_id": plan.run_id,
            "rounds": plan.rounds,
            "start_round": plan.start_round,
            "incremental_rounds": plan.incremental_rounds,
            "continuation_session_id": plan.continuation_session_id,
            "required_measurement_rounds": list(plan.required_measurement_rounds),
            "config_fingerprint": run.config.fingerprint,
            "response_id": f"resp_{plan.session_id}",
            "tool_audit": {},
        }
        (root / f"{plan.session_id}.json").write_text(json.dumps(payload), encoding="utf-8")


def materialize_baselines(run: StudyRun) -> None:
    root = run.root / "baselines"
    root.mkdir(exist_ok=True)
    conditions = {
        "bf16",
        "gguf_q2_k",
        "gguf_q3_k_m",
        "gguf_q4_k_m",
        "gguf_q5_k_m",
        "gguf_q6_k",
        "gguf_q8_0",
        "gguf_fp16",
        "awq_int4",
        "gptq_int4",
        "gptq_int8",
    }
    for condition in conditions:
        artifact_id = "awq" if condition == "awq_int4" else condition
        payload = {
            "condition": condition,
            "artifact_sha256": ARTIFACT_MANIFESTS[artifact_id].files[0].expected_sha256,
            "runtime_id": "test-runtime",
            "metrics": {"gsm8k": 0.1, "ifeval": 0.2},
        }
        (root / f"{condition}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_run_is_preregistered_and_has_expected_screen_plan(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    assert run.stage is RunStage.PREREGISTERED
    assert len(run.session_plan("screen")) == 30
    assert len(run.session_plan("pilot")) == 10
    run.verify_event_chain()


def test_nested_plan_preserves_independent_trajectory_identity(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    pilot = {plan.trajectory_id: plan for plan in run.session_plan("pilot")}
    screen = run.session_plan("screen")

    continued = [plan for plan in screen if not plan.starts_fresh]
    fresh = [plan for plan in screen if plan.starts_fresh]
    assert len(continued) == 10
    assert len(fresh) == 20
    assert all(plan.start_round == 10 and plan.incremental_rounds == 15 for plan in continued)
    assert all(plan.required_measurement_rounds == (25,) for plan in continued)
    assert all(plan.start_round == 0 and plan.incremental_rounds == 25 for plan in fresh)
    assert all(plan.required_measurement_rounds == (0, 10, 25) for plan in fresh)
    for plan in continued:
        assert plan.trajectory_id in pilot
        assert plan.continuation_session_id == pilot[plan.trajectory_id].session_id


def test_confirmation_extends_screen_paths_instead_of_restarting(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    confirm = run.session_plan("confirm", selected_conditions=("gguf_q2_k", "gptq_int4"))
    screen_ids = {plan.session_id for plan in run.session_plan("screen")}

    assert len(confirm) == 9
    assert all(plan.start_round == 25 and plan.incremental_rounds == 25 for plan in confirm)
    assert all(plan.required_measurement_rounds == (50,) for plan in confirm)
    assert all(plan.continuation_session_id in screen_ids for plan in confirm)


def test_empty_event_log_is_rejected(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    (run.root / StudyRun.EVENT_FILE).write_text("", encoding="utf-8")

    with pytest.raises(ExperimentError, match="preregistration root"):
        run.verify_event_chain()


def test_state_stage_must_match_event_chain(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    state = dict(run.state)
    state["stage"] = RunStage.ARTIFACTS_VERIFIED.value
    (run.root / StudyRun.STATE_FILE).write_text(json.dumps(state), encoding="utf-8")

    with pytest.raises(ExperimentError, match="stage does not match"):
        run.verify_event_chain()


def test_invalid_model_contract_does_not_create_partial_run(tmp_path: Path) -> None:
    invalid_models = tmp_path / "invalid-models.yaml"
    invalid_models.write_text("schema_version: 1\nmodels: {}\n", encoding="utf-8")
    destination = tmp_path / "run"

    with pytest.raises(ConfigError):
        StudyRun.create(
            destination,
            experiment_config=ROOT / "configs" / "experiment.yaml",
            model_config=invalid_models,
        )

    assert not destination.exists()


def test_stages_cannot_be_skipped(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    with pytest.raises(ExperimentError, match="Invalid stage"):
        run.advance(RunStage.BASELINES_COMPLETE, evidence(RunStage.BASELINES_COMPLETE))


def test_preregistration_mutation_is_detected(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    path = run.root / "preregistration" / "experiment.yaml"
    path.chmod(0o644)
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ExperimentError, match="integrity"):
        run.assert_preregistration_integrity()


def test_locked_selection_rule_and_tiebreak(tmp_path: Path, monkeypatch) -> None:
    run = make_run(tmp_path)
    artifact_body = {
        "verified_artifacts": 11,
        "checksum_record_sha256": "a" * 64,
    }
    monkeypatch.setattr(StudyRun, "_artifact_evidence", lambda self: artifact_body)
    monkeypatch.setattr(
        StudyRun,
        "final_dataset_fingerprints",
        lambda self: {"gsm8k": "1" * 64, "ifeval": "2" * 64},
    )
    monkeypatch.setattr(
        StudyRun,
        "_checkpoint_measurement_evidence_through",
        lambda self, phase: {
            "checkpoint_evaluations": 0,
            "cumulative_checkpoint_evaluations": 0,
            "checkpoint_horizon_counts": {"0": 0, "10": 0, "25": 0, "50": 0},
            "checkpoint_manifest_sha256": hashlib.sha256(phase.encode()).hexdigest(),
        },
    )
    for target in (
        RunStage.ARTIFACTS_VERIFIED,
        RunStage.BASELINES_COMPLETE,
        RunStage.PILOT_COMPLETE,
        RunStage.SCREEN_COMPLETE,
    ):
        if target is RunStage.ARTIFACTS_VERIFIED:
            sealed = run.derive_transition_evidence(target)
        elif target is RunStage.BASELINES_COMPLETE:
            materialize_baselines(run)
            sealed = run.derive_transition_evidence(target)
        elif target is RunStage.PILOT_COMPLETE:
            materialize_sessions(run, "pilot")
            sealed = run.derive_transition_evidence(target)
        elif target is RunStage.SCREEN_COMPLETE:
            materialize_sessions(run, "screen")
            sealed = run.derive_transition_evidence(target)
        else:
            sealed = evidence(target)
        run.advance(target, sealed)
    candidates = []
    for plan in run.session_plan("screen"):
        if plan.condition == "gguf_q2_k":
            gain, blocks, drift = 0.03, 9, 0.1
        elif plan.condition == "gptq_int4":
            gain, blocks, drift = 0.03, 5, 0.2
        else:
            gain, blocks, drift = 0.01, 1, 0.0
        candidates.append(
            Candidate(
                plan.session_id,
                plan.condition,
                hashlib.sha256(plan.session_id.encode()).hexdigest(),
                gain,
                gain,
                0.0,
                blocks,
                drift,
                True,
                True,
            )
        )
    selected = run.select_and_record_exploratory_candidates(candidates, count=2)
    assert [item.condition for item in selected] == ["gptq_int4", "gguf_q2_k"]
    assert len(run.session_plan("confirm")) == 9
    materialize_sessions(run, "confirm")
    run.advance(
        RunStage.CONFIRM_COMPLETE,
        run.derive_transition_evidence(RunStage.CONFIRM_COMPLETE),
    )
    patches, _, _ = materialize_lineage_patches(
        run,
        monkeypatch,
        selected_conditions=("gptq_int4", "gguf_q2_k"),
    )
    run.record_frozen_patches(patches)
    run.advance(
        RunStage.PATCHES_FROZEN,
        run.derive_transition_evidence(RunStage.PATCHES_FROZEN),
    )
    run.require_final_access()


def test_missing_required_horizon_blocks_phase_advance(tmp_path: Path, monkeypatch) -> None:
    run = make_run(tmp_path)
    artifact_body = {
        "verified_artifacts": 11,
        "checksum_record_sha256": "a" * 64,
    }
    monkeypatch.setattr(StudyRun, "_artifact_evidence", lambda self: artifact_body)
    monkeypatch.setattr(
        StudyRun,
        "final_dataset_fingerprints",
        lambda self: {"gsm8k": "1" * 64, "ifeval": "2" * 64},
    )
    run.advance(
        RunStage.ARTIFACTS_VERIFIED,
        run.derive_transition_evidence(RunStage.ARTIFACTS_VERIFIED),
    )
    materialize_baselines(run)
    run.advance(
        RunStage.BASELINES_COMPLETE,
        run.derive_transition_evidence(RunStage.BASELINES_COMPLETE),
    )
    materialize_sessions(run, "pilot")
    for plan in run.session_plan("pilot"):
        path = run.root / "editor_sessions" / f"{plan.session_id}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["checkpoints"] = [{"round_target": 0}]
        path.write_text(json.dumps(payload), encoding="utf-8")

    supplied = run.seal_evidence({"completed_sessions": 10})
    with pytest.raises(ExperimentError, match="Checkpoint evaluation set is incomplete"):
        run.advance(RunStage.PILOT_COMPLETE, supplied)
    assert run.stage is RunStage.BASELINES_COMPLETE
