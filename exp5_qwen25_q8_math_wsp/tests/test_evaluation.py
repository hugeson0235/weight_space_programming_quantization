from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import pytest

from tests.final_lineage_support import materialize_lineage_patches
from wsp_quant.evaluation import (
    DatasetIntegrityError,
    EditorAccessError,
    EvaluationStateError,
    FinalEvaluator,
    PredictionProvenance,
    detect_refusal,
    detect_repetition,
    extract_gsm8k_answer,
    fingerprint_data,
    fingerprint_predictions,
    gsm8k_flexible_exact_match,
    output_telemetry,
    pair_condition_results,
)
from wsp_quant.experiment import Candidate, ExperimentError, RunStage, StudyRun
from wsp_quant.ifeval_official import OfficialIFEvalJudgment

ROOT = Path(__file__).resolve().parents[1]


def _patch_official_ifeval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep run-state tests independent of the optional pinned dependency."""

    def fake_checker(records, outputs):
        judgments = {}
        for record in records:
            item_id = str(record["item_id"])
            row = outputs[item_id]
            passed = row.get("output") == "ok"
            judgments[item_id] = OfficialIFEvalJudgment(
                item_id=item_id,
                prompt_strict=passed,
                prompt_loose=passed,
                instruction_strict=(passed,),
                instruction_loose=(passed,),
            )
        return judgments

    monkeypatch.setattr("wsp_quant.ifeval_official.evaluate_official_ifeval", fake_checker)


def _materialize_sessions(run: StudyRun, phase: str) -> None:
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


def _make_frozen_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[StudyRun, dict[tuple[str, str], str]]:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    artifact_evidence = {
        "verified_artifacts": 11,
        "checksum_record_sha256": "a" * 64,
    }
    baseline_evidence = {
        "conditions": sorted(
            {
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
        ),
        "final_data_opened": False,
        "results_sha256": "b" * 64,
    }
    monkeypatch.setattr(StudyRun, "_artifact_evidence", lambda self: artifact_evidence)
    monkeypatch.setattr(StudyRun, "_baseline_evidence", lambda self: baseline_evidence)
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
    registered_rows = {
        "gsm8k": [{"item_id": "a", "answer": "#### 2"}],
        "ifeval": [{"item_id": "p1"}],
    }
    monkeypatch.setattr(
        StudyRun,
        "final_dataset_records",
        lambda self, task: (
            registered_rows[task],
            fingerprint_data(registered_rows[task]),
        ),
    )
    run.advance(
        RunStage.ARTIFACTS_VERIFIED,
        run.derive_transition_evidence(RunStage.ARTIFACTS_VERIFIED),
    )
    run.advance(
        RunStage.BASELINES_COMPLETE,
        run.derive_transition_evidence(RunStage.BASELINES_COMPLETE),
    )
    _materialize_sessions(run, "pilot")
    run.advance(
        RunStage.PILOT_COMPLETE,
        run.derive_transition_evidence(RunStage.PILOT_COMPLETE),
    )
    _materialize_sessions(run, "screen")
    run.advance(
        RunStage.SCREEN_COMPLETE,
        run.derive_transition_evidence(RunStage.SCREEN_COMPLETE),
    )
    candidates = []
    for plan in run.session_plan("screen"):
        gain = 0.03 if plan.condition in {"gptq_int4", "gguf_q2_k"} else 0.0
        candidates.append(
            Candidate(
                plan.session_id,
                plan.condition,
                hashlib.sha256(plan.session_id.encode()).hexdigest(),
                gain,
                gain,
                0.0,
                1,
                0.0,
                True,
                True,
            )
        )
    run.select_and_record_exploratory_candidates(candidates, count=2)
    _materialize_sessions(run, "confirm")
    run.advance(
        RunStage.CONFIRM_COMPLETE,
        run.derive_transition_evidence(RunStage.CONFIRM_COMPLETE),
    )

    patches, digests, _ = materialize_lineage_patches(
        run,
        monkeypatch,
        selected_conditions=("gptq_int4", "gguf_q2_k"),
    )
    run.record_frozen_patches(patches)
    run.advance(
        RunStage.PATCHES_FROZEN,
        run.derive_transition_evidence(RunStage.PATCHES_FROZEN),
    )
    return run, digests


def _provenance(
    lock,
    predictions,
    digests: dict[tuple[str, str], str],
    *,
    format_id: str,
    arm: str,
    task: str = "gsm8k",
) -> PredictionProvenance:
    return PredictionProvenance(
        format_id=format_id,
        arm=arm,
        artifact_sha256=digests[(format_id, arm)],
        task=task,
        dataset_name=lock.name,
        dataset_fingerprint=lock.fingerprint,
        prediction_fingerprint=fingerprint_predictions(predictions, task=task),
        producer="wsp_quant.TransformersBackend",
        producer_version="test",
        prompt_sha256="c" * 64,
        generation_config_sha256="d" * 64,
    )


def _performance_provenance(
    lock,
    predictions,
    digests: dict[tuple[str, str], str],
    *,
    format_id: str,
    arm: str,
    task: str = "gsm8k",
    peak_memory: bool = True,
) -> PredictionProvenance:
    generation_config = {
        "do_sample": False,
        "max_new_tokens": 1280,
        "temperature": 0.0,
    }
    return PredictionProvenance(
        format_id=format_id,
        arm=arm,
        artifact_sha256=digests[(format_id, arm)],
        task=task,
        dataset_name=lock.name,
        dataset_fingerprint=lock.fingerprint,
        prediction_fingerprint=fingerprint_predictions(predictions, task=task),
        producer="wsp_quant.final_runner",
        producer_version="test",
        prompt_sha256="c" * 64,
        generation_config_sha256=fingerprint_data(generation_config),
        measurement_scope="quality_and_performance",
        runtime_provenance={
            "backend_name": "TransformersBackend",
            "backend_version": "test",
            "backend_build_sha256": "e" * 64,
            "hardware": {"device_type": "cuda", "device_name": "test-gpu"},
            "software": {"torch": "test", "transformers": "test"},
            "execution": {"dtype": "float16", "device_count": 1},
        },
        generation_provenance={
            "prompt_protocol_id": "gsm8k-cot-8shot" if task == "gsm8k" else "ifeval-zero-shot",
            "prompt_protocol_sha256": "f" * 64,
            "rendered_prompts_sha256": "c" * 64,
            "tokenizer_sha256": "a" * 64,
            "generation_config": generation_config,
            "batch_size": 1,
            "timing_method": "perf_counter_wall_clock_per_item",
            "warmup_policy": "one_unscored_generation",
            "sampling_seed": 0,
            "peak_memory_method": "torch.cuda.max_memory_allocated" if peak_memory else None,
            "peak_memory_unavailable_reason": None if peak_memory else "cpu backend",
        },
        prediction_artifact_path=(f"final_predictions/{format_id}/{arm}/{task}/manifest.json"),
        prediction_artifact_sha256="9" * 64,
    )


class FingerprintAndGateTests(unittest.TestCase):
    def test_standalone_mode_must_be_explicit(self) -> None:
        with self.assertRaises(ValueError):
            FinalEvaluator()

    def test_fingerprint_is_stable_to_mapping_key_order(self) -> None:
        self.assertEqual(
            fingerprint_data({"a": 1, "b": 2}),
            fingerprint_data({"b": 2, "a": 1}),
        )

    def test_final_data_is_locked_until_patch_freeze_and_denied_to_editor(self) -> None:
        source = [{"item_id": "a", "answer": "#### 2", "prompt": "1+1"}]
        evaluator = FinalEvaluator.exploratory()
        lock = evaluator.lock_dataset("gsm-final", source)
        source[0]["answer"] = "#### 999"
        self.assertEqual(lock.n_items, 1)
        with self.assertRaises(EvaluationStateError):
            evaluator.access_dataset("gsm-final")
        with self.assertRaises(EvaluationStateError):
            evaluator.score_gsm8k("gsm-final", {"a": "#### 2"})

        patch_hash = evaluator.freeze_patch({"patches": ["q4-seed-1"]})
        self.assertEqual(patch_hash, evaluator.patch_fingerprint)
        self.assertEqual(evaluator.access_dataset("gsm-final")[0]["answer"], "#### 2")
        with self.assertRaises(EditorAccessError):
            evaluator.access_dataset("gsm-final", actor="editor")
        with self.assertRaises(EditorAccessError):
            evaluator.score_gsm8k("gsm-final", {"a": "#### 2"}, actor="editor")
        with self.assertRaises(EvaluationStateError):
            evaluator.freeze_patch({"patches": ["changed-after-test"]})


def test_run_bound_scoring_binds_arms_and_is_durably_one_shot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_official_ifeval(monkeypatch)
    run, digests = _make_frozen_run(tmp_path, monkeypatch)
    records = [{"item_id": "a", "answer": "#### 2"}]
    predictions = {"a": {"output": "#### 2", "token_count": 2}}

    evaluator = FinalEvaluator(run)
    with pytest.raises(EvaluationStateError, match="lock_registered_dataset"):
        evaluator.lock_dataset("injected", records)
    lock = evaluator.lock_registered_dataset("gsm8k", name="gsm-final")
    untreated = _provenance(
        lock,
        predictions,
        digests,
        format_id="gptq_int4",
        arm="quant_untouched",
    )
    result = evaluator.score_gsm8k("gsm-final", predictions, provenance=untreated)
    assert result.format_id == "gptq_int4"
    assert result.arm == "quant_untouched"
    assert result.artifact_sha256 == digests[("gptq_int4", "quant_untouched")]
    assert result.prediction_fingerprint == fingerprint_predictions(predictions, task="gsm8k")
    assert result.provenance_fingerprint == untreated.fingerprint

    reloaded = FinalEvaluator(run)
    reloaded.lock_registered_dataset("gsm8k", name="gsm-final")
    with pytest.raises(EvaluationStateError, match="already consumed"):
        reloaded.score_gsm8k("gsm-final", predictions, provenance=untreated)

    direct = _provenance(
        lock,
        predictions,
        digests,
        format_id="gptq_int4",
        arm="quant_direct_wsp",
    )
    direct_result = evaluator.score_gsm8k("gsm-final", predictions, provenance=direct)
    assert direct_result.arm == "quant_direct_wsp"

    ifeval_judgments = {
        "p1": {
            "prompt_strict": True,
            "prompt_loose": True,
            "instruction_strict": [True],
            "instruction_loose": [True],
            "output": "ok",
        }
    }
    ifeval_lock = evaluator.lock_registered_dataset("ifeval", name="ifeval-final")
    ifeval_provenance = _provenance(
        ifeval_lock,
        ifeval_judgments,
        digests,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )
    ifeval_result = evaluator.score_ifeval(
        "ifeval-final", ifeval_judgments, provenance=ifeval_provenance
    )
    assert ifeval_result.task == "ifeval"
    assert len(evaluator.consumed_scores) == 3

    final_body = {
        "evaluated_arms": len(digests),
        "score_records": len(digests) * 2,
        "gsm8k_items": 1319,
        "ifeval_prompts": 541,
        "dataset_fingerprints": {"gsm8k": "1" * 64, "ifeval": "2" * 64},
        "results_sha256": "e" * 64,
    }
    monkeypatch.setattr(StudyRun, "_final_evidence", lambda self: final_body)
    run.advance(
        RunStage.FINAL_COMPLETE,
        run.derive_transition_evidence(RunStage.FINAL_COMPLETE),
    )
    monkeypatch.setattr(
        FinalEvaluator,
        "_verify_final_record_manifest",
        lambda self, records: None,
    )
    completed = FinalEvaluator(run)
    assert len(completed.consumed_scores) == 3
    completed_lock = completed.lock_registered_dataset("gsm8k", name="gsm-final")
    random_control = _provenance(
        completed_lock,
        predictions,
        digests,
        format_id="gptq_int4",
        arm="matched_random_edit",
    )
    with pytest.raises(EvaluationStateError, match="read-only"):
        completed.score_gsm8k("gsm-final", predictions, provenance=random_control)


def test_run_bound_scoring_rejects_prediction_or_artifact_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, digests = _make_frozen_run(tmp_path, monkeypatch)
    evaluator = FinalEvaluator(run)
    lock = evaluator.lock_registered_dataset("gsm8k", name="gsm-final")
    original = {"a": {"output": "#### 2"}}
    provenance = _provenance(
        lock,
        original,
        digests,
        format_id="gptq_int4",
        arm="quant_noop_roundtrip",
    )
    with pytest.raises(DatasetIntegrityError, match="prediction rows"):
        evaluator.score_gsm8k("gsm-final", {"a": {"output": "#### 3"}}, provenance=provenance)
    assert evaluator.consumed_scores == ()

    frozen = next(
        patch
        for patch in run.state["frozen_patches"]
        if patch["format_id"] == "gptq_int4" and patch["arm"] == "quant_noop_roundtrip"
    )
    artifact = run.root / frozen["artifact_path"]
    artifact.write_text("mutated", encoding="utf-8")
    with pytest.raises(DatasetIntegrityError, match="SHA-256 mismatch"):
        evaluator.score_gsm8k("gsm-final", original, provenance=provenance)


def test_direct_performance_rows_cannot_bypass_sealed_prediction_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, digests = _make_frozen_run(tmp_path, monkeypatch)
    evaluator = FinalEvaluator(run)
    lock = evaluator.lock_registered_dataset("gsm8k", name="gsm-final")
    predictions = {
        "a": {
            "output": "reasoning\n#### 2",
            "prompt_tokens": 37,
            "generated_tokens": 5,
            "latency_seconds": 0.25,
            "finish_reason": "stop",
            "peak_memory_bytes": 4096,
        }
    }
    provenance = _performance_provenance(
        lock,
        predictions,
        digests,
        format_id="gptq_int4",
        arm="quant_untouched",
    )

    with pytest.raises(EvaluationStateError, match="sealed final-prediction artifact"):
        evaluator.score_gsm8k(lock.name, predictions, provenance=provenance)

    assert evaluator.consumed_scores == ()


def test_final_performance_boundary_rejects_incomplete_or_implicitly_downgraded_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, digests = _make_frozen_run(tmp_path, monkeypatch)
    evaluator = FinalEvaluator(run)
    lock = evaluator.lock_registered_dataset("gsm8k", name="gsm-final")
    incomplete = {
        "a": {
            "output": "#### 2",
            "prompt_tokens": 8,
            "generated_tokens": 2,
            "finish_reason": "stop",
            "peak_memory_bytes": None,
        }
    }
    performance = _performance_provenance(
        lock,
        incomplete,
        digests,
        format_id="gptq_int4",
        arm="quant_untouched",
        peak_memory=False,
    )
    with pytest.raises(EvaluationStateError, match="sealed final-prediction artifact"):
        evaluator.score_gsm8k(lock.name, incomplete, provenance=performance)
    assert evaluator.consumed_scores == ()

    quality_only = _provenance(
        lock,
        incomplete,
        digests,
        format_id="gptq_int4",
        arm="quant_direct_wsp",
    )
    with pytest.raises(EvaluationStateError, match="quality-only provenance"):
        evaluator.score_gsm8k(lock.name, incomplete, provenance=quality_only)
    assert evaluator.consumed_scores == ()


def test_final_quality_only_measurement_scope_is_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, digests = _make_frozen_run(tmp_path, monkeypatch)
    evaluator = FinalEvaluator(run)
    lock = evaluator.lock_registered_dataset("gsm8k", name="gsm-final")
    predictions = {"a": {"output": "#### 2", "token_count": 2}}
    result = evaluator.score_gsm8k(
        lock.name,
        predictions,
        provenance=_provenance(
            lock,
            predictions,
            digests,
            format_id="gptq_int4",
            arm="quant_untouched",
        ),
    )

    assert result.measurement_scope == "quality_only"
    assert result.generation_telemetry is None
    report = evaluator.final_generation_measurements()
    assert report["quality_only_record_count"] == 1
    assert report["performance_record_count"] == 0
    assert report["records"][0]["speed_claim_eligible"] is False


def test_direct_performance_rows_with_unavailable_memory_still_require_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, digests = _make_frozen_run(tmp_path, monkeypatch)
    evaluator = FinalEvaluator(run)
    lock = evaluator.lock_registered_dataset("gsm8k", name="gsm-final")
    predictions = {
        "a": {
            "output": "#### 2",
            "prompt_tokens": 8,
            "generated_tokens": 2,
            "latency_seconds": 0.5,
            "finish_reason": "stop",
            "peak_memory_bytes": None,
        }
    }
    with pytest.raises(EvaluationStateError, match="sealed final-prediction artifact"):
        evaluator.score_gsm8k(
            lock.name,
            predictions,
            provenance=_performance_provenance(
                lock,
                predictions,
                digests,
                format_id="gptq_int4",
                arm="quant_untouched",
                peak_memory=False,
            ),
        )

    assert evaluator.consumed_scores == ()


def test_run_bound_ifeval_uses_raw_output_and_rejects_supplied_score_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_official_ifeval(monkeypatch)
    run, digests = _make_frozen_run(tmp_path, monkeypatch)
    evaluator = FinalEvaluator(run)
    lock = evaluator.lock_registered_dataset("ifeval", name="ifeval-final")

    raw_only = {"p1": {"output": "not-ok", "token_count": 2}}
    raw_provenance = _provenance(
        lock,
        raw_only,
        digests,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )
    result = evaluator.score_ifeval(lock.name, raw_only, provenance=raw_provenance)
    assert result.metrics == {
        "prompt_strict": 0.0,
        "prompt_loose": 0.0,
        "instruction_strict": 0.0,
        "instruction_loose": 0.0,
    }

    forged = {
        "p1": {
            "output": "not-ok",
            "prompt_strict": True,
            "prompt_loose": True,
            "instruction_strict": [True],
            "instruction_loose": [True],
        }
    }
    forged_provenance = _provenance(
        lock,
        forged,
        digests,
        format_id="gptq_int4",
        arm="quant_direct_wsp",
        task="ifeval",
    )
    with pytest.raises(DatasetIntegrityError, match="disagree with the official checker"):
        evaluator.score_ifeval(lock.name, forged, provenance=forged_provenance)


def test_final_gate_is_derived_from_every_frozen_arm_and_registered_item(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_official_ifeval(monkeypatch)
    run, digests = _make_frozen_run(tmp_path, monkeypatch)
    gsm_rows = [{"item_id": f"g{index}", "answer": "#### 1"} for index in range(1319)]
    ifeval_rows = [{"item_id": f"i{index}"} for index in range(541)]
    rows_by_task = {"gsm8k": gsm_rows, "ifeval": ifeval_rows}
    fingerprints = {task: fingerprint_data(rows) for task, rows in rows_by_task.items()}
    monkeypatch.setattr(
        StudyRun,
        "final_dataset_records",
        lambda self, task: (rows_by_task[task], fingerprints[task]),
    )
    monkeypatch.setattr(
        StudyRun,
        "final_dataset_fingerprints",
        lambda self: fingerprints,
    )

    evaluator = FinalEvaluator(run)
    gsm_lock = evaluator.lock_registered_dataset("gsm8k")
    ifeval_lock = evaluator.lock_registered_dataset("ifeval")
    with pytest.raises(ExperimentError, match="incomplete"):
        run.derive_transition_evidence(RunStage.FINAL_COMPLETE)

    gsm_predictions = {row["item_id"]: {"output": "#### 1"} for row in gsm_rows}
    ifeval_judgments = {
        row["item_id"]: {
            "prompt_strict": True,
            "prompt_loose": True,
            "instruction_strict": [True],
            "instruction_loose": [True],
            "output": "ok",
        }
        for row in ifeval_rows
    }
    for format_id, arm in sorted(digests):
        evaluator.score_gsm8k(
            gsm_lock.name,
            gsm_predictions,
            provenance=_provenance(
                gsm_lock,
                gsm_predictions,
                digests,
                format_id=format_id,
                arm=arm,
            ),
        )
        evaluator.score_ifeval(
            ifeval_lock.name,
            ifeval_judgments,
            provenance=_provenance(
                ifeval_lock,
                ifeval_judgments,
                digests,
                format_id=format_id,
                arm=arm,
                task="ifeval",
            ),
        )

    sealed = run.derive_transition_evidence(RunStage.FINAL_COMPLETE)
    assert sealed["evaluated_arms"] == len(digests)
    assert sealed["score_records"] == len(digests) * 2
    assert sealed["gsm8k_items"] == 1319
    assert sealed["ifeval_prompts"] == 541
    run.advance(RunStage.FINAL_COMPLETE, sealed)
    assert run.stage is RunStage.FINAL_COMPLETE
    paired = FinalEvaluator(run).paired_results()
    assert len(paired) == 2 * (1319 + 541)
    assert {row.format_id for row in paired if row.engine_reference is not None} == {"gguf_q2_k"}
    assert {row.format_id for row in paired if row.engine_reference is None} == {"gptq_int4"}
    gsm_row = next(row for row in paired if row.task == "gsm8k")
    assert set(gsm_row.secondary_endpoints) == {"strict_exact_match"}
    assert set(gsm_row.secondary_endpoints["strict_exact_match"]) == set(gsm_row.output_telemetry)
    assert {"length", "truncated", "repetition", "refusal", "invalid"}.issubset(
        gsm_row.output_telemetry["treated"]
    )
    ifeval_row = next(row for row in paired if row.task == "ifeval")
    assert set(ifeval_row.secondary_endpoints) == {
        "prompt_loose",
        "instruction_strict",
        "instruction_loose",
    }
    assert len(ifeval_row.secondary_endpoints["instruction_strict"]["treated"]) == 1


class GSM8KEvaluationTests(unittest.TestCase):
    def test_flexible_answer_extraction(self) -> None:
        self.assertEqual(extract_gsm8k_answer("work\n#### 1,200"), "1200")
        self.assertEqual(extract_gsm8k_answer("Final: \\boxed{42.0}"), "42")
        self.assertEqual(extract_gsm8k_answer("The answer is 1/2."), "0.5")
        self.assertTrue(gsm8k_flexible_exact_match("answer is 42.0", "#### 42"))
        self.assertIsNone(extract_gsm8k_answer("there is no numeric answer"))

    def test_scoring_and_output_telemetry(self) -> None:
        evaluator = FinalEvaluator.exploratory()
        evaluator.lock_dataset(
            "gsm-final",
            [
                {"item_id": "a", "answer": "reasoning #### 42"},
                {"item_id": "b", "answer": "#### 1,200"},
            ],
        )
        evaluator.freeze_patch({"id": "q4-patch"})
        result = evaluator.score_gsm8k(
            "gsm-final",
            {
                "a": {"output": "The answer is 42", "token_count": 5},
                "b": {
                    "output": "#### 1199",
                    "finish_reason": "length",
                    "token_count": 2,
                },
            },
        )
        self.assertEqual(result.metrics["flexible_exact_match"], 0.5)
        self.assertEqual(result.metrics["strict_exact_match"], 0.0)
        self.assertEqual(result.telemetry["truncation_rate"], 0.5)
        self.assertEqual(result.telemetry["invalid_rate"], 0.0)
        self.assertEqual(result.patch_fingerprint, evaluator.patch_fingerprint)

    def test_predictions_must_exactly_cover_lock(self) -> None:
        evaluator = FinalEvaluator.exploratory()
        evaluator.lock_dataset("gsm-final", [{"item_id": "a", "answer": "#### 2"}])
        evaluator.freeze_patch({"id": "patch"})
        with self.assertRaises(ValueError):
            evaluator.score_gsm8k("gsm-final", {})


class IFEvalEvaluationTests(unittest.TestCase):
    def test_external_booleans_and_instruction_weighting(self) -> None:
        evaluator = FinalEvaluator.exploratory()
        evaluator.lock_dataset("ifeval-final", [{"item_id": "p1"}, {"item_id": "p2"}])
        evaluator.freeze_patch({"id": "q4-patch"})
        result = evaluator.score_ifeval(
            "ifeval-final",
            {
                "p1": {
                    "prompt_strict": True,
                    "prompt_loose": True,
                    "instruction_strict": [True],
                    "instruction_loose": [True],
                    "output": "valid",
                },
                "p2": {
                    "prompt_strict": False,
                    "prompt_loose": True,
                    "instruction_strict": [False, False, False],
                    "instruction_loose": [True, False, False],
                    "output": "also valid",
                },
            },
        )
        self.assertEqual(result.metrics["prompt_strict"], 0.5)
        self.assertEqual(result.metrics["prompt_loose"], 1.0)
        self.assertEqual(result.metrics["instruction_strict"], 0.25)
        self.assertEqual(result.metrics["instruction_loose"], 0.5)

    def test_non_boolean_judgment_fails(self) -> None:
        evaluator = FinalEvaluator.exploratory()
        evaluator.lock_dataset("ifeval-final", [{"item_id": "p1"}])
        evaluator.freeze_patch({"id": "patch"})
        with self.assertRaises(ValueError):
            evaluator.score_ifeval(
                "ifeval-final",
                {"p1": {"prompt_strict": 1, "prompt_loose": True}},
            )


class TelemetryAndPairingTests(unittest.TestCase):
    def test_quality_flags(self) -> None:
        repeated = "repeat these words\nrepeat these words"
        self.assertTrue(detect_repetition(repeated))
        self.assertTrue(detect_refusal("Sorry, but I cannot assist with that."))
        telemetry = output_telemetry("", item_id="x", finish_reason="max_tokens", token_count=0)
        self.assertTrue(telemetry.truncated)
        self.assertTrue(telemetry.invalid)
        self.assertEqual(telemetry.length, 0)

    def test_pairing_aligns_by_item_id_not_input_order(self) -> None:
        reference = [
            {"item_id": "a", "correct": True},
            {"item_id": "b", "correct": True},
        ]
        untreated = [
            {"item_id": "b", "correct": True},
            {"item_id": "a", "correct": False},
        ]
        treated = [
            {"item_id": "a", "correct": True},
            {"item_id": "b", "correct": True},
        ]
        paired = pair_condition_results(
            reference,
            untreated,
            treated,
            format_id="q4",
            task="gsm8k",
            score_key="correct",
        )
        self.assertEqual([row.item_id for row in paired], ["a", "b"])
        self.assertEqual(paired[0].untreated, 0.0)
        self.assertEqual(paired[0].treated, 1.0)


if __name__ == "__main__":
    unittest.main()
