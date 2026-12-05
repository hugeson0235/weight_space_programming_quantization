from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import wsp_quant.checkpoint_evidence as checkpoint_evidence
from wsp_quant.checkpoint_evidence import (
    CheckpointEvidenceAccessError,
    CheckpointEvidenceError,
    CheckpointGenerationBundle,
    CheckpointPrediction,
    TaskGenerationPlan,
    TaskGenerations,
    checkpoint_measurement_completeness,
    checkpoint_report_markdown,
    checkpoint_report_rows,
    checkpoint_uncertainty_rows,
    generate_checkpoint_bundle,
    publish_checkpoint_evidence,
    registered_checkpoint_generation_plans,
    runtime_manifest_rows,
    validate_checkpoint_evidence,
    visible_baseline_completeness,
    visible_baseline_progress_rows,
    visible_baseline_report_rows,
)
from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.datasets import Example, fingerprint_examples
from wsp_quant.experiment import StudyRun
from wsp_quant.inference import ChatMessage, GenerationResult, GenerationSettings
from wsp_quant.session import _publish_checkpoint

ROOT = Path(__file__).resolve().parents[1]
_REAL_ASSERT_RENDERED_PROMPT_HASHES = checkpoint_evidence._assert_rendered_prompt_hashes


class _Run:
    EVENT_FILE = "events.jsonl"

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir()
        self.config = SimpleNamespace(
            study_id="checkpoint-test",
            fingerprint="f" * 64,
            seed=20261126,
            checkpoint_measurements=SimpleNamespace(
                horizons=(0, 10, 25, 50),
                gsm8k_hidden_items=2,
                ifeval_synthetic_hidden_items=2,
                recovery_loss_threshold=0.02,
            ),
            phase=lambda name: SimpleNamespace(
                replicates=3,
                selection_count=2,
                include_bf16_control=True,
            ),
        )
        self.state = {"final_opened": False}

    @staticmethod
    def session_plan(phase, **unused):
        return []


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _hidden(run: _Run) -> checkpoint_evidence._HiddenDatasets:
    data = run.root / "data"
    data.mkdir()
    manifest = data / "manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    gsm_path = data / "gsm.jsonl"
    ifeval_path = data / "ifeval.jsonl"
    gsm_path.write_text("fixture\n", encoding="utf-8")
    ifeval_path.write_text("fixture\n", encoding="utf-8")
    gsm = (
        Example("g1", "one plus one", "#### 2"),
        Example("g2", "one plus two", "#### 3"),
    )
    ifeval = (
        Example(
            "i1",
            "include amber",
            metadata={"constraints": [{"op": "include", "value": "amber"}]},
        ),
        Example(
            "i2",
            "include cedar",
            metadata={"constraints": [{"op": "include", "value": "cedar"}]},
        ),
    )

    def record(key: str, path: Path, examples: tuple[Example, ...]):
        return checkpoint_evidence._HiddenDataset(
            key=key,
            path=path,
            examples=examples,
            fingerprint=dataclasses.asdict(fingerprint_examples(key, "hidden", examples)),
            file_sha256=file_sha256(path),
        )

    return checkpoint_evidence._HiddenDatasets(
        manifest_path=manifest,
        manifest_sha256=file_sha256(manifest),
        datasets={
            "gsm8k": record("gsm8k_hidden", gsm_path, gsm),
            "ifeval_synthetic": record("ifeval_synthetic_hidden", ifeval_path, ifeval),
        },
    )


def _zero_usage() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 0,
    }


def _checkpoint(
    run: _Run,
    *,
    condition: str,
    horizon: int,
    parent: dict | None = None,
) -> tuple[Path, dict]:
    replicate = 1
    run_id = 31415
    trajectory = f"{condition}-r{replicate}-{run_id}"
    session = f"pilot-{trajectory}"
    checkpoint_id = _sha(f"{condition}:{horizon}")
    artifact_file = run.root / "artifacts" / f"{checkpoint_id}.bin"
    artifact_file.parent.mkdir(exist_ok=True)
    artifact_file.write_bytes(f"artifact:{condition}:{horizon}".encode())
    token = file_sha256(artifact_file)
    empty_audit_sha = _sha("[]")
    toolbox = {
        "schema_version": 1,
        "store_token": token,
        "quota_contract": {},
        "quota_counters": {
            "probe_rounds": 0,
            "probe_sequences": 0,
            "analysis_calls": 0,
            "commits": 0,
            "effective_edits": 0,
            "unique_edited": [],
        },
        "audit": {"sha256": empty_audit_sha, "entries": []},
    }
    audit = {
        "probe_rounds": 0,
        "probe_sequences": 0,
        "analysis_calls": 0,
        "commits": 0,
        "effective_logical_edits_conservative": 0,
        "unique_logical_weights": 0,
        "audit_sha256": empty_audit_sha,
        "committed_edits": [],
    }
    if horizon == 0:
        segment_usage = cumulative_usage = _zero_usage()
        segment_cost = cumulative_cost = "0"
        segment_requests = cumulative_requests = 0
        continuation = None
        resumable = False
        started_from = None
    else:
        segment_usage = {
            "input_tokens": 10,
            "cached_input_tokens": 2,
            "cache_write_tokens": 0,
            "output_tokens": 3,
        }
        cumulative_usage = dict(segment_usage)
        segment_cost = cumulative_cost = "0.000046"
        segment_requests = cumulative_requests = 1
        continuation = {"schema_version": 1}
        resumable = True
        started_from = None
    start = 0 if horizon == 0 else 0 if horizon == 10 else horizon - 15
    payload = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "checkpoint_id": checkpoint_id,
        "trajectory_id": trajectory,
        "session_id": session,
        "phase": "pilot",
        "condition": condition,
        "replicate": replicate,
        "run_id": run_id,
        "round_start": start,
        "round_target": horizon,
        "incremental_rounds": horizon - start,
        "parent": parent,
        "resumable_editor": resumable,
        "api": {
            "segment": {
                "usage": segment_usage,
                "cost_usd": segment_cost,
                "requests": segment_requests,
                "tool_rounds": 0,
                "credential_source": None if horizon == 0 else "self",
                "started_from_response_id": started_from,
                "output_text": "" if horizon == 0 else "done",
                "transcript": [],
            },
            "continuation": continuation,
            "cumulative": {
                "usage": cumulative_usage,
                "cost_usd": cumulative_cost,
                "requests": cumulative_requests,
                "tool_rounds": 0,
            },
        },
        "toolbox_state": toolbox,
        "tool_audit": audit,
        "artifact": {
            "schema_version": 1,
            "kind": "reloadable_packed",
            "store_token": token,
            "current": {
                "path": str(artifact_file.relative_to(run.root)),
                "sha256": token,
            },
        },
        "evaluation_binding": {
            "schema_version": 1,
            "checkpoint_id": checkpoint_id,
            "trajectory_id": trajectory,
            "round_target": horizon,
            "artifact_store_token": token,
            "record_path": f"checkpoint_evaluations/{checkpoint_id}.json",
            "final_data_opened": False,
        },
    }
    path = run.root / "editor_checkpoints" / session / f"round-{horizon:04d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    payload["_record_path"] = str(path.resolve())
    return path, payload


def _bundle(token: str, gsm: tuple[str, str], ifeval: tuple[str, str]):
    settings = GenerationSettings(max_new_tokens=32)

    def predictions(prefix: str, outputs: tuple[str, str]):
        return tuple(
            CheckpointPrediction(
                item_id=f"{prefix}{index}",
                prediction=output,
                prompt_sha256=_sha(f"prompt:{prefix}{index}"),
                prompt_tokens=5,
                generated_tokens=3,
                latency_seconds=0.25,
                finish_reason="stop",
                peak_memory_bytes=100,
            )
            for index, output in enumerate(outputs, start=1)
        )

    return CheckpointGenerationBundle(
        artifact_store_token=token,
        backend_name="fake-local",
        producer="tests.fake",
        producer_version="1",
        tasks=(
            TaskGenerations(
                "gsm8k",
                "gsm8k-8shot-test",
                _sha("gsm-prompt-protocol"),
                settings,
                predictions("g", gsm),
            ),
            TaskGenerations(
                "ifeval_synthetic",
                "ifeval-zero-shot-test",
                _sha("ifeval-prompt-protocol"),
                settings,
                predictions("i", ifeval),
            ),
        ),
    )


def _fake_native_gate_binding(unused_run, checkpoint):
    condition = checkpoint["condition"]
    record = {
        "schema_version": 1,
        "study_id": "checkpoint-test",
        "config_fingerprint": "f" * 64,
        "condition": condition,
        "artifact": {"sha256": checkpoint["artifact"].get("source_sha256")},
        "gate": {
            "name": "source-specific-native-editability/v1",
            "status": "not_applicable" if condition == "bf16" else "pass",
            "native_layout_verified": None if condition == "bf16" else True,
            "noop_gate_verified": None if condition == "bf16" else True,
            "editor_eligible": condition != "bf16",
        },
        "provenance": {},
        "diagnostics": {"stage": "test", "error_type": None, "message": None},
        "evidence": {
            "editable_logical_weights": None if condition == "bf16" else 100,
        },
    }
    record["record_id"] = canonical_sha256(record)
    return {
        "record_path": f"native_editability_gates/{condition}.json",
        "record_sha256": _sha(f"gate:{condition}"),
        "record": record,
    }


@pytest.fixture
def evidence_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    run = _Run(tmp_path / "run")
    hidden = _hidden(run)
    checkpoints: dict[Path, dict] = {}

    def register(**kwargs):
        path, payload = _checkpoint(run, **kwargs)
        checkpoints[path.resolve()] = payload
        return path, payload

    monkeypatch.setattr(checkpoint_evidence, "_load_hidden_datasets", lambda unused: hidden)
    monkeypatch.setattr(
        checkpoint_evidence,
        "_assert_registered_generation_contract",
        lambda unused_run, unused_generations: None,
    )
    monkeypatch.setattr(
        checkpoint_evidence,
        "_assert_rendered_prompt_hashes",
        lambda unused_run, unused_hidden, unused_generations: None,
    )
    monkeypatch.setattr(checkpoint_evidence, "_native_gate_binding", _fake_native_gate_binding)

    def load(unused_run, path):
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = run.root / resolved
        try:
            return checkpoints[resolved.resolve()]
        except KeyError as exc:
            raise CheckpointEvidenceError("unknown test checkpoint") from exc

    monkeypatch.setattr(checkpoint_evidence, "_load_validated_checkpoint", load)
    return run, register


def _publish_curve(run: _Run, register):
    bf16_path, bf16 = register(condition="bf16", horizon=0)
    bf16_evidence = publish_checkpoint_evidence(
        run,
        bf16_path,
        _bundle(
            bf16["artifact"]["store_token"],
            ("#### 2", "#### 3"),
            ("amber", "cedar"),
        ),
    )
    bf16_parent = {
        "checkpoint_id": bf16["checkpoint_id"],
        "record_path": str(bf16_path.relative_to(run.root)),
        "record_sha256": file_sha256(bf16_path),
        "session_id": bf16["session_id"],
        "round_target": 0,
    }
    bf16_10_path, bf16_10 = register(condition="bf16", horizon=10, parent=bf16_parent)
    publish_checkpoint_evidence(
        run,
        bf16_10_path,
        _bundle(
            bf16_10["artifact"]["store_token"],
            ("#### 2", "#### 3"),
            ("amber", "cedar"),
        ),
    )
    quant0_path, quant0 = register(condition="gguf_q4_k_m", horizon=0)
    quant0_evidence = publish_checkpoint_evidence(
        run,
        quant0_path,
        _bundle(
            quant0["artifact"]["store_token"],
            ("#### 2", "#### 9"),
            ("amber", "wrong"),
        ),
    )
    parent = {
        "checkpoint_id": quant0["checkpoint_id"],
        "record_path": str(quant0_path.relative_to(run.root)),
        "record_sha256": file_sha256(quant0_path),
        "session_id": quant0["session_id"],
        "round_target": 0,
    }
    quant10_path, quant10 = register(condition="gguf_q4_k_m", horizon=10, parent=parent)
    quant10_evidence = publish_checkpoint_evidence(
        run,
        quant10_path,
        _bundle(
            quant10["artifact"]["store_token"],
            ("#### 2", "#### 3"),
            ("amber", "cedar"),
        ),
    )
    return bf16_evidence, quant0_evidence, quant10_evidence


def test_write_once_curve_recomputes_recovery_and_report(evidence_run) -> None:
    run, register = evidence_run
    _, _, round10 = _publish_curve(run, register)
    record = validate_checkpoint_evidence(run, round10)

    assert record["schema_version"] == 2
    assert record["metrics"] == {
        "gsm8k": 1.0,
        "ifeval_synthetic": 1.0,
        "macro": 1.0,
    }
    assert record["comparisons"]["delta_from_round_zero"] == {
        "gsm8k": 0.5,
        "ifeval_synthetic": 0.5,
        "macro": 0.5,
    }
    assert record["comparisons"]["recovery_ratio"] == {
        "gsm8k": 1.0,
        "ifeval_synthetic": 1.0,
        "macro": 1.0,
    }
    assert record["comparisons"]["excess_vs_bf16"] == {
        "gsm8k": 0.0,
        "ifeval_synthetic": 0.0,
        "macro": 0.0,
    }
    assert record["comparisons"]["bf16_delta_from_round_zero"] == {
        "gsm8k": 0.0,
        "ifeval_synthetic": 0.0,
        "macro": 0.0,
    }
    assert record["comparisons"]["difference_in_differences_vs_bf16"] == {
        "gsm8k": 0.5,
        "ifeval_synthetic": 0.5,
        "macro": 0.5,
    }
    assert record["comparisons"]["one_sided_regression_from_round_zero"] == {
        "gsm8k": 0.0,
        "ifeval_synthetic": 0.0,
        "macro": 0.0,
    }
    matched = record["lineage"]["bf16_matched_horizon_evaluation"]
    assert matched["kind"] == "record"
    assert matched["round_target"] == 10
    assert len(record["tasks"]["gsm8k"]["items"]) == 2
    assert record["tasks"]["gsm8k"]["items"][0]["prediction"] == "#### 2"
    assert record["tasks"]["gsm8k"]["items"][0]["reference"] == "#### 2"
    assert round10.stat().st_mode & 0o077 == 0

    rows = checkpoint_report_rows(run)
    assert len(rows) == 4
    assert rows[-1]["round"] == 10
    assert rows[-1]["wsp_estimable"] is True
    assert rows[-1]["structural_missing_reason"] is None
    assert rows[-1]["difference_in_differences_vs_bf16"]["macro"] == 0.5
    assert rows[-1]["one_sided_regression_from_round_zero"]["macro"] == 0.0
    assert rows[-1]["baseline_loss_vs_bf16"]["macro"] == 0.5
    assert rows[-1]["one_sided_quantization_regression_vs_bf16"] == {
        "gsm8k": 0.5,
        "ifeval_synthetic": 0.5,
        "macro": 0.5,
    }
    assert rows[-1]["hidden_checkpoint_generation_telemetry"]["gsm8k"] == {
        "items": 2,
        "prompt_tokens_total": 10,
        "generated_tokens_total": 6,
        "generated_tokens_mean": 3.0,
        "latency_seconds_total": 0.5,
        "latency_seconds_mean": 0.25,
        "peak_memory_bytes_max": 100,
        "output_characters_mean": 6.0,
        "output_words_mean": 2.0,
        "truncation_rate": 0.0,
        "repetition_rate": 0.0,
        "refusal_rate": 0.0,
        "invalid_rate": 0.0,
    }
    assert rows[-1]["cumulative_api_usage"] == {
        "input_tokens": 10,
        "cached_input_tokens": 2,
        "cache_write_tokens": 0,
        "output_tokens": 3,
    }
    assert rows[-1]["edit_audit_summary"]["probe_rounds"] == 0
    assert rows[-1]["edit_audit_summary"]["probe_sequences"] == 0
    assert rows[-1]["edit_audit_summary"]["analysis_calls"] == 0
    assert rows[-1]["edit_audit_summary"]["commits"] == 0
    assert rows[-1]["edit_audit_summary"]["editable_logical_weights"] == 100
    assert rows[-1]["edit_audit_summary"]["logical_edit_fraction"] == 0.0
    assert set(rows[-1]["edit_audit_hashes"]) == {
        "toolbox_state_sha256",
        "tool_audit_sha256",
        "committed_edit_audit_sha256",
    }
    uncertainty = checkpoint_uncertainty_rows(run)
    quant10 = next(
        row for row in uncertainty if row["condition"] == "gguf_q4_k_m" and row["round"] == 10
    )
    assert quant10["trajectory_count"] == 1
    assert quant10["wsp_estimable"] is True
    assert quant10["structural_missing_reason"] is None
    assert quant10["metrics"]["macro"]["sample_standard_deviation"] is None
    assert "gguf_q4_k_m" in checkpoint_report_markdown(run)
    assert "BF16-adjusted Delta" in checkpoint_report_markdown(run)
    assert "Sample SD is across independent editor starts" in checkpoint_report_markdown(run)

    with pytest.raises(CheckpointEvidenceError, match="already|measurement"):
        publish_checkpoint_evidence(
            run,
            record["checkpoint"]["record_path"],
            _bundle(
                record["artifact"]["store_token"],
                ("#### 2", "#### 3"),
                ("amber", "cedar"),
            ),
        )


def test_validator_rejects_rehashed_external_score_tampering(evidence_run) -> None:
    run, register = evidence_run
    _, _, round10 = _publish_curve(run, register)
    payload = json.loads(round10.read_text(encoding="utf-8"))
    payload["tasks"]["gsm8k"]["items"][0]["score"] = False
    core = {key: value for key, value in payload.items() if key != "evidence_id"}
    payload["evidence_id"] = canonical_sha256(core)
    round10.chmod(0o600)
    round10.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(CheckpointEvidenceError, match="scores or telemetry"):
        validate_checkpoint_evidence(run, round10)


def test_one_sided_regression_counts_negative_flips_without_netting_improvements(
    evidence_run,
) -> None:
    run, register = evidence_run
    bf16_path, bf16 = register(condition="bf16", horizon=0)
    publish_checkpoint_evidence(
        run,
        bf16_path,
        _bundle(
            bf16["artifact"]["store_token"],
            ("#### 2", "#### 3"),
            ("amber", "cedar"),
        ),
    )
    bf16_parent = {
        "checkpoint_id": bf16["checkpoint_id"],
        "record_path": str(bf16_path.relative_to(run.root)),
        "record_sha256": file_sha256(bf16_path),
        "session_id": bf16["session_id"],
        "round_target": 0,
    }
    bf16_10_path, bf16_10 = register(condition="bf16", horizon=10, parent=bf16_parent)
    publish_checkpoint_evidence(
        run,
        bf16_10_path,
        _bundle(
            bf16_10["artifact"]["store_token"],
            ("#### 2", "#### 3"),
            ("amber", "cedar"),
        ),
    )

    quant0_path, quant0 = register(condition="gguf_q4_k_m", horizon=0)
    publish_checkpoint_evidence(
        run,
        quant0_path,
        _bundle(
            quant0["artifact"]["store_token"],
            ("#### 2", "wrong"),
            ("amber", "wrong"),
        ),
    )
    quant_parent = {
        "checkpoint_id": quant0["checkpoint_id"],
        "record_path": str(quant0_path.relative_to(run.root)),
        "record_sha256": file_sha256(quant0_path),
        "session_id": quant0["session_id"],
        "round_target": 0,
    }
    quant10_path, quant10 = register(condition="gguf_q4_k_m", horizon=10, parent=quant_parent)
    evidence = publish_checkpoint_evidence(
        run,
        quant10_path,
        _bundle(
            quant10["artifact"]["store_token"],
            ("wrong", "#### 3"),
            ("wrong", "cedar"),
        ),
    )
    record = validate_checkpoint_evidence(run, evidence)
    assert record["comparisons"]["delta_from_round_zero"] == {
        "gsm8k": 0.0,
        "ifeval_synthetic": 0.0,
        "macro": 0.0,
    }
    assert record["comparisons"]["one_sided_regression_from_round_zero"] == {
        "gsm8k": 0.5,
        "ifeval_synthetic": 0.5,
        "macro": 0.5,
    }


def test_checkpoint_uncertainty_uses_independent_trajectory_sample_sd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _Run(tmp_path / "run")
    base = {
        "condition": "gptq_int4",
        "round": 25,
        "metrics": {"gsm8k": 0.5, "ifeval_synthetic": 0.4, "macro": 0.45},
        "delta_from_round_zero": {"gsm8k": 0.1, "ifeval_synthetic": 0.0, "macro": 0.05},
        "baseline_loss_vs_bf16": {"gsm8k": 0.2, "ifeval_synthetic": 0.1, "macro": 0.15},
        "difference_in_differences_vs_bf16": {
            "gsm8k": 0.08,
            "ifeval_synthetic": -0.02,
            "macro": 0.03,
        },
        "one_sided_regression_from_round_zero": {
            "gsm8k": 0.02,
            "ifeval_synthetic": 0.01,
            "macro": 0.015,
        },
        "one_sided_quantization_regression_vs_bf16": {
            "gsm8k": 0.2,
            "ifeval_synthetic": 0.1,
            "macro": 0.15,
        },
        "recovery_ratio": {"gsm8k": 0.5, "ifeval_synthetic": 0.0, "macro": 1 / 3},
        "excess_vs_bf16": {"gsm8k": -0.1, "ifeval_synthetic": -0.1, "macro": -0.1},
        "cumulative_cost_usd": "2.00",
    }
    rows = [
        {**base, "replicate": 1, "run_id": 31415},
        {
            **base,
            "replicate": 2,
            "run_id": 27182,
            "metrics": {"gsm8k": 0.7, "ifeval_synthetic": 0.6, "macro": 0.65},
            "cumulative_cost_usd": "2.50",
        },
    ]
    monkeypatch.setattr(checkpoint_evidence, "checkpoint_report_rows", lambda *args, **kwargs: rows)

    summary = checkpoint_uncertainty_rows(run)[0]

    assert summary["trajectory_count"] == 2
    assert summary["metrics"]["macro"]["mean"] == pytest.approx(0.55)
    assert summary["metrics"]["macro"]["sample_standard_deviation"] == pytest.approx(2**0.5 / 10)
    assert summary["cumulative_cost_usd"]["mean"] == pytest.approx(2.25)


def test_failed_native_gates_are_structural_not_ordinary_checkpoint_missingness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    failed = {
        "gguf_q2_k",
        "gguf_q3_k_m",
        "gguf_q4_k_m",
        "gguf_q5_k_m",
        "gguf_q6_k",
    }
    gate_rows = tuple(
        {
            "condition": condition,
            "status": "fail",
            "editor_eligible": False,
            "record_id": _sha(f"gate-record:{condition}"),
            "record_sha256": _sha(f"gate-file:{condition}"),
        }
        for condition in sorted(failed)
    )
    monkeypatch.setattr(
        checkpoint_evidence,
        "native_editability_gate_rows",
        lambda *args, **kwargs: gate_rows,
    )

    state_path = run.root / StudyRun.STATE_FILE
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["selected_candidates"] = [
        {"condition": "gguf_q8_0"},
        {"condition": "awq_int4"},
    ]
    state_path.write_text(json.dumps(state), encoding="utf-8")

    observed: list[dict] = []
    for phase in ("pilot", "screen", "confirm"):
        plans = (
            run.session_plan(phase, selected_conditions=["gguf_q8_0", "awq_int4"])
            if phase == "confirm"
            else run.session_plan(phase)
        )
        for plan in plans:
            if plan.condition in failed:
                continue
            for horizon in plan.required_measurement_rounds:
                observed.append(
                    {
                        "condition": plan.condition,
                        "replicate": plan.replicate,
                        "run_id": plan.run_id,
                        "round": horizon,
                        "wsp_estimable": True,
                        "structural_missing_reason": None,
                    }
                )
    monkeypatch.setattr(
        checkpoint_evidence,
        "checkpoint_report_rows",
        lambda *args, **kwargs: tuple(observed),
    )

    completeness = checkpoint_measurement_completeness(run)

    assert completeness["complete"] is True
    assert completeness["expected_total"] == 99
    assert completeness["estimable_expected_total"] == 54
    assert completeness["estimable_observed_total"] == 54
    assert completeness["missing_total"] == 0
    assert completeness["ordinary_missing_total"] == 0
    assert completeness["structural_missing_total"] == 45
    assert completeness["structural_observed_total"] == 0
    assert completeness["expected_by_horizon"] == {"0": 30, "10": 30, "25": 30, "50": 9}
    assert completeness["estimable_expected_by_horizon"] == {
        "0": 15,
        "10": 15,
        "25": 15,
        "50": 9,
    }
    assert completeness["structural_missing_by_horizon"] == {
        "0": 15,
        "10": 15,
        "25": 15,
        "50": 0,
    }
    structural = completeness["structural_missing"]
    assert len(structural) == 45
    assert {row["condition"] for row in structural} == failed
    assert all(row["wsp_estimable"] is False for row in structural)
    assert all(row["structural_missing_reason"] == "native_gate_failed" for row in structural)
    assert all(row["native_gate_status"] == "fail" for row in structural)

    # Baseline evidence remains required for the failed formats; the structural
    # classification applies only to WSP checkpoint trajectories.
    baseline = visible_baseline_completeness(run)
    assert failed.issubset(set(baseline["missing_conditions"]))
    assert baseline["missing_total"] == baseline["expected_total"]

    # Even a forged/legacy observation with a failed-gate identity is
    # unexpected. It cannot satisfy or replace the structural row.
    forged = structural[0]
    observed.append(
        {
            "condition": forged["condition"],
            "replicate": forged["replicate"],
            "run_id": forged["run_id"],
            "round": forged["round"],
            "wsp_estimable": True,
            "structural_missing_reason": None,
        }
    )
    with_forgery = checkpoint_measurement_completeness(run)
    assert with_forgery["complete"] is False
    assert with_forgery["unexpected_total"] == 1
    assert with_forgery["structural_missing_total"] == 45
    assert with_forgery["structural_observed_total"] == 1
    assert with_forgery["ordinary_missing_total"] == 0


def test_structural_checkpoint_rows_cannot_enter_observed_or_uncertainty_aggregates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _Run(tmp_path / "run")
    structural = {
        "condition": "gguf_q2_k",
        "replicate": 1,
        "run_id": 31415,
        "round": 10,
        "wsp_estimable": False,
        "structural_missing_reason": "native_gate_failed",
    }
    monkeypatch.setattr(
        checkpoint_evidence,
        "checkpoint_report_rows",
        lambda *args, **kwargs: (structural,),
    )

    with pytest.raises(CheckpointEvidenceError, match="structural checkpoint rows"):
        checkpoint_measurement_completeness(run)
    with pytest.raises(CheckpointEvidenceError, match="uncertainty aggregates"):
        checkpoint_uncertainty_rows(run)


def test_checkpoint_markdown_labels_structural_missingness_as_not_zero_or_mar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _Run(tmp_path / "run")
    horizons = {"0": 1, "10": 1, "25": 0, "50": 0}
    structural = [
        {
            "condition": "gguf_q2_k",
            "replicate": 1,
            "run_id": 31415,
            "round": 0,
            "wsp_estimable": False,
            "structural_missing_reason": "native_gate_failed",
        }
    ]
    completeness = {
        "complete": False,
        "expected_total": 2,
        "observed_total": 0,
        "missing_total": 1,
        "unexpected_total": 0,
        "unresolved_expected": 0,
        "expected_by_horizon": horizons,
        "observed_by_horizon": {key: 0 for key in horizons},
        "missing_by_horizon": {"0": 0, "10": 1, "25": 0, "50": 0},
        "unexpected_by_horizon": {key: 0 for key in horizons},
        "estimable_expected_total": 1,
        "estimable_observed_total": 0,
        "ordinary_missing_total": 1,
        "structural_missing_total": 1,
        "structural_observed_total": 0,
        "estimable_expected_by_horizon": {"0": 0, "10": 1, "25": 0, "50": 0},
        "estimable_observed_by_horizon": {key: 0 for key in horizons},
        "ordinary_missing_by_horizon": {"0": 0, "10": 1, "25": 0, "50": 0},
        "structural_missing_by_horizon": {"0": 1, "10": 0, "25": 0, "50": 0},
        "structural_observed_by_horizon": {key: 0 for key in horizons},
        "structural_missing": structural,
    }
    monkeypatch.setattr(
        checkpoint_evidence,
        "checkpoint_measurement_completeness",
        lambda *args, **kwargs: completeness,
    )
    monkeypatch.setattr(
        checkpoint_evidence,
        "visible_baseline_completeness",
        lambda *args, **kwargs: {
            "complete": False,
            "validated_total": 0,
            "expected_total": 11,
            "missing_total": 11,
            "progress": [],
        },
    )
    monkeypatch.setattr(
        checkpoint_evidence, "visible_baseline_report_rows", lambda *args, **kwargs: ()
    )
    monkeypatch.setattr(checkpoint_evidence, "runtime_manifest_rows", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        checkpoint_evidence, "native_editability_gate_rows", lambda *args, **kwargs: ()
    )
    monkeypatch.setattr(checkpoint_evidence, "checkpoint_report_rows", lambda *args, **kwargs: ())
    monkeypatch.setattr(
        checkpoint_evidence, "checkpoint_uncertainty_rows", lambda *args, **kwargs: ()
    )

    markdown = checkpoint_report_markdown(run)

    assert "Structurally non-estimable WSP checkpoints" in markdown
    assert "not zero-valued outcomes" in markdown
    assert "not missing at random (MAR)" in markdown
    assert "gguf_q2_k | 0 | 1 | false | native_gate_failed" in markdown


def test_visible_baseline_report_recomputes_compact_rows_and_completeness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wsp_quant.production as production

    run = _Run(tmp_path / "run")
    baseline_root = run.root / "baselines"
    baseline_root.mkdir()
    for condition in ("bf16", "gguf_q2_k"):
        (baseline_root / f"{condition}.json").write_text("{}\n", encoding="utf-8")

    def item(item_id: str, task: str, correct: bool, *, latency: float) -> dict:
        return {
            "item_id": item_id,
            "task": task,
            "correct": correct,
            "output": "not exposed by the report",
            "prompt_tokens": 5,
            "generated_tokens": 2,
            "latency_seconds": latency,
            "finish_reason": "stop",
            "peak_memory_bytes": 100,
            "telemetry": {},
        }

    def payload(condition: str, gsm: bool, ifeval: bool, size: int) -> dict:
        metrics = {"gsm8k": float(gsm), "ifeval": float(ifeval)}
        return {
            "condition": condition,
            "items": [
                item("g1", "gsm8k", gsm, latency=0.5),
                item("i1", "ifeval", ifeval, latency=0.25),
            ],
            "datasets": {"gsm8k": "a" * 64, "ifeval": "b" * 64},
            "metrics": metrics,
            "macro_accuracy": sum(metrics.values()) / 2,
            "telemetry": {"gsm8k": {"n_outputs": 1}, "ifeval": {"n_outputs": 1}},
            "artifact_size": size,
            "study_id": "checkpoint-test",
            "config_fingerprint": "f" * 64,
            "artifact_id": condition,
            "artifact_sha256": "a" * 64,
            "auxiliary_manifest_sha256": None,
            "runtime_id": "b" * 64,
            "runtime": {"backend": "fixture"},
            "prompt_protocol_sha256": "c" * 64,
            "tokenizer": {"sha256": "d" * 64},
            "generation": {"decoding": "greedy"},
        }

    payloads = {
        "bf16": payload("bf16", True, True, 100),
        "gguf_q2_k": payload("gguf_q2_k", False, True, 50),
    }
    monkeypatch.setattr(production, "load_visible_probe_data", lambda unused: object())
    monkeypatch.setattr(
        production,
        "_load_existing_baseline",
        lambda path, condition, artifact_sha256, **kwargs: payloads[condition],
    )

    rows = visible_baseline_report_rows(run)
    completeness = visible_baseline_completeness(run)

    assert len(rows) == 2
    quantized = rows[1]
    assert quantized["metrics"] == {"gsm8k": 0.0, "ifeval": 1.0, "macro": 0.5}
    assert quantized["task_score_uncertainty"]["gsm8k"]["successes"] == 0
    assert quantized["task_score_uncertainty"]["ifeval"]["successes"] == 1
    assert quantized["task_score_uncertainty"]["gsm8k"]["wilson_95_ci"][0] == 0.0
    assert quantized["task_score_uncertainty"]["ifeval"]["wilson_95_ci"][1] == 1.0
    assert quantized["comparison_vs_bf16"]["untreated_loss"] == {
        "gsm8k": 1.0,
        "ifeval": 0.0,
        "macro": 0.5,
    }
    assert quantized["comparison_vs_bf16"]["negative_flip_rate"]["macro"] == 0.5
    assert quantized["relative_size_vs_bf16"] == 0.5
    assert quantized["compression_factor_vs_bf16"] == 2.0
    assert quantized["visible_baseline_generation_performance"]["all"]["finish_reason_counts"] == {
        "stop": 2
    }
    assert "items" not in quantized
    assert "not exposed by the report" not in json.dumps(quantized)
    assert completeness["expected_total"] == 11
    assert completeness["validated_total"] == 2
    assert completeness["missing_total"] == 9
    assert not completeness["complete"]


def test_visible_progress_binds_exact_sealed_auxiliary_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wsp_quant.production as production
    from wsp_quant.artifacts import ARTIFACT_MANIFESTS

    run = _Run(tmp_path / "run")
    condition = "awq_int4"
    artifact_id = "awq"
    artifact = ARTIFACT_MANIFESTS[artifact_id].files[0]
    messages = (ChatMessage("user", "fixture"),)
    cases = (
        SimpleNamespace(case_id="g1", task="gsm8k", messages=messages),
        SimpleNamespace(case_id="i1", task="ifeval", messages=messages),
    )
    visible = SimpleNamespace(
        cases=cases,
        dataset_fingerprints={"gsm8k": "a" * 64, "ifeval": "b" * 64},
        prompt_protocol_sha256="c" * 64,
    )
    auxiliary_sha256 = "d" * 64
    monkeypatch.setattr(production, "load_visible_probe_data", lambda unused: visible)
    monkeypatch.setattr(
        production,
        "load_auxiliary_spec",
        lambda unused_run, unused_artifact: SimpleNamespace(manifest_sha256=auxiliary_sha256),
    )

    progress = run.root / "baseline_progress" / condition
    items = progress / "items"
    staging = progress / ".staging"
    for directory in (run.root / "baseline_progress", progress, items, staging):
        directory.mkdir(exist_ok=True)
        directory.chmod(0o700)
    workload = [
        {
            "index": index,
            "item_id": case.case_id,
            "task": case.task,
            "messages": [dataclasses.asdict(message) for message in case.messages],
        }
        for index, case in enumerate(cases)
    ]
    runtime = {"backend": "fixture"}
    header = {
        "schema_version": production._BASELINE_PROGRESS_SCHEMA_VERSION,
        "record_type": production._BASELINE_PROGRESS_HEADER_TYPE,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "condition": condition,
        "artifact_id": artifact_id,
        "artifact_sha256": artifact.expected_sha256,
        "artifact_size": artifact.expected_size,
        "auxiliary_manifest_sha256": auxiliary_sha256,
        "runtime_id": canonical_sha256(runtime),
        "runtime": runtime,
        "generation": {
            "decoding": "greedy",
            "task_max_new_tokens": dict(production._TASK_LIMITS),
        },
        "datasets": dict(visible.dataset_fingerprints),
        "prompt_protocol_sha256": visible.prompt_protocol_sha256,
        "tokenizer": {"cases": len(cases), "sha256": "e" * 64},
        "total_items": len(cases),
        "workload_sha256": canonical_sha256(workload),
        "final_data_opened": False,
    }
    header["journal_id"] = canonical_sha256(header)
    header_path = progress / "header.json"
    header_path.write_text(json.dumps(header), encoding="utf-8")
    header_path.chmod(0o600)

    rows = visible_baseline_progress_rows(run)

    assert rows[0]["condition"] == condition
    assert rows[0]["completed_items"] == 0

    header["auxiliary_manifest_sha256"] = "f" * 64
    header.pop("journal_id")
    header["journal_id"] = canonical_sha256(header)
    header_path.write_text(json.dumps(header), encoding="utf-8")
    with pytest.raises(CheckpointEvidenceError, match="progress binding"):
        visible_baseline_progress_rows(run)


def test_runtime_manifest_inventory_exposes_only_identity_metadata(tmp_path: Path) -> None:
    run = _Run(tmp_path / "run")
    root = run.root / "runtime_manifests"
    root.mkdir(mode=0o700)
    for name, payload in (
        ("host_environment.json", {"schema_version": 1, "secret_detail": "not reported"}),
        ("llama_cpp_cuda.json", {"schema_version": 1, "build_detail": "not reported"}),
    ):
        path = root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        path.chmod(0o600)

    rows = runtime_manifest_rows(run)

    assert [row["name"] for row in rows] == ["host_environment", "llama_cpp_cuda"]
    assert all(set(row) == {"name", "record_path", "record_sha256", "size_bytes"} for row in rows)
    assert "not reported" not in json.dumps(rows)


def test_non_bf16_horizon_requires_exact_matched_bf16_evidence(evidence_run) -> None:
    run, register = evidence_run
    bf16_path, bf16 = register(condition="bf16", horizon=0)
    publish_checkpoint_evidence(
        run,
        bf16_path,
        _bundle(
            bf16["artifact"]["store_token"],
            ("#### 2", "#### 3"),
            ("amber", "cedar"),
        ),
    )
    quant0_path, quant0 = register(condition="gguf_q4_k_m", horizon=0)
    publish_checkpoint_evidence(
        run,
        quant0_path,
        _bundle(
            quant0["artifact"]["store_token"],
            ("#### 2", "wrong"),
            ("amber", "wrong"),
        ),
    )
    quant_parent = {
        "checkpoint_id": quant0["checkpoint_id"],
        "record_path": str(quant0_path.relative_to(run.root)),
        "record_sha256": file_sha256(quant0_path),
        "session_id": quant0["session_id"],
        "round_target": 0,
    }
    quant10_path, quant10 = register(condition="gguf_q4_k_m", horizon=10, parent=quant_parent)
    with pytest.raises(CheckpointEvidenceError, match="horizon-10 evaluation"):
        publish_checkpoint_evidence(
            run,
            quant10_path,
            _bundle(
                quant10["artifact"]["store_token"],
                ("#### 2", "#### 3"),
                ("amber", "cedar"),
            ),
        )
    destination = run.root / quant10["evaluation_binding"]["record_path"]
    assert not destination.exists()


def test_hidden_scores_are_not_available_to_editor_and_final_must_be_sealed(
    evidence_run,
) -> None:
    run, register = evidence_run
    path, checkpoint = register(condition="bf16", horizon=0)
    bundle = _bundle(
        checkpoint["artifact"]["store_token"],
        ("#### 2", "#### 3"),
        ("amber", "cedar"),
    )
    with pytest.raises(CheckpointEvidenceAccessError):
        publish_checkpoint_evidence(run, path, bundle, actor="editor")
    run.state["final_opened"] = True
    with pytest.raises(CheckpointEvidenceError, match="final data remain sealed"):
        publish_checkpoint_evidence(run, path, bundle)


def test_publication_rejects_wrong_rendered_prompt_hash(evidence_run, monkeypatch) -> None:
    run, register = evidence_run
    path, checkpoint = register(condition="bf16", horizon=0)

    def builder(task, prompt):
        assert task in {"gsm8k", "ifeval_synthetic"}
        return (ChatMessage("user", prompt.prompt),)

    monkeypatch.setattr(
        checkpoint_evidence,
        "registered_checkpoint_generation_plans",
        lambda unused: tuple(
            TaskGenerationPlan(
                task,  # type: ignore[arg-type]
                f"{task}-protocol",
                _sha(f"{task}-protocol"),
                GenerationSettings(max_new_tokens=32),
                builder,
            )
            for task in ("gsm8k", "ifeval_synthetic")
        ),
    )
    monkeypatch.setattr(
        checkpoint_evidence,
        "_assert_rendered_prompt_hashes",
        _REAL_ASSERT_RENDERED_PROMPT_HASHES,
    )
    with pytest.raises(CheckpointEvidenceError, match="rendered prompt hashes"):
        publish_checkpoint_evidence(
            run,
            path,
            _bundle(
                checkpoint["artifact"]["store_token"],
                ("#### 2", "#### 3"),
                ("amber", "cedar"),
            ),
        )


def test_generic_backend_generator_binds_live_model_and_hides_targets(evidence_run) -> None:
    run, register = evidence_run
    path, checkpoint = register(condition="bf16", horizon=0)
    token = checkpoint["artifact"]["store_token"]
    model = object()
    store = SimpleNamespace(
        model=model,
        current_state_evidence=lambda: {"store_token": token},
    )

    class Backend:
        name = "fake-live"

        def __init__(self, bound_model):
            self.model = bound_model

        def generate(self, conversations, settings):
            assert all(message[0].role == "user" for message in conversations)
            return [
                GenerationResult("amber cedar #### 2", 4, 4, 0.1, "stop") for _ in conversations
            ]

        def tokenize_chat(self, conversation):
            return [1]

    seen = []

    def builder(task, prompt):
        seen.append(prompt)
        assert not hasattr(prompt, "target")
        return [ChatMessage("user", prompt.prompt)]

    plans = [
        TaskGenerationPlan(
            task,
            f"{task}-protocol",
            _sha(f"{task}-protocol"),
            GenerationSettings(16),
            builder,
        )
        for task in ("gsm8k", "ifeval_synthetic")
    ]
    bundle = generate_checkpoint_bundle(
        run,
        path,
        Backend(model),
        store,
        plans,
        producer="tests.backend",
        producer_version="1",
    )
    assert bundle.artifact_store_token == token
    assert len(seen) == 4

    with pytest.raises(CheckpointEvidenceError, match="exact live model"):
        generate_checkpoint_bundle(
            run,
            path,
            Backend(object()),
            store,
            plans,
            producer="tests.backend",
            producer_version="1",
        )


def test_round_zero_evidence_accepts_the_production_checkpoint_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = StudyRun.create(
        tmp_path / "production-run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    hidden = _hidden(run)  # type: ignore[arg-type]
    monkeypatch.setattr(checkpoint_evidence, "_load_hidden_datasets", lambda unused: hidden)
    monkeypatch.setattr(
        checkpoint_evidence,
        "_assert_registered_generation_contract",
        lambda unused_run, unused_generations: None,
    )
    monkeypatch.setattr(
        checkpoint_evidence,
        "_assert_rendered_prompt_hashes",
        lambda unused_run, unused_hidden, unused_generations: None,
    )
    monkeypatch.setattr(checkpoint_evidence, "_native_gate_binding", _fake_native_gate_binding)
    token = _sha("logical-bf16-state")
    empty_audit_sha = _sha("[]")

    class Store:
        source_sha256 = _sha("source")

        def export_checkpoint(self, destination):
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"test checkpoint")
            return {
                "schema_version": 1,
                "kind": "torch_sparse_checkpoint",
                "path": str(destination.resolve()),
                "sha256": file_sha256(destination),
                "store_token": token,
                "changed_logical_values": 0,
                "history_depth": 0,
            }

    probe_policy = {
        "schema_version": 1,
        "policy": "runtime-probe-sequence-cap/v1",
        "preregistered_max_sequences_per_call": 512,
        "effective_max_sequences_per_call": 512,
    }
    toolbox_state = {
        "schema_version": 1,
        "store_token": token,
        "probe_execution_policy": probe_policy,
        "quota_contract": {},
        "quota_counters": {
            "probe_rounds": 0,
            "probe_sequences": 0,
            "analysis_calls": 0,
            "commits": 0,
            "effective_edits": 0,
            "unique_edited": [],
        },
        "audit": {"sha256": empty_audit_sha, "entries": []},
    }
    audit = {
        "probe_rounds": 0,
        "probe_sequences": 0,
        "analysis_calls": 0,
        "commits": 0,
        "effective_logical_edits_conservative": 0,
        "unique_logical_weights": 0,
        "audit_sha256": empty_audit_sha,
        "committed_edits": [],
    }

    class Toolbox:
        store = Store()
        probe_execution_policy = probe_policy

        @staticmethod
        def checkpoint_state():
            return toolbox_state

        @staticmethod
        def dispatch(name, arguments):
            assert name == "audit_summary"
            assert arguments == {}
            return audit

    checkpoint, _ = _publish_checkpoint(
        run,
        session_id="pilot-bf16-r1-31415",
        phase="pilot",
        condition="bf16",
        replicate=1,
        run_id=31415,
        trajectory_id="bf16-r1-31415",
        round_start=0,
        round_target=0,
        parent=None,
        toolbox=Toolbox(),  # type: ignore[arg-type]
        result=None,
        transcript=(),
    )
    evidence = publish_checkpoint_evidence(
        run,
        checkpoint["_record_path"],
        _bundle(token, ("#### 2", "#### 3"), ("amber", "cedar")),
    )
    validated = validate_checkpoint_evidence(run, evidence)
    assert validated["checkpoint"]["trajectory_id"] == "bf16-r1-31415"
    assert validated["api"]["cumulative"]["cost_usd"] == "0"


def test_registered_generation_plans_reuse_production_gsm8k_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wsp_quant.production as production

    demonstrations = tuple((f"question {index}", f"answer {index}") for index in range(8))
    protocol_sha = _sha("pinned-lm-eval-yaml")
    monkeypatch.setattr(
        production,
        "load_gsm8k_prompt_protocol",
        lambda: (demonstrations, protocol_sha),
    )
    monkeypatch.setattr(
        production,
        "gsm8k_lm_eval_messages",
        lambda prompt, demos: (ChatMessage("user", f"registered:{len(demos)}:{prompt}"),),
    )
    run = SimpleNamespace(config=SimpleNamespace(seed=20261126), root=tmp_path)
    plans = {plan.task: plan for plan in registered_checkpoint_generation_plans(run)}
    assert plans["gsm8k"].prompt_protocol_sha256 == protocol_sha
    assert plans["gsm8k"].settings.max_new_tokens == 768
    assert plans["gsm8k"].conversation_builder(
        "gsm8k", checkpoint_evidence.HiddenPrompt("g", "2+2?")
    ) == (ChatMessage("user", "registered:8:2+2?"),)
    assert plans["ifeval_synthetic"].settings.max_new_tokens == 1280


def test_gate_report_rows_preserve_failures_without_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wsp_quant.production as production

    run = _Run(tmp_path / "run")
    root = run.root / "native_editability_gates"
    root.mkdir(mode=0o700)
    records = {}
    for condition, status in (("gguf_q2_k", "fail"), ("gguf_q8_0", "pass")):
        path = root / f"{condition}.json"
        path.write_text(f'{{"condition":"{condition}"}}\n', encoding="utf-8")
        path.chmod(0o600)
        records[condition] = {
            "condition": condition,
            "gate": {
                "status": status,
                "native_layout_verified": True,
                "noop_gate_verified": status == "pass",
                "editor_eligible": status == "pass",
            },
            "artifact": {"sha256": _sha(f"artifact:{condition}")},
            "provenance": {
                "codec_id": "ggml-wsp/test",
                "bridge": {"commit": "abc"},
            },
            "diagnostics": {
                "stage": "noop_roundtrip",
                "error_type": None if status == "pass" else "SafetyGateError",
                "message": None if status == "pass" else "reference re-encode differs",
            },
            "evidence": {"source_unchanged": True},
            "record_id": _sha(f"record:{condition}"),
        }
    monkeypatch.setattr(
        production, "load_native_gate_record", lambda unused_run, condition: records[condition]
    )

    rows = checkpoint_evidence.native_editability_gate_rows(run)
    assert [row["status"] for row in rows] == ["fail", "pass"]
    assert rows[0]["diagnostics"]["error_type"] == "SafetyGateError"
    assert rows[0]["record_sha256"] == file_sha256(root / "gguf_q2_k.json")
    markdown = checkpoint_report_markdown(run)
    assert "Native editability gates" in markdown
    assert "gguf_q2_k | fail" in markdown
