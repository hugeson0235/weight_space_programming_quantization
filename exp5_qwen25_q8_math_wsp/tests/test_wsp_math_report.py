from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.wsp_math_report import (
    MathReportError,
    compile_wsp_math_report,
    render_wsp_math_report_markdown,
    write_wsp_math_report,
)
from wsp_quant.wsp_math_run import MathRunStage

STUDY_ID = "fixture-q8-math-study"
CONDITION = "gguf_q8_0"
SOURCE = "1" * 64
FROZEN = "2" * 64


class _Run:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.config = SimpleNamespace(study_id=STUDY_ID)
        self._stage = MathRunStage.EVALUATED
        self._state: dict[str, object] = {}
        self.transitions: list[tuple[MathRunStage, dict[str, object]]] = []

    @property
    def stage(self):
        return self._stage

    @property
    def state(self):
        return dict(self._state)

    def transition(self, stage, evidence):
        assert self._stage is MathRunStage.EVALUATED
        assert stage is MathRunStage.REPORTED
        self.transitions.append((stage, dict(evidence)))
        self._stage = stage


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _record(body: dict[str, object], digest_field: str) -> dict[str, object]:
    return {**body, digest_field: canonical_sha256(body)}


def _write_chain(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    previous = "0" * 64
    encoded = []
    for index, source in enumerate(records, 1):
        value = dict(source)
        body = {
            "schema_version": 1,
            "index": index,
            "time_utc": value.pop("time_utc", f"2026-11-29T00:00:{index:02d}+00:00"),
            "type": value.pop("type"),
            "previous_sha256": previous,
            "payload": value.pop("payload", {}),
            **value,
        }
        row = {**body, "sha256": canonical_sha256(body)}
        encoded.append(json.dumps(row, sort_keys=True, separators=(",", ":")))
        previous = row["sha256"]
    path.write_text("\n".join(encoded) + "\n", encoding="utf-8")


def _rewrite_last_chain_payload(path: Path, **updates: object) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    body = dict(record)
    body.pop("sha256")
    body["payload"] = {**body["payload"], **updates}
    lines[-1] = json.dumps(
        {**body, "sha256": canonical_sha256(body)},
        sort_keys=True,
        separators=(",", ":"),
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _append_chain_event(path: Path, event_type: str) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    previous = json.loads(lines[-1])
    body = {
        "schema_version": 1,
        "index": len(lines) + 1,
        "time_utc": "2026-11-29T00:02:02+00:00",
        "type": event_type,
        "previous_sha256": previous["sha256"],
        "payload": {},
    }
    lines.append(
        json.dumps(
            {**body, "sha256": canonical_sha256(body)},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _task_outcome(*, samples: int) -> dict[str, object]:
    return {
        "items": 2,
        "samples": samples,
        "round0": 0.25,
        "round10": 0.5,
        "absolute_delta": 0.25,
        "bf16": 0.75,
        "bf16_minus_round0_gap": 0.5,
        "recovery": 0.5,
        "sample_flips": {"positive": 2, "negative": 1, "unchanged": samples - 3},
        "item_score_flips": {"positive": 1, "negative": 0, "unchanged": 1},
        "confidence_interval": {
            "estimate": 0.25,
            "lower": -0.05,
            "upper": 0.55,
            "standard_error": 0.1,
            "confidence": 0.95,
            "n_resamples": 10000,
            "unit": "benchmark_item_with_all_samples_retained",
            "seed": 20261129,
        },
        "mcnemar": {
            "treated_only": 2,
            "untreated_only": 1,
            "discordant": 3,
            "p_value": 1.0,
        },
        "paired_permutation": {
            "statistic": 0.25,
            "p_value": 0.5,
            "method": "exact_sign_permutation",
            "n_permutations": 4,
            "seed": None,
        },
    }


def _formal_evidence(root: Path) -> dict[str, object]:
    summaries: dict[str, object] = {}
    generation_records = []
    for condition, round_number, score in (
        ("bf16", 0, 0.75),
        (CONDITION, 0, 0.25),
        (CONDITION, 10, 0.5),
    ):
        for task, samples in (("gsm8k", 4), ("math500", 8)):
            summaries[f"{condition}/round-{round_number}/{task}"] = {
                "condition": condition,
                "round": round_number,
                "task": task,
                "samples": samples,
                "items": 2,
                "sample_accuracy": score,
                "item_mean_accuracy": score,
                "telemetry_counts": {
                    "truncated": 1,
                    "answer_extracted": samples - 1,
                    "verbatim_loop_end": 0,
                    "repetitive_tail": 1,
                    "empty_or_whitespace": 0,
                },
                "generated_tokens": samples * 10,
                "latency_seconds": 0.5,
            }
            raw_path = (
                root
                / "formal_evaluation"
                / "raw"
                / condition
                / f"round-{round_number:02d}"
                / f"{task}.jsonl"
            )
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text('{"event":"header"}\n{"event":"sample"}\n', encoding="utf-8")
            seal_body = {
                "schema_version": 2,
                "journal_path": raw_path.name,
                "journal_sha256": file_sha256(raw_path),
                "header_sha256": hashlib.sha256(b"header").hexdigest(),
                "sample_count": samples,
                "samples_sha256": hashlib.sha256(b"samples").hexdigest(),
                "condition": condition,
                "round": round_number,
                "task": task,
                "artifact_sha256": SOURCE if round_number == 0 else FROZEN,
                "generation_provenance_sha256": hashlib.sha256(b"provenance").hexdigest(),
            }
            seal = _record(seal_body, "seal_sha256")
            _write_json(raw_path.with_suffix(".jsonl.seal.json"), seal)
            generation_records.append(
                {
                    "condition": condition,
                    "round": round_number,
                    "task": task,
                    "generation": {
                        "success": True,
                        "resumed_existing": 0,
                        "appended": samples,
                        "completed": samples,
                        "expected": samples,
                        "wall_seconds_this_call": 0.2,
                    },
                    "seal": seal,
                }
            )
    tests = {
        task: {
            "condition": CONDITION,
            "task": task,
            "n_items": 2,
            "n_samples": 4 if task == "gsm8k" else 8,
            "round0_accuracy": 0.25,
            "round10_accuracy": 0.5,
            "absolute_delta": 0.25,
            "positive_flips": 2,
            "negative_flips": 1,
            "discordant": 3,
            "exact_mcnemar_p": 1.0,
            "cluster_bootstrap": {
                "estimate": 0.25,
                "lower": -0.05,
                "upper": 0.55,
                "confidence": 0.95,
                "n_resamples": 10000,
                "seed": 20261129,
            },
            "paired_sign_flip_p": 0.5,
        }
        for task in ("gsm8k", "math500")
    }
    body = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "exploratory_one_replicate": True,
        "states": 3,
        "formal_tasks": ["gsm8k", "math500"],
        "sampling": {"fixture": True},
        "summaries": summaries,
        "paired": {
            CONDITION: {
                "outcomes": {
                    "schema_version": 1,
                    "estimand": "sample_accuracy_with_equal_task_macro",
                    "tasks": {
                        "gsm8k": _task_outcome(samples=4),
                        "math500": _task_outcome(samples=8),
                    },
                    "math_macro": {
                        "round0": 0.25,
                        "round10": 0.5,
                        "absolute_delta": 0.25,
                        "bf16": 0.75,
                        "bf16_minus_round0_gap": 0.5,
                        "recovery": 0.5,
                        "confidence_interval": {
                            "estimate": 0.25,
                            "lower": -0.05,
                            "upper": 0.55,
                            "standard_error": 0.1,
                            "confidence": 0.95,
                            "n_resamples": 10000,
                            "unit": "task_stratified_benchmark_item",
                            "seed": 20261329,
                        },
                    },
                    "interpretation_rule": "one-replicate exploratory",
                },
                "paired_tests": tests,
            }
        },
        "generation_records": generation_records,
    }
    summary = _record(body, "report_sha256")
    path = root / "formal_evaluation" / "summary.json"
    _write_json(path, summary)
    return summary


def _trajectory_evidence(root: Path) -> None:
    directory = root / "trajectories" / f"{CONDITION}-r1"
    practice_directory = directory / "practice-probes"
    practice_directory.mkdir(parents=True, exist_ok=True)
    tensor = "model.layers.0.self_attn.q_proj.weight"
    commit = {
        "time_unix": 1.0,
        "commit_number": 1,
        "tensor": tensor,
        "requested_count": 3,
        "effective_count": 2,
        "changed_codes": 2,
        "changed_scales": 1,
        "max_abs_requested_delta": 0.1,
        "max_abs_effective_delta": 0.1,
        "touched_blocks": [1, 2],
        "audit_sha256": "3" * 64,
        "rounding_noop_count": 1,
        "noop_request": False,
        "collateral_count": 1,
        "affected_rows": 1,
        "affected_columns": 2,
        "affected_row_ranges": [[0, 1]],
        "affected_column_ranges": [[1, 3]],
    }
    finalization = {
        "time_unix": 2.0,
        "action": "finalize_best_observed_state",
        "decision": "keep_active",
        "discarded_staged_edit": False,
        "restore_result": "not_requested",
        "reason": None,
        "active_store_token": FROZEN,
    }
    entries = [commit, finalization]
    audit_sha = canonical_sha256(entries)
    exact = {
        "schema_version": 1,
        "method": "exact-immutable-root-vs-active-logical-and-native",
        "root_store_token": SOURCE,
        "active_store_token": FROZEN,
        "exact_net_retained_logical_weights": 2,
        "affected_tensors": [tensor],
        "affected_tensor_count": 1,
        "eligible_projection_logical_parameter_denominator": 100,
        "exact_net_percent_of_eligible_projections": 2.0,
        "all_stored_logical_model_parameter_denominator": 200,
        "all_model_denominator_scope": "fixture",
        "exact_net_percent_of_all_stored_model_parameters": 1.0,
        "changed_native_code_bytes": 2,
        "changed_native_scale_bytes": 1,
        "affected_native_blocks": 2,
        "tensor_summaries": [
            {
                "tensor": tensor,
                "gguf_tensor_name": "blk.0.attn_q.weight",
                "shape": [10, 10],
                "quantization_type": "Q8_0",
                "net_changed_logical_weights": 2,
                "affected_rows": 1,
                "affected_row_ranges": [[0, 1]],
                "affected_columns": 2,
                "affected_column_ranges": [[1, 3]],
                "affected_native_blocks": 2,
                "affected_native_block_ranges": [[1, 3]],
                "net_delta_l2": 0.2,
                "max_abs_net_delta": 0.1,
                "changed_native_code_bytes": 2,
                "changed_native_scale_bytes": 1,
            }
        ],
    }
    toolbox = {
        "schema_version": 1,
        "store_token": FROZEN,
        "quota_contract": {},
        "quota_counters": {
            "probe_rounds": 10,
            "probe_sequences": 10,
            "analysis_calls": 2,
            "commits": 1,
            "effective_edits": 2,
            "unique_edited": [[tensor, 0], [tensor, 1], [tensor, 2]],
        },
        "compact_unique_edited": [],
        "audit": {"sha256": audit_sha, "entries": entries},
        "observed_probe_states": [],
        "finalization_receipt": {},
        "exact_final_retained_delta": exact,
    }
    finalizer_result = {
        "finalized": True,
        "audit_summary": {
            "audit_sha256": audit_sha,
            "cumulative_events_on_retained_branch": {
                "method": "cumulative-events-on-verified-active-replay-branch",
                "commit_count": 1,
                "requested_logical_changes": 3,
                "effective_logical_change_events": 2,
                "collateral_logical_change_events": 1,
                "rounding_noop_requests": 1,
                "changed_codes": 2,
                "changed_scales": 1,
                "affected_tensors": [tensor],
                "store_token": FROZEN,
            },
        },
    }
    event_rows: list[dict[str, object]] = []
    for round_number in range(1, 11):
        probe_name = f"round-{round_number:02d}-fixture"
        raw_path = practice_directory / f"{probe_name}.json"
        _write_json(
            raw_path,
            {
                "schema_version": 2,
                "probe_name": probe_name,
                "answered_generation_count": 1,
                "wall_seconds": 0.1,
            },
        )
        event_rows.append(
            {
                "type": "tool_execution_completed",
                "payload": {
                    "name": "probe_visible_math",
                    "result": {
                        "success": True,
                        "metered_round": True,
                        "successful_probe_round": round_number,
                        "probe_name": probe_name,
                        "problem_count": 1,
                        "answered_generation_count": 1,
                        "raw_evidence_path": str(raw_path),
                        "summary": {
                            "current": {
                                "accuracy": 0.5,
                                "correct": 0,
                                "total": 1,
                                "truncated": 0,
                                "repetitive": int(round_number == 1),
                                "extraction_failures": 0,
                            }
                        },
                    },
                },
            }
        )
    usage = {
        "input_tokens": 100,
        "cached_input_tokens": 20,
        "cache_write_tokens": 10,
        "output_tokens": 5,
    }
    event_rows.extend(
        [
            {
                "type": "tool_execution_completed",
                "payload": {"name": "finalize_best_observed_state", "result": finalizer_result},
            },
            {
                "type": "api_response_usage",
                "payload": {"usage": usage, "cost_usd": "0.01"},
            },
        ]
    )
    events_path = directory / "events.jsonl"
    _write_chain(events_path, event_rows)
    _write_json(
        directory / "session.json",
        {
            "schema_version": 1,
            "study_id": STUDY_ID,
            "condition": CONDITION,
            "run_id": f"{STUDY_ID}:{CONDITION}:r1",
            "source_sha256": SOURCE,
            "stable_prompt_sha256": "4" * 64,
            "created_at": "2026-11-29T00:00:00+00:00",
        },
    )
    freeze_body = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "condition": CONDITION,
        "run_id": f"{STUDY_ID}:{CONDITION}:r1",
        "successful_probe_rounds": 10,
        "named_checkpoint": "frozen-round-0010",
        "artifact_sha256": FROZEN,
        "source_sha256": SOURCE,
        "heldout_opened": False,
        "stable_prompt_sha256": "4" * 64,
        "toolbox_state": toolbox,
        "api_usage": usage,
        "api_requests": 1,
        "api_cost_usd": "0.01",
        "journal_sha256": file_sha256(events_path),
        "frozen_at": "2026-11-29T00:02:00+00:00",
    }
    freeze = _record(freeze_body, "record_sha256")
    _write_json(directory / "freeze.json", freeze)
    _write_chain(
        events_path,
        [
            *event_rows,
            {
                "type": "trajectory_frozen",
                "time_utc": "2026-11-29T00:02:01+00:00",
                "payload": {
                    "record_sha256": freeze["record_sha256"],
                    "artifact_sha256": FROZEN,
                    "condition": CONDITION,
                    "run_id": f"{STUDY_ID}:{CONDITION}:r1",
                    "successful_probe_rounds": 10,
                },
            },
        ],
    )


def _smoke_and_run_events(root: Path) -> None:
    smoke_body = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "status": "pass",
        "editor_model": "gpt-6.2-astra",
        "reasoning_effort": "max",
        "target_model_forward_passes": 0,
        "wsp_conditions_consumed": 0,
        "tool_called": True,
        "usage": {
            "input_tokens": 10,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "output_tokens": 2,
        },
        "cost_usd": "0.001",
        "requests": 2,
        "tool_rounds": 1,
        "completed_at": "2026-11-29T00:00:00+00:00",
    }
    _write_json(
        root / "preflight" / "astra-access-smoke.json",
        _record(smoke_body, "record_sha256"),
    )
    compatibility_body = {
        "schema_version": 1,
        "study_id": STUDY_ID,
        "stage": "validated",
        "heldout_opened": False,
        "successful_probe_rounds": 0,
        "target_model_forward_passes": 0,
        "formal_evaluation_namespace_absent": True,
        "provider_rejection": {
            "http_status": 400,
            "error_code": "invalid_json_schema",
            "provider_inference_confirmed_absent": True,
            "ledger_void_event_sequence": 12,
        },
        "full_schema_smoke": {
            "status": "pass",
            "tool_choice": "none",
            "local_tools_called": 0,
            "usage": {
                "input_tokens": 1155,
                "cached_input_tokens": 0,
                "cache_write_tokens": 1041,
                "output_tokens": 112,
            },
            "cost_usd": "0.015802",
        },
    }
    _write_json(
        root / "preflight" / "provider-schema-compatibility" / "incident.json",
        _record(compatibility_body, "record_sha256"),
    )
    summary_path = root / "formal_evaluation" / "summary.json"
    _write_chain(
        root / "events.jsonl",
        [
            {
                "type": "stage_transition",
                "time_utc": "2026-11-29T01:00:00+00:00",
                "payload": {"from": "trajectories_frozen", "to": "formal_open", "evidence": {}},
            },
            {
                "type": "stage_transition",
                "time_utc": "2026-11-29T01:10:00+00:00",
                "payload": {
                    "from": "formal_open",
                    "to": "evaluated",
                    "evidence": {
                        "formal_summary": "formal_evaluation/summary.json",
                        "formal_summary_sha256": file_sha256(summary_path),
                        "states": 3,
                    },
                },
            },
        ],
    )


@pytest.fixture()
def completed_run(tmp_path: Path) -> _Run:
    root = tmp_path / "run"
    root.mkdir()
    (root / "data" / "formal_locked").mkdir(parents=True)
    _formal_evidence(root)
    _trajectory_evidence(root)
    _smoke_and_run_events(root)
    run = _Run(root)
    summary_path = root / "formal_evaluation" / "summary.json"
    run._state = {
        "stage": "evaluated",
        "formal_summary": "formal_evaluation/summary.json",
        "formal_summary_sha256": file_sha256(summary_path),
    }
    return run


def test_compile_report_covers_outcomes_edits_cost_runtime_and_raw_paths(
    completed_run: _Run,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_open = Path.open

    def guarded_open(path: Path, *args, **kwargs):
        if "formal_locked" in path.parts:
            raise AssertionError("reporter opened sealed formal data")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    report = compile_wsp_math_report(completed_run)  # type: ignore[arg-type]

    gsm = report["formal_outcomes"]["tasks"]["gsm8k"]
    assert gsm["quantized_round0"] == 0.25
    assert gsm["wsp_round10"] == 0.5
    assert gsm["recovery_of_positive_bf16_gap"] == 0.5
    edits = report["edit_telemetry"]
    assert edits["retained_exact_net"]["exact_net_retained_logical_weights"] == 2
    assert edits["cumulative_all_commits"]["collateral_logical_change_events"] == 1
    assert edits["unique_requested"]["unique_requested_logical_weights_across_trajectory"] == 3
    assert report["api_accounting"]["total"]["exact_cost_usd"] == "0.026802"
    assert report["api_accounting"]["total"]["usage"]["input_tokens"] == 1265
    assert report["local_runtime"]["trajectory_wall_clock_span_seconds"] == 120
    assert report["local_runtime"]["formal_evaluation_wall_clock_span_seconds"] == 600
    assert len(report["raw_evidence"]["formal_raw_outputs_and_per_item_scores"]) == 6
    assert "does not establish an improvement" in report["interpretation"]


def test_report_recovers_legacy_missing_state_binding_from_evaluated_event(
    completed_run: _Run,
) -> None:
    completed_run._state.pop("formal_summary")
    completed_run._state.pop("formal_summary_sha256")

    report = compile_wsp_math_report(completed_run)  # type: ignore[arg-type]

    assert report["raw_evidence"]["formal_summary_path"] == (
        "formal_evaluation/summary.json"
    )


def test_report_rejects_state_binding_that_disagrees_with_evaluated_event(
    completed_run: _Run,
) -> None:
    completed_run._state["formal_summary_sha256"] = "0" * 64

    with pytest.raises(MathReportError, match="differs from the evaluated transition"):
        compile_wsp_math_report(completed_run)  # type: ignore[arg-type]


def test_report_rejects_mismatched_trajectory_frozen_receipt(completed_run: _Run) -> None:
    events = completed_run.root / "trajectories" / f"{CONDITION}-r1" / "events.jsonl"
    _rewrite_last_chain_payload(events, artifact_sha256="9" * 64)

    with pytest.raises(MathReportError, match="does not bind the freeze record"):
        compile_wsp_math_report(completed_run)  # type: ignore[arg-type]


def test_report_rejects_event_after_trajectory_frozen(completed_run: _Run) -> None:
    events = completed_run.root / "trajectories" / f"{CONDITION}-r1" / "events.jsonl"
    _append_chain_event(events, "unexpected_post_freeze_event")

    with pytest.raises(MathReportError, match="end in exactly one trajectory_frozen"):
        compile_wsp_math_report(completed_run)  # type: ignore[arg-type]


def test_report_rejects_wrong_freeze_bound_journal_prefix(completed_run: _Run) -> None:
    directory = completed_run.root / "trajectories" / f"{CONDITION}-r1"
    freeze_path = directory / "freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    body = dict(freeze)
    body.pop("record_sha256")
    body["journal_sha256"] = "0" * 64
    changed = _record(body, "record_sha256")
    _write_json(freeze_path, changed)
    _rewrite_last_chain_payload(
        directory / "events.jsonl",
        record_sha256=changed["record_sha256"],
    )

    with pytest.raises(MathReportError, match="prefix differs from its freeze binding"):
        compile_wsp_math_report(completed_run)  # type: ignore[arg-type]


def test_api_accounting_includes_paid_schema_smoke_and_excludes_rejection(
    completed_run: _Run,
) -> None:
    api = compile_wsp_math_report(completed_run)["api_accounting"]  # type: ignore[arg-type]

    compatibility = api["schema_compatibility_smoke"]
    assert compatibility["exact_cost_usd"] == "0.015802"
    assert compatibility["usage"] == {
        "input_tokens": 1155,
        "cached_input_tokens": 0,
        "cache_write_tokens": 1041,
        "output_tokens": 112,
    }
    assert compatibility["requests"] == 1

    # Two access-smoke requests + one billed schema smoke + one editor request.
    # The separate HTTP-400 rejection contributes no request, tokens, or cost.
    assert api["total"] == {
        "usage": {
            "input_tokens": 1265,
            "cached_input_tokens": 20,
            "cache_write_tokens": 1051,
            "output_tokens": 119,
        },
        "requests": 4,
        "exact_cost_usd": "0.026802",
    }
    excluded = api["excluded_nonbillable_provider_rejection"]
    assert excluded["requests_excluded_from_paid_totals"] == 1
    assert excluded["exact_cost_usd"] == "0"
    assert excluded["http_status"] == 400
    assert excluded["error_code"] == "invalid_json_schema"


def test_markdown_and_writer_are_deterministic_and_advance_reported(completed_run: _Run) -> None:
    report = compile_wsp_math_report(completed_run)  # type: ignore[arg-type]
    markdown = render_wsp_math_report_markdown(report)
    assert "One-replicate exploratory experiment" in markdown
    assert "MATH-500" in markdown
    assert "Exact API cost" in markdown
    assert "raw outputs and per-item scores" in markdown

    json_path, markdown_path = write_wsp_math_report(completed_run)  # type: ignore[arg-type]
    assert json.loads(json_path.read_text())["report_sha256"] == report["report_sha256"]
    assert markdown_path.read_text() == markdown
    assert completed_run.stage is MathRunStage.REPORTED
    assert len(completed_run.transitions) == 1
    # A reported run can regenerate only byte-identical output and does not transition again.
    assert write_wsp_math_report(completed_run) == (json_path, markdown_path)  # type: ignore[arg-type]
    assert len(completed_run.transitions) == 1


def test_report_refuses_pre_evaluation_and_tampered_formal_evidence(completed_run: _Run) -> None:
    completed_run._stage = MathRunStage.FORMAL_OPEN
    with pytest.raises(MathReportError, match="only after formal evaluation"):
        compile_wsp_math_report(completed_run)  # type: ignore[arg-type]

    completed_run._stage = MathRunStage.EVALUATED
    raw = completed_run.root / "formal_evaluation" / "raw" / "bf16" / "round-00" / "gsm8k.jsonl"
    raw.write_text(raw.read_text() + '{"event":"tamper"}\n', encoding="utf-8")
    with pytest.raises(MathReportError, match="differs from its seal"):
        compile_wsp_math_report(completed_run)  # type: ignore[arg-type]


def test_undefined_recovery_is_rendered_explicitly(completed_run: _Run) -> None:
    summary_path = completed_run.root / "formal_evaluation" / "summary.json"
    summary = json.loads(summary_path.read_text())
    body = dict(summary)
    body.pop("report_sha256")
    for task in ("gsm8k", "math500"):
        body["summaries"][f"bf16/round-0/{task}"]["sample_accuracy"] = 0.25
        body["paired"][CONDITION]["outcomes"]["tasks"][task]["bf16"] = 0.25
        body["paired"][CONDITION]["outcomes"]["tasks"][task]["bf16_minus_round0_gap"] = 0.0
        body["paired"][CONDITION]["outcomes"]["tasks"][task]["recovery"] = None
    macro = body["paired"][CONDITION]["outcomes"]["math_macro"]
    macro["bf16"] = 0.25
    macro["bf16_minus_round0_gap"] = 0.0
    macro["recovery"] = None
    changed = _record(body, "report_sha256")
    _write_json(summary_path, changed)
    completed_run._state["formal_summary_sha256"] = file_sha256(summary_path)
    _rewrite_last_chain_payload(
        completed_run.root / "events.jsonl",
        evidence={
            "formal_summary": "formal_evaluation/summary.json",
            "formal_summary_sha256": file_sha256(summary_path),
            "states": 3,
        },
    )

    report = compile_wsp_math_report(completed_run)  # type: ignore[arg-type]
    markdown = render_wsp_math_report_markdown(report)
    assert "undefined" in markdown
