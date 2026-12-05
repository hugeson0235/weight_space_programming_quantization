"""Evidence-only final report for the one-condition GGUF Q8 math study.

This module deliberately has no dependency on the math data loaders, model
backends, editor, credentials, or budget ledger.  It is callable only after the
formal evaluator has advanced the run to ``evaluated``.  The official dataset
tree is never opened: all reported outcomes come from the hash-bound formal
summary, trajectory freeze record, session journal, and already-produced raw
prediction evidence.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .config import canonical_sha256, file_sha256
from .wsp_math_run import MathRunStage, MathStudyRun


class MathReportError(RuntimeError):
    """The completed run evidence is missing, inconsistent, or incomplete."""


_CONDITION = "gguf_q8_0"
_TASKS = ("gsm8k", "math500")
_FORMAL_STATES = (("bf16", 0), (_CONDITION, 0), (_CONDITION, 10))
_USAGE_KEYS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_tokens",
    "output_tokens",
)
_FINALIZER = "finalize_best_observed_state"


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MathReportError(f"{label} is not an object")
    return value


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise MathReportError(f"{label} is not an array")
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathReportError(f"{label} is not numeric")
    result = float(value)
    if not math.isfinite(result):
        raise MathReportError(f"{label} is not finite")
    return result


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MathReportError(f"{label} is not a non-negative integer")
    return value


def _read_json(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise MathReportError(f"{label} is missing or is a symlink: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MathReportError(f"{label} is not valid JSON: {path}") from exc
    return _mapping(value, label)


def _verified_record(
    path: Path,
    label: str,
    *,
    digest_field: str,
) -> Mapping[str, Any]:
    value = _read_json(path, label)
    body = dict(value)
    claimed = body.pop(digest_field, None)
    if claimed != canonical_sha256(body):
        raise MathReportError(f"{label} content digest is invalid")
    return value


def _relative_evidence_path(
    run_root: Path,
    candidate: str | Path,
    *,
    prefix: Path,
    label: str,
) -> tuple[Path, str]:
    raw = Path(candidate)
    path = raw if raw.is_absolute() else run_root / raw
    if path.is_symlink():
        raise MathReportError(f"{label} is a symlink")
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to((run_root / prefix).resolve(strict=True))
    except (OSError, ValueError) as exc:
        raise MathReportError(f"{label} escaped its evidence directory") from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise MathReportError(f"{label} is missing or is a symlink")
    return resolved, resolved.relative_to(run_root).as_posix()


def _stage_name(run: MathStudyRun) -> str:
    stage = run.stage
    return stage.value if isinstance(stage, MathRunStage) else str(stage)


def _parse_time(value: Any, label: str) -> dt.datetime:
    if not isinstance(value, str):
        raise MathReportError(f"{label} is not an ISO timestamp")
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise MathReportError(f"{label} is not an ISO timestamp") from exc
    if parsed.tzinfo is None:
        raise MathReportError(f"{label} has no timezone")
    return parsed


def _seconds_between(start: Any, stop: Any, label: str) -> float:
    elapsed = (_parse_time(stop, f"{label} stop") - _parse_time(start, f"{label} start")).total_seconds()
    if elapsed < 0:
        raise MathReportError(f"{label} has a negative duration")
    return elapsed


def _read_hash_chain(path: Path, label: str) -> tuple[Mapping[str, Any], ...]:
    if path.is_symlink() or not path.is_file():
        raise MathReportError(f"{label} is missing or is a symlink")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise MathReportError(f"{label} cannot be read") from exc
    if not lines:
        raise MathReportError(f"{label} is empty")
    previous = "0" * 64
    records: list[Mapping[str, Any]] = []
    for index, line in enumerate(lines, 1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise MathReportError(f"{label} row {index} is invalid JSON") from exc
        record = _mapping(value, f"{label} row {index}")
        body = dict(record)
        digest = body.pop("sha256", None)
        if (
            body.get("index") != index
            or body.get("previous_sha256") != previous
            or digest != canonical_sha256(body)
        ):
            raise MathReportError(f"{label} hash chain failed at row {index}")
        previous = str(digest)
        records.append(record)
    return tuple(records)


def _read_frozen_trajectory_journal(
    path: Path,
    freeze: Mapping[str, Any],
    expected_run_id: str,
) -> tuple[Mapping[str, Any], ...]:
    """Validate the freeze-bound journal prefix and its sole completion event.

    The freeze record is written after ``editor_terminal`` and therefore binds
    the exact byte prefix through that event. The operator then appends one
    hash-chained ``trajectory_frozen`` receipt that can bind the newly created
    freeze-record digest. No other post-freeze trajectory event is permitted.
    """

    events = _read_hash_chain(path, "trajectory session journal")
    frozen_indices = [
        index for index, event in enumerate(events) if event.get("type") == "trajectory_frozen"
    ]
    if frozen_indices != [len(events) - 1]:
        raise MathReportError(
            "trajectory journal must end in exactly one trajectory_frozen event"
        )
    receipt = _mapping(events[-1].get("payload"), "trajectory_frozen payload")
    expected_receipt = {
        "record_sha256": freeze.get("record_sha256"),
        "artifact_sha256": freeze.get("artifact_sha256"),
        "condition": _CONDITION,
        "run_id": expected_run_id,
        "successful_probe_rounds": 10,
    }
    if any(receipt.get(name) != expected for name, expected in expected_receipt.items()):
        raise MathReportError("trajectory_frozen event does not bind the freeze record")

    try:
        raw_lines = path.read_bytes().splitlines(keepends=True)
    except OSError as exc:
        raise MathReportError("trajectory session journal cannot be read") from exc
    if len(raw_lines) != len(events):
        raise MathReportError("trajectory session journal byte rows are inconsistent")
    frozen_prefix_sha256 = hashlib.sha256(b"".join(raw_lines[:-1])).hexdigest()
    if freeze.get("journal_sha256") != frozen_prefix_sha256:
        raise MathReportError("trajectory journal prefix differs from its freeze binding")
    return events


def _usage(value: Any, label: str) -> dict[str, int]:
    raw = _mapping(value, label)
    if set(raw) != set(_USAGE_KEYS):
        raise MathReportError(f"{label} token fields are incomplete")
    result = {name: _nonnegative_int(raw[name], f"{label}.{name}") for name in _USAGE_KEYS}
    if result["cached_input_tokens"] + result["cache_write_tokens"] > result["input_tokens"]:
        raise MathReportError(f"{label} cached/write tokens exceed input tokens")
    return result


def _add_usage(*values: Mapping[str, int]) -> dict[str, int]:
    return {name: sum(value[name] for value in values) for name in _USAGE_KEYS}


def _cost(value: Any, label: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise MathReportError(f"{label} is not a decimal cost") from exc
    if not result.is_finite() or result < 0:
        raise MathReportError(f"{label} is not a non-negative finite cost")
    return result


def _decimal_text(value: Decimal) -> str:
    return format(value, "f")


def _load_formal_summary(run: MathStudyRun) -> tuple[Mapping[str, Any], Path]:
    state = _mapping(run.state, "run state")
    evaluated_bindings: list[Mapping[str, Any]] = []
    for event in _read_hash_chain(run.root / "events.jsonl", "run event journal"):
        if event.get("type") != "stage_transition":
            continue
        payload = _mapping(event.get("payload"), "run transition payload")
        if payload.get("to") != MathRunStage.EVALUATED.value:
            continue
        if payload.get("from") != MathRunStage.FORMAL_OPEN.value:
            raise MathReportError("evaluated transition has the wrong predecessor")
        evaluated_bindings.append(
            _mapping(payload.get("evidence"), "evaluated transition evidence")
        )
    if len(evaluated_bindings) != 1:
        raise MathReportError("run journal must contain exactly one evaluated transition")
    binding = evaluated_bindings[0]
    relative = binding.get("formal_summary")
    expected_sha256 = binding.get("formal_summary_sha256")
    if relative != "formal_evaluation/summary.json" or not isinstance(expected_sha256, str):
        raise MathReportError("evaluated transition is not bound to the expected formal summary")

    state_relative = state.get("formal_summary")
    state_sha256 = state.get("formal_summary_sha256")
    state_binding_absent = state_relative is None and state_sha256 is None
    if not state_binding_absent and (
        state_relative != relative or state_sha256 != expected_sha256
    ):
        raise MathReportError("run state differs from the evaluated transition binding")
    path, _ = _relative_evidence_path(
        run.root,
        str(relative),
        prefix=Path("formal_evaluation"),
        label="formal summary",
    )
    if expected_sha256 != file_sha256(path):
        raise MathReportError("formal summary differs from the evaluated transition binding")
    summary = _verified_record(path, "formal summary", digest_field="report_sha256")
    if (
        summary.get("study_id") != run.config.study_id
        or summary.get("exploratory_one_replicate") is not True
        or summary.get("states") != 3
        or summary.get("formal_tasks") != list(_TASKS)
    ):
        raise MathReportError("formal summary has the wrong study scope")
    return summary, path


def _validate_formal_outputs(
    run: MathStudyRun,
    formal: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], float]:
    records = _sequence(formal.get("generation_records"), "formal generation records")
    indexed: dict[tuple[str, int, str], Mapping[str, Any]] = {}
    for raw in records:
        record = _mapping(raw, "formal generation record")
        key = (str(record.get("condition")), int(record.get("round", -1)), str(record.get("task")))
        if key in indexed:
            raise MathReportError("formal generation record identity is duplicated")
        indexed[key] = record
    expected = {(condition, round_number, task) for condition, round_number in _FORMAL_STATES for task in _TASKS}
    if set(indexed) != expected:
        raise MathReportError("formal generation records do not cover exactly the three states")

    outputs: list[dict[str, Any]] = []
    measured_wall = 0.0
    for condition, round_number, task in sorted(expected):
        record = indexed[(condition, round_number, task)]
        generation = _mapping(record.get("generation"), "formal generation result")
        if generation.get("success") is not True or generation.get("completed") != generation.get("expected"):
            raise MathReportError("formal generation record is incomplete")
        measured_wall += _finite_number(
            generation.get("wall_seconds_this_call"),
            "formal generation wall seconds",
        )
        seal = _mapping(record.get("seal"), "formal journal seal")
        seal_body = dict(seal)
        seal_digest = seal_body.pop("seal_sha256", None)
        if seal_digest != canonical_sha256(seal_body):
            raise MathReportError("formal journal seal digest is invalid")
        if (
            seal.get("condition") != condition
            or seal.get("round") != round_number
            or seal.get("task") != task
            or seal.get("sample_count") != generation.get("expected")
        ):
            raise MathReportError("formal journal seal identity is invalid")
        relative = Path("formal_evaluation") / "raw" / condition / f"round-{round_number:02d}" / f"{task}.jsonl"
        raw_path, raw_relative = _relative_evidence_path(
            run.root,
            relative,
            prefix=Path("formal_evaluation") / "raw",
            label="formal raw prediction journal",
        )
        if file_sha256(raw_path) != seal.get("journal_sha256"):
            raise MathReportError("formal raw prediction journal differs from its seal")
        seal_path = raw_path.with_suffix(raw_path.suffix + ".seal.json")
        actual_seal = _read_json(seal_path, "formal raw prediction seal")
        if actual_seal != seal:
            raise MathReportError("formal summary seal differs from the raw prediction seal")
        outputs.append(
            {
                "condition": condition,
                "round": round_number,
                "task": task,
                "raw_outputs_and_per_item_scores_path": raw_relative,
                "raw_outputs_and_per_item_scores_sha256": seal["journal_sha256"],
                "seal_path": seal_path.relative_to(run.root).as_posix(),
                "seal_sha256": seal["seal_sha256"],
                "sample_count": seal["sample_count"],
                "fields_of_interest": ["raw_output", "score", "telemetry", "item_id", "sample_index", "seed"],
            }
        )
    return outputs, measured_wall


def _formal_outcomes(formal: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    summaries = _mapping(formal.get("summaries"), "formal state summaries")
    expected_keys = {
        f"{condition}/round-{round_number}/{task}"
        for condition, round_number in _FORMAL_STATES
        for task in _TASKS
    }
    if set(summaries) != expected_keys:
        raise MathReportError("formal state summaries do not cover exactly the three states")
    paired_all = _mapping(formal.get("paired"), "paired formal outcomes")
    if set(paired_all) != {_CONDITION}:
        raise MathReportError("paired formal outcomes contain the wrong conditions")
    paired = _mapping(paired_all[_CONDITION], "GGUF Q8 paired outcome")
    outcomes = _mapping(paired.get("outcomes"), "GGUF Q8 paired outcome statistics")
    tasks = _mapping(outcomes.get("tasks"), "paired task outcomes")
    tests = _mapping(paired.get("paired_tests"), "paired task tests")
    if set(tasks) != set(_TASKS) or set(tests) != set(_TASKS):
        raise MathReportError("paired task outcomes are incomplete")

    result: dict[str, Any] = {}
    for task in _TASKS:
        task_outcome = _mapping(tasks[task], f"{task} outcome")
        formal_test = _mapping(tests[task], f"{task} paired test")
        bf16 = _finite_number(
            _mapping(summaries[f"bf16/round-0/{task}"], f"BF16 {task} summary").get("sample_accuracy"),
            f"BF16 {task} score",
        )
        round0 = _finite_number(
            _mapping(summaries[f"{_CONDITION}/round-0/{task}"], f"Q8 round-0 {task} summary").get("sample_accuracy"),
            f"Q8 round-0 {task} score",
        )
        round10 = _finite_number(
            _mapping(summaries[f"{_CONDITION}/round-10/{task}"], f"Q8 round-10 {task} summary").get("sample_accuracy"),
            f"Q8 round-10 {task} score",
        )
        for label, value in (("bf16", bf16), ("round0", round0), ("round10", round10)):
            if not 0 <= value <= 1:
                raise MathReportError(f"{task} {label} score lies outside [0, 1]")
        if not (
            math.isclose(float(task_outcome.get("bf16")), bf16, abs_tol=1e-15)
            and math.isclose(float(task_outcome.get("round0")), round0, abs_tol=1e-15)
            and math.isclose(float(task_outcome.get("round10")), round10, abs_tol=1e-15)
            and math.isclose(float(task_outcome.get("absolute_delta")), round10 - round0, abs_tol=1e-15)
        ):
            raise MathReportError(f"{task} paired scores differ from the state summaries")
        result[task] = {
            "bf16_round0": bf16,
            "quantized_round0": round0,
            "wsp_round10": round10,
            "absolute_delta": round10 - round0,
            "bf16_minus_quantized_gap": bf16 - round0,
            "recovery_of_positive_bf16_gap": task_outcome.get("recovery"),
            "sample_flips": dict(_mapping(task_outcome.get("sample_flips"), f"{task} sample flips")),
            "item_score_flips": dict(_mapping(task_outcome.get("item_score_flips"), f"{task} item flips")),
            "paired_item_bootstrap_confidence_interval": dict(
                _mapping(task_outcome.get("confidence_interval"), f"{task} confidence interval")
            ),
            "exact_mcnemar": dict(_mapping(task_outcome.get("mcnemar"), f"{task} McNemar result")),
            "paired_item_sign_permutation": dict(
                _mapping(task_outcome.get("paired_permutation"), f"{task} permutation result")
            ),
            "formal_evaluator_paired_tests": dict(formal_test),
        }
    macro = dict(_mapping(outcomes.get("math_macro"), "equal-weight math macro"))
    expected_macro0 = sum(result[task]["quantized_round0"] for task in _TASKS) / 2
    expected_macro10 = sum(result[task]["wsp_round10"] for task in _TASKS) / 2
    expected_bf16 = sum(result[task]["bf16_round0"] for task in _TASKS) / 2
    if not (
        math.isclose(float(macro.get("round0")), expected_macro0, abs_tol=1e-15)
        and math.isclose(float(macro.get("round10")), expected_macro10, abs_tol=1e-15)
        and math.isclose(float(macro.get("bf16")), expected_bf16, abs_tol=1e-15)
    ):
        raise MathReportError("equal-weight math macro is inconsistent with task outcomes")
    return result, macro


def _normalize_ranges(value: Any, label: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for raw in _sequence(value, label):
        pair = _sequence(raw, f"{label} range")
        if len(pair) != 2:
            raise MathReportError(f"{label} contains a malformed range")
        start = _nonnegative_int(pair[0], f"{label} start")
        stop = _nonnegative_int(pair[1], f"{label} stop")
        if stop <= start:
            raise MathReportError(f"{label} contains an empty/reversed range")
        ranges.append((start, stop))
    return ranges


def _merge_ranges(values: Sequence[tuple[int, int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, stop in sorted(values):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return merged


def _indices_to_ranges(value: Any, label: str) -> list[tuple[int, int]]:
    indices = sorted({_nonnegative_int(item, label) for item in _sequence(value, label)})
    if not indices:
        return []
    ranges: list[tuple[int, int]] = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index != previous + 1:
            ranges.append((start, previous + 1))
            start = index
        previous = index
    ranges.append((start, previous + 1))
    return ranges


def _cumulative_edits(entries: Sequence[Any], expected_commits: int) -> dict[str, Any]:
    commits = [_mapping(entry, "tool audit entry") for entry in entries if isinstance(entry, Mapping) and "commit_number" in entry]
    if [entry.get("commit_number") for entry in commits] != list(range(1, expected_commits + 1)):
        raise MathReportError("commit audit numbering differs from the quota counter")
    totals = {
        "commit_count": len(commits),
        "requested_logical_change_events": 0,
        "effective_logical_change_events": 0,
        "collateral_logical_change_events": 0,
        "rounding_noop_requests": 0,
        "noop_commit_requests": 0,
        "changed_native_codes": 0,
        "changed_native_scales": 0,
    }
    tensors: dict[str, dict[str, Any]] = {}
    for entry in commits:
        tensor = entry.get("tensor")
        if not isinstance(tensor, str) or not tensor:
            raise MathReportError("committed edit has no tensor identity")
        item = tensors.setdefault(
            tensor,
            {
                "requested_logical_change_events": 0,
                "effective_logical_change_events": 0,
                "collateral_logical_change_events": 0,
                "rounding_noop_requests": 0,
                "noop_commit_requests": 0,
                "changed_native_codes": 0,
                "changed_native_scales": 0,
                "affected_rows_event_sum": 0,
                "affected_columns_event_sum": 0,
                "_row_ranges": [],
                "_column_ranges": [],
                "_block_ranges": [],
            },
        )
        pairs = (
            ("requested_logical_change_events", "requested_count"),
            ("effective_logical_change_events", "effective_count"),
            ("collateral_logical_change_events", "collateral_count"),
            ("rounding_noop_requests", "rounding_noop_count"),
            ("changed_native_codes", "changed_codes"),
            ("changed_native_scales", "changed_scales"),
        )
        for target, source in pairs:
            amount = _nonnegative_int(entry.get(source, 0), f"commit {source}")
            totals[target] += amount
            item[target] += amount
        noop = int(bool(entry.get("noop_request", False)))
        totals["noop_commit_requests"] += noop
        item["noop_commit_requests"] += noop
        affected_rows = _nonnegative_int(entry.get("affected_rows", 0), "commit affected_rows")
        affected_columns = _nonnegative_int(entry.get("affected_columns", 0), "commit affected_columns")
        item["affected_rows_event_sum"] += affected_rows
        item["affected_columns_event_sum"] += affected_columns
        item["_row_ranges"].extend(_normalize_ranges(entry.get("affected_row_ranges", []), "affected row ranges"))
        item["_column_ranges"].extend(_normalize_ranges(entry.get("affected_column_ranges", []), "affected column ranges"))
        item["_block_ranges"].extend(_indices_to_ranges(entry.get("touched_blocks", []), "touched block"))
    for item in tensors.values():
        for source, target in (
            ("_row_ranges", "affected_row_ranges"),
            ("_column_ranges", "affected_column_ranges"),
            ("_block_ranges", "affected_native_block_ranges"),
        ):
            merged = _merge_ranges(item.pop(source))
            item[target] = merged
            item[target.replace("_ranges", "_unique_count")] = sum(stop - start for start, stop in merged)
    totals["affected_tensors"] = sorted(tensors)
    totals["affected_by_tensor"] = dict(sorted(tensors.items()))
    return totals


def _unique_edits(toolbox: Mapping[str, Any], exact: Mapping[str, Any]) -> dict[str, Any]:
    counters = _mapping(toolbox.get("quota_counters"), "toolbox quota counters")
    simple = _sequence(counters.get("unique_edited"), "unique requested edit list")
    by_tensor: dict[str, int] = {}
    identities: set[tuple[str, int]] = set()
    for raw in simple:
        pair = _sequence(raw, "unique requested edit")
        if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0]:
            raise MathReportError("unique requested edit identity is invalid")
        identity = (pair[0], _nonnegative_int(pair[1], "unique requested edit index"))
        if identity in identities:
            raise MathReportError("unique requested edit identity is duplicated")
        identities.add(identity)
        by_tensor[identity[0]] = by_tensor.get(identity[0], 0) + 1
    compact = _sequence(toolbox.get("compact_unique_edited", []), "compact unique edit list")
    compact_tensors: set[str] = set()
    for raw in compact:
        item = _mapping(raw, "compact unique edit entry")
        tensor = item.get("tensor")
        if not isinstance(tensor, str) or not tensor or tensor in compact_tensors:
            raise MathReportError("compact unique edit tensor identity is invalid")
        if any(name == tensor for name, _ in identities):
            raise MathReportError("unique edit tensor appears in both encodings")
        compact_tensors.add(tensor)
        by_tensor[tensor] = _nonnegative_int(item.get("unique_count"), "compact unique count")
    count = len(identities) + sum(by_tensor[name] for name in compact_tensors)
    denominator = _nonnegative_int(
        exact.get("eligible_projection_logical_parameter_denominator"),
        "eligible projection denominator",
    )
    if denominator <= 0:
        raise MathReportError("eligible projection denominator is zero")
    return {
        "unique_requested_logical_weights_across_trajectory": count,
        "unique_requested_by_tensor": dict(sorted(by_tensor.items())),
        "eligible_projection_logical_parameter_denominator": denominator,
        "unique_requested_percent_of_eligible_projections": 100.0 * count / denominator,
    }


def _trajectory_evidence(
    run: MathStudyRun,
) -> tuple[dict[str, Any], tuple[Mapping[str, Any], ...], Mapping[str, Any]]:
    directory = run.root / "trajectories" / f"{_CONDITION}-r1"
    freeze = _verified_record(directory / "freeze.json", "trajectory freeze", digest_field="record_sha256")
    expected_run_id = f"{run.config.study_id}:{_CONDITION}:r1"
    if (
        freeze.get("study_id") != run.config.study_id
        or freeze.get("condition") != _CONDITION
        or freeze.get("run_id") != expected_run_id
        or freeze.get("successful_probe_rounds") != 10
        or freeze.get("heldout_opened") is not False
        or freeze.get("named_checkpoint") != "frozen-round-0010"
    ):
        raise MathReportError("trajectory freeze has the wrong identity or boundary")
    header = _read_json(directory / "session.json", "trajectory session header")
    for name, expected in (
        ("study_id", run.config.study_id),
        ("condition", _CONDITION),
        ("run_id", expected_run_id),
        ("source_sha256", freeze.get("source_sha256")),
    ):
        if header.get(name) != expected:
            raise MathReportError(f"trajectory session header differs on {name}")
    events_path = directory / "events.jsonl"
    events = _read_frozen_trajectory_journal(events_path, freeze, expected_run_id)
    toolbox = _mapping(freeze.get("toolbox_state"), "frozen toolbox state")
    counters = _mapping(toolbox.get("quota_counters"), "frozen quota counters")
    if counters.get("probe_rounds") != 10:
        raise MathReportError("frozen toolbox does not contain exactly ten probes")
    if toolbox.get("store_token") != freeze.get("artifact_sha256"):
        raise MathReportError("frozen toolbox token differs from the artifact binding")
    audit = _mapping(toolbox.get("audit"), "frozen tool audit")
    entries = _sequence(audit.get("entries"), "frozen tool audit entries")
    if audit.get("sha256") != canonical_sha256(entries):
        raise MathReportError("frozen tool audit digest is invalid")
    exact = _mapping(toolbox.get("exact_final_retained_delta"), "exact retained-delta audit")
    if (
        exact.get("method") != "exact-immutable-root-vs-active-logical-and-native"
        or exact.get("root_store_token") != freeze.get("source_sha256")
        or exact.get("active_store_token") != freeze.get("artifact_sha256")
    ):
        raise MathReportError("exact retained-delta audit is not bound to the frozen artifact")
    commits = _nonnegative_int(counters.get("commits"), "frozen commit count")
    cumulative = _cumulative_edits(entries, commits)
    unique = _unique_edits(toolbox, exact)
    return (
        {
            "freeze_record": f"trajectories/{_CONDITION}-r1/freeze.json",
            "freeze_record_sha256": file_sha256(directory / "freeze.json"),
            "run_id": expected_run_id,
            "successful_probe_rounds": 10,
            "final_checkpoint": freeze["named_checkpoint"],
            "source_artifact_sha256": freeze["source_sha256"],
            "frozen_artifact_sha256": freeze["artifact_sha256"],
            "retained_exact_net": dict(exact),
            "cumulative_all_commits": cumulative,
            "unique_requested": unique,
        },
        events,
        {"freeze": freeze, "header": header, "toolbox": toolbox},
    )


def _practice_evidence(
    run: MathStudyRun,
    events: Sequence[Mapping[str, Any]],
    toolbox: Mapping[str, Any],
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    successful: list[Mapping[str, Any]] = []
    finalizer: Mapping[str, Any] | None = None
    for event in events:
        if event.get("type") != "tool_execution_completed":
            continue
        payload = _mapping(event.get("payload"), "completed tool event payload")
        result = _mapping(payload.get("result"), "completed tool result")
        if payload.get("name") == "probe_visible_math" and result.get("metered_round") is True:
            successful.append(result)
        elif payload.get("name") == _FINALIZER:
            if finalizer is not None:
                raise MathReportError("trajectory contains multiple completed finalizers")
            finalizer = result
    if len(successful) != 10 or [item.get("successful_probe_round") for item in successful] != list(range(1, 11)):
        raise MathReportError("session journal does not contain exactly ten ordered successful probes")
    if finalizer is None or finalizer.get("finalized") is not True:
        raise MathReportError("session journal has no completed finalization")

    total_answered = 0
    totals = {"truncated": 0, "repetitive": 0, "extraction_failures": 0, "generations": 0}
    per_probe: list[dict[str, Any]] = []
    raw_wall = 0.0
    for result in successful:
        answered = _nonnegative_int(result.get("answered_generation_count"), "practice answered count")
        if answered <= 0 or answered > 512:
            raise MathReportError("practice answered count lies outside the protocol")
        total_answered += answered
        summary = _mapping(result.get("summary"), "practice probe summary")
        aggregate = {name: 0 for name in totals}
        for model, raw_model in sorted(summary.items()):
            model_summary = _mapping(raw_model, f"practice {model} summary")
            count = _nonnegative_int(model_summary.get("total"), "practice model total")
            aggregate["generations"] += count
            for name in ("truncated", "repetitive", "extraction_failures"):
                aggregate[name] += _nonnegative_int(model_summary.get(name), f"practice {name}")
        if aggregate["generations"] != answered:
            raise MathReportError("practice summary count differs from answered generations")
        for name in totals:
            totals[name] += aggregate[name]
        raw_path, raw_relative = _relative_evidence_path(
            run.root,
            str(result.get("raw_evidence_path")),
            prefix=Path("trajectories") / f"{_CONDITION}-r1" / "practice-probes",
            label="practice raw evidence",
        )
        raw = _read_json(raw_path, "practice raw evidence")
        if raw.get("probe_name") != result.get("probe_name") or raw.get("answered_generation_count") != answered:
            raise MathReportError("practice raw evidence differs from its journaled result")
        wall = _finite_number(raw.get("wall_seconds"), "practice probe wall seconds")
        if wall < 0:
            raise MathReportError("practice probe wall seconds are negative")
        raw_wall += wall
        per_probe.append(
            {
                "round": result["successful_probe_round"],
                "probe_name": result.get("probe_name"),
                "problem_count": result.get("problem_count"),
                "answered_generation_count": answered,
                "raw_evidence_path": raw_relative,
                "raw_evidence_sha256": file_sha256(raw_path),
                "telemetry_counts": aggregate,
                "wall_seconds": wall,
            }
        )
    counters = _mapping(toolbox.get("quota_counters"), "frozen quota counters")
    if counters.get("probe_sequences") != total_answered:
        raise MathReportError("practice answered total differs from the frozen quota meter")
    audit_summary = _mapping(finalizer.get("audit_summary"), "finalizer audit summary")
    audit = _mapping(toolbox.get("audit"), "frozen tool audit")
    if audit_summary.get("audit_sha256") != audit.get("sha256"):
        raise MathReportError("finalizer audit summary differs from frozen toolbox state")
    retained_branch = audit_summary.get("cumulative_events_on_retained_branch")
    if retained_branch is not None:
        retained_branch = dict(_mapping(retained_branch, "retained-branch edit summary"))
    return (
        {
            "successful_probes": 10,
            "answered_generations": total_answered,
            "telemetry_counts": totals,
            "telemetry_rates": {
                name: (totals[name] / totals["generations"] if totals["generations"] else None)
                for name in ("truncated", "repetitive", "extraction_failures")
            },
            "measured_probe_generation_wall_seconds": raw_wall,
            "per_probe": per_probe,
        },
        {"finalizer": finalizer, "retained_branch": retained_branch},
    )


def _formal_telemetry(formal: Mapping[str, Any]) -> tuple[list[dict[str, Any]], float]:
    summaries = _mapping(formal.get("summaries"), "formal state summaries")
    rows: list[dict[str, Any]] = []
    latency = 0.0
    for condition, round_number in _FORMAL_STATES:
        for task in _TASKS:
            summary = _mapping(summaries[f"{condition}/round-{round_number}/{task}"], "formal state summary")
            samples = _nonnegative_int(summary.get("samples"), "formal sample count")
            counts = dict(_mapping(summary.get("telemetry_counts"), "formal telemetry counts"))
            for name, value in counts.items():
                count = _nonnegative_int(value, f"formal telemetry {name}")
                if count > samples:
                    raise MathReportError("formal telemetry count exceeds samples")
                counts[name] = count
            state_latency = _finite_number(summary.get("latency_seconds"), "formal latency")
            if state_latency < 0:
                raise MathReportError("formal latency is negative")
            latency += state_latency
            rows.append(
                {
                    "condition": condition,
                    "round": round_number,
                    "task": task,
                    "samples": samples,
                    "telemetry_counts": counts,
                    "telemetry_rates": {name: value / samples for name, value in counts.items()},
                    "generated_tokens": summary.get("generated_tokens"),
                    "sample_latency_seconds_sum": state_latency,
                }
            )
    return rows, latency


def _api_accounting(
    run: MathStudyRun,
    events: Sequence[Mapping[str, Any]],
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    trajectory_usage = {name: 0 for name in _USAGE_KEYS}
    trajectory_cost = Decimal(0)
    trajectory_requests = 0
    for event in events:
        if event.get("type") != "api_response_usage":
            continue
        payload = _mapping(event.get("payload"), "API usage event")
        trajectory_usage = _add_usage(trajectory_usage, _usage(payload.get("usage"), "API usage event"))
        trajectory_cost += _cost(payload.get("cost_usd"), "API usage event cost")
        trajectory_requests += 1
    if (
        trajectory_usage != _usage(freeze.get("api_usage"), "freeze API usage")
        or trajectory_cost != _cost(freeze.get("api_cost_usd"), "freeze API cost")
        or trajectory_requests != freeze.get("api_requests")
    ):
        raise MathReportError("trajectory API accounting differs from the freeze record")
    smoke = _verified_record(
        run.root / "preflight" / "astra-access-smoke.json",
        "Astra access smoke",
        digest_field="record_sha256",
    )
    if (
        smoke.get("study_id") != run.config.study_id
        or smoke.get("status") != "pass"
        or smoke.get("target_model_forward_passes") != 0
        or smoke.get("wsp_conditions_consumed") != 0
    ):
        raise MathReportError("Astra access smoke has the wrong scope")
    smoke_usage = _usage(smoke.get("usage"), "smoke API usage")
    smoke_cost = _cost(smoke.get("cost_usd"), "smoke API cost")
    smoke_requests = _nonnegative_int(smoke.get("requests"), "smoke API requests")

    compatibility_path = (
        run.root / "preflight" / "provider-schema-compatibility" / "incident.json"
    )
    compatibility = _verified_record(
        compatibility_path,
        "provider schema compatibility incident",
        digest_field="record_sha256",
    )
    if (
        compatibility.get("study_id") != run.config.study_id
        or compatibility.get("heldout_opened") is not False
        or compatibility.get("successful_probe_rounds") != 0
        or compatibility.get("target_model_forward_passes") != 0
        or compatibility.get("formal_evaluation_namespace_absent") is not True
    ):
        raise MathReportError("provider schema compatibility incident has the wrong scope")
    compatibility_smoke = _mapping(
        compatibility.get("full_schema_smoke"),
        "full-schema compatibility smoke",
    )
    if (
        compatibility_smoke.get("status") != "pass"
        or compatibility_smoke.get("tool_choice") != "none"
        or compatibility_smoke.get("local_tools_called") != 0
    ):
        raise MathReportError("full-schema compatibility smoke is not a tool-free pass")
    compatibility_usage = _usage(
        compatibility_smoke.get("usage"),
        "full-schema compatibility smoke API usage",
    )
    compatibility_cost = _cost(
        compatibility_smoke.get("cost_usd"),
        "full-schema compatibility smoke API cost",
    )

    rejected = _mapping(
        compatibility.get("provider_rejection"),
        "provider invalid-schema rejection",
    )
    if (
        rejected.get("http_status") != 400
        or rejected.get("error_code") != "invalid_json_schema"
        or rejected.get("provider_inference_confirmed_absent") is not True
        or not isinstance(rejected.get("ledger_void_event_sequence"), int)
        or isinstance(rejected.get("ledger_void_event_sequence"), bool)
        or rejected["ledger_void_event_sequence"] < 0
    ):
        raise MathReportError("provider invalid-schema rejection is not verified as nonbillable")

    compatibility_requests = 1
    total_usage = _add_usage(smoke_usage, compatibility_usage, trajectory_usage)
    total_cost = smoke_cost + compatibility_cost + trajectory_cost
    return {
        "currency": "USD",
        "access_smoke": {
            "usage": smoke_usage,
            "requests": smoke_requests,
            "exact_cost_usd": _decimal_text(smoke_cost),
            "evidence_path": "preflight/astra-access-smoke.json",
        },
        "schema_compatibility_smoke": {
            "usage": compatibility_usage,
            "requests": compatibility_requests,
            "exact_cost_usd": _decimal_text(compatibility_cost),
            "evidence_path": "preflight/provider-schema-compatibility/incident.json",
        },
        "excluded_nonbillable_provider_rejection": {
            "requests_excluded_from_paid_totals": 1,
            "exact_cost_usd": "0",
            "http_status": rejected["http_status"],
            "error_code": rejected["error_code"],
            "provider_inference_confirmed_absent": True,
            "ledger_reservation_voided": True,
            "evidence_path": "preflight/provider-schema-compatibility/incident.json",
        },
        "trajectory": {
            "usage": trajectory_usage,
            "requests": trajectory_requests,
            "exact_cost_usd": _decimal_text(trajectory_cost),
            "evidence_path": f"trajectories/{_CONDITION}-r1/freeze.json",
        },
        "total": {
            "usage": total_usage,
            "requests": smoke_requests + compatibility_requests + trajectory_requests,
            "exact_cost_usd": _decimal_text(total_cost),
        },
        "cost_scope": (
            "all paid Responses API calls in this sub-experiment (access smoke, "
            "full-schema compatibility smoke, and sole editor trajectory); the "
            "provider-rejected invalid-schema request is nonbillable and excluded, "
            "and local inference has no API charge"
        ),
    }


def _run_events(run: MathStudyRun) -> tuple[Mapping[str, Any], ...]:
    return _read_hash_chain(run.root / "events.jsonl", "run event journal")


def _runtime_accounting(
    run: MathStudyRun,
    run_events: Sequence[Mapping[str, Any]],
    header: Mapping[str, Any],
    freeze: Mapping[str, Any],
    formal_generation_wall: float,
    formal_latency: float,
    practice_wall: float,
) -> dict[str, Any]:
    formal_open: str | None = None
    evaluated: str | None = None
    for event in run_events:
        if event.get("type") != "stage_transition":
            continue
        payload = _mapping(event.get("payload"), "run transition payload")
        if payload.get("to") == MathRunStage.FORMAL_OPEN.value:
            formal_open = str(event.get("time_utc"))
        elif payload.get("to") == MathRunStage.EVALUATED.value:
            evaluated = str(event.get("time_utc"))
    if formal_open is None or evaluated is None:
        raise MathReportError("run journal lacks formal-open/evaluated transition times")
    return {
        "trajectory_wall_clock_span_seconds": _seconds_between(
            header.get("created_at"), freeze.get("frozen_at"), "trajectory wall-clock span"
        ),
        "formal_evaluation_wall_clock_span_seconds": _seconds_between(
            formal_open, evaluated, "formal-evaluation wall-clock span"
        ),
        "practice_generation_wall_seconds_sum": practice_wall,
        "formal_generation_call_wall_seconds_sum": formal_generation_wall,
        "formal_sample_latency_seconds_sum": formal_latency,
        "measurement_notes": [
            "Wall-clock spans include model loading, checkpointing, API/network waits, crash-resume gaps, and evaluator overhead between their timestamped boundaries.",
            "Generation-call wall seconds and sample-latency sums are separately reported evidence and must not be added to wall-clock spans as if mutually exclusive.",
        ],
    }


def _interpretation(macro: Mapping[str, Any]) -> str:
    interval = _mapping(macro.get("confidence_interval"), "macro confidence interval")
    lower = _finite_number(interval.get("lower"), "macro confidence lower bound")
    upper = _finite_number(interval.get("upper"), "macro confidence upper bound")
    delta = _finite_number(macro.get("absolute_delta"), "macro delta")
    if lower > 0:
        return (
            "The paired macro bootstrap interval excludes zero on the positive side. This is "
            "exploratory one-trajectory evidence, not an established or replicated gain."
        )
    if upper < 0:
        return (
            "The paired macro bootstrap interval excludes zero on the negative side; this "
            "exploratory trajectory provides evidence of degradation."
        )
    direction = "positive" if delta > 0 else "negative" if delta < 0 else "zero"
    return (
        f"The observed macro delta is {direction}, but its paired bootstrap interval includes "
        "zero; this experiment does not establish an improvement."
    )


def compile_wsp_math_report(run: MathStudyRun) -> Mapping[str, Any]:
    """Compile a validated report object without writing or opening dataset files."""

    stage = _stage_name(run)
    if stage not in {MathRunStage.EVALUATED.value, MathRunStage.REPORTED.value}:
        raise MathReportError("reporting is allowed only after formal evaluation is complete")
    formal, formal_path = _load_formal_summary(run)
    outcomes, macro = _formal_outcomes(formal)
    raw_outputs, formal_generation_wall = _validate_formal_outputs(run, formal)
    formal_telemetry, formal_latency = _formal_telemetry(formal)
    edits, session_events, trajectory = _trajectory_evidence(run)
    practice, finalizer = _practice_evidence(
        run,
        session_events,
        _mapping(trajectory["toolbox"], "frozen toolbox state"),
    )
    edits["cumulative_events_on_final_retained_branch"] = finalizer["retained_branch"]
    api = _api_accounting(
        run,
        session_events,
        _mapping(trajectory["freeze"], "trajectory freeze"),
    )
    run_events = _run_events(run)
    runtime = _runtime_accounting(
        run,
        run_events,
        _mapping(trajectory["header"], "trajectory header"),
        _mapping(trajectory["freeze"], "trajectory freeze"),
        formal_generation_wall,
        formal_latency,
        float(practice["measured_probe_generation_wall_seconds"]),
    )
    body: dict[str, Any] = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "condition": _CONDITION,
        "replicates": 1,
        "exploratory_one_replicate": True,
        "scope": "Qwen2.5-0.5B-Instruct-GGUF Q8_0; GSM8K test and MATH-500 only",
        "caveat": (
            "One-replicate exploratory experiment. A small observed gain must not be described "
            "as established without support from the paired uncertainty and significance tests, "
            "and replication remains necessary."
        ),
        "formal_outcomes": {"tasks": outcomes, "equal_weight_math_macro": macro},
        "interpretation": _interpretation(macro),
        "edit_telemetry": edits,
        "behavior_telemetry": {
            "visible_train_practice": practice,
            "formal_heldout": formal_telemetry,
        },
        "api_accounting": api,
        "local_runtime": runtime,
        "raw_evidence": {
            "formal_summary_path": formal_path.relative_to(run.root).as_posix(),
            "formal_summary_sha256": file_sha256(formal_path),
            "formal_raw_outputs_and_per_item_scores": raw_outputs,
            "trajectory_session_journal_path": f"trajectories/{_CONDITION}-r1/events.jsonl",
            "trajectory_session_journal_sha256": file_sha256(
                run.root / "trajectories" / f"{_CONDITION}-r1" / "events.jsonl"
            ),
        },
    }
    body["report_sha256"] = canonical_sha256(body)
    return body


def _percent(value: Any) -> str:
    if value is None:
        return "undefined"
    return f"{100.0 * float(value):.3f}%"


def _score(value: Any) -> str:
    return f"{100.0 * float(value):.3f}%"


def _number(value: Any) -> str:
    return f"{float(value):.6g}"


def render_wsp_math_report_markdown(report: Mapping[str, Any]) -> str:
    """Render the validated JSON report as a human-readable Markdown report."""

    outcomes = _mapping(report.get("formal_outcomes"), "report formal outcomes")
    tasks = _mapping(outcomes.get("tasks"), "report task outcomes")
    macro = _mapping(outcomes.get("equal_weight_math_macro"), "report math macro")
    lines = [
        "# Qwen2.5-0.5B-Instruct GGUF Q8_0 Weight-Space Programming report",
        "",
        str(report["caveat"]),
        "",
        "## Formal outcomes",
        "",
        "| Task | BF16 r0 | Q8 r0 | WSP r10 | Absolute delta | BF16-Q8 gap | Gap recovery | 95% paired CI | Positive / negative sample flips | McNemar p | Paired permutation p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task in _TASKS:
        value = _mapping(tasks[task], f"{task} report outcome")
        interval = _mapping(value["paired_item_bootstrap_confidence_interval"], f"{task} interval")
        flips = _mapping(value["sample_flips"], f"{task} flips")
        mcnemar = _mapping(value["exact_mcnemar"], f"{task} McNemar")
        permutation = _mapping(value["paired_item_sign_permutation"], f"{task} permutation")
        lines.append(
            "| {task} | {bf16} | {r0} | {r10} | {delta} | {gap} | {recovery} | [{lower}, {upper}] | {positive} / {negative} | {mcnemar} | {permutation} |".format(
                task="GSM8K" if task == "gsm8k" else "MATH-500",
                bf16=_score(value["bf16_round0"]),
                r0=_score(value["quantized_round0"]),
                r10=_score(value["wsp_round10"]),
                delta=_score(value["absolute_delta"]),
                gap=_score(value["bf16_minus_quantized_gap"]),
                recovery=_percent(value["recovery_of_positive_bf16_gap"]),
                lower=_score(interval["lower"]),
                upper=_score(interval["upper"]),
                positive=flips["positive"],
                negative=flips["negative"],
                mcnemar=_number(mcnemar["p_value"]),
                permutation=_number(permutation["p_value"]),
            )
        )
    macro_interval = _mapping(macro["confidence_interval"], "macro interval")
    lines.extend(
        [
            "",
            "The equally weighted math macro is {r0} at Q8 round 0 and {r10} after round 10 (delta {delta}; BF16 {bf16}; recovery {recovery}; paired 95% CI [{lower}, {upper}]).".format(
                r0=_score(macro["round0"]),
                r10=_score(macro["round10"]),
                delta=_score(macro["absolute_delta"]),
                bf16=_score(macro["bf16"]),
                recovery=_percent(macro.get("recovery")),
                lower=_score(macro_interval["lower"]),
                upper=_score(macro_interval["upper"]),
            ),
            "",
            str(report["interpretation"]),
            "",
            "The JSON report retains both sample- and item-level flip counts, both paired CI implementations, exact McNemar results, and paired sign-permutation tests for each task.",
            "",
            "## Weight edits",
            "",
        ]
    )
    edits = _mapping(report["edit_telemetry"], "edit telemetry")
    exact = _mapping(edits["retained_exact_net"], "exact retained telemetry")
    cumulative = _mapping(edits["cumulative_all_commits"], "cumulative edit telemetry")
    unique = _mapping(edits["unique_requested"], "unique edit telemetry")
    lines.extend(
        [
            f"- Exact net retained logical weights: {exact['exact_net_retained_logical_weights']} ({float(exact['exact_net_percent_of_all_stored_model_parameters']):.9f}% of all stored logical model parameters; {float(exact['exact_net_percent_of_eligible_projections']):.9f}% of eligible projections).",
            f"- Cumulative requested/effective/collateral logical change events: {cumulative['requested_logical_change_events']} / {cumulative['effective_logical_change_events']} / {cumulative['collateral_logical_change_events']} across {cumulative['commit_count']} commits.",
            f"- Unique requested logical weights: {unique['unique_requested_logical_weights_across_trajectory']} ({float(unique['unique_requested_percent_of_eligible_projections']):.9f}% of eligible projections).",
            f"- Retained affected tensors/rows/columns/native blocks: {exact['affected_tensor_count']} tensors; {sum(int(item['affected_rows']) for item in exact['tensor_summaries'])} row counts; {sum(int(item['affected_columns']) for item in exact['tensor_summaries'])} column counts; {exact['affected_native_blocks']} native blocks.",
            f"- Retained changed native code/scale bytes: {exact['changed_native_code_bytes']} / {exact['changed_native_scale_bytes']}.",
            f"- Cumulative rounding no-op scalar requests/no-op commits: {cumulative['rounding_noop_requests']} / {cumulative['noop_commit_requests']}.",
            "",
            "Exact tensor names, compact row/column/block ranges, delta norms, cumulative per-tensor effects, retained-branch events, code/scale changes, and collateral changes are preserved in the JSON report.",
            "",
            "## Repetition and truncation",
            "",
            "| State | Task | Samples | Truncated | Verbatim loop end | Repetitive tail | Extraction succeeded |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    behavior = _mapping(report["behavior_telemetry"], "behavior telemetry")
    for row in _sequence(behavior["formal_heldout"], "formal behavior telemetry"):
        value = _mapping(row, "formal behavior row")
        counts = _mapping(value["telemetry_counts"], "formal telemetry counts")
        condition = "BF16 r0" if value["condition"] == "bf16" else f"Q8 r{value['round']}"
        lines.append(
            f"| {condition} | {'GSM8K' if value['task'] == 'gsm8k' else 'MATH-500'} | {value['samples']} | {counts['truncated']} | {counts['verbatim_loop_end']} | {counts['repetitive_tail']} | {counts['answer_extracted']} |"
        )
    practice = _mapping(behavior["visible_train_practice"], "practice telemetry")
    practice_counts = _mapping(practice["telemetry_counts"], "practice telemetry counts")
    lines.extend(
        [
            "",
            f"Across the 10 visible train-only probes, {practice['answered_generations']} generations were answered; truncation/repetition/extraction-failure counts were {practice_counts['truncated']} / {practice_counts['repetitive']} / {practice_counts['extraction_failures']}.",
            "",
            "## API usage, cost, and runtime",
            "",
        ]
    )
    api = _mapping(report["api_accounting"], "API accounting")
    total_api = _mapping(api["total"], "total API accounting")
    usage = _mapping(total_api["usage"], "total API usage")
    runtime = _mapping(report["local_runtime"], "local runtime")
    lines.extend(
        [
            f"- Responses API requests: {total_api['requests']}; input/cached/cache-write/output tokens: {usage['input_tokens']} / {usage['cached_input_tokens']} / {usage['cache_write_tokens']} / {usage['output_tokens']}.",
            f"- Exact API cost (access smoke, schema-compatibility smoke, and editor trajectory): USD {total_api['exact_cost_usd']}.",
            "- One provider-rejected invalid-schema request was nonbillable and is excluded from the paid request, token, and cost totals.",
            f"- Trajectory wall-clock span: {_number(runtime['trajectory_wall_clock_span_seconds'])} seconds.",
            f"- Formal-evaluation wall-clock span: {_number(runtime['formal_evaluation_wall_clock_span_seconds'])} seconds.",
            f"- Measured practice/formal generation-call seconds: {_number(runtime['practice_generation_wall_seconds_sum'])} / {_number(runtime['formal_generation_call_wall_seconds_sum'])}.",
            "",
            "## Raw evidence",
            "",
            f"- [Formal summary](../{report['raw_evidence']['formal_summary_path']})",
            f"- [Trajectory session journal](../{report['raw_evidence']['trajectory_session_journal_path']})",
        ]
    )
    raw = _mapping(report["raw_evidence"], "raw evidence")
    for output in _sequence(raw["formal_raw_outputs_and_per_item_scores"], "formal raw outputs"):
        value = _mapping(output, "formal raw output")
        label = f"{value['condition']} r{value['round']} {value['task']} raw outputs and per-item scores"
        lines.append(f"- [{label}](../{value['raw_outputs_and_per_item_scores_path']})")
    lines.extend(
        [
            "",
            f"JSON report content hash: `{report['report_sha256']}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _atomic_exact(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        if path.is_symlink() or path.read_bytes() != payload:
            raise MathReportError(f"existing report differs from regenerated evidence: {path}")
        return
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def write_wsp_math_report(run: MathStudyRun) -> tuple[Path, Path]:
    """Write deterministic JSON/Markdown reports and advance ``evaluated`` to ``reported``."""

    report = compile_wsp_math_report(run)
    json_path = run.root / "reports" / "wsp-math-q8-final.json"
    markdown_path = run.root / "reports" / "wsp-math-q8-final.md"
    json_bytes = (json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
    markdown_bytes = render_wsp_math_report_markdown(report).encode("utf-8")
    _atomic_exact(json_path, json_bytes)
    _atomic_exact(markdown_path, markdown_bytes)
    if _stage_name(run) == MathRunStage.EVALUATED.value:
        run.transition(
            MathRunStage.REPORTED,
            {
                "report_json": json_path.relative_to(run.root).as_posix(),
                "report_json_sha256": file_sha256(json_path),
                "report_markdown": markdown_path.relative_to(run.root).as_posix(),
                "report_markdown_sha256": file_sha256(markdown_path),
                "content_sha256": report["report_sha256"],
            },
        )
    return json_path, markdown_path


__all__ = [
    "MathReportError",
    "compile_wsp_math_report",
    "render_wsp_math_report_markdown",
    "write_wsp_math_report",
]
