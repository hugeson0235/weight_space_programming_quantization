"""Read-only status and fail-fast continuation for the visible baseline matrix.

The production runner owns model loading and durable evidence.  This module
only validates matrix state, preflights the remaining local dependencies, and
invokes that runner for one condition at a time in the registered order.  It
does not import or call an editor API.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .checkpoint_evidence import visible_baseline_completeness
from .config import canonical_sha256, file_sha256
from .experiment import RunStage, StudyRun
from .production import (
    _VISIBLE_BASELINE_ITEM_COUNT,
    BASELINE_CONDITIONS,
    SAFETENSORS_ARTIFACTS,
    _assert_run_integrity,
    _build_baseline_backend,
    _preflight_runtime,
    _runtime_metadata,
    load_auxiliary_spec,
    load_visible_probe_data,
    run_visible_baselines,
    verified_artifact,
)

BaselineEventSink = Callable[[Mapping[str, Any]], None]
BaselineRunner = Callable[..., Sequence[Mapping[str, Any]]]


class BaselineOrchestrationError(RuntimeError):
    """Raised when the visible baseline matrix cannot safely continue."""


def visible_baseline_matrix_status(run: StudyRun) -> Mapping[str, Any]:
    """Return validated, count-only status for every registered condition.

    This is a read-only operation.  Completed result records and all resumable
    journals are fully validated by the report-side evidence validators before
    their state is summarized here.
    """

    if not isinstance(run, StudyRun):
        raise TypeError("visible baseline status requires a StudyRun")
    run.assert_preregistration_integrity()
    run.verify_event_chain()
    raw = visible_baseline_completeness(run)
    expected = tuple(BASELINE_CONDITIONS)

    completed = _condition_sequence(raw.get("validated_conditions"), "validated conditions")
    missing = _condition_sequence(raw.get("missing_conditions"), "missing conditions")
    if (
        raw.get("expected_total") != len(expected)
        or raw.get("validated_total") != len(completed)
        or raw.get("missing_total") != len(missing)
        or len(set(completed)) != len(completed)
        or set(completed).difference(expected)
        or missing != tuple(condition for condition in expected if condition not in completed)
        or completed != tuple(condition for condition in expected if condition in completed)
        or raw.get("complete") is not (not missing)
    ):
        raise BaselineOrchestrationError("Visible baseline completeness summary is inconsistent")

    progress_raw = raw.get("progress")
    if not isinstance(progress_raw, list):
        raise BaselineOrchestrationError("Visible baseline progress summary is invalid")
    progress: dict[str, Mapping[str, Any]] = {}
    for item in progress_raw:
        if not isinstance(item, Mapping):
            raise BaselineOrchestrationError("Visible baseline progress row is invalid")
        condition = item.get("condition")
        if not isinstance(condition, str) or condition not in expected or condition in progress:
            raise BaselineOrchestrationError("Visible baseline progress condition is invalid")
        completed_items = _bounded_count(item.get("completed_items"), condition)
        total_items = _bounded_count(item.get("total_items"), condition)
        remaining_items = _bounded_count(item.get("remaining_items"), condition)
        if (
            total_items != _VISIBLE_BASELINE_ITEM_COUNT
            or completed_items + remaining_items != total_items
        ):
            raise BaselineOrchestrationError(
                f"Visible baseline progress counts are inconsistent: {condition}"
            )
        runtime_id = item.get("runtime_id")
        journal_id = item.get("journal_id")
        if not _sha256(runtime_id) or not _sha256(journal_id):
            raise BaselineOrchestrationError(
                f"Visible baseline progress identity is invalid: {condition}"
            )
        progress[condition] = item

    completed_set = set(completed)
    rows: list[Mapping[str, Any]] = []
    for ordinal, condition in enumerate(expected, start=1):
        item = progress.get(condition)
        if condition in completed_set:
            baseline_path = run.root / "baselines" / f"{condition}.json"
            _require_owner_only_regular_file(baseline_path, f"{condition} visible baseline")
            if item is not None and item.get("completed_items") != _VISIBLE_BASELINE_ITEM_COUNT:
                raise BaselineOrchestrationError(
                    f"Completed baseline has an incomplete journal: {condition}"
                )
            rows.append(
                {
                    "ordinal": ordinal,
                    "condition": condition,
                    "status": "completed",
                    "completed_items": _VISIBLE_BASELINE_ITEM_COUNT,
                    "total_items": _VISIBLE_BASELINE_ITEM_COUNT,
                    "remaining_items": 0,
                    "runtime_id": None if item is None else item["runtime_id"],
                    "journal_id": None if item is None else item["journal_id"],
                    "baseline_sha256": file_sha256(baseline_path),
                }
            )
            continue

        if item is None:
            rows.append(
                {
                    "ordinal": ordinal,
                    "condition": condition,
                    "status": "pending",
                    "completed_items": 0,
                    "total_items": _VISIBLE_BASELINE_ITEM_COUNT,
                    "remaining_items": _VISIBLE_BASELINE_ITEM_COUNT,
                    "runtime_id": None,
                    "journal_id": None,
                    "baseline_sha256": None,
                }
            )
            continue

        completed_items = int(item["completed_items"])
        rows.append(
            {
                "ordinal": ordinal,
                "condition": condition,
                "status": (
                    "complete_journal_pending_baseline"
                    if completed_items == _VISIBLE_BASELINE_ITEM_COUNT
                    else "in_progress"
                ),
                "completed_items": completed_items,
                "total_items": _VISIBLE_BASELINE_ITEM_COUNT,
                "remaining_items": _VISIBLE_BASELINE_ITEM_COUNT - completed_items,
                "runtime_id": item["runtime_id"],
                "journal_id": item["journal_id"],
                "baseline_sha256": None,
            }
        )

    next_condition = next(
        (str(row["condition"]) for row in rows if row["status"] != "completed"),
        None,
    )
    return {
        "schema_version": 1,
        "run": str(run.root),
        "stage": run.stage.value,
        "condition_order": list(expected),
        "complete": next_condition is None,
        "completed_total": len(completed),
        "remaining_total": len(expected) - len(completed),
        "next_condition": next_condition,
        "conditions": rows,
        "final_data_opened": False,
        "editor_api_calls": 0,
    }


def continue_visible_baseline_matrix(
    run: StudyRun,
    *,
    event_sink: BaselineEventSink | None = None,
    runner: BaselineRunner = run_visible_baselines,
) -> Mapping[str, Any]:
    """Resume the full matrix sequentially in its registered condition order.

    The caller's process environment is used unchanged.  Each production-runner
    call contains exactly one condition, so cleanup completes before the next
    model is opened.  Existing result files and journals are never moved,
    deleted, or overwritten.
    """

    status = visible_baseline_matrix_status(run)
    _emit(event_sink, "matrix_start", status=status)
    if status["complete"] is True:
        _emit(event_sink, "matrix_complete", status=status)
        return status

    preflight = _preflight_visible_baseline_matrix(run, status)
    _emit(event_sink, "matrix_preflight_complete", status=status, **preflight)

    for condition in BASELINE_CONDITIONS:
        status = visible_baseline_matrix_status(run)
        row = _condition_row(status, condition)
        if row["status"] == "completed":
            _emit(event_sink, "condition_skip", status=status, condition=condition)
            continue

        _emit(
            event_sink,
            "condition_start",
            status=status,
            condition=condition,
            completed_items=row["completed_items"],
            total_items=row["total_items"],
        )
        try:
            results = tuple(runner(run, conditions=(condition,)))
            if (
                len(results) != 1
                or not isinstance(results[0], Mapping)
                or results[0].get("condition") != condition
            ):
                raise BaselineOrchestrationError(
                    f"Production runner returned an invalid result for {condition}"
                )
            status = visible_baseline_matrix_status(run)
            completed_row = _condition_row(status, condition)
            if completed_row["status"] != "completed":
                raise BaselineOrchestrationError(
                    f"Production runner did not publish a complete baseline: {condition}"
                )
        except Exception as exc:
            _emit(
                event_sink,
                "condition_failed",
                status=status,
                condition=condition,
                error_type=type(exc).__name__,
            )
            raise
        _emit(
            event_sink,
            "condition_complete",
            status=status,
            condition=condition,
            completed_items=completed_row["completed_items"],
            total_items=completed_row["total_items"],
            baseline_sha256=completed_row["baseline_sha256"],
        )

    final_status = visible_baseline_matrix_status(run)
    if final_status["complete"] is not True:
        raise BaselineOrchestrationError("Visible baseline continuation ended incomplete")
    _emit(event_sink, "matrix_complete", status=final_status)
    return final_status


def _preflight_visible_baseline_matrix(
    run: StudyRun,
    status: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Validate all remaining local inputs without opening a model."""

    if run.stage is not RunStage.ARTIFACTS_VERIFIED:
        raise BaselineOrchestrationError(
            "Visible baseline continuation requires the artifacts_verified stage"
        )
    _assert_run_integrity(run)
    visible = load_visible_probe_data(run)
    if len(visible.cases) != _VISIBLE_BASELINE_ITEM_COUNT:
        raise BaselineOrchestrationError(
            "Visible baseline workload must contain exactly 2,048 registered items"
        )

    rows = {str(row["condition"]): row for row in _status_rows(status)}
    remaining = [
        condition for condition in BASELINE_CONDITIONS if rows[condition]["status"] != "completed"
    ]
    runtime_journals_checked = 0
    for condition in remaining:
        artifact = verified_artifact(run, condition)
        auxiliary = (
            load_auxiliary_spec(run, artifact.artifact_id)
            if artifact.artifact_id in SAFETENSORS_ARTIFACTS
            else None
        )
        _preflight_runtime(condition)

        journal_runtime_id = rows[condition].get("runtime_id")
        if journal_runtime_id is None:
            continue
        backend = None
        try:
            backend, _auxiliary_sha = _build_baseline_backend(
                run,
                condition,
                artifact,
                auxiliary,
            )
            current_runtime_id = canonical_sha256(_runtime_metadata(backend, condition))
        finally:
            if backend is not None:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
        if current_runtime_id != journal_runtime_id:
            raise BaselineOrchestrationError(
                f"Current runtime does not match the resumable journal: {condition}"
            )
        runtime_journals_checked += 1

    return {
        "conditions_checked": len(remaining),
        "runtime_journals_checked": runtime_journals_checked,
        "model_loads": 0,
        "editor_api_calls": 0,
    }


def _condition_sequence(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise BaselineOrchestrationError(f"Visible baseline {label} are invalid")
    return tuple(value)


def _bounded_count(value: Any, condition: str) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= _VISIBLE_BASELINE_ITEM_COUNT
    ):
        raise BaselineOrchestrationError(f"Visible baseline progress count is invalid: {condition}")
    return value


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_owner_only_regular_file(path: Path, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise BaselineOrchestrationError(f"Missing {label}: {path}") from exc
    if (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise BaselineOrchestrationError(f"{label} must be an owner-owned, owner-only regular file")


def _status_rows(status: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    raw = status.get("conditions")
    if not isinstance(raw, list) or any(not isinstance(row, Mapping) for row in raw):
        raise BaselineOrchestrationError("Visible baseline matrix status is invalid")
    rows = tuple(raw)
    if tuple(row.get("condition") for row in rows) != tuple(BASELINE_CONDITIONS):
        raise BaselineOrchestrationError("Visible baseline matrix condition order is invalid")
    return rows


def _condition_row(status: Mapping[str, Any], condition: str) -> Mapping[str, Any]:
    return next(row for row in _status_rows(status) if row["condition"] == condition)


def _emit(
    sink: BaselineEventSink | None,
    event: str,
    *,
    status: Mapping[str, Any],
    **fields: Any,
) -> None:
    if sink is None:
        return
    sink(
        {
            "event": event,
            "completed_total": status["completed_total"],
            "remaining_total": status["remaining_total"],
            "next_condition": status["next_condition"],
            **fields,
        }
    )


__all__ = [
    "BaselineOrchestrationError",
    "continue_visible_baseline_matrix",
    "visible_baseline_matrix_status",
]
