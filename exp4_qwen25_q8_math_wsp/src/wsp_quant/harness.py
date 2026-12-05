"""Constrained tools exposed to the weight-space editor.

The editor never receives a live model object, unrestricted Python, filesystem access,
or final benchmark examples. Every model observation and mutation passes through the
interfaces in this module so it can be metered and audited.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import math
import re
import time
import zlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import numpy as np


class HarnessError(RuntimeError):
    """Base class for a rejected editor action."""


class RecoverableToolRejection(HarnessError):
    """A public, state-preserving rejection that the editor may correct and retry.

    Raise this only before the current tool call mutates model, quota, or audit
    state.  All unclassified handler failures remain fatal to the API trajectory.
    """


class NoCommitToRestore(HarnessError):
    """Raised by a strict tensor store when its one-level undo is exhausted."""


class QuotaExceeded(HarnessError):
    """Raised before an action that would exceed the preregistered quota."""


class IneligibleTensor(HarnessError):
    """Raised when the editor attempts to inspect or edit an excluded tensor."""


@dataclasses.dataclass(frozen=True, slots=True)
class TensorDescriptor:
    name: str
    shape: tuple[int, ...]
    storage_dtype: str
    logical_dtype: str
    quantization: Mapping[str, Any]
    editable: bool

    @property
    def size(self) -> int:
        return math.prod(self.shape)


@dataclasses.dataclass(frozen=True, slots=True)
class EffectiveEdit:
    tensor: str
    requested_count: int
    effective_count: int
    changed_codes: int
    changed_scales: int
    max_abs_requested_delta: float
    max_abs_effective_delta: float
    touched_blocks: tuple[int, ...]
    audit_sha256: str
    effective_l2: float = 0.0
    collateral_count: int = 0
    requested_l2: float = 0.0
    requested_effective_l2: float = 0.0
    requested_effective_cosine: float = 0.0
    rounding_noop_count: int = 0
    noop_request: bool = False
    affected_rows: int = 0
    affected_columns: int = 0
    affected_row_ranges: tuple[tuple[int, int], ...] = ()
    affected_column_ranges: tuple[tuple[int, int], ...] = ()


class TensorStore(Protocol):
    """A quantization-aware tensor proxy; implementations own native repacking."""

    def descriptors(self) -> Sequence[TensorDescriptor]: ...

    def read_flat(self, name: str, indices: Sequence[int]) -> np.ndarray: ...

    def read_matrix(self, name: str) -> np.ndarray: ...

    def aggregate(self, name: str) -> Mapping[str, Any]: ...

    def stage_sparse_delta(
        self, name: str, indices: Sequence[int], deltas: Sequence[float]
    ) -> Mapping[str, Any]: ...

    def commit(self) -> EffectiveEdit: ...

    def revert_staged(self) -> None: ...

    def restore_last_commit(self) -> None: ...


class ProbeRunner(Protocol):
    """Runs only preregistered visible-development examples."""

    @property
    def visible_count(self) -> int: ...

    def run_visible(self, offset: int, count: int) -> Mapping[str, Any]: ...


_EDITABLE_COMPONENT = re.compile(
    r"(?:^|\.)(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)(?:\.|$)"
)
_EXCLUDED_COMPONENT = re.compile(r"(?:embed|embedding|lm_head|norm|bias)", re.IGNORECASE)

FINALIZER_TOOL_NAME = "finalize_best_observed_state"
FINALIZATION_ACTION = FINALIZER_TOOL_NAME
_FINALIZATION_DECISIONS = {"keep_active", "restore_last_commit", "restore_named"}
_FINALIZATION_RESTORE_RESULTS = {
    "not_requested",
    "restored_last_commit",
    "restored_named_checkpoint",
    "no_commit_to_restore",
}


def primary_tensor_eligible(name: str) -> bool:
    """Primary sparse arm: quantized attention/MLP projections only."""

    return bool(_EDITABLE_COMPONENT.search(name)) and not _EXCLUDED_COMPONENT.search(name)


def compact_index_ranges(indices: Sequence[int] | np.ndarray) -> tuple[tuple[int, int], ...]:
    """Return sorted half-open runs without retaining a large Python index set."""

    raw = indices if isinstance(indices, np.ndarray) else tuple(indices)
    values = np.unique(np.asarray(raw, dtype=np.int64).reshape(-1))
    if not values.size:
        return ()
    breaks = np.flatnonzero(np.diff(values) != 1) + 1
    starts = np.concatenate((values[:1], values[breaks]))
    stops = np.concatenate((values[breaks - 1] + 1, values[-1:] + 1))
    return tuple((int(start), int(stop)) for start, stop in zip(starts, stops, strict=True))


def merge_index_ranges(
    ranges: Sequence[Sequence[int]],
) -> tuple[tuple[int, int], ...]:
    """Merge sorted or unsorted half-open integer ranges without expansion."""

    normalized = sorted(
        (int(item[0]), int(item[1]))
        for item in ranges
        if len(item) == 2 and int(item[1]) > int(item[0])
    )
    if not normalized:
        return ()
    merged: list[tuple[int, int]] = [normalized[0]]
    for start, stop in normalized[1:]:
        prior_start, prior_stop = merged[-1]
        if start <= prior_stop:
            merged[-1] = (prior_start, max(prior_stop, stop))
        else:
            merged.append((start, stop))
    return tuple(merged)


def delta_alignment_metrics(
    requested: Sequence[float] | np.ndarray,
    effective: Sequence[float] | np.ndarray,
) -> tuple[float, float, float]:
    requested_values = np.asarray(requested, dtype=np.float64).reshape(-1)
    effective_values = np.asarray(effective, dtype=np.float64).reshape(-1)
    if requested_values.size != effective_values.size:
        raise HarnessError("Requested/effective delta audit length mismatch")
    requested_l2 = float(np.linalg.vector_norm(requested_values))
    effective_l2 = float(np.linalg.vector_norm(effective_values))
    denominator = requested_l2 * effective_l2
    cosine = (
        0.0
        if denominator == 0.0
        else float(np.dot(requested_values, effective_values) / denominator)
    )
    return requested_l2, effective_l2, cosine


def finalization_restore_applied(value: Mapping[str, Any]) -> bool:
    """Validate one finalization audit entry and report whether it applied an undo."""

    legacy_expected = {
        "time_unix",
        "action",
        "decision",
        "discarded_staged_edit",
        "restore_result",
        "reason",
        "active_store_token",
    }
    extended_expected = legacy_expected | {"checkpoint_name"}
    if not isinstance(value, Mapping) or frozenset(value) not in {
        frozenset(legacy_expected),
        frozenset(extended_expected),
    }:
        raise HarnessError("Finalization audit schema is invalid")
    timestamp = value.get("time_unix")
    if (
        not isinstance(timestamp, (int, float))
        or isinstance(timestamp, bool)
        or not math.isfinite(float(timestamp))
    ):
        raise HarnessError("Finalization audit timestamp is invalid")
    if value.get("action") != FINALIZATION_ACTION:
        raise HarnessError("Finalization audit action is invalid")
    decision = value.get("decision")
    restore_result = value.get("restore_result")
    if decision not in _FINALIZATION_DECISIONS:
        raise HarnessError("Finalization audit decision is invalid")
    if restore_result not in _FINALIZATION_RESTORE_RESULTS:
        raise HarnessError("Finalization audit restore result is invalid")
    if decision == "keep_active" and restore_result != "not_requested":
        raise HarnessError("Keep-active finalization cannot report a restore")
    if decision == "restore_last_commit" and restore_result == "not_requested":
        raise HarnessError("Restore finalization must report its outcome")
    if decision == "restore_named" and restore_result != "restored_named_checkpoint":
        raise HarnessError("Named finalization must report a named restoration")
    checkpoint_name = value.get("checkpoint_name")
    if decision == "restore_named":
        if not isinstance(checkpoint_name, str) or re.fullmatch(
            r"[A-Za-z0-9_.-]{1,64}", checkpoint_name
        ) is None:
            raise HarnessError("Named finalization checkpoint is invalid")
    elif "checkpoint_name" in value and checkpoint_name is not None:
        raise HarnessError("Non-named finalization cannot identify a checkpoint")
    expected_reason = "no_commit_to_restore" if restore_result == "no_commit_to_restore" else None
    if value.get("reason") != expected_reason:
        raise HarnessError("Finalization audit reason is invalid")
    if not isinstance(value.get("discarded_staged_edit"), bool):
        raise HarnessError("Finalization staged-edit evidence is invalid")
    token = value.get("active_store_token")
    if token is not None and (
        not isinstance(token, str) or re.fullmatch(r"[0-9a-f]{64}", token) is None
    ):
        raise HarnessError("Finalization active store token is invalid")
    return restore_result == "restored_last_commit"


def _validate_finalization_receipt(
    value: Mapping[str, Any] | None,
    *,
    horizon: int,
    store_token: str | None,
    audit_sha256: str,
) -> None:
    legacy_expected = {
        "schema_version",
        "horizon",
        "decision",
        "restore_result",
        "reason",
        "active_store_token",
        "audit_sha256",
    }
    extended_expected = legacy_expected | {"checkpoint_name"}
    if not isinstance(value, Mapping) or frozenset(value) not in {
        frozenset(legacy_expected),
        frozenset(extended_expected),
    }:
        raise HarnessError("Finalization receipt schema is invalid")
    expected_schema = 2 if "checkpoint_name" in value else 1
    if value.get("schema_version") != expected_schema or value.get("horizon") != horizon:
        raise HarnessError("Finalization receipt horizon is invalid")
    decision = value.get("decision")
    restore_result = value.get("restore_result")
    if decision not in _FINALIZATION_DECISIONS:
        raise HarnessError("Finalization receipt decision is invalid")
    if restore_result not in _FINALIZATION_RESTORE_RESULTS:
        raise HarnessError("Finalization receipt restore result is invalid")
    if decision == "keep_active" and restore_result != "not_requested":
        raise HarnessError("Keep-active finalization receipt cannot report a restore")
    if decision == "restore_last_commit" and restore_result == "not_requested":
        raise HarnessError("Restore finalization receipt must report its outcome")
    if decision == "restore_named" and restore_result != "restored_named_checkpoint":
        raise HarnessError("Named finalization receipt must report a named restoration")
    checkpoint_name = value.get("checkpoint_name")
    if decision == "restore_named":
        if not isinstance(checkpoint_name, str) or re.fullmatch(
            r"[A-Za-z0-9_.-]{1,64}", checkpoint_name
        ) is None:
            raise HarnessError("Named finalization receipt checkpoint is invalid")
    elif "checkpoint_name" in value and checkpoint_name is not None:
        raise HarnessError("Non-named finalization receipt cannot identify a checkpoint")
    expected_reason = "no_commit_to_restore" if restore_result == "no_commit_to_restore" else None
    if value.get("reason") != expected_reason:
        raise HarnessError("Finalization receipt reason is invalid")
    if value.get("active_store_token") != store_token:
        raise HarnessError("Finalization receipt active store token mismatch")
    if (
        not isinstance(audit_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", audit_sha256) is None
        or value.get("audit_sha256") != audit_sha256
    ):
        raise HarnessError("Finalization receipt audit digest mismatch")


@dataclasses.dataclass(slots=True)
class ToolQuota:
    max_probe_rounds: int
    max_sequences_per_round: int = 512
    total_sequence_multiplier: int = 64
    max_analysis_calls: int = 100
    max_commits: int = 50
    max_logical_edit_fraction: float = 0.001
    strict_analysis_fraction: float = 0.00016
    max_sparse_entries_per_call: int = 4096
    require_balanced_probe_pairs: bool = True

    probe_rounds: int = 0
    probe_sequences: int = 0
    analysis_calls: int = 0
    commits: int = 0
    effective_edits: int = 0
    unique_edited: set[tuple[str, int]] = dataclasses.field(default_factory=set)
    compact_unique_bitmaps: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)
    compact_unique_counts: dict[str, int] = dataclasses.field(default_factory=dict)

    @property
    def max_total_sequences(self) -> int:
        return self.max_probe_rounds * self.total_sequence_multiplier


class EditorToolbox:
    """Function-call dispatcher with strict validation, metering, and compact outputs."""

    def __init__(
        self,
        tensor_store: TensorStore,
        probe_runner: ProbeRunner,
        quota: ToolQuota,
        *,
        total_non_embedding_weights: int,
    ) -> None:
        if total_non_embedding_weights <= 0:
            raise ValueError("total_non_embedding_weights must be positive")
        self.store = tensor_store
        self.probes = probe_runner
        store_path = getattr(tensor_store, "current_path", None)
        store_token = getattr(tensor_store, "current_version_token", None)
        if (store_path is None) != (store_token is None):
            raise ValueError(
                "versioned tensor stores must expose both current_path and current_version_token"
            )
        if store_path is not None:
            from .versioned_probes import VERSIONED_BACKEND_PROTOCOL

            probe_backend = getattr(probe_runner, "backend", None)
            if (
                getattr(probe_backend, "versioned_artifact_protocol", None)
                != VERSIONED_BACKEND_PROTOCOL
            ):
                raise ValueError(
                    "versioned tensor stores require a VersionAwareLocalBackend "
                    "for development probes"
                )
            if getattr(probe_backend, "artifact_store", None) is not tensor_store:
                raise ValueError(
                    "probe backend must follow the same TensorStore instance used by the editor"
                )
        self.quota = quota
        # This execution cap may only narrow the preregistered quota.  Keeping it
        # separate preserves the immutable quota contract while allowing an
        # operator to choose a smaller, explicitly evidenced probe batch.
        self._probe_sequence_cap = quota.max_sequences_per_round
        self._selected_math_probes = callable(getattr(probe_runner, "run_selected", None))
        self._active_probe_horizon = quota.max_probe_rounds
        self.total_non_embedding_weights = total_non_embedding_weights
        self._audit: list[Mapping[str, Any]] = []
        self._observed_probe_states: dict[str, set[int]] = {}
        self._finalized = False
        self._finalization_receipt: Mapping[str, Any] | None = None
        self._exact_final_retained_delta: Mapping[str, Any] | None = None
        descriptors = tuple(tensor_store.descriptors())
        if not descriptors:
            raise ValueError("tensor_store must expose at least one tensor")
        if len({item.name for item in descriptors}) != len(descriptors):
            raise ValueError("tensor_store descriptors must have unique names")
        if any(not item.name or item.size <= 0 for item in descriptors):
            raise ValueError("tensor_store descriptors must have nonempty positive shapes")
        self._descriptors = {item.name: item for item in descriptors}
        from .analysis_sandbox import AnalysisSession
        from .structured_edits import ProposalRegistry

        self._proposals = ProposalRegistry(
            descriptors,
            lambda: _analysis_store_token(self.store),
            max_entries=quota.max_sparse_entries_per_call,
        )
        self._analysis = AnalysisSession(self.store, descriptors, self._proposals)

    @property
    def probe_sequence_cap(self) -> int:
        """Effective per-call sequence ceiling for visible probes."""

        return self._probe_sequence_cap

    @property
    def probe_execution_policy(self) -> Mapping[str, Any]:
        """Durable evidence for the registered and effective probe ceilings."""

        return {
            "schema_version": 1,
            "policy": "runtime-probe-sequence-cap/v1",
            "preregistered_max_sequences_per_call": self.quota.max_sequences_per_round,
            "effective_max_sequences_per_call": self._probe_sequence_cap,
        }

    def set_probe_sequence_cap(self, cap: int) -> None:
        """Apply a pre-execution narrowing without mutating registered quotas."""

        if not isinstance(cap, int) or isinstance(cap, bool):
            raise HarnessError("Probe sequence cap must be an integer")
        minimum = 2 if self.quota.require_balanced_probe_pairs else 1
        if cap < minimum or cap > self.quota.max_sequences_per_round:
            raise HarnessError(
                "Probe sequence cap must lie between the usable minimum and "
                "the preregistered per-call ceiling"
            )
        if (
            self._audit
            or self._finalized
            or any(
                (
                    self.quota.probe_rounds,
                    self.quota.probe_sequences,
                    self.quota.analysis_calls,
                    self.quota.commits,
                    self.quota.effective_edits,
                )
            )
            or self.quota.unique_edited
            or self.quota.compact_unique_bitmaps
            or getattr(self.store, "has_staged_edit", None) is not False
        ):
            raise HarnessError("Probe sequence cap must be set before trajectory work begins")
        self._probe_sequence_cap = cap

    def set_active_probe_horizon(self, horizon: int) -> None:
        """Set the next cumulative measurement boundary without changing the contract."""

        if not isinstance(horizon, int) or isinstance(horizon, bool):
            raise HarnessError("Active probe horizon must be an integer")
        if not self.quota.probe_rounds <= horizon <= self.quota.max_probe_rounds:
            raise HarnessError("Active probe horizon is outside the remaining trajectory")
        if horizon > self.quota.probe_rounds:
            # Finalization is a measurement-boundary decision, not a permanent lock
            # on a trajectory that is later extended to another registered horizon.
            self._finalized = False
            self._finalization_receipt = None
            self._exact_final_retained_delta = None
        self._active_probe_horizon = horizon

    @property
    def finalized(self) -> bool:
        """Whether the active measurement boundary has been finalized exactly once."""

        return self._finalized

    @property
    def finalizer_tool_definition(self) -> Mapping[str, Any]:
        """The sole tool exposed after the successful-probe horizon is reached."""

        return _function_tool(
            FINALIZER_TOOL_NAME,
                (
                    "Finalize the best already-observed state. Discard any staged edit, "
                    "then either keep the active probed state or restore any named state "
                    "whose exact content token was previously probed; freeze that state."
                ),
            {
                "type": "object",
                "properties": {
                    "decision": {
                        "type": "string",
                        "enum": ["keep_active", "restore_named"],
                    },
                    "checkpoint_name": {
                        "type": ["string", "null"],
                        "pattern": "^[A-Za-z0-9_.-]{1,64}$",
                    },
                },
                "required": ["decision", "checkpoint_name"],
                "additionalProperties": False,
            },
        )

    @property
    def tool_definitions(self) -> list[Mapping[str, Any]]:
        return [
            _function_tool(
                "list_tensors",
                "List quantized attention and MLP tensors available to the editor.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
            _function_tool(
                "tensor_stats",
                "Return bounded aggregate statistics for one eligible tensor.",
                {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                    "additionalProperties": False,
                },
            ),
            _function_tool(
                "read_tensor_values",
                "Read up to 256 dequantized logical values at explicit flat indices.",
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "indices": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0},
                            "maxItems": 256,
                        },
                    },
                    "required": ["name", "indices"],
                    "additionalProperties": False,
                },
            ),
            _function_tool(
                "run_python_analysis",
                (
                    "Run persistent, CPU-only AST-interpreted NumPy/PyTorch analysis over "
                    "logical tensors. Imports, files, network, gradients, training, CUDA, "
                    "dunders, eval, and exec are unavailable. Use weights.full/slice/chunk "
                    "and edits.row/column/block/sparse/rank_one/direction."
                ),
                {
                    "type": "object",
                    "properties": {"code": {"type": "string", "maxLength": 24000}},
                    "required": ["code"],
                    "additionalProperties": False,
                },
            ),
            *(
                [self._visible_practice_tool_definition()]
                if self._selected_math_probes
                else []
            ),
            self._probe_tool_definition(),
            _function_tool(
                "stage_sparse_delta",
                "Stage logical deltas; the native codec determines effective post-repack edits.",
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "indices": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0},
                            "maxItems": self.quota.max_sparse_entries_per_call,
                        },
                        "deltas": {
                            "type": "array",
                            "items": {"type": "number"},
                            "maxItems": self.quota.max_sparse_entries_per_call,
                        },
                    },
                    "required": ["name", "indices", "deltas"],
                    "additionalProperties": False,
                },
            ),
            _function_tool(
                "stage_edit_proposal",
                "Stage a content-bound structured proposal produced by edits.* in run_python_analysis.",
                {
                    "type": "object",
                    "properties": {
                        "proposal_id": {
                            "type": "string",
                            "pattern": "^[0-9a-f]{64}$",
                        }
                    },
                    "required": ["proposal_id"],
                    "additionalProperties": False,
                },
            ),
            _function_tool(
                "commit_native_patch",
                "Repack and commit staged native blocks after all hard safety assertions.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
            _function_tool(
                "revert_staged_patch",
                "Discard uncommitted staged edits.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
            _function_tool(
                "restore_last_commit",
                "Undo the most recent committed patch.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
            _function_tool(
                "save_named_checkpoint",
                "Name the exact active packed state without copying another full artifact.",
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,64}$"}
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
            ),
            _function_tool(
                "list_named_checkpoints",
                "List exact content-addressed states that can be restored by name.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
            _function_tool(
                "restore_named_checkpoint",
                "Restore any named packed state by deterministic replay from the immutable artifact.",
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,64}$"}
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
            ),
            _function_tool(
                "audit_summary",
                "Show quota use and hashes of committed actions without exposing test data.",
                {"type": "object", "properties": {}, "additionalProperties": False},
            ),
        ]

    def _probe_tool_definition(self) -> Mapping[str, Any]:
        if self._selected_math_probes:
            return _function_tool(
                "probe_visible_math",
                (
                    "Run one metered, train-only math practice probe on adaptively selected "
                    "GSM8K-train/MATH-train IDs. A backend result with success=false does "
                    "not consume a round. No held-out item is addressable."
                ),
                {
                    "type": "object",
                    "properties": {
                        "problem_ids": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                            "minItems": 1,
                            "maxItems": self._probe_sequence_cap,
                            # Astra's strict-schema compiler does not implement
                            # JSON Schema ``uniqueItems``.  Dispatch validates
                            # uniqueness before any probe can run.
                        },
                        "model": {
                            "type": "string",
                            "enum": ["current", "original", "both"],
                        },
                        "n": {"type": "integer", "enum": [1]},
                        "max_new_tokens": {
                            "type": "integer",
                            "enum": [2048],
                        },
                    },
                    "required": ["problem_ids", "model", "n", "max_new_tokens"],
                    "additionalProperties": False,
                },
            )
        return _function_tool(
            "probe_visible_dev",
            (
                "Run a metered batch from the configured visible development pool; "
                f"this execution permits at most {self._probe_sequence_cap} sequences."
            ),
            {
                "type": "object",
                "properties": {
                    "offset": {"type": "integer", "minimum": 0},
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": self._probe_sequence_cap,
                    },
                },
                "required": ["offset", "count"],
                "additionalProperties": False,
            },
        )

    def _visible_practice_tool_definition(self) -> Mapping[str, Any]:
        return _function_tool(
            "visible_math_practice",
            (
                "List, search, or retrieve bounded GSM8K-train/MATH-train practice "
                "examples. This capability contains no formal records."
            ),
            {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["list", "search", "get"]},
                    "offset": {"type": "integer", "minimum": 0},
                    "count": {"type": "integer", "minimum": 1, "maximum": 32},
                    "task": {"type": "string", "enum": ["all", "gsm8k", "math"]},
                    "query": {"type": ["string", "null"], "maxLength": 256},
                    "problem_ids": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                        "maxItems": 32,
                        # Duplicate IDs are rejected locally before the train-only
                        # practice viewer is called; see _visible_math_practice.
                    },
                    "include_solutions": {"type": "boolean"},
                },
                "required": [
                    "mode",
                    "offset",
                    "count",
                    "task",
                    "query",
                    "problem_ids",
                    "include_solutions",
                ],
                "additionalProperties": False,
            },
        )

    def dispatch(self, name: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._finalized and name != "audit_summary":
            raise HarnessError("This probe horizon has already been finalized")
        handlers = {
            "list_tensors": self._list_tensors,
            "tensor_stats": self._tensor_stats,
            "read_tensor_values": self._read_tensor_values,
            "run_python_analysis": self._run_python_analysis,
            "probe_visible_dev": self._probe,
            "probe_visible_math": self._probe,
            "visible_math_practice": self._visible_math_practice,
            "stage_sparse_delta": self._stage,
            "stage_edit_proposal": self._stage_edit_proposal,
            "commit_native_patch": self._commit,
            "revert_staged_patch": self._revert,
            "restore_last_commit": self._restore,
            "save_named_checkpoint": self._save_named_checkpoint,
            "list_named_checkpoints": self._list_named_checkpoints,
            "restore_named_checkpoint": self._restore_named_checkpoint,
            "audit_summary": self._audit_summary,
            FINALIZER_TOOL_NAME: self._finalize_best_observed_state,
        }
        try:
            handler = handlers[name]
        except KeyError as exc:
            raise HarnessError(f"Unknown editor tool: {name}") from exc
        try:
            result = handler(**dict(arguments))
        except TypeError as exc:
            raise HarnessError(f"Invalid arguments for {name}") from exc
        return _json_safe(result)

    def checkpoint_state(self) -> Mapping[str, Any]:
        """Return a JSON-safe, exact snapshot of all trajectory-local tool state."""

        staged = getattr(self.store, "has_staged_edit", None)
        if staged is not False:
            raise HarnessError(
                "Checkpoint-capable stores must report no staged edit before checkpointing"
            )
        token = _active_store_token(self.store)
        audit = json.loads(
            json.dumps(self._audit, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
        digest = hashlib.sha256(
            json.dumps(audit, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        receipt = self._finalization_receipt
        if self._finalized:
            _validate_finalization_receipt(
                receipt,
                horizon=self._active_probe_horizon,
                store_token=token,
                audit_sha256=digest,
            )
        elif receipt is not None:
            raise HarnessError("Unfinalized toolbox cannot retain a finalization receipt")
        if self._finalized and self._exact_final_retained_delta is None:
            exact_reader = getattr(self.store, "exact_retained_delta_audit", None)
            if callable(exact_reader):
                self._exact_final_retained_delta = _json_safe(exact_reader())
        quota_contract = {
            name: getattr(self.quota, name)
            for name in (
                "max_probe_rounds",
                "max_sequences_per_round",
                "total_sequence_multiplier",
                "max_analysis_calls",
                "max_commits",
                "max_logical_edit_fraction",
                "strict_analysis_fraction",
                "max_sparse_entries_per_call",
                "require_balanced_probe_pairs",
            )
        }
        compact_unique = []
        for name, bitmap in sorted(self.quota.compact_unique_bitmaps.items()):
            descriptor = self._descriptors[name]
            raw = np.ascontiguousarray(bitmap, dtype=np.uint8).tobytes()
            compact_unique.append(
                {
                    "tensor": name,
                    "logical_size": descriptor.size,
                    "unique_count": self.quota.compact_unique_counts[name],
                    "encoding": "zlib-base64-lsb0-bitmap-v1",
                    "raw_sha256": hashlib.sha256(raw).hexdigest(),
                    "payload": base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"),
                }
            )
        return {
            "schema_version": 1,
            "store_token": token,
            "probe_execution_policy": self.probe_execution_policy,
            "quota_contract": quota_contract,
            "quota_counters": {
                "probe_rounds": self.quota.probe_rounds,
                "probe_sequences": self.quota.probe_sequences,
                "analysis_calls": self.quota.analysis_calls,
                "commits": self.quota.commits,
                "effective_edits": self.quota.effective_edits,
                "unique_edited": [
                    [name, index] for name, index in sorted(self.quota.unique_edited)
                ],
            },
            "compact_unique_edited": compact_unique,
            "audit": {"sha256": digest, "entries": audit},
            "observed_probe_states": [
                {"store_token": token, "probe_rounds": sorted(rounds)}
                for token, rounds in sorted(self._observed_probe_states.items())
            ],
            "finalization_receipt": receipt,
            "exact_final_retained_delta": self._exact_final_retained_delta,
        }

    def restore_checkpoint_state(
        self,
        value: Mapping[str, Any],
        *,
        allow_probe_policy_adoption: bool = False,
    ) -> None:
        """Restore counters and audit after the store's exact state is reloaded."""

        if not isinstance(value, Mapping) or value.get("schema_version") != 1:
            raise HarnessError("Unsupported toolbox checkpoint schema")
        if (
            self._audit
            or any(
                (
                    self.quota.probe_rounds,
                    self.quota.probe_sequences,
                    self.quota.analysis_calls,
                    self.quota.commits,
                    self.quota.effective_edits,
                )
            )
            or self.quota.unique_edited
            or self.quota.compact_unique_bitmaps
        ):
            raise HarnessError("Toolbox checkpoint restore requires fresh mutable state")
        if getattr(self.store, "has_staged_edit", None) is not False:
            raise HarnessError("Cannot restore toolbox state over a staged edit")
        if value.get("store_token") != _active_store_token(self.store):
            raise HarnessError("Toolbox checkpoint does not match the active model artifact")

        raw_probe_policy = value.get("probe_execution_policy")
        if raw_probe_policy is None:
            # Checkpoints written before this opt-in execution cap implicitly used
            # the preregistered ceiling.  This keeps completed evidence readable.
            checkpoint_probe_policy: Mapping[str, Any] = {
                "schema_version": 1,
                "policy": "runtime-probe-sequence-cap/v1",
                "preregistered_max_sequences_per_call": self.quota.max_sequences_per_round,
                "effective_max_sequences_per_call": self.quota.max_sequences_per_round,
            }
        else:
            if (
                not isinstance(raw_probe_policy, Mapping)
                or set(raw_probe_policy)
                != {
                    "schema_version",
                    "policy",
                    "preregistered_max_sequences_per_call",
                    "effective_max_sequences_per_call",
                }
                or raw_probe_policy.get("schema_version") != 1
                or raw_probe_policy.get("policy") != "runtime-probe-sequence-cap/v1"
                or raw_probe_policy.get("preregistered_max_sequences_per_call")
                != self.quota.max_sequences_per_round
            ):
                raise HarnessError("Checkpoint probe execution policy is invalid")
            effective = raw_probe_policy.get("effective_max_sequences_per_call")
            minimum = 2 if self.quota.require_balanced_probe_pairs else 1
            if (
                not isinstance(effective, int)
                or isinstance(effective, bool)
                or effective < minimum
                or effective > self.quota.max_sequences_per_round
            ):
                raise HarnessError("Checkpoint probe sequence cap is invalid")
            checkpoint_probe_policy = dict(raw_probe_policy)
        if checkpoint_probe_policy != self.probe_execution_policy:
            if not allow_probe_policy_adoption:
                raise HarnessError("Checkpoint probe execution policy differs from this trajectory")
            self._probe_sequence_cap = int(
                checkpoint_probe_policy["effective_max_sequences_per_call"]
            )

        raw_contract = value.get("quota_contract")
        if not isinstance(raw_contract, Mapping):
            raise HarnessError("Toolbox checkpoint lacks its quota contract")
        contract_names = {
            "max_probe_rounds",
            "max_sequences_per_round",
            "total_sequence_multiplier",
            "max_analysis_calls",
            "max_commits",
            "max_logical_edit_fraction",
            "strict_analysis_fraction",
            "max_sparse_entries_per_call",
            "require_balanced_probe_pairs",
        }
        if set(raw_contract) != contract_names:
            raise HarnessError("Toolbox checkpoint quota contract is incomplete")
        # A later horizon may increase only the probe-round ceiling.  Every other
        # safety limit must be byte-for-byte equivalent to the parent segment.
        for name, prior_value in raw_contract.items():
            if name == "max_probe_rounds":
                if (
                    not isinstance(prior_value, int)
                    or isinstance(prior_value, bool)
                    or prior_value > self.quota.max_probe_rounds
                ):
                    raise HarnessError("Checkpoint probe-round ceiling is incompatible")
            elif not hasattr(self.quota, name) or getattr(self.quota, name) != prior_value:
                raise HarnessError("Checkpoint quota contract differs from this trajectory")

        counters = value.get("quota_counters")
        if not isinstance(counters, Mapping):
            raise HarnessError("Toolbox checkpoint lacks quota counters")
        if set(counters) != {
            "probe_rounds",
            "probe_sequences",
            "analysis_calls",
            "commits",
            "effective_edits",
            "unique_edited",
        }:
            raise HarnessError("Toolbox checkpoint quota counters are incomplete")
        integer_names = (
            "probe_rounds",
            "probe_sequences",
            "analysis_calls",
            "commits",
            "effective_edits",
        )
        parsed: dict[str, int] = {}
        for name in integer_names:
            raw = counters.get(name)
            if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
                raise HarnessError(f"Invalid checkpoint quota counter: {name}")
            parsed[name] = raw
        if parsed["probe_rounds"] > self.quota.max_probe_rounds:
            raise HarnessError("Checkpoint exceeds the probe-round ceiling")
        if parsed["probe_sequences"] > self.quota.max_total_sequences:
            raise HarnessError("Checkpoint exceeds the probe-sequence ceiling")
        if parsed["analysis_calls"] > self.quota.max_analysis_calls:
            raise HarnessError("Checkpoint exceeds the analysis-call ceiling")
        if parsed["commits"] > self.quota.max_commits:
            raise HarnessError("Checkpoint exceeds the commit ceiling")
        logical_cap = math.floor(
            self.total_non_embedding_weights * self.quota.max_logical_edit_fraction
        )
        if parsed["effective_edits"] > logical_cap:
            raise HarnessError("Checkpoint exceeds the effective-edit ceiling")

        raw_unique = counters.get("unique_edited")
        if not isinstance(raw_unique, list):
            raise HarnessError("Checkpoint unique-edit state must be an array")
        unique: set[tuple[str, int]] = set()
        for entry in raw_unique:
            if (
                not isinstance(entry, list)
                or len(entry) != 2
                or not isinstance(entry[0], str)
                or not isinstance(entry[1], int)
                or isinstance(entry[1], bool)
            ):
                raise HarnessError("Invalid checkpoint unique-edit entry")
            descriptor = self._descriptor(entry[0], require_editable=True)
            if entry[1] < 0 or entry[1] >= descriptor.size:
                raise HarnessError("Checkpoint unique-edit index is outside logical bounds")
            unique.add((entry[0], entry[1]))
        if len(unique) != len(raw_unique) or len(unique) > logical_cap:
            raise HarnessError("Checkpoint unique-edit state is invalid")

        raw_compact = value.get("compact_unique_edited", [])
        if not isinstance(raw_compact, list):
            raise HarnessError("Checkpoint compact unique-edit state is invalid")
        compact_bitmaps: dict[str, np.ndarray] = {}
        compact_counts: dict[str, int] = {}
        for item in raw_compact:
            if not isinstance(item, Mapping) or set(item) != {
                "tensor",
                "logical_size",
                "unique_count",
                "encoding",
                "raw_sha256",
                "payload",
            }:
                raise HarnessError("Checkpoint compact unique-edit entry is invalid")
            name = item.get("tensor")
            descriptor = self._descriptor(str(name), require_editable=True)
            if (
                name in compact_bitmaps
                or item.get("logical_size") != descriptor.size
                or item.get("encoding") != "zlib-base64-lsb0-bitmap-v1"
                or any(tensor == name for tensor, _ in unique)
            ):
                raise HarnessError("Checkpoint compact unique-edit identity is invalid")
            try:
                compressed = base64.b64decode(str(item.get("payload")), validate=True)
                raw = zlib.decompress(compressed)
            except (ValueError, zlib.error) as exc:
                raise HarnessError("Checkpoint compact unique-edit payload is invalid") from exc
            if (
                len(raw) != (descriptor.size + 7) // 8
                or hashlib.sha256(raw).hexdigest() != item.get("raw_sha256")
            ):
                raise HarnessError("Checkpoint compact unique-edit bitmap hash is invalid")
            bitmap = np.frombuffer(raw, dtype=np.uint8).copy()
            if descriptor.size % 8 and bitmap[-1] >> (descriptor.size % 8):
                raise HarnessError("Checkpoint compact bitmap sets out-of-range weights")
            observed_count = int(
                np.unpackbits(bitmap, bitorder="little")[: descriptor.size].sum()
            )
            if item.get("unique_count") != observed_count:
                raise HarnessError("Checkpoint compact unique-edit count is invalid")
            compact_bitmaps[str(name)] = bitmap
            compact_counts[str(name)] = observed_count
        if len(unique) + sum(compact_counts.values()) > logical_cap:
            raise HarnessError("Checkpoint exceeds the unique logical-edit ceiling")

        raw_audit = value.get("audit")
        if (
            not isinstance(raw_audit, Mapping)
            or set(raw_audit) != {"sha256", "entries"}
            or not isinstance(raw_audit.get("entries"), list)
        ):
            raise HarnessError("Checkpoint audit state is invalid")
        audit = json.loads(
            json.dumps(raw_audit["entries"], sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
        digest = hashlib.sha256(
            json.dumps(audit, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if raw_audit.get("sha256") != digest:
            raise HarnessError("Checkpoint audit hash mismatch")
        commit_entries = [
            entry for entry in audit if isinstance(entry, Mapping) and "commit_number" in entry
        ]
        if len(commit_entries) != parsed["commits"] or [
            entry.get("commit_number") for entry in commit_entries
        ] != list(range(1, parsed["commits"] + 1)):
            raise HarnessError("Checkpoint audit commit sequence is invalid")
        for entry in audit:
            if isinstance(entry, Mapping) and entry.get("action") == FINALIZATION_ACTION:
                finalization_restore_applied(entry)

        receipt = value.get("finalization_receipt")
        if receipt is not None:
            _validate_finalization_receipt(
                receipt,
                horizon=parsed["probe_rounds"],
                store_token=_active_store_token(self.store),
                audit_sha256=digest,
            )

        raw_exact_final = value.get("exact_final_retained_delta")
        exact_final: Mapping[str, Any] | None = None
        if raw_exact_final is not None:
            if receipt is None or not isinstance(raw_exact_final, Mapping):
                raise HarnessError("Exact final retained audit requires a finalized checkpoint")
            exact_final = json.loads(
                json.dumps(
                    raw_exact_final,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            )
            active_token = exact_final.get("active_store_token")
            if active_token is not None and active_token != _active_store_token(self.store):
                raise HarnessError("Exact final retained audit has the wrong active token")

        raw_observed = value.get("observed_probe_states", [])
        if not isinstance(raw_observed, list):
            raise HarnessError("Checkpoint observed-probe state is invalid")
        observed: dict[str, set[int]] = {}
        for item in raw_observed:
            if not isinstance(item, Mapping) or set(item) != {"store_token", "probe_rounds"}:
                raise HarnessError("Checkpoint observed-probe entry is invalid")
            token = item.get("store_token")
            rounds = item.get("probe_rounds")
            if (
                not isinstance(token, str)
                or re.fullmatch(r"[0-9a-f]{64}", token) is None
                or not isinstance(rounds, list)
                or not rounds
                or any(
                    not isinstance(round_number, int)
                    or isinstance(round_number, bool)
                    or not 1 <= round_number <= parsed["probe_rounds"]
                    for round_number in rounds
                )
                or len(set(rounds)) != len(rounds)
            ):
                raise HarnessError("Checkpoint observed-probe entry is invalid")
            observed[token] = set(rounds)

        for name, counter in parsed.items():
            setattr(self.quota, name, counter)
        self.quota.unique_edited = unique
        self.quota.compact_unique_bitmaps = compact_bitmaps
        self.quota.compact_unique_counts = compact_counts
        self._audit = audit
        self._observed_probe_states = observed
        self._finalized = receipt is not None
        self._finalization_receipt = receipt
        self._exact_final_retained_delta = exact_final
        if receipt is not None:
            self._active_probe_horizon = parsed["probe_rounds"]

    def _descriptor(self, name: str, *, require_editable: bool = False) -> TensorDescriptor:
        try:
            descriptor = self._descriptors[name]
        except KeyError as exc:
            raise IneligibleTensor("Tensor is absent or not exposed") from exc
        if not primary_tensor_eligible(name):
            raise IneligibleTensor("Tensor is outside the preregistered projection set")
        if require_editable and not descriptor.editable:
            raise IneligibleTensor("Tensor format has no verified native write codec")
        return descriptor

    def _take_analysis_call(self) -> None:
        if self.quota.analysis_calls >= self.quota.max_analysis_calls:
            raise QuotaExceeded("Tensor-analysis call cap reached")
        self.quota.analysis_calls += 1

    def _list_tensors(self) -> Mapping[str, Any]:
        tensors = []
        for item in self._descriptors.values():
            if primary_tensor_eligible(item.name):
                tensors.append(
                    {
                        "name": item.name,
                        "shape": list(item.shape),
                        "storage_dtype": item.storage_dtype,
                        "quantization": dict(item.quantization),
                        "editable": item.editable,
                    }
                )
        return {"tensors": tensors, "count": len(tensors)}

    def _tensor_stats(self, name: str) -> Mapping[str, Any]:
        self._descriptor(name)
        self._take_analysis_call()
        return {"name": name, "stats": self.store.aggregate(name)}

    def _read_tensor_values(self, name: str, indices: Sequence[int]) -> Mapping[str, Any]:
        descriptor = self._descriptor(name)
        self._take_analysis_call()
        if len(indices) > 256 or len(indices) != len(set(indices)):
            raise HarnessError("Read indices must be unique and contain at most 256 entries")
        normalized = [int(index) for index in indices]
        if any(index < 0 or index >= descriptor.size for index in normalized):
            raise HarnessError("Tensor index outside logical bounds")
        values = self.store.read_flat(name, normalized)
        return {"name": name, "indices": normalized, "values": np.asarray(values).tolist()}

    def _run_python_analysis(self, code: str) -> Mapping[str, Any]:
        self._take_analysis_call()
        try:
            return self._analysis.execute(code)
        except ValueError as exc:
            raise RecoverableToolRejection(str(exc)) from exc

    def _visible_math_practice(
        self,
        mode: str,
        offset: int,
        count: int,
        task: str,
        query: str | None,
        problem_ids: Sequence[str],
        include_solutions: bool,
    ) -> Mapping[str, Any]:
        if not self._selected_math_probes:
            raise HarnessError("Visible math practice is unavailable for this runner")
        viewer = getattr(self.probes, "visible_practice", None)
        if not callable(viewer):
            raise HarnessError("Math practice runner lacks its train-only discovery capability")
        if mode not in {"list", "search", "get"}:
            raise RecoverableToolRejection("practice mode must be list, search, or get")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise RecoverableToolRejection("practice offset must be non-negative")
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 32:
            raise RecoverableToolRejection("practice count must be from 1 through 32")
        if task not in {"all", "gsm8k", "math"}:
            raise RecoverableToolRejection("practice task must be all, gsm8k, or math")
        if not isinstance(problem_ids, Sequence) or isinstance(problem_ids, (str, bytes)):
            raise RecoverableToolRejection("problem_ids must be an array")
        ids = list(problem_ids)
        if len(ids) > 32 or len(ids) != len(set(ids)) or any(
            not isinstance(item, str) or not item for item in ids
        ):
            raise RecoverableToolRejection("problem_ids must contain at most 32 unique IDs")
        if not isinstance(include_solutions, bool):
            raise RecoverableToolRejection("include_solutions must be boolean")
        if mode == "list" and (query is not None or ids):
            raise RecoverableToolRejection("list mode requires null query and empty problem_ids")
        if mode == "search" and (
            not isinstance(query, str) or not query.strip() or ids
        ):
            raise RecoverableToolRejection(
                "search mode requires a nonempty query and empty problem_ids"
            )
        if mode == "get" and (query is not None or not ids):
            raise RecoverableToolRejection("get mode requires problem_ids and null query")
        try:
            result = viewer(
                mode=mode,
                offset=offset,
                count=count,
                task=task,
                query=query,
                problem_ids=ids,
                include_solutions=include_solutions,
            )
        except ValueError as exc:
            raise RecoverableToolRejection(str(exc)) from exc
        return _json_safe(result)

    def _probe(
        self,
        offset: int | None = None,
        count: int | None = None,
        problem_ids: Sequence[str] | None = None,
        model: str | None = None,
        n: int | None = None,
        max_new_tokens: int | None = None,
    ) -> Mapping[str, Any]:
        if self._selected_math_probes:
            if offset is not None or count is not None:
                raise HarnessError("Math practice probes require explicit train problem IDs")
            return self._probe_selected_math(
                problem_ids=problem_ids,
                model=model,
                n=n,
                max_new_tokens=max_new_tokens,
            )
        if problem_ids is not None or model is not None or n is not None or max_new_tokens is not None:
            raise HarnessError("Legacy visible probes accept only offset and count")
        if offset is None or count is None:
            raise HarnessError("Visible probe requires offset and count")
        if self.quota.probe_rounds >= self._active_probe_horizon:
            raise QuotaExceeded("Active successful-probe horizon reached")
        if count > self._probe_sequence_cap:
            raise QuotaExceeded("Effective per-probe sequence cap exceeded")
        if self.quota.require_balanced_probe_pairs and count % 2:
            raise HarnessError("Balanced joint probes require an even sequence count")
        if count <= 0 or offset < 0 or offset + count > self.probes.visible_count:
            raise RecoverableToolRejection("Probe range is outside visible development data")
        active_sequence_cap = self._active_probe_horizon * self.quota.total_sequence_multiplier
        if self.quota.probe_sequences + count > active_sequence_cap:
            raise QuotaExceeded("Total probe-sequence cap exceeded")
        # A failed or non-serializable backend result is not a successful
        # forward-pass request and therefore must not consume the WSP dose.
        result = _json_safe(self.probes.run_visible(offset, count))
        return self._record_successful_probe(
            result,
            answered_count=count,
            metadata={"offset": offset, "selection": "legacy_visible_range"},
            annotate_result=False,
        )

    def _probe_selected_math(
        self,
        *,
        problem_ids: Sequence[str] | None,
        model: str | None,
        n: int | None,
        max_new_tokens: int | None,
    ) -> Mapping[str, Any]:
        if self.quota.probe_rounds >= self._active_probe_horizon:
            raise QuotaExceeded("Active successful-probe horizon reached")
        if not isinstance(problem_ids, Sequence) or isinstance(problem_ids, (str, bytes)):
            raise RecoverableToolRejection("problem_ids must be a nonempty sequence")
        normalized_ids = list(problem_ids)
        if (
            not normalized_ids
            or len(normalized_ids) > self._probe_sequence_cap
            or len(set(normalized_ids)) != len(normalized_ids)
            or any(not isinstance(item, str) or not item for item in normalized_ids)
        ):
            raise RecoverableToolRejection(
                "problem_ids must be unique train-only IDs within the per-probe cap"
            )
        if model == "edited":
            # Undeclared compatibility alias for pre-v2 local session mocks.
            model = "current"
        if model not in {"current", "original", "both"}:
            raise RecoverableToolRejection("model must be current, original, or both")
        if n != 1 or isinstance(n, bool):
            raise RecoverableToolRejection("the preregistered practice sample count is n=1")
        if max_new_tokens != 2048 or isinstance(max_new_tokens, bool):
            raise RecoverableToolRejection(
                "the preregistered practice generation limit is exactly 2048 tokens"
            )
        expected_answered = len(normalized_ids) * (2 if model == "both" else 1)
        if expected_answered > self._probe_sequence_cap:
            raise QuotaExceeded("Per-probe answered-generation cap exceeded")
        active_sequence_cap = self._active_probe_horizon * self.quota.total_sequence_multiplier
        if self.quota.probe_sequences + expected_answered > active_sequence_cap:
            raise QuotaExceeded("Total answered-generation cap exceeded")
        next_round = self.quota.probe_rounds + 1
        selection_digest = hashlib.sha256(
            json.dumps(
                {
                    "problem_ids": normalized_ids,
                    "model": model,
                    "n": n,
                    "max_new_tokens": max_new_tokens,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        probe_name = f"round-{next_round:02d}-{selection_digest[:12]}"
        result = _json_safe(
            self.probes.run_selected(
                normalized_ids,
                model=model,
                n=n,
                probe_name=probe_name,
                max_new_tokens=max_new_tokens,
            )
        )
        if not isinstance(result, Mapping) or not isinstance(result.get("success"), bool):
            raise HarnessError("Math practice runner returned no explicit success evidence")
        if result["success"] is False:
            return {**dict(result), "metered_round": False}
        raw_answered = result.get(
            "answered_generation_count",
            result.get(
                "answered_problem_count",
                result.get("actual_count", result.get("answered_count")),
            ),
        )
        if (
            isinstance(raw_answered, bool)
            or not isinstance(raw_answered, int)
            or raw_answered != expected_answered
            or raw_answered > self._probe_sequence_cap
        ):
            raise HarnessError(
                "Successful math probe returned an invalid answered-generation count"
            )
        return self._record_successful_probe(
            result,
            answered_count=raw_answered,
            metadata={
                "selection": "explicit_math_train_ids",
                "problem_ids_sha256": hashlib.sha256(
                    json.dumps(normalized_ids, separators=(",", ":")).encode()
                ).hexdigest(),
                "model": model,
                "n": n,
                "max_new_tokens": max_new_tokens,
                "selected_problem_count": len(normalized_ids),
                "answered_generation_count": raw_answered,
                "probe_name": probe_name,
            },
            annotate_result=True,
        )

    def _record_successful_probe(
        self,
        result: Mapping[str, Any],
        *,
        answered_count: int,
        metadata: Mapping[str, Any],
        annotate_result: bool,
    ) -> Mapping[str, Any]:
        self.quota.probe_rounds += 1
        self.quota.probe_sequences += answered_count
        observed_token = _analysis_store_token(self.store)
        self._observed_probe_states.setdefault(observed_token, set()).add(
            self.quota.probe_rounds
        )
        self._save_named_internal(
            f"probe-{self.quota.probe_rounds:04d}",
            {
                "kind": "successful_visible_probe",
                "probe_round": self.quota.probe_rounds,
                "answered_problems": answered_count,
                "observed_store_token": observed_token,
                **dict(metadata),
            },
        )
        if not annotate_result:
            return result
        return {
            **dict(result),
            "metered_round": True,
            "successful_probe_round": self.quota.probe_rounds,
        }

    def _total_unique_edited(self) -> int:
        return len(self.quota.unique_edited) + sum(self.quota.compact_unique_counts.values())

    def _account_unique_indices(
        self,
        name: str,
        descriptor: TensorDescriptor,
        indices: np.ndarray,
        *,
        compact: bool,
        apply: bool,
    ) -> int:
        """Apply exact unique accounting, using one bit per logical weight when dense."""

        use_bitmap = compact or name in self.quota.compact_unique_bitmaps
        current_total = self._total_unique_edited()
        if not use_bitmap:
            additions = {
                (name, int(index))
                for index in indices
                if (name, int(index)) not in self.quota.unique_edited
            }
            projected = current_total + len(additions)
            cap = math.floor(
                self.total_non_embedding_weights * self.quota.max_logical_edit_fraction
            )
            if projected > cap:
                raise QuotaExceeded(
                    f"Logical sparse-edit cap exceeded ({projected} > {cap})"
                )
            if apply:
                self.quota.unique_edited.update(additions)
            return projected

        bitmap = self.quota.compact_unique_bitmaps.get(name)
        legacy = {index for tensor, index in self.quota.unique_edited if tensor == name}
        if bitmap is None:
            bitmap = np.zeros((descriptor.size + 7) // 8, dtype=np.uint8)
        byte_indices = np.right_shift(indices, 3).astype(np.int64, copy=False)
        masks = np.left_shift(
            np.uint8(1), np.bitwise_and(indices, 7).astype(np.uint8, copy=False)
        )
        already_bitmap = np.bitwise_and(bitmap[byte_indices], masks) != 0
        if legacy:
            legacy_values = np.fromiter(legacy, dtype=np.int64, count=len(legacy))
            already_legacy = np.isin(indices, legacy_values, assume_unique=True)
        else:
            already_legacy = np.zeros(indices.size, dtype=bool)
        new_count = int(np.count_nonzero(~(already_bitmap | already_legacy)))
        projected = current_total + new_count
        cap = math.floor(
            self.total_non_embedding_weights * self.quota.max_logical_edit_fraction
        )
        if projected > cap:
            raise QuotaExceeded(f"Logical sparse-edit cap exceeded ({projected} > {cap})")

        if not apply:
            return projected

        if legacy:
            legacy_bytes = np.right_shift(legacy_values, 3).astype(np.int64, copy=False)
            legacy_masks = np.left_shift(
                np.uint8(1),
                np.bitwise_and(legacy_values, 7).astype(np.uint8, copy=False),
            )
            np.bitwise_or.at(bitmap, legacy_bytes, legacy_masks)
            self.quota.unique_edited = {
                item for item in self.quota.unique_edited if item[0] != name
            }
        np.bitwise_or.at(bitmap, byte_indices, masks)
        self.quota.compact_unique_bitmaps[name] = bitmap
        self.quota.compact_unique_counts[name] = len(legacy) + (
            self.quota.compact_unique_counts.get(name, 0)
        ) + new_count
        # If a bitmap already existed, legacy is necessarily empty; guard the
        # count against accidental double migration in restored legacy states.
        self.quota.compact_unique_counts[name] = int(
            np.unpackbits(bitmap, bitorder="little")[: descriptor.size].sum()
        )
        return projected

    def _stage(
        self,
        name: str,
        indices: Sequence[int] | np.ndarray,
        deltas: Sequence[float] | np.ndarray,
        *,
        _compact_accounting: bool = False,
    ) -> Mapping[str, Any]:
        if getattr(self.store, "has_staged_edit", None) is True:
            raise RecoverableToolRejection("Commit or revert the existing staged edit first")
        descriptor = self._descriptor(name, require_editable=True)
        if len(indices) == 0 or len(indices) != len(deltas):
            raise RecoverableToolRejection(
                "indices and deltas must be nonempty and have equal length"
            )
        if len(indices) > self.quota.max_sparse_entries_per_call:
            raise QuotaExceeded("Sparse edit call is too large")
        raw_indices = np.asarray(indices)
        if raw_indices.dtype.kind not in {"i", "u"} or raw_indices.dtype.kind == "b":
            raise RecoverableToolRejection("Sparse edit indices must be integers")
        normalized_indices = np.ascontiguousarray(raw_indices, dtype=np.int64).reshape(-1)
        try:
            normalized_deltas = np.ascontiguousarray(deltas, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RecoverableToolRejection("Sparse edit deltas must be finite") from exc
        if np.unique(normalized_indices).size != normalized_indices.size:
            raise RecoverableToolRejection("Sparse edit indices must be unique")
        if np.any(normalized_indices < 0) or np.any(normalized_indices >= descriptor.size):
            raise RecoverableToolRejection("Sparse edit index outside logical bounds")
        if not np.all(np.isfinite(normalized_deltas)):
            raise RecoverableToolRejection("Sparse edit deltas must be finite")
        total_unique = self._account_unique_indices(
            name,
            descriptor,
            normalized_indices,
            compact=_compact_accounting,
            apply=False,
        )
        result = self.store.stage_sparse_delta(name, normalized_indices, normalized_deltas)
        applied_total = self._account_unique_indices(
            name,
            descriptor,
            normalized_indices,
            compact=_compact_accounting,
            apply=True,
        )
        if applied_total != total_unique:  # pragma: no cover - internal invariant.
            raise HarnessError("Unique-edit accounting changed during native staging")
        cap = math.floor(self.total_non_embedding_weights * self.quota.max_logical_edit_fraction)
        return {
            "staged": int(normalized_indices.size),
            "total_unique_edited": total_unique,
            "logical_edit_cap": cap,
            "codec_preview": result,
        }

    def _stage_edit_proposal(self, proposal_id: str) -> Mapping[str, Any]:
        try:
            proposal = self._proposals.get(proposal_id, require_current=True)
        except ValueError as exc:
            raise RecoverableToolRejection(str(exc)) from exc
        result = dict(
            self._stage(
                proposal.tensor,
                proposal.indices,
                proposal.deltas,
                _compact_accounting=True,
            )
        )
        result["proposal"] = {
            "proposal_id": proposal.proposal_id,
            "kind": proposal.kind,
            "tensor": proposal.tensor,
            "count": proposal.count,
            "compiled_store_token": proposal.store_token,
            "metadata": dict(proposal.metadata),
        }
        return result

    def _commit(self) -> Mapping[str, Any]:
        if self.quota.commits >= self.quota.max_commits:
            raise QuotaExceeded("Edit-commit cap reached")
        effective = self.store.commit()
        cap = math.floor(self.total_non_embedding_weights * self.quota.max_logical_edit_fraction)
        projected_effective = self.quota.effective_edits + effective.effective_count
        if projected_effective > cap:
            # Native block repacking can change values that were not explicitly
            # requested. Undo before rejecting so an over-cap state never becomes
            # observable to subsequent probes.
            self.store.restore_last_commit()
            raise QuotaExceeded(
                f"Effective post-repack edit cap exceeded ({projected_effective} > {cap})"
            )
        self.quota.effective_edits = projected_effective
        self.quota.commits += 1
        record = {
            "time_unix": time.time(),
            "commit_number": self.quota.commits,
            **dataclasses.asdict(effective),
        }
        self._audit.append(record)
        self._save_named_internal(
            f"commit-{self.quota.commits:04d}",
            {
                "kind": "committed_native_edit",
                "commit_number": self.quota.commits,
                "audit_sha256": effective.audit_sha256,
            },
        )
        return record

    def _revert(self) -> Mapping[str, Any]:
        self.store.revert_staged()
        return {"reverted": "staged"}

    def _restore(self) -> Mapping[str, Any]:
        try:
            self.store.restore_last_commit()
        except NoCommitToRestore:
            # Packed stores deliberately retain only the immediately preceding
            # artifact.  Repeating restore after that one undo is consumed must
            # not abort an otherwise valid editor trajectory.  Do not append a
            # restore audit entry: the active artifact and active commit stack
            # did not change.
            return {
                "restored": "none",
                "no_op": True,
                "reason": "no_commit_to_restore",
            }
        self._audit.append({"time_unix": time.time(), "action": "restore_last_commit"})
        return {"restored": "last_commit"}

    def _save_named_internal(self, name: str, metadata: Mapping[str, Any]) -> Mapping[str, Any] | None:
        saver = getattr(self.store, "save_named_checkpoint", None)
        if not callable(saver):
            return None
        result = saver(name, metadata=metadata)
        return _json_safe(result)

    def _save_named_checkpoint(self, name: str) -> Mapping[str, Any]:
        if getattr(self.store, "has_staged_edit", None) is not False:
            raise RecoverableToolRejection("Commit or revert the staged edit before checkpointing")
        result = self._save_named_internal(
            name,
            {
                "kind": "editor_named_state",
                "probe_round": self.quota.probe_rounds,
                "commit_count": self.quota.commits,
            },
        )
        if result is None:
            raise HarnessError("Tensor store does not support named checkpoints")
        self._audit.append(
            {"time_unix": time.time(), "action": "save_named_checkpoint", "name": name}
        )
        return result

    def _list_named_checkpoints(self) -> Mapping[str, Any]:
        lister = getattr(self.store, "list_named_checkpoints", None)
        if not callable(lister):
            raise HarnessError("Tensor store does not support named checkpoints")
        checkpoints = _json_safe(lister())
        return {"checkpoints": checkpoints, "count": len(checkpoints)}

    def _restore_named_checkpoint(self, name: str) -> Mapping[str, Any]:
        if getattr(self.store, "has_staged_edit", None) is not False:
            raise RecoverableToolRejection("Commit or revert the staged edit before restoration")
        restorer = getattr(self.store, "restore_named_checkpoint", None)
        if not callable(restorer):
            raise HarnessError("Tensor store does not support named checkpoints")
        before = _analysis_store_token(self.store)
        result = _json_safe(restorer(name))
        after = _analysis_store_token(self.store)
        self._audit.append(
            {
                "time_unix": time.time(),
                "action": "restore_named_checkpoint",
                "name": name,
                "before_store_token": before,
                "active_store_token": after,
            }
        )
        return {"restored": name, "active_store_token": after, "store_result": result}

    def _audit_summary(self) -> Mapping[str, Any]:
        audit_digest = hashlib.sha256(
            json.dumps(self._audit, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        unique_by_tensor: dict[str, int] = {}
        for name, _index in self.quota.unique_edited:
            unique_by_tensor[name] = unique_by_tensor.get(name, 0) + 1
        for name, count in self.quota.compact_unique_counts.items():
            unique_by_tensor[name] = unique_by_tensor.get(name, 0) + count
        commit_records = [entry for entry in self._audit if "commit_number" in entry]
        affected_events: dict[str, dict[str, Any]] = {}
        for entry in commit_records:
            tensor = str(entry.get("tensor", ""))
            if not tensor:
                continue
            item = affected_events.setdefault(
                tensor,
                {
                    "requested_logical_change_events": 0,
                    "effective_logical_change_events": 0,
                    "collateral_logical_change_events": 0,
                    "rounding_noop_requests": 0,
                    "changed_codes": 0,
                    "changed_scales": 0,
                    "noop_commit_requests": 0,
                    "affected_rows_event_sum": 0,
                    "affected_columns_event_sum": 0,
                    "affected_row_ranges": [],
                    "affected_column_ranges": [],
                    "affected_native_block_ranges": [],
                },
            )
            for target, source in (
                ("requested_logical_change_events", "requested_count"),
                ("effective_logical_change_events", "effective_count"),
                ("collateral_logical_change_events", "collateral_count"),
                ("rounding_noop_requests", "rounding_noop_count"),
                ("changed_codes", "changed_codes"),
                ("changed_scales", "changed_scales"),
                ("affected_rows_event_sum", "affected_rows"),
                ("affected_columns_event_sum", "affected_columns"),
            ):
                item[target] += int(entry.get(source, 0))
            item["noop_commit_requests"] += int(bool(entry.get("noop_request", False)))
            for target, source in (
                ("affected_row_ranges", "affected_row_ranges"),
                ("affected_column_ranges", "affected_column_ranges"),
            ):
                raw_ranges = entry.get(source, [])
                if isinstance(raw_ranges, Sequence) and not isinstance(
                    raw_ranges, (str, bytes)
                ):
                    item[target].extend(raw_ranges)
            touched = entry.get("touched_blocks", [])
            if isinstance(touched, Sequence) and not isinstance(touched, (str, bytes)):
                item["affected_native_block_ranges"].extend(
                    compact_index_ranges(touched)
                )
        for item in affected_events.values():
            for key in (
                "affected_row_ranges",
                "affected_column_ranges",
                "affected_native_block_ranges",
            ):
                merged = merge_index_ranges(item[key])
                item[key] = [list(value) for value in merged]
                item[key.replace("_ranges", "_unique_count")] = sum(
                    stop - start for start, stop in merged
                )
        cumulative = {
            "requested_logical_changes": sum(
                int(entry.get("requested_count", 0)) for entry in commit_records
            ),
            "effective_logical_change_events": sum(
                int(entry.get("effective_count", 0)) for entry in commit_records
            ),
            "rounding_noop_requests": sum(
                int(entry.get("rounding_noop_count", 0)) for entry in commit_records
            ),
            "collateral_logical_change_events": sum(
                int(entry.get("collateral_count", 0)) for entry in commit_records
            ),
            "changed_codes": sum(int(entry.get("changed_codes", 0)) for entry in commit_records),
            "changed_scales": sum(
                int(entry.get("changed_scales", 0)) for entry in commit_records
            ),
            "noop_commit_requests": sum(
                bool(entry.get("noop_request", False)) for entry in commit_records
            ),
            "affected_tensors": sorted(
                {str(entry["tensor"]) for entry in commit_records if "tensor" in entry}
            ),
            "affected_by_tensor": dict(sorted(affected_events.items())),
        }
        total_unique = self._total_unique_edited()
        retained_reader = getattr(self.store, "retained_edit_summary", None)
        retained = _json_safe(retained_reader()) if callable(retained_reader) else None
        if self._finalized and self._exact_final_retained_delta is None:
            exact_reader = getattr(self.store, "exact_retained_delta_audit", None)
            if callable(exact_reader):
                self._exact_final_retained_delta = _json_safe(exact_reader())
        final_edit_summary = (
            None
            if self._exact_final_retained_delta is None
            else {
                "exact_retained_delta": self._exact_final_retained_delta,
                "cumulative_commit_events": cumulative,
                "unique_requested_logical_weights_across_trajectory": total_unique,
                "unique_requested_by_tensor": dict(sorted(unique_by_tensor.items())),
                "unique_requested_percent_of_eligible_projections": 100.0
                * total_unique
                / self.total_non_embedding_weights,
                "eligible_projection_logical_parameter_denominator": (
                    self.total_non_embedding_weights
                ),
            }
        )
        return {
            "probe_rounds": self.quota.probe_rounds,
            "probe_sequences": self.quota.probe_sequences,
            "analysis_calls": self.quota.analysis_calls,
            "commits": self.quota.commits,
            "effective_logical_edits_conservative": self.quota.effective_edits,
            "unique_requested_logical_weights_across_trajectory": total_unique,
            "unique_requested_logical_weights_by_tensor": dict(
                sorted(unique_by_tensor.items())
            ),
            "unique_requested_percent_of_eligible_projections": 100.0
            * total_unique
            / self.total_non_embedding_weights,
            "eligible_projection_logical_parameter_denominator": (
                self.total_non_embedding_weights
            ),
            "cumulative_edit_summary": cumulative,
            "cumulative_events_on_retained_branch": retained,
            "final_edit_summary": final_edit_summary,
            "active_store_token": _active_store_token(self.store),
            "audit_sha256": audit_digest,
            "committed_edits": self._audit,
        }

    def _finalize_best_observed_state(
        self, decision: str, checkpoint_name: str | None = None
    ) -> Mapping[str, Any]:
        """Atomically expose one keep-or-one-level-restore boundary decision.

        The operation is deliberately a single model tool interaction. Uncommitted
        work can never leak into a checkpoint, and the only committed-state mutation
        permitted after the final probe is one undo of the immediately prior commit.
        """

        if self._finalized:
            raise HarnessError("This probe horizon has already been finalized")
        if self.quota.probe_rounds != self._active_probe_horizon:
            raise HarnessError("Finalization requires the complete active probe horizon")
        if decision not in _FINALIZATION_DECISIONS:
            raise HarnessError("Invalid finalization decision")
        if decision == "restore_named":
            if not isinstance(checkpoint_name, str) or re.fullmatch(
                r"[A-Za-z0-9_.-]{1,64}", checkpoint_name
            ) is None:
                raise HarnessError("Named finalization requires a valid checkpoint name")
        elif checkpoint_name is not None:
            raise HarnessError("Checkpoint name is valid only for restore_named")

        staged = getattr(self.store, "has_staged_edit", None)
        if not isinstance(staged, bool):
            raise HarnessError("Finalization requires explicit staged-edit state")
        self.store.revert_staged()
        if getattr(self.store, "has_staged_edit", None) is not False:
            raise HarnessError("Finalization could not discard the staged edit")

        restore_result = "not_requested"
        reason = None
        if decision == "restore_last_commit":
            pre_restore_token = _active_store_token(self.store)
            try:
                self.store.restore_last_commit()
            except NoCommitToRestore:
                restore_result = "no_commit_to_restore"
                reason = "no_commit_to_restore"
                if _active_store_token(self.store) != pre_restore_token:
                    raise HarnessError("No-op restore changed the active store token") from None
            else:
                restore_result = "restored_last_commit"
        elif decision == "restore_named":
            lister = getattr(self.store, "list_named_checkpoints", None)
            restorer = getattr(self.store, "restore_named_checkpoint", None)
            if not callable(lister) or not callable(restorer):
                raise HarnessError("Tensor store does not support named finalization")
            candidates = [
                item
                for item in lister()
                if isinstance(item, Mapping) and item.get("name") == checkpoint_name
            ]
            if len(candidates) != 1:
                raise HarnessError("Named finalization checkpoint does not exist uniquely")
            candidate_token = candidates[0].get("store_token")
            metadata = candidates[0].get("metadata")
            if (
                not isinstance(candidate_token, str)
                or candidate_token not in self._observed_probe_states
                or not isinstance(metadata, Mapping)
                or not isinstance(metadata.get("probe_round"), int)
                or metadata.get("probe_round")
                not in self._observed_probe_states[candidate_token]
            ):
                raise HarnessError(
                    "Named finalization is restricted to an exact previously probed state"
                )
            restorer(checkpoint_name)
            if _analysis_store_token(self.store) != candidate_token:
                raise HarnessError("Named finalization restored a different content token")
            restore_result = "restored_named_checkpoint"

        active_analysis_token = _analysis_store_token(self.store)
        if (
            decision != "restore_last_commit"
            and active_analysis_token not in self._observed_probe_states
        ):
            raise HarnessError("Final state was not observed by a successful visible probe")

        entry = {
            "time_unix": time.time(),
            "action": FINALIZATION_ACTION,
            "decision": decision,
            "discarded_staged_edit": staged,
            "restore_result": restore_result,
            "reason": reason,
            "active_store_token": _active_store_token(self.store),
        }
        if decision == "restore_named":
            entry["checkpoint_name"] = checkpoint_name
        # Validate before committing the audit record so malformed store evidence
        # cannot create a nominally finalized boundary.
        finalization_restore_applied(entry)
        self._audit.append(entry)
        entry_sha256 = hashlib.sha256(
            json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        exact_reader = getattr(self.store, "exact_retained_delta_audit", None)
        if callable(exact_reader):
            self._exact_final_retained_delta = _json_safe(exact_reader())
        audit_summary = self._audit_summary()
        receipt = {
            "schema_version": 2 if decision == "restore_named" else 1,
            "horizon": self._active_probe_horizon,
            "decision": decision,
            "restore_result": restore_result,
            "reason": reason,
            "active_store_token": entry["active_store_token"],
            "audit_sha256": audit_summary["audit_sha256"],
        }
        if decision == "restore_named":
            receipt["checkpoint_name"] = checkpoint_name
        _validate_finalization_receipt(
            receipt,
            horizon=self._active_probe_horizon,
            store_token=entry["active_store_token"],
            audit_sha256=audit_summary["audit_sha256"],
        )
        self._finalization_receipt = receipt
        self._finalized = True
        return {
            "finalized": True,
            "decision": decision,
            "discarded_staged_edit": staged,
            "restore_result": restore_result,
            "reason": reason,
            "active_store_token": entry["active_store_token"],
            "checkpoint_name": checkpoint_name,
            "finalization_audit_sha256": entry_sha256,
            "finalization_receipt": receipt,
            "final_edit_summary": audit_summary["final_edit_summary"],
            "audit_summary": audit_summary,
        }


def _function_tool(name: str, description: str, parameters: Mapping[str, Any]) -> Mapping[str, Any]:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": parameters,
        "strict": True,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if dataclasses.is_dataclass(value):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise HarnessError("Tool result contained a non-finite value")
    return value


def _active_store_token(store: Any) -> str | None:
    token = getattr(store, "current_version_token", None)
    if token is not None:
        if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{64}", token):
            raise HarnessError("Active store token is not a lowercase SHA-256")
        return token
    evidence = getattr(store, "current_state_evidence", None)
    if callable(evidence):
        payload = evidence()
        token = payload.get("store_token") if isinstance(payload, Mapping) else None
        if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{64}", token):
            raise HarnessError("Active store evidence has no lowercase SHA-256 token")
        return token
    return None


def _require_active_store_token(store: Any) -> str:
    token = _active_store_token(store)
    if token is None:
        raise HarnessError("Active tensor store has no content token")
    return token


def _analysis_store_token(store: Any) -> str:
    token = _active_store_token(store)
    if token is None:
        getter = getattr(store, "analysis_state_token", None)
        token = getter() if callable(getter) else None
    if not isinstance(token, str) or re.fullmatch(r"[0-9a-f]{64}", token) is None:
        raise HarnessError("Analysis tensor store has no content token")
    return token


class NumpyTensorStore:
    """Reference store for BF16 controls and unit tests, not a packed-quant codec."""

    def __init__(self, tensors: Mapping[str, np.ndarray]) -> None:
        self._tensors = {
            name: np.asarray(value, dtype=np.float32).copy() for name, value in tensors.items()
        }
        self._staged: tuple[str, np.ndarray, np.ndarray] | None = None
        self._history: list[tuple[str, np.ndarray, np.ndarray]] = []
        self._named: dict[str, tuple[str, dict[str, np.ndarray], Mapping[str, Any]]] = {}

    @property
    def has_staged_edit(self) -> bool:
        return self._staged is not None

    def descriptors(self) -> Sequence[TensorDescriptor]:
        return [
            TensorDescriptor(
                name=name,
                shape=tuple(value.shape),
                storage_dtype="float32-reference",
                logical_dtype="float32",
                quantization={"kind": "none"},
                editable=True,
            )
            for name, value in self._tensors.items()
        ]

    def read_flat(self, name: str, indices: Sequence[int]) -> np.ndarray:
        return self._tensors[name].reshape(-1)[list(indices)].copy()

    def read_matrix(self, name: str) -> np.ndarray:
        return self._tensors[name].copy()

    def analysis_state_token(self) -> str:
        digest = hashlib.sha256()
        for name in sorted(self._tensors):
            value = np.ascontiguousarray(self._tensors[name], dtype=np.float32)
            digest.update(name.encode("utf-8"))
            digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
            digest.update(value.astype("<f4", copy=False).tobytes())
        return digest.hexdigest()

    def aggregate(self, name: str) -> Mapping[str, Any]:
        value = self._tensors[name]
        return {
            "count": value.size,
            "mean": float(value.mean()),
            "std": float(value.std()),
            "min": float(value.min()),
            "max": float(value.max()),
            "l1": float(np.abs(value).sum()),
            "l2": float(np.linalg.vector_norm(value)),
            "zero_fraction": float(np.mean(value == 0)),
        }

    def stage_sparse_delta(
        self, name: str, indices: Sequence[int], deltas: Sequence[float]
    ) -> Mapping[str, Any]:
        if self._staged is not None:
            raise HarnessError("Commit or revert the existing staged edit first")
        index_array = np.asarray(indices, dtype=np.int64)
        delta_array = np.asarray(deltas, dtype=np.float32)
        self._staged = (name, index_array, delta_array)
        return {"effective_if_committed": len(indices), "native_repack": False}

    def commit(self) -> EffectiveEdit:
        if self._staged is None:
            raise HarnessError("No staged edit to commit")
        name, indices, deltas = self._staged
        flat = self._tensors[name].reshape(-1)
        before = flat[indices].copy()
        flat[indices] += deltas
        after = flat[indices].copy()
        effective = after - before
        requested_l2, requested_effective_l2, cosine = delta_alignment_metrics(
            deltas, effective
        )
        width = self._tensors[name].shape[-1] if self._tensors[name].ndim == 2 else 1
        changed = indices[effective != 0]
        rows = changed // width
        columns = changed % width
        self._history.append((name, indices.copy(), before))
        self._staged = None
        payload = name.encode() + indices.tobytes() + effective.tobytes()
        return EffectiveEdit(
            tensor=name,
            requested_count=len(indices),
            effective_count=int(np.count_nonzero(effective)),
            changed_codes=0,
            changed_scales=0,
            max_abs_requested_delta=float(np.max(np.abs(deltas))),
            max_abs_effective_delta=float(np.max(np.abs(effective))),
            touched_blocks=(),
            audit_sha256=hashlib.sha256(payload).hexdigest(),
            effective_l2=float(np.linalg.vector_norm(effective)),
            collateral_count=0,
            requested_l2=requested_l2,
            requested_effective_l2=requested_effective_l2,
            requested_effective_cosine=cosine,
            rounding_noop_count=int(len(indices) - np.count_nonzero(effective)),
            noop_request=not bool(np.count_nonzero(effective)),
            affected_rows=int(np.unique(rows).size),
            affected_columns=int(np.unique(columns).size),
            affected_row_ranges=compact_index_ranges(rows),
            affected_column_ranges=compact_index_ranges(columns),
        )

    def revert_staged(self) -> None:
        self._staged = None

    def restore_last_commit(self) -> None:
        if not self._history:
            raise NoCommitToRestore("No commit to restore")
        name, indices, before = self._history.pop()
        self._tensors[name].reshape(-1)[indices] = before

    def save_named_checkpoint(
        self, name: str, *, metadata: Mapping[str, Any] | None = None
    ) -> Mapping[str, Any]:
        if not isinstance(name, str) or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name) is None:
            raise HarnessError("Invalid checkpoint name")
        token = self.analysis_state_token()
        snapshot = {key: value.copy() for key, value in self._tensors.items()}
        record = (token, snapshot, dict(metadata or {}))
        if name in self._named:
            prior = self._named[name]
            if prior[0] != token or prior[2] != record[2]:
                raise HarnessError("Refusing to overwrite a named checkpoint")
        else:
            self._named[name] = record
        return {"name": name, "store_token": token, "metadata": record[2]}

    def list_named_checkpoints(self) -> Sequence[Mapping[str, Any]]:
        return [
            {"name": name, "store_token": record[0], "metadata": dict(record[2])}
            for name, record in sorted(self._named.items())
        ]

    def restore_named_checkpoint(self, name: str) -> Mapping[str, Any]:
        if self._staged is not None:
            raise HarnessError("Cannot restore with a staged edit")
        try:
            token, tensors, metadata = self._named[name]
        except KeyError as exc:
            raise HarnessError("Named checkpoint does not exist") from exc
        self._tensors = {key: value.copy() for key, value in tensors.items()}
        self._history.clear()
        if self.analysis_state_token() != token:
            raise HarnessError("Restored reference checkpoint token mismatch")
        return {"name": name, "store_token": token, "metadata": dict(metadata)}
