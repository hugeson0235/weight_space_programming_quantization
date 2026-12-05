"""Deterministic structured logical edits compiled to native sparse deltas."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .harness import TensorDescriptor


_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class StructuredEditError(ValueError):
    """Raised before a malformed structured proposal can reach a native codec."""


@dataclass(frozen=True, slots=True)
class SparseEditProposal:
    proposal_id: str
    kind: str
    tensor: str
    indices: np.ndarray
    deltas: np.ndarray
    store_token: str
    metadata: Mapping[str, Any]

    @property
    def count(self) -> int:
        return int(self.indices.size)


def _array(value: Any, *, dtype: Any, label: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as exc:
        raise StructuredEditError(f"{label} is not a numeric array") from exc
    return result


def _selector(value: Any, size: int, *, label: str) -> np.ndarray:
    values = _array([value] if np.isscalar(value) else value, dtype=np.int64, label=label).reshape(-1)
    if not values.size or np.any(values < 0) or np.any(values >= size):
        raise StructuredEditError(f"{label} is empty or outside logical bounds")
    if np.unique(values).size != values.size:
        raise StructuredEditError(f"{label} must contain unique indices")
    return values


class ProposalRegistry:
    """Content-addressed proposal registry bound to the current model token."""

    def __init__(
        self,
        descriptors: Sequence[TensorDescriptor],
        token_getter: Callable[[], str],
        *,
        max_entries: int,
    ) -> None:
        self._descriptors = {item.name: item for item in descriptors if item.editable}
        self._token_getter = token_getter
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries <= 0:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self._proposals: dict[str, SparseEditProposal] = {}

    def _descriptor(self, name: str) -> TensorDescriptor:
        try:
            descriptor = self._descriptors[name]
        except KeyError as exc:
            raise StructuredEditError("tensor is absent or not editable") from exc
        if len(descriptor.shape) != 2:
            raise StructuredEditError("structured edits require a two-dimensional tensor")
        return descriptor

    def _register(
        self,
        kind: str,
        tensor: str,
        indices: Any,
        deltas: Any,
        metadata: Mapping[str, Any],
    ) -> str:
        descriptor = self._descriptor(tensor)
        raw_indices = _array(indices, dtype=np.int64, label="indices").reshape(-1)
        raw_deltas = _array(deltas, dtype=np.float64, label="deltas").reshape(-1)
        if raw_indices.size != raw_deltas.size or not raw_indices.size:
            raise StructuredEditError("indices and deltas must be nonempty and equal length")
        if np.any(raw_indices < 0) or np.any(raw_indices >= descriptor.size):
            raise StructuredEditError("proposal index is outside logical bounds")
        if not np.all(np.isfinite(raw_deltas)):
            raise StructuredEditError("proposal deltas must be finite")

        # Merge overlaps deterministically, remove exact zero requests, and use
        # flat-index ordering as the stable tie breaker for all proposal kinds.
        order = np.argsort(raw_indices, kind="stable")
        ordered_indices = raw_indices[order]
        ordered_deltas = raw_deltas[order]
        unique, starts = np.unique(ordered_indices, return_index=True)
        merged = np.add.reduceat(ordered_deltas, starts)
        keep = merged != 0.0
        normalized_indices = np.ascontiguousarray(unique[keep], dtype=np.int64)
        normalized_deltas = np.ascontiguousarray(merged[keep], dtype=np.float64)
        if not normalized_indices.size:
            raise StructuredEditError("proposal has no nonzero deltas")
        if normalized_indices.size > self.max_entries:
            raise StructuredEditError(
                f"proposal exceeds sparse-entry cap ({normalized_indices.size} > {self.max_entries})"
            )
        token = self._token_getter()
        if not isinstance(token, str) or _SHA256_RE.fullmatch(token) is None:
            raise StructuredEditError("active store has no valid content token")
        normalized_metadata = {
            "kind": kind,
            "tensor": tensor,
            "shape": list(descriptor.shape),
            "count": int(normalized_indices.size),
            **dict(metadata),
        }
        digest = hashlib.sha256()
        digest.update(token.encode())
        digest.update(json.dumps(normalized_metadata, sort_keys=True, separators=(",", ":")).encode())
        digest.update(normalized_indices.astype("<i8", copy=False).tobytes())
        digest.update(normalized_deltas.astype("<f8", copy=False).tobytes())
        proposal_id = digest.hexdigest()
        proposal = SparseEditProposal(
            proposal_id,
            kind,
            tensor,
            normalized_indices,
            normalized_deltas,
            token,
            normalized_metadata,
        )
        prior = self._proposals.get(proposal_id)
        if prior is not None and (
            prior.store_token != proposal.store_token
            or not np.array_equal(prior.indices, proposal.indices)
            or not np.array_equal(prior.deltas, proposal.deltas)
        ):
            raise StructuredEditError("proposal digest collision")
        self._proposals[proposal_id] = proposal
        return proposal_id

    def get(self, proposal_id: str, *, require_current: bool = True) -> SparseEditProposal:
        if not isinstance(proposal_id, str) or _SHA256_RE.fullmatch(proposal_id) is None:
            raise StructuredEditError("proposal id must be a lowercase SHA-256")
        try:
            proposal = self._proposals[proposal_id]
        except KeyError as exc:
            raise StructuredEditError("proposal is absent from this analysis session") from exc
        if require_current and proposal.store_token != self._token_getter():
            raise StructuredEditError("proposal was compiled against a different model state")
        return proposal

    def sparse(self, tensor: str, indices: Any, deltas: Any) -> str:
        return self._register("sparse", tensor, indices, deltas, {})

    def row(self, tensor: str, rows: Any, deltas: Any) -> str:
        descriptor = self._descriptor(tensor)
        out_features, in_features = descriptor.shape
        selected = _selector(rows, out_features, label="rows")
        raw = _array(deltas, dtype=np.float64, label="row deltas")
        try:
            expanded = np.broadcast_to(raw, (selected.size, in_features))
        except ValueError as exc:
            raise StructuredEditError(
                "row deltas must be scalar, one row, or one row per selected output"
            ) from exc
        indices = selected[:, None] * in_features + np.arange(in_features)[None, :]
        return self._register(
            "row",
            tensor,
            indices.reshape(-1),
            expanded.reshape(-1),
            {"rows": selected.tolist()},
        )

    def column(self, tensor: str, columns: Any, deltas: Any) -> str:
        descriptor = self._descriptor(tensor)
        out_features, in_features = descriptor.shape
        selected = _selector(columns, in_features, label="columns")
        raw = _array(deltas, dtype=np.float64, label="column deltas")
        if raw.ndim == 1 and raw.size == out_features:
            raw = raw.reshape(out_features, 1)
        try:
            expanded = np.broadcast_to(raw, (out_features, selected.size))
        except ValueError as exc:
            raise StructuredEditError(
                "column deltas must be scalar, one column, or one value per output/column"
            ) from exc
        indices = np.arange(out_features)[:, None] * in_features + selected[None, :]
        return self._register(
            "column",
            tensor,
            indices.reshape(-1),
            expanded.reshape(-1),
            {"columns": selected.tolist()},
        )

    def block(
        self,
        tensor: str,
        row_start: int,
        row_stop: int,
        column_start: int,
        column_stop: int,
        deltas: Any,
    ) -> str:
        descriptor = self._descriptor(tensor)
        out_features, in_features = descriptor.shape
        bounds = (row_start, row_stop, column_start, column_stop)
        if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in bounds):
            raise StructuredEditError("block bounds must be integers")
        if not 0 <= row_start < row_stop <= out_features or not 0 <= column_start < column_stop <= in_features:
            raise StructuredEditError("block bounds are empty or outside logical shape")
        rows = np.arange(row_start, row_stop, dtype=np.int64)
        columns = np.arange(column_start, column_stop, dtype=np.int64)
        raw = _array(deltas, dtype=np.float64, label="block deltas")
        try:
            expanded = np.broadcast_to(raw, (rows.size, columns.size))
        except ValueError as exc:
            raise StructuredEditError("block deltas do not broadcast to the selected block") from exc
        indices = rows[:, None] * in_features + columns[None, :]
        return self._register(
            "block",
            tensor,
            indices.reshape(-1),
            expanded.reshape(-1),
            {
                "row_range": [int(row_start), int(row_stop)],
                "column_range": [int(column_start), int(column_stop)],
            },
        )

    def rank_one(
        self,
        tensor: str,
        left: Any,
        right: Any,
        *,
        scale: float = 1.0,
        top_k: int | None = None,
        threshold: float | None = None,
        direction: bool = False,
    ) -> str:
        descriptor = self._descriptor(tensor)
        out_features, in_features = descriptor.shape
        left_array = _array(left, dtype=np.float64, label="left direction").reshape(-1)
        right_array = _array(right, dtype=np.float64, label="right direction").reshape(-1)
        if left_array.size != out_features or right_array.size != in_features:
            raise StructuredEditError("rank-one factors must match tensor rows and columns")
        if not np.all(np.isfinite(left_array)) or not np.all(np.isfinite(right_array)):
            raise StructuredEditError("rank-one factors must be finite")
        if isinstance(scale, bool) or not isinstance(scale, (int, float, np.number)):
            raise StructuredEditError("rank-one scale must be finite")
        scale_value = float(scale)
        if not math.isfinite(scale_value):
            raise StructuredEditError("rank-one scale must be finite")
        if direction:
            scale_value = -abs(scale_value)
        dense = scale_value * np.multiply.outer(left_array, right_array)
        flat = dense.reshape(-1)
        candidates = np.arange(flat.size, dtype=np.int64)
        if threshold is not None:
            threshold_value = float(threshold)
            if not math.isfinite(threshold_value) or threshold_value < 0:
                raise StructuredEditError("rank-one threshold must be finite and non-negative")
            keep = np.abs(flat) >= threshold_value
            candidates = candidates[keep]
            flat = flat[keep]
        if top_k is not None:
            if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or top_k <= 0:
                raise StructuredEditError("top_k must be a positive integer")
            if top_k < flat.size:
                # lexsort makes equal-magnitude ties deterministic by flat index.
                order = np.lexsort((candidates, -np.abs(flat)))[: int(top_k)]
                candidates = candidates[order]
                flat = flat[order]
        kind = "direction" if direction else "rank_one"
        return self._register(
            kind,
            tensor,
            candidates,
            flat,
            {
                "scale": scale_value,
                "top_k": None if top_k is None else int(top_k),
                "threshold": None if threshold is None else float(threshold),
                "left_sha256": hashlib.sha256(left_array.astype("<f8").tobytes()).hexdigest(),
                "right_sha256": hashlib.sha256(right_array.astype("<f8").tobytes()).hexdigest(),
            },
        )

    def direction(
        self,
        tensor: str,
        left: Any,
        right: Any,
        *,
        scale: float = 1.0,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> str:
        return self.rank_one(
            tensor,
            left,
            right,
            scale=scale,
            top_k=top_k,
            threshold=threshold,
            direction=True,
        )
