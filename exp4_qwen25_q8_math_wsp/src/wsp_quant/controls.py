"""Preregistered sham and transfer-control construction."""

from __future__ import annotations

import dataclasses
import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence

from .harness import EffectiveEdit


class ControlError(ValueError):
    """Raised when a requested matched control cannot be constructed."""


@dataclasses.dataclass(frozen=True, slots=True)
class LogicalEdit:
    tensor: str
    flat_index: int
    delta: float
    block_index: int

    def __post_init__(self) -> None:
        if not self.tensor:
            raise ControlError("tensor must be nonempty")
        if self.flat_index < 0 or self.block_index < 0:
            raise ControlError("edit indices must be nonnegative")
        if not math.isfinite(self.delta):
            raise ControlError("edit delta must be finite")


@dataclasses.dataclass(frozen=True, slots=True)
class ControlManifest:
    kind: str
    seed: int | None
    source_patch_sha256: str | None
    edits: tuple[LogicalEdit, ...]
    metadata: Mapping[str, object]


CONTROL_ARMS = (
    "float_untouched",
    "float_wsp",
    "quant_untouched",
    "quant_noop_roundtrip",
    "quant_direct_wsp",
    "matched_random_edit",
    "float_wsp_then_quantize",
)


def matched_random_edits(
    source: Sequence[LogicalEdit],
    *,
    tensor_sizes: Mapping[str, int],
    block_sizes: Mapping[str, int],
    seed: int,
    source_patch_sha256: str | None = None,
) -> ControlManifest:
    """Match tensor, touched-block, count, and delta-norm distributions exactly."""

    if not source:
        raise ControlError("A sham edit requires a nonempty source patch")
    grouped: dict[tuple[str, int], list[LogicalEdit]] = defaultdict(list)
    for edit in source:
        if edit.tensor not in tensor_sizes or edit.tensor not in block_sizes:
            raise ControlError(f"Missing tensor/block metadata for {edit.tensor}")
        block_size = block_sizes[edit.tensor]
        if block_size <= 0:
            raise ControlError("block sizes must be positive")
        if edit.flat_index >= tensor_sizes[edit.tensor]:
            raise ControlError("source edit lies outside its tensor")
        if edit.flat_index // block_size != edit.block_index:
            raise ControlError("source block_index does not match flat_index")
        grouped[(edit.tensor, edit.block_index)].append(edit)

    rng = random.Random(seed)
    sham: list[LogicalEdit] = []
    for (tensor, block_index), edits in sorted(grouped.items()):
        block_size = block_sizes[tensor]
        start = block_index * block_size
        end = min(start + block_size, tensor_sizes[tensor])
        candidates = list(range(start, end))
        source_indices = {item.flat_index for item in edits}
        preferred = [index for index in candidates if index not in source_indices]
        pool = preferred if len(preferred) >= len(edits) else candidates
        if len(pool) < len(edits):
            raise ControlError("Touched block cannot fit a sparsity-matched sham")
        chosen = rng.sample(pool, len(edits))
        magnitudes = [abs(item.delta) for item in edits]
        rng.shuffle(magnitudes)
        signs = [1.0 if rng.getrandbits(1) else -1.0 for _ in edits]
        for flat_index, magnitude, sign in zip(chosen, magnitudes, signs, strict=True):
            sham.append(
                LogicalEdit(
                    tensor=tensor,
                    flat_index=flat_index,
                    delta=magnitude * sign,
                    block_index=block_index,
                )
            )

    source_l2 = math.sqrt(sum(item.delta * item.delta for item in source))
    sham_l2 = math.sqrt(sum(item.delta * item.delta for item in sham))
    if not math.isclose(source_l2, sham_l2, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError("Sham construction failed the exact delta-norm match")
    return ControlManifest(
        kind="matched_random_edit",
        seed=seed,
        source_patch_sha256=source_patch_sha256,
        edits=tuple(sham),
        metadata={
            "logical_sparsity": len(sham),
            "tensors": len({item.tensor for item in sham}),
            "touched_blocks": len({(item.tensor, item.block_index) for item in sham}),
            "delta_l2": sham_l2,
        },
    )


def noop_control(*, source_sha256: str, artifact_bytes: int) -> ControlManifest:
    if len(source_sha256) != 64:
        raise ControlError("source_sha256 must be a SHA-256 hex digest")
    if artifact_bytes <= 0:
        raise ControlError("artifact_bytes must be positive")
    return ControlManifest(
        kind="quant_noop_roundtrip",
        seed=None,
        source_patch_sha256=source_sha256,
        edits=(),
        metadata={"expected_sha256": source_sha256, "expected_bytes": artifact_bytes},
    )


def summarize_edits(edits: Sequence[LogicalEdit]) -> Mapping[str, float | int]:
    return {
        "logical_sparsity": len(edits),
        "tensors": len({item.tensor for item in edits}),
        "touched_blocks": len({(item.tensor, item.block_index) for item in edits}),
        "delta_l1": sum(abs(item.delta) for item in edits),
        "delta_l2": math.sqrt(sum(item.delta * item.delta for item in edits)),
        "delta_max_abs": max((abs(item.delta) for item in edits), default=0.0),
    }


def validate_effective_sham_match(
    source: Sequence[EffectiveEdit],
    sham: Sequence[EffectiveEdit],
    *,
    l2_relative_tolerance: float = 0.01,
) -> Mapping[str, object]:
    """Hard gate a sham using actual post-repack changes, not requested deltas.

    The control must match effective logical sparsity and touched native blocks
    per tensor.  Total post-repack L2 may differ only by the preregistered small
    tolerance; callers must discard and regenerate a sham when this gate fails.
    """

    if not source or not sham:
        raise ControlError("Effective sham validation requires nonempty edit audits")
    if (
        not math.isfinite(l2_relative_tolerance)
        or l2_relative_tolerance < 0
        or l2_relative_tolerance > 0.1
    ):
        raise ControlError("l2_relative_tolerance must be in [0, 0.1]")

    def aggregate(values: Sequence[EffectiveEdit]) -> dict[str, dict[str, object]]:
        result: dict[str, dict[str, object]] = {}
        for item in values:
            bucket = result.setdefault(
                item.tensor,
                {
                    "effective_count": 0,
                    "collateral_count": 0,
                    "effective_l2_squared": 0.0,
                    "touched_blocks": set(),
                },
            )
            bucket["effective_count"] = int(bucket["effective_count"]) + item.effective_count
            bucket["collateral_count"] = int(bucket["collateral_count"]) + item.collateral_count
            bucket["effective_l2_squared"] = (
                float(bucket["effective_l2_squared"]) + item.effective_l2**2
            )
            touched = bucket["touched_blocks"]
            assert isinstance(touched, set)
            touched.update(item.touched_blocks)
        return result

    source_by_tensor = aggregate(source)
    sham_by_tensor = aggregate(sham)
    if set(source_by_tensor) != set(sham_by_tensor):
        raise ControlError("Sham does not match the source tensor set")
    for tensor in source_by_tensor:
        left = source_by_tensor[tensor]
        right = sham_by_tensor[tensor]
        if left["effective_count"] != right["effective_count"]:
            raise ControlError(f"Effective sparsity mismatch for {tensor}")
        if left["collateral_count"] != right["collateral_count"]:
            raise ControlError(f"Collateral-change mismatch for {tensor}")
        if len(left["touched_blocks"]) != len(right["touched_blocks"]):
            raise ControlError(f"Touched-block mismatch for {tensor}")

    source_l2 = math.sqrt(
        sum(float(item["effective_l2_squared"]) for item in source_by_tensor.values())
    )
    sham_l2 = math.sqrt(
        sum(float(item["effective_l2_squared"]) for item in sham_by_tensor.values())
    )
    absolute_tolerance = max(1e-12, source_l2 * l2_relative_tolerance)
    if not math.isclose(source_l2, sham_l2, rel_tol=0.0, abs_tol=absolute_tolerance):
        raise ControlError(f"Post-repack L2 mismatch: source={source_l2}, sham={sham_l2}")
    return {
        "matched": True,
        "tensors": len(source_by_tensor),
        "effective_count": sum(int(item["effective_count"]) for item in source_by_tensor.values()),
        "collateral_count": sum(
            int(item["collateral_count"]) for item in source_by_tensor.values()
        ),
        "touched_blocks": sum(len(item["touched_blocks"]) for item in source_by_tensor.values()),
        "source_effective_l2": source_l2,
        "sham_effective_l2": sham_l2,
        "l2_relative_tolerance": l2_relative_tolerance,
    }
