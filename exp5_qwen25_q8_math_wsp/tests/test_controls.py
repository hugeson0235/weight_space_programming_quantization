import math

import pytest

from wsp_quant.controls import (
    ControlError,
    LogicalEdit,
    matched_random_edits,
    summarize_edits,
    validate_effective_sham_match,
)
from wsp_quant.harness import EffectiveEdit


def test_sham_matches_tensor_blocks_sparsity_and_norm() -> None:
    source = [
        LogicalEdit("a", 0, 0.5, 0),
        LogicalEdit("a", 1, -0.25, 0),
        LogicalEdit("a", 8, 0.1, 1),
    ]
    sham = matched_random_edits(
        source,
        tensor_sizes={"a": 16},
        block_sizes={"a": 8},
        seed=4001,
    )
    assert len(sham.edits) == len(source)
    assert {(item.tensor, item.block_index) for item in sham.edits} == {("a", 0), ("a", 1)}
    assert math.isclose(
        summarize_edits(source)["delta_l2"], summarize_edits(sham.edits)["delta_l2"]
    )


def _effective(l2: float, *, count: int = 2, collateral: int = 1) -> EffectiveEdit:
    return EffectiveEdit(
        tensor="a.q_proj.weight",
        requested_count=1,
        effective_count=count,
        changed_codes=1,
        changed_scales=0,
        max_abs_requested_delta=0.1,
        max_abs_effective_delta=0.1,
        touched_blocks=(3,),
        audit_sha256="a" * 64,
        effective_l2=l2,
        collateral_count=collateral,
    )


def test_effective_sham_gate_uses_post_repack_l2_and_collateral() -> None:
    result = validate_effective_sham_match([_effective(1.0)], [_effective(1.005)])
    assert result["matched"] is True
    with pytest.raises(ControlError, match="L2 mismatch"):
        validate_effective_sham_match([_effective(1.0)], [_effective(1.02)])
    with pytest.raises(ControlError, match="Collateral"):
        validate_effective_sham_match([_effective(1.0)], [_effective(1.0, collateral=0)])
