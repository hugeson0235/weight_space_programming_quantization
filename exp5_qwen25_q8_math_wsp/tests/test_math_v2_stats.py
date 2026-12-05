import pytest

from wsp_quant.math_v2_stats import (
    MathStatsError,
    paired_sign_permutation,
    recovery_ratio,
    summarize_paired_math,
)


def _rows():
    rows = []
    for task, samples in (("gsm8k", 2), ("math500", 4)):
        for item in range(3):
            for sample in range(samples):
                rows.append(
                    {
                        "item_id": f"{task}-{item}",
                        "task": task,
                        "sample_index": sample,
                        "round0": int(item == 0),
                        "round10": int(item <= 1),
                    }
                )
    return rows


def test_summary_is_equal_task_macro_and_paired() -> None:
    result = summarize_paired_math(
        _rows(),
        bf16_scores={"gsm8k": 1.0, "math500": 1.0},
        n_bootstrap=200,
        n_permutations=100,
    )
    assert result["tasks"]["gsm8k"]["round0"] == pytest.approx(1 / 3)
    assert result["tasks"]["gsm8k"]["round10"] == pytest.approx(2 / 3)
    assert result["math_macro"]["absolute_delta"] == pytest.approx(1 / 3)
    assert result["tasks"]["math500"]["sample_flips"]["positive"] == 4


def test_recovery_is_undefined_without_positive_gap() -> None:
    assert recovery_ratio(bf16=0.5, quantized_round0=0.5, round10=0.6) is None
    assert recovery_ratio(bf16=0.4, quantized_round0=0.5, round10=0.6) is None
    assert recovery_ratio(bf16=0.8, quantized_round0=0.6, round10=0.7) == pytest.approx(0.5)


def test_duplicate_or_missing_sample_rejected() -> None:
    rows = _rows()
    rows.pop()
    with pytest.raises(MathStatsError):
        summarize_paired_math(rows, bf16_scores={"gsm8k": 1.0, "math500": 1.0})


def test_permutation_degenerate() -> None:
    result = paired_sign_permutation([0, 0, 0])
    assert result["p_value"] == 1.0
