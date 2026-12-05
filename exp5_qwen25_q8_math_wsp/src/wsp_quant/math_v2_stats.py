"""Paired statistics for the one-replicate GSM8K/MATH-500 experiment."""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any

import numpy as np

from .stats import exact_mcnemar


class MathStatsError(ValueError):
    """Formal paired rows are incomplete or not aligned."""


@dataclasses.dataclass(frozen=True, slots=True)
class PairedMathSample:
    item_id: str
    task: str
    sample_index: int
    round0: int
    round10: int

    def __post_init__(self) -> None:
        if not self.item_id or self.task not in {"gsm8k", "math500"}:
            raise MathStatsError("invalid paired math identity")
        if isinstance(self.sample_index, bool) or self.sample_index < 0:
            raise MathStatsError("sample_index must be non-negative")
        if self.round0 not in {0, 1} or self.round10 not in {0, 1}:
            raise MathStatsError("paired correctness values must be binary")


def _coerce(value: PairedMathSample | Mapping[str, Any]) -> PairedMathSample:
    if isinstance(value, PairedMathSample):
        return value
    return PairedMathSample(
        item_id=str(value["item_id"]),
        task=str(value["task"]),
        sample_index=int(value["sample_index"]),
        round0=int(value["round0"]),
        round10=int(value["round10"]),
    )


def _validated_rows(
    rows: Sequence[PairedMathSample | Mapping[str, Any]],
) -> tuple[PairedMathSample, ...]:
    result = tuple(_coerce(value) for value in rows)
    if not result:
        raise MathStatsError("at least one paired sample is required")
    keys = [(row.task, row.item_id, row.sample_index) for row in result]
    if len(keys) != len(set(keys)):
        raise MathStatsError("paired sample keys must be unique")
    expected_samples = {"gsm8k": 2, "math500": 4}
    grouped: dict[tuple[str, str], set[int]] = defaultdict(set)
    for row in result:
        grouped[(row.task, row.item_id)].add(row.sample_index)
    for (task, _), indices in grouped.items():
        if indices != set(range(expected_samples[task])):
            raise MathStatsError(f"{task} item does not have its preregistered samples")
    return result


def _item_differences(rows: Sequence[PairedMathSample], task: str) -> np.ndarray:
    grouped: dict[str, list[PairedMathSample]] = defaultdict(list)
    for row in rows:
        if row.task == task:
            grouped[row.item_id].append(row)
    if not grouped:
        raise MathStatsError(f"no rows for {task}")
    return np.asarray(
        [
            fmean(sample.round10 for sample in values) - fmean(sample.round0 for sample in values)
            for _, values in sorted(grouped.items())
        ],
        dtype=np.float64,
    )


def paired_item_bootstrap(
    differences: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 20261129,
) -> Mapping[str, Any]:
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise MathStatsError("bootstrap differences must be a finite non-empty vector")
    if n_resamples <= 0 or not 0 < confidence < 1:
        raise MathStatsError("invalid bootstrap options")
    rng = np.random.default_rng(seed)
    means: list[np.ndarray] = []
    for start in range(0, n_resamples, 512):
        count = min(512, n_resamples - start)
        indices = rng.integers(0, values.size, size=(count, values.size))
        means.append(values[indices].mean(axis=1))
    samples = np.concatenate(means)
    alpha = (1 - confidence) / 2
    return {
        "estimate": float(values.mean()),
        "lower": float(np.quantile(samples, alpha)),
        "upper": float(np.quantile(samples, 1 - alpha)),
        "standard_error": float(samples.std(ddof=1)),
        "confidence": confidence,
        "n_resamples": n_resamples,
        "unit": "benchmark_item_with_all_samples_retained",
        "seed": seed,
    }


def paired_sign_permutation(
    differences: Sequence[float],
    *,
    n_permutations: int = 100_000,
    seed: int = 20261129,
) -> Mapping[str, Any]:
    """Two-sided paired randomization test on item-level score differences."""

    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise MathStatsError("permutation differences must be finite and non-empty")
    observed = abs(float(values.mean()))
    nonzero = values[values != 0]
    if nonzero.size == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "exact_degenerate",
            "n_permutations": 1,
            "seed": seed,
        }
    if nonzero.size <= 20:
        count = 1 << int(nonzero.size)
        exceed = 0
        for mask in range(count):
            signs = np.fromiter(
                (1.0 if mask & (1 << index) else -1.0 for index in range(nonzero.size)),
                dtype=np.float64,
                count=nonzero.size,
            )
            statistic = abs(float(np.sum(nonzero * signs) / values.size))
            exceed += int(statistic >= observed - 1e-15)
        return {
            "statistic": float(values.mean()),
            "p_value": exceed / count,
            "method": "exact_sign_permutation",
            "n_permutations": count,
            "seed": None,
        }
    if n_permutations <= 0:
        raise MathStatsError("n_permutations must be positive")
    rng = np.random.default_rng(seed)
    exceed = 0
    completed = 0
    for start in range(0, n_permutations, 2048):
        count = min(2048, n_permutations - start)
        signs = rng.integers(0, 2, size=(count, nonzero.size), dtype=np.int8) * 2 - 1
        statistics = np.abs((signs * nonzero).sum(axis=1) / values.size)
        exceed += int(np.count_nonzero(statistics >= observed - 1e-15))
        completed += count
    # Phipson-Smyth correction prevents a Monte Carlo p-value of zero.
    return {
        "statistic": float(values.mean()),
        "p_value": (exceed + 1) / (completed + 1),
        "method": "monte_carlo_sign_permutation",
        "n_permutations": completed,
        "seed": seed,
    }


def recovery_ratio(*, bf16: float, quantized_round0: float, round10: float) -> float | None:
    values = (bf16, quantized_round0, round10)
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise MathStatsError("recovery scores must lie in [0, 1]")
    gap = bf16 - quantized_round0
    if gap <= 0:
        return None
    return (round10 - quantized_round0) / gap


def summarize_paired_math(
    rows: Sequence[PairedMathSample | Mapping[str, Any]],
    *,
    bf16_scores: Mapping[str, float],
    n_bootstrap: int = 10_000,
    n_permutations: int = 100_000,
    seed: int = 20261129,
) -> Mapping[str, Any]:
    """Return all preregistered paired outcomes for one quantized condition."""

    paired = _validated_rows(rows)
    if set(bf16_scores) != {"gsm8k", "math500"}:
        raise MathStatsError("BF16 reference scores must contain both math tasks")
    task_results: dict[str, Any] = {}
    macro_round0: list[float] = []
    macro_round10: list[float] = []
    macro_bf16: list[float] = []
    for task_index, task in enumerate(("gsm8k", "math500")):
        selected = [row for row in paired if row.task == task]
        before = [row.round0 for row in selected]
        after = [row.round10 for row in selected]
        round0 = fmean(before)
        round10 = fmean(after)
        differences = _item_differences(paired, task)
        mcnemar = exact_mcnemar(before, after)
        positive_items = int(np.count_nonzero(differences > 0))
        negative_items = int(np.count_nonzero(differences < 0))
        task_results[task] = {
            "items": int(differences.size),
            "samples": len(selected),
            "round0": round0,
            "round10": round10,
            "absolute_delta": round10 - round0,
            "bf16": float(bf16_scores[task]),
            "bf16_minus_round0_gap": float(bf16_scores[task]) - round0,
            "recovery": recovery_ratio(
                bf16=float(bf16_scores[task]),
                quantized_round0=round0,
                round10=round10,
            ),
            "sample_flips": {
                "positive": mcnemar.treated_only,
                "negative": mcnemar.untreated_only,
                "unchanged": len(selected) - mcnemar.discordant,
            },
            "item_score_flips": {
                "positive": positive_items,
                "negative": negative_items,
                "unchanged": int(differences.size) - positive_items - negative_items,
            },
            "confidence_interval": paired_item_bootstrap(
                differences,
                n_resamples=n_bootstrap,
                seed=seed + task_index,
            ),
            "mcnemar": mcnemar.to_dict(),
            "paired_permutation": paired_sign_permutation(
                differences,
                n_permutations=n_permutations,
                seed=seed + 100 + task_index,
            ),
        }
        macro_round0.append(round0)
        macro_round10.append(round10)
        macro_bf16.append(float(bf16_scores[task]))

    # Macro uncertainty resamples each benchmark independently, then averages
    # the two task effects so the larger GSM8K set does not dominate.
    gsm = _item_differences(paired, "gsm8k")
    math500 = _item_differences(paired, "math500")
    rng = np.random.default_rng(seed + 200)
    macro_samples: list[np.ndarray] = []
    for start in range(0, n_bootstrap, 512):
        count = min(512, n_bootstrap - start)
        gsm_indices = rng.integers(0, gsm.size, size=(count, gsm.size))
        math_indices = rng.integers(0, math500.size, size=(count, math500.size))
        macro_samples.append(
            (gsm[gsm_indices].mean(axis=1) + math500[math_indices].mean(axis=1)) / 2
        )
    macro_distribution = np.concatenate(macro_samples)
    macro0 = fmean(macro_round0)
    macro10 = fmean(macro_round10)
    macro_bf = fmean(macro_bf16)
    macro_gap = macro_bf - macro0
    return {
        "schema_version": 1,
        "estimand": "sample_accuracy_with_equal_task_macro",
        "tasks": task_results,
        "math_macro": {
            "round0": macro0,
            "round10": macro10,
            "absolute_delta": macro10 - macro0,
            "bf16": macro_bf,
            "bf16_minus_round0_gap": macro_gap,
            "recovery": None if macro_gap <= 0 else (macro10 - macro0) / macro_gap,
            "confidence_interval": {
                "estimate": macro10 - macro0,
                "lower": float(np.quantile(macro_distribution, 0.025)),
                "upper": float(np.quantile(macro_distribution, 0.975)),
                "standard_error": float(macro_distribution.std(ddof=1)),
                "confidence": 0.95,
                "n_resamples": n_bootstrap,
                "unit": "task_stratified_benchmark_item",
                "seed": seed + 200,
            },
        },
        "interpretation_rule": (
            "one-replicate exploratory; do not claim an established gain unless paired "
            "uncertainty and significance support it"
        ),
    }


__all__ = [
    "MathStatsError",
    "PairedMathSample",
    "paired_item_bootstrap",
    "paired_sign_permutation",
    "recovery_ratio",
    "summarize_paired_math",
]
