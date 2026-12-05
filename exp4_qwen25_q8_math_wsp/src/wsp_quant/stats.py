"""Statistical utilities for paired weight-space-programming evaluations.

The functions in this module deliberately operate on per-item paired outcomes.
That keeps comparisons efficient and, more importantly, prevents accidentally
treating model runs on the same benchmark item as independent observations.
NumPy and SciPy are optional accelerators; the standard-library fallbacks retain
the same public behavior.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from fractions import Fraction
from statistics import fmean, stdev
from typing import Iterable, Mapping, Sequence

try:  # pragma: no cover - availability is environment-dependent.
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

try:  # pragma: no cover - availability is environment-dependent.
    from scipy.stats import binomtest as _scipy_binomtest
except ImportError:  # pragma: no cover
    _scipy_binomtest = None


RECOVERY_LOSS_THRESHOLD = 0.02
"""Minimum untreated loss needed before a recovery ratio is meaningful."""

NONINFERIORITY_MARGINS = {
    ("gsm8k", "flexible_exact_match"): 0.02,
    ("ifeval", "prompt_strict"): 0.04,
}


@dataclass(frozen=True, slots=True)
class PairedItemResult:
    """Scores for one benchmark item under all relevant conditions.

    Scores may be binary correctness indicators or fractional scores in [0, 1].
    ``reference`` is the unquantized model, ``untreated`` the quantized model,
    ``treated`` the post-quantization WSP model, and ``reference_treated`` the
    optional unquantized+WSP control used for difference-in-differences.
    ``noop_roundtrip``, ``matched_random``, and ``float_wsp_then_quantize``
    carry the three attribution controls materialized for each selected format.
    ``cluster_id`` identifies an IFEval prompt when rows represent instructions.
    """

    item_id: str
    format_id: str
    task: str
    reference: float
    untreated: float
    treated: float
    reference_treated: float | None = None
    noop_roundtrip: float | None = None
    matched_random: float | None = None
    float_wsp_then_quantize: float | None = None
    cluster_id: str | None = None
    engine_reference: float | None = None
    dataset_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if not self.item_id:
            raise ValueError("item_id must be non-empty")
        if not self.format_id:
            raise ValueError("format_id must be non-empty")
        if not self.task:
            raise ValueError("task must be non-empty")
        for name in ("reference", "untreated", "treated"):
            _validate_score(getattr(self, name), name)
        if self.reference_treated is not None:
            _validate_score(self.reference_treated, "reference_treated")
        if self.noop_roundtrip is not None:
            _validate_score(self.noop_roundtrip, "noop_roundtrip")
        if self.matched_random is not None:
            _validate_score(self.matched_random, "matched_random")
        if self.float_wsp_then_quantize is not None:
            _validate_score(self.float_wsp_then_quantize, "float_wsp_then_quantize")
        if self.engine_reference is not None:
            _validate_score(self.engine_reference, "engine_reference")
        if self.dataset_fingerprint is not None and (
            len(self.dataset_fingerprint) != 64
            or any(char not in "0123456789abcdef" for char in self.dataset_fingerprint)
        ):
            raise ValueError("dataset_fingerprint must be a lowercase SHA-256")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "PairedItemResult":
        return cls(
            item_id=str(value["item_id"]),
            format_id=str(value["format_id"]),
            task=str(value["task"]),
            reference=float(value["reference"]),
            untreated=float(value["untreated"]),
            treated=float(value["treated"]),
            reference_treated=(
                None
                if value.get("reference_treated") is None
                else float(value["reference_treated"])
            ),
            noop_roundtrip=(
                None if value.get("noop_roundtrip") is None else float(value["noop_roundtrip"])
            ),
            matched_random=(
                None if value.get("matched_random") is None else float(value["matched_random"])
            ),
            float_wsp_then_quantize=(
                None
                if value.get("float_wsp_then_quantize") is None
                else float(value["float_wsp_then_quantize"])
            ),
            cluster_id=(None if value.get("cluster_id") is None else str(value["cluster_id"])),
            engine_reference=(
                None if value.get("engine_reference") is None else float(value["engine_reference"])
            ),
            dataset_fingerprint=(
                None
                if value.get("dataset_fingerprint") is None
                else str(value["dataset_fingerprint"])
            ),
        )


@dataclass(frozen=True, slots=True)
class RecoveryEstimands:
    """Point estimates for quantization damage and WSP recovery.

    ``D`` = reference - untreated (quantization degradation)
    ``G`` = treated - untreated (WSP gain)
    ``R`` = G / D, reported only when D >= ``loss_threshold``
    ``E`` = treated - reference (exceedance over original performance)
    ``difference_in_differences`` = G - (reference_treated - reference)
    """

    n_items: int
    D: float
    G: float
    R: float | None
    E: float
    difference_in_differences: float | None
    loss_threshold: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    estimate: float
    lower: float
    upper: float
    standard_error: float
    confidence: float
    n_resamples: int
    seed: int | None
    clustered: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class McNemarResult:
    n_items: int
    untreated_only: int
    treated_only: int
    discordant: int
    effect: float
    p_value: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class NonInferiorityResult:
    task: str
    metric: str
    n_items: int
    difference: float
    margin: float
    lower: float
    upper: float
    confidence: float
    noninferior: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def recovery_estimands(
    records: Iterable[PairedItemResult | Mapping[str, object]],
    *,
    loss_threshold: float = RECOVERY_LOSS_THRESHOLD,
) -> RecoveryEstimands:
    """Calculate D/G/R/E and an optional difference-in-differences estimate."""

    rows = [_coerce_record(record) for record in records]
    if not rows:
        raise ValueError("at least one paired result is required")
    if loss_threshold < 0:
        raise ValueError("loss_threshold must be non-negative")

    # GGUF rows can carry an engine-matched FP16 reference.  It is used only for
    # attribution of quantization damage; exceedance remains relative to the
    # user's original BF16 model.
    engine_controls = [row.engine_reference is not None for row in rows]
    if any(engine_controls) and not all(engine_controls):
        raise ValueError("engine_reference must be supplied for every row or for no rows")
    degradation = fmean(
        (float(row.engine_reference) if row.engine_reference is not None else row.reference)
        - row.untreated
        for row in rows
    )
    gain = fmean(row.treated - row.untreated for row in rows)
    exceedance = fmean(row.treated - row.reference for row in rows)
    clears_loss_floor = degradation > loss_threshold or math.isclose(
        degradation, loss_threshold, rel_tol=0.0, abs_tol=1e-12
    )
    ratio = gain / degradation if clears_loss_floor else None

    controls_present = [row.reference_treated is not None for row in rows]
    if any(controls_present) and not all(controls_present):
        raise ValueError("reference_treated must be supplied for every row or for no rows")
    did = None
    if all(controls_present):
        did = fmean(
            (row.treated - row.untreated) - (float(row.reference_treated) - row.reference)
            for row in rows
        )

    return RecoveryEstimands(
        n_items=len(rows),
        D=degradation,
        G=gain,
        R=ratio,
        E=exceedance,
        difference_in_differences=did,
        loss_threshold=loss_threshold,
    )


def difference_in_differences(
    untreated: Sequence[float],
    treated: Sequence[float],
    reference: Sequence[float],
    reference_treated: Sequence[float],
) -> float:
    """Return paired (treated - untreated) - (reference_treated - reference)."""

    before, after = _validate_pair(untreated, treated)
    control_before, control_after = _validate_pair(reference, reference_treated)
    if len(before) != len(control_before):
        raise ValueError("all four condition vectors must have equal length")
    return fmean(
        (b_after - b_before) - (c_after - c_before)
        for b_before, b_after, c_before, c_after in zip(
            before, after, control_before, control_after
        )
    )


def paired_bootstrap(
    untreated: Sequence[float],
    treated: Sequence[float],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int | None = 0,
) -> BootstrapResult:
    """Percentile bootstrap CI for the paired mean ``treated - untreated``."""

    before, after = _validate_pair(untreated, treated)
    _validate_bootstrap_options(n_resamples, confidence)
    differences = [right - left for left, right in zip(before, after)]
    estimate = fmean(differences)

    if _np is not None:
        samples = _numpy_bootstrap_means(differences, n_resamples, seed)
    else:  # pragma: no cover - exercised only in minimal Python environments.
        rng = random.Random(seed)
        count = len(differences)
        samples = [
            fmean(differences[rng.randrange(count)] for _ in range(count))
            for _ in range(n_resamples)
        ]

    lower, upper = _percentile_interval(samples, confidence)
    standard_error = stdev(samples) if len(samples) > 1 else 0.0
    return BootstrapResult(
        estimate=estimate,
        lower=lower,
        upper=upper,
        standard_error=standard_error,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
        clustered=False,
    )


def prompt_cluster_bootstrap(
    untreated: Sequence[float],
    treated: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int | None = 0,
) -> BootstrapResult:
    """Bootstrap prompts while retaining all instruction rows within a prompt."""

    before, after = _validate_pair(untreated, treated)
    if len(cluster_ids) != len(before):
        raise ValueError("cluster_ids must have one entry per paired outcome")
    if any(cluster is None or str(cluster) == "" for cluster in cluster_ids):
        raise ValueError("cluster_ids must be non-empty")
    _validate_bootstrap_options(n_resamples, confidence)

    groups: dict[str, list[float]] = {}
    for left, right, cluster in zip(before, after, cluster_ids):
        groups.setdefault(str(cluster), []).append(right - left)
    cluster_values = list(groups.values())
    cluster_count = len(cluster_values)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        item_count = 0
        for _ in range(cluster_count):
            values = cluster_values[rng.randrange(cluster_count)]
            total += sum(values)
            item_count += len(values)
        samples.append(total / item_count)

    differences = [right - left for left, right in zip(before, after)]
    lower, upper = _percentile_interval(samples, confidence)
    return BootstrapResult(
        estimate=fmean(differences),
        lower=lower,
        upper=upper,
        standard_error=stdev(samples) if len(samples) > 1 else 0.0,
        confidence=confidence,
        n_resamples=n_resamples,
        seed=seed,
        clustered=True,
    )


def exact_mcnemar(
    untreated: Sequence[bool | int | float],
    treated: Sequence[bool | int | float],
    *,
    alternative: str = "two-sided",
) -> McNemarResult:
    """Exact McNemar/binomial test for paired binary outcomes.

    ``alternative='greater'`` tests whether the right/``treated`` condition has
    more discordant wins than the left condition.  It is used for directional
    degradation, repair, and superiority claims.
    """

    if alternative not in {"two-sided", "greater", "less"}:
        raise ValueError("alternative must be two-sided, greater, or less")

    before, after = _validate_pair(untreated, treated)
    binary_before = [_as_binary(value) for value in before]
    binary_after = [_as_binary(value) for value in after]
    untreated_only = sum(
        left == 1 and right == 0 for left, right in zip(binary_before, binary_after)
    )
    treated_only = sum(left == 0 and right == 1 for left, right in zip(binary_before, binary_after))
    discordant = untreated_only + treated_only
    if discordant == 0:
        p_value = 1.0
    elif _scipy_binomtest is not None:
        successes = treated_only
        p_value = float(
            _scipy_binomtest(
                successes,
                discordant,
                p=0.5,
                alternative=alternative,
            ).pvalue
        )
    else:  # Exact integer arithmetic avoids underflow for benchmark-sized n.
        if alternative == "greater":
            numerator = sum(math.comb(discordant, k) for k in range(treated_only, discordant + 1))
            p_value = float(Fraction(numerator, 1 << discordant))
        elif alternative == "less":
            numerator = sum(math.comb(discordant, k) for k in range(treated_only + 1))
            p_value = float(Fraction(numerator, 1 << discordant))
        else:
            tail_numerator = sum(
                math.comb(discordant, k) for k in range(min(untreated_only, treated_only) + 1)
            )
            one_tail = Fraction(tail_numerator, 1 << discordant)
            p_value = min(1.0, 2.0 * float(one_tail))

    return McNemarResult(
        n_items=len(before),
        untreated_only=untreated_only,
        treated_only=treated_only,
        discordant=discordant,
        effect=(treated_only - untreated_only) / len(before),
        p_value=p_value,
    )


def holm_correction(
    p_values: Mapping[str, float], *, family_size: int | None = None
) -> dict[str, float]:
    """Return Holm adjusted p-values with an optional preregistered family size.

    A larger ``family_size`` is equivalent to including the unobserved hypotheses
    with p=1.  This prevents post-selection finalists from shrinking the original
    nine-quantization multiplicity family.
    """

    if not p_values:
        return {}
    validated: list[tuple[str, float]] = []
    for key, value in p_values.items():
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"invalid p-value for {key!r}: {value!r}")
        validated.append((key, number))

    ordered = sorted(validated, key=lambda pair: pair[1])
    resolved_family_size = len(ordered) if family_size is None else family_size
    if (
        not isinstance(resolved_family_size, int)
        or isinstance(resolved_family_size, bool)
        or resolved_family_size < len(ordered)
    ):
        raise ValueError("family_size must be an integer at least as large as p_values")
    running_max = 0.0
    adjusted: dict[str, float] = {}
    for rank, (key, value) in enumerate(ordered):
        candidate = min(1.0, (resolved_family_size - rank) * value)
        running_max = max(running_max, candidate)
        adjusted[key] = running_max
    return {key: adjusted[key] for key in p_values}


def noninferiority_margin(task: str, metric: str | None = None) -> float:
    """Resolve preregistered non-inferiority margins for primary metrics."""

    normalized_task = task.strip().lower().replace("-", "_")
    if normalized_task.startswith("gsm8k"):
        normalized_task = "gsm8k"
        normalized_metric = metric or "flexible_exact_match"
    elif normalized_task.startswith("ifeval"):
        normalized_task = "ifeval"
        normalized_metric = metric or "prompt_strict"
    else:
        raise ValueError(f"no preregistered non-inferiority margin for {task!r}")
    normalized_metric = normalized_metric.strip().lower().replace("-", "_")
    try:
        return NONINFERIORITY_MARGINS[(normalized_task, normalized_metric)]
    except KeyError as error:
        raise ValueError(
            f"no preregistered non-inferiority margin for {normalized_task}/{normalized_metric}"
        ) from error


def noninferiority_check(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    task: str,
    metric: str | None = None,
    margin: float | None = None,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int | None = 0,
) -> NonInferiorityResult:
    """Check whether candidate-reference is above the negative NI margin.

    The lower end of a paired two-sided confidence interval is used, matching the
    conservative preregistered 95% CI rule in the experiment plan.
    """

    resolved_metric = metric or (
        "prompt_strict" if task.lower().startswith("ifeval") else "flexible_exact_match"
    )
    resolved_margin = (
        noninferiority_margin(task, resolved_metric) if margin is None else float(margin)
    )
    if not math.isfinite(resolved_margin) or resolved_margin < 0:
        raise ValueError("margin must be a finite non-negative number")
    interval = paired_bootstrap(
        reference,
        candidate,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    return NonInferiorityResult(
        task=task,
        metric=resolved_metric,
        n_items=len(reference),
        difference=interval.estimate,
        margin=resolved_margin,
        lower=interval.lower,
        upper=interval.upper,
        confidence=confidence,
        noninferior=interval.lower > -resolved_margin,
    )


def _coerce_record(
    value: PairedItemResult | Mapping[str, object],
) -> PairedItemResult:
    if isinstance(value, PairedItemResult):
        return value
    return PairedItemResult.from_mapping(value)


def _validate_score(value: float, name: str) -> None:
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite score in [0, 1]")


def _validate_pair(
    left: Sequence[float], right: Sequence[float]
) -> tuple[list[float], list[float]]:
    left_values = [float(value) for value in left]
    right_values = [float(value) for value in right]
    if not left_values:
        raise ValueError("paired vectors must be non-empty")
    if len(left_values) != len(right_values):
        raise ValueError("paired vectors must have equal length")
    if any(not math.isfinite(value) for value in left_values + right_values):
        raise ValueError("paired vectors must contain only finite values")
    return left_values, right_values


def _validate_bootstrap_options(n_resamples: int, confidence: float) -> None:
    if not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")


def _numpy_bootstrap_means(
    differences: Sequence[float], n_resamples: int, seed: int | None
) -> list[float]:
    array = _np.asarray(differences, dtype=float)
    rng = _np.random.default_rng(seed)
    samples: list[float] = []
    # Chunking avoids a large n_resamples x n_items allocation on GSM8K.
    for start in range(0, n_resamples, 512):
        chunk_size = min(512, n_resamples - start)
        indices = rng.integers(0, len(array), size=(chunk_size, len(array)))
        samples.extend(array[indices].mean(axis=1).tolist())
    return samples


def _percentile_interval(samples: Sequence[float], confidence: float) -> tuple[float, float]:
    ordered = sorted(float(value) for value in samples)
    alpha = (1.0 - confidence) / 2.0
    return _quantile(ordered, alpha), _quantile(ordered, 1.0 - alpha)


def _quantile(ordered: Sequence[float], probability: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return ordered[lower_index]
    fraction = position - lower_index
    return ordered[lower_index] * (1.0 - fraction) + ordered[upper_index] * fraction


def _as_binary(value: float) -> int:
    if value == 0.0:
        return 0
    if value == 1.0:
        return 1
    raise ValueError("McNemar outcomes must be binary (0/1 or bool)")


__all__ = [
    "BootstrapResult",
    "McNemarResult",
    "NONINFERIORITY_MARGINS",
    "NonInferiorityResult",
    "PairedItemResult",
    "RECOVERY_LOSS_THRESHOLD",
    "RecoveryEstimands",
    "difference_in_differences",
    "exact_mcnemar",
    "holm_correction",
    "noninferiority_check",
    "noninferiority_margin",
    "paired_bootstrap",
    "prompt_cluster_bootstrap",
    "recovery_estimands",
]
