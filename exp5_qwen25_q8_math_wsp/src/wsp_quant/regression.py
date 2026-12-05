"""General-language regression guards computed from local model outputs."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def mean_token_kl(
    reference_log_probs: Sequence[Sequence[float]] | np.ndarray,
    candidate_log_probs: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    reference = np.asarray(reference_log_probs, dtype=np.float64)
    candidate = np.asarray(candidate_log_probs, dtype=np.float64)
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("log-probability arrays must have equal [token, vocabulary] shape")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(candidate)):
        raise ValueError("log probabilities must be finite")
    reference_normalized = reference - _logsumexp(reference, axis=1)[:, None]
    candidate_normalized = candidate - _logsumexp(candidate, axis=1)[:, None]
    probabilities = np.exp(reference_normalized)
    return float(
        np.mean(np.sum(probabilities * (reference_normalized - candidate_normalized), axis=1))
    )


def perplexity(token_log_probabilities: Sequence[float]) -> float:
    values = np.asarray(token_log_probabilities, dtype=np.float64)
    if values.ndim != 1 or not values.size:
        raise ValueError("perplexity requires a nonempty vector")
    if not np.all(np.isfinite(values)):
        raise ValueError("token log probabilities must be finite")
    return math.exp(-float(values.mean()))


def _logsumexp(values: np.ndarray, *, axis: int) -> np.ndarray:
    maximum = np.max(values, axis=axis, keepdims=True)
    return np.squeeze(maximum, axis=axis) + np.log(np.sum(np.exp(values - maximum), axis=axis))
