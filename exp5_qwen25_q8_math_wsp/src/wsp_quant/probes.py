"""Balanced, metered development probes for the editor tool boundary."""

from __future__ import annotations

import dataclasses
import decimal
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from .inference import ChatMessage, GenerationSettings, LocalBackend

TaskName = Literal["gsm8k", "ifeval"]
ScoreFunction = Callable[[str], bool]


@dataclasses.dataclass(frozen=True, slots=True)
class ProbeCase:
    case_id: str
    task: TaskName
    messages: tuple[ChatMessage, ...]
    score: ScoreFunction
    expected_summary: str | None = None


_NUMBER_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_HASH_ANSWER_RE = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")


def normalize_number(value: str) -> decimal.Decimal | None:
    try:
        return decimal.Decimal(value.replace(",", "").strip()).normalize()
    except decimal.InvalidOperation:
        return None


def extract_gsm8k_number(text: str) -> decimal.Decimal | None:
    """Flexible exact-match extraction compatible with common GSM8K answer forms."""

    hash_matches = _HASH_ANSWER_RE.findall(text)
    candidates = hash_matches or _NUMBER_RE.findall(text)
    if not candidates:
        return None
    return normalize_number(candidates[-1])


def gsm8k_score_function(target: str) -> ScoreFunction:
    target_number = extract_gsm8k_number(target)
    if target_number is None:
        raise ValueError("GSM8K target contains no numeric answer")

    def score(response: str) -> bool:
        return extract_gsm8k_number(response) == target_number

    return score


class BalancedProbeRunner:
    """Interleaves both tasks and returns aggregates plus bounded visible failures."""

    def __init__(
        self,
        backend: LocalBackend,
        gsm8k_cases: Sequence[ProbeCase],
        ifeval_cases: Sequence[ProbeCase],
        *,
        max_new_tokens: int = 768,
        task_max_new_tokens: Mapping[str, int] | None = None,
        failure_sample_cap: int = 8,
    ) -> None:
        if not gsm8k_cases or not ifeval_cases:
            raise ValueError("Balanced probes require both GSM8K and IFEval cases")
        if any(item.task != "gsm8k" for item in gsm8k_cases):
            raise ValueError("gsm8k_cases contains a different task")
        if any(item.task != "ifeval" for item in ifeval_cases):
            raise ValueError("ifeval_cases contains a different task")
        self.backend = backend
        self.max_new_tokens = max_new_tokens
        self.task_max_new_tokens = {
            "gsm8k": max_new_tokens,
            "ifeval": max_new_tokens,
            **dict(task_max_new_tokens or {}),
        }
        if set(self.task_max_new_tokens) != {"gsm8k", "ifeval"} or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in self.task_max_new_tokens.values()
        ):
            raise ValueError("task generation limits must be positive GSM8K/IFEval integers")
        self.failure_sample_cap = failure_sample_cap
        self._cases = tuple(_interleave(gsm8k_cases, ifeval_cases))

    @property
    def visible_count(self) -> int:
        return len(self._cases)

    def run_visible(self, offset: int, count: int) -> Mapping[str, Any]:
        selected = self._cases[offset : offset + count]
        results = []
        for item in selected:
            generated = self.backend.generate(
                [item.messages],
                GenerationSettings(max_new_tokens=self.task_max_new_tokens[item.task]),
            )
            if len(generated) != 1:
                raise RuntimeError("Inference backend returned the wrong number of generations")
            results.append(generated[0])
        if len(results) != len(selected):
            raise RuntimeError("Inference backend returned the wrong number of generations")

        totals = {"gsm8k": 0, "ifeval": 0}
        correct = {"gsm8k": 0, "ifeval": 0}
        failures: list[Mapping[str, Any]] = []
        latency = 0.0
        generated_tokens = 0
        length_finishes = 0
        for case, result in zip(selected, results, strict=True):
            passed = bool(case.score(result.text))
            totals[case.task] += 1
            correct[case.task] += int(passed)
            latency += result.latency_seconds
            generated_tokens += result.generated_tokens
            length_finishes += int(result.finish_reason == "length")
            if not passed and len(failures) < self.failure_sample_cap:
                failures.append(
                    {
                        "id": case.case_id,
                        "task": case.task,
                        "response_excerpt": result.text[:500],
                        "expected_summary": case.expected_summary,
                    }
                )

        accuracies = {
            task: (correct[task] / totals[task] if totals[task] else None)
            for task in ("gsm8k", "ifeval")
        }
        available = [value for value in accuracies.values() if value is not None]
        return {
            "range": {"offset": offset, "count": count},
            "correct": correct,
            "totals": totals,
            "accuracy": accuracies,
            "macro_accuracy": sum(available) / len(available),
            "failures": failures,
            "telemetry": {
                "latency_seconds": latency,
                "generated_tokens": generated_tokens,
                "tokens_per_second": generated_tokens / latency if latency > 0 else None,
                "length_finish_count": length_finishes,
            },
        }

    def close(self) -> None:
        """Release an optional local inference backend owned by this probe runner."""

        close = getattr(self.backend, "close", None)
        if callable(close):
            close()


def _interleave(left: Sequence[ProbeCase], right: Sequence[ProbeCase]) -> list[ProbeCase]:
    result: list[ProbeCase] = []
    limit = max(len(left), len(right))
    for index in range(limit):
        if index < len(left):
            result.append(left[index])
        if index < len(right):
            result.append(right[index])
    return result
