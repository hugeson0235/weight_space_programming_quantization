"""Sequential local baseline/frozen-patch evaluation with one model resident at a time."""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import canonical_json
from .inference import GenerationResult, GenerationSettings, LocalBackend
from .probes import ProbeCase

BackendFactory = Callable[[], LocalBackend]


@dataclasses.dataclass(frozen=True, slots=True)
class ConditionSummary:
    condition: str
    cases: int
    task_accuracy: Mapping[str, float]
    total_latency_seconds: float
    generated_tokens: int
    tokens_per_second: float | None
    peak_memory_bytes: int | None
    artifact_bytes: int | None
    output_sha256: str
    output_path: str


class MatrixError(RuntimeError):
    """Raised when a local model condition cannot be evaluated reproducibly."""


def evaluate_condition(
    condition: str,
    backend: LocalBackend,
    cases: Sequence[ProbeCase],
    output_path: str | Path,
    *,
    task_max_new_tokens: Mapping[str, int] | None = None,
    artifact_bytes: int | None = None,
) -> ConditionSummary:
    if not cases:
        raise MatrixError("At least one evaluation case is required")
    limits = {"gsm8k": 768, "ifeval": 1280, **dict(task_max_new_tokens or {})}
    destination = Path(output_path).expanduser().resolve()
    if destination.exists():
        raise MatrixError(f"Refusing to overwrite condition output: {destination}")

    rows: list[Mapping[str, Any]] = []
    task_totals: dict[str, int] = {}
    task_correct: dict[str, int] = {}
    total_latency = 0.0
    total_generated = 0
    peak_memory: int | None = None
    for case in cases:
        try:
            maximum = limits[case.task]
        except KeyError as exc:
            raise MatrixError(f"No generation limit for task {case.task}") from exc
        generated = backend.generate([case.messages], GenerationSettings(max_new_tokens=maximum))
        if len(generated) != 1:
            raise MatrixError("Backend returned the wrong number of outputs")
        result: GenerationResult = generated[0]
        correct = bool(case.score(result.text))
        task_totals[case.task] = task_totals.get(case.task, 0) + 1
        task_correct[case.task] = task_correct.get(case.task, 0) + int(correct)
        total_latency += result.latency_seconds
        total_generated += result.generated_tokens
        if result.peak_memory_bytes is not None:
            peak_memory = max(peak_memory or 0, result.peak_memory_bytes)
        rows.append(
            {
                "condition": condition,
                "item_id": case.case_id,
                "task": case.task,
                "correct": correct,
                "output": result.text,
                "prompt_tokens": result.prompt_tokens,
                "generated_tokens": result.generated_tokens,
                "latency_seconds": result.latency_seconds,
                "finish_reason": result.finish_reason,
                "peak_memory_bytes": result.peak_memory_bytes,
            }
        )

    _write_jsonl_once(destination, rows)
    digest = _sha256(destination)
    return ConditionSummary(
        condition=condition,
        cases=len(rows),
        task_accuracy={task: task_correct[task] / total for task, total in task_totals.items()},
        total_latency_seconds=total_latency,
        generated_tokens=total_generated,
        tokens_per_second=(total_generated / total_latency if total_latency > 0 else None),
        peak_memory_bytes=peak_memory,
        artifact_bytes=artifact_bytes,
        output_sha256=digest,
        output_path=str(destination),
    )


def run_local_matrix(
    factories: Mapping[str, BackendFactory],
    cases: Sequence[ProbeCase],
    output_directory: str | Path,
    *,
    artifact_sizes: Mapping[str, int] | None = None,
) -> tuple[ConditionSummary, ...]:
    """Evaluate conditions sequentially to avoid retaining multiple checkpoints."""

    root = Path(output_directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    summaries: list[ConditionSummary] = []
    for condition, factory in factories.items():
        started = time.time()
        backend = factory()
        try:
            summary = evaluate_condition(
                condition,
                backend,
                cases,
                root / f"{condition}.jsonl",
                artifact_bytes=(artifact_sizes or {}).get(condition),
            )
            summaries.append(summary)
        finally:
            close = getattr(backend, "close", None)
            if callable(close):
                close()
            del backend
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
        _write_json_once(
            root / f"{condition}.summary.json",
            {**dataclasses.asdict(summaries[-1]), "started_unix": started},
        )
    _write_json_once(
        root / "matrix-summary.json",
        {"schema_version": 1, "conditions": [dataclasses.asdict(item) for item in summaries]},
    )
    return tuple(summaries)


def _write_jsonl_once(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    encoded = "".join(canonical_json(row) + "\n" for row in rows)
    _publish_once(path, encoded)


def _write_json_once(path: Path, value: Mapping[str, Any]) -> None:
    _publish_once(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _publish_once(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise MatrixError(f"Refusing to overwrite evaluation output: {path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(contents)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
