"""Locked benchmark evaluation and output-quality telemetry.

This module contains no benchmark data. Callers supply final records, lock them
before editing begins, freeze a patch manifest, and only then obtain evaluator
access or score predictions. The state checks are intentionally local as well as
documentary: accidental test-set use by an editor fails loudly.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from statistics import fmean, median
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from .stats import PairedItemResult

if TYPE_CHECKING:
    from .experiment import StudyRun


class EvaluationStateError(RuntimeError):
    """Raised when evaluation is attempted in the wrong experiment phase."""


class EditorAccessError(PermissionError):
    """Raised when an editor attempts to access protected final data or scores."""


class DatasetIntegrityError(RuntimeError):
    """Raised when a locked dataset no longer matches its fingerprint."""


_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_QUALITY_ONLY_SCOPE = "quality_only"
_PERFORMANCE_SCOPE = "quality_and_performance"
_MEASUREMENT_SCOPES = frozenset({_QUALITY_ONLY_SCOPE, _PERFORMANCE_SCOPE})
_PERFORMANCE_ROW_FIELDS = frozenset(
    {
        "prompt_tokens",
        "generated_tokens",
        "latency_seconds",
        "finish_reason",
        "peak_memory_bytes",
    }
)
_PERFORMANCE_ONLY_ROW_FIELDS = _PERFORMANCE_ROW_FIELDS - {"finish_reason"}
_RUNTIME_PROVENANCE_FIELDS = frozenset(
    {
        "backend_name",
        "backend_version",
        "backend_build_sha256",
        "hardware",
        "software",
        "execution",
    }
)
_GENERATION_PROVENANCE_FIELDS = frozenset(
    {
        "prompt_protocol_id",
        "prompt_protocol_sha256",
        "rendered_prompts_sha256",
        "tokenizer_sha256",
        "generation_config",
        "batch_size",
        "timing_method",
        "warmup_policy",
        "sampling_seed",
        "peak_memory_method",
        "peak_memory_unavailable_reason",
    }
)


@dataclass(frozen=True, slots=True)
class PredictionProvenance:
    """Cryptographic identity of the exact inputs to a final score.

    The prompt and generation-config hashes refer to the exact serialized
    inputs used by the generation/checker pipeline. ``prediction_fingerprint``
    is computed over the canonical, item-ID-sorted rows passed to the scorer.
    Together with the frozen artifact digest this prevents accidentally scoring
    outputs from a different format/arm, prompt set, or decoding setup.
    """

    format_id: str
    arm: str
    artifact_sha256: str
    task: str
    dataset_name: str
    dataset_fingerprint: str
    prediction_fingerprint: str
    producer: str
    producer_version: str
    prompt_sha256: str
    generation_config_sha256: str
    measurement_scope: str = _QUALITY_ONLY_SCOPE
    runtime_provenance: Mapping[str, object] | None = None
    generation_provenance: Mapping[str, object] | None = None
    prediction_artifact_path: str | None = None
    prediction_artifact_sha256: str | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "format_id",
            "arm",
            "task",
            "dataset_name",
            "producer",
            "producer_version",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        for field_name in (
            "artifact_sha256",
            "dataset_fingerprint",
            "prediction_fingerprint",
            "prompt_sha256",
            "generation_config_sha256",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
                raise ValueError(f"{field_name} must be a lowercase SHA-256")
        if self.measurement_scope not in _MEASUREMENT_SCOPES:
            raise ValueError(
                "measurement_scope must be 'quality_only' or 'quality_and_performance'"
            )
        if self.measurement_scope == _QUALITY_ONLY_SCOPE:
            if (
                self.runtime_provenance is not None
                or self.generation_provenance is not None
                or self.prediction_artifact_path is not None
                or self.prediction_artifact_sha256 is not None
            ):
                raise ValueError(
                    "quality-only provenance must not carry a claimable prediction artifact "
                    "or runtime/generation provenance"
                )
            return
        if not isinstance(self.prediction_artifact_path, str) or not self.prediction_artifact_path:
            raise ValueError("performance provenance requires prediction_artifact_path")
        artifact_path = PurePosixPath(self.prediction_artifact_path)
        if (
            artifact_path.is_absolute()
            or ".." in artifact_path.parts
            or artifact_path.parts[:1] != ("final_predictions",)
            or artifact_path.name != "manifest.json"
        ):
            raise ValueError("prediction_artifact_path must name a run-relative manifest")
        if (
            not isinstance(self.prediction_artifact_sha256, str)
            or _SHA256_RE.fullmatch(self.prediction_artifact_sha256) is None
        ):
            raise ValueError("prediction_artifact_sha256 must be a lowercase SHA-256")
        runtime = _validated_provenance_mapping(
            self.runtime_provenance,
            label="runtime_provenance",
            required_fields=_RUNTIME_PROVENANCE_FIELDS,
        )
        generation = _validated_provenance_mapping(
            self.generation_provenance,
            label="generation_provenance",
            required_fields=_GENERATION_PROVENANCE_FIELDS,
        )
        _validate_runtime_provenance(runtime)
        _validate_generation_provenance(
            generation,
            prompt_sha256=self.prompt_sha256,
            generation_config_sha256=self.generation_config_sha256,
        )
        # Keep the exact validated JSON value, rather than a caller-owned mutable
        # mapping, in the provenance fingerprint and durable score record.
        object.__setattr__(self, "runtime_provenance", runtime)
        object.__setattr__(self, "generation_provenance", generation)

    @property
    def fingerprint(self) -> str:
        return fingerprint_data(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DatasetLock:
    name: str
    fingerprint: str
    n_items: int
    id_field: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class OutputTelemetry:
    """Observable generation-quality signals for one output.

    ``length`` is Unicode-character length. A tokenizer-provided length can be
    recorded separately in ``token_count`` without making this module depend on
    a particular tokenizer implementation.
    """

    item_id: str
    length: int
    word_count: int
    token_count: int | None
    truncated: bool
    repetition: bool
    refusal: bool
    invalid: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True, kw_only=True)
class FinalPairedItemResult(PairedItemResult):
    """Run-derived paired row with preregistered descriptive measurements.

    The inherited scalar fields are the primary outcomes consumed by the
    confirmatory analysis. ``secondary_endpoints`` and ``output_telemetry`` are
    deliberately separate payloads: reports may summarize them descriptively,
    but must not add them to the primary multiplicity family.
    """

    secondary_endpoints: Mapping[str, Mapping[str, object]]
    output_telemetry: Mapping[str, Mapping[str, object]]

    def __post_init__(self) -> None:
        PairedItemResult.__post_init__(self)
        if not isinstance(self.secondary_endpoints, Mapping) or not self.secondary_endpoints:
            raise ValueError("secondary_endpoints must be a non-empty mapping")
        if not isinstance(self.output_telemetry, Mapping) or not self.output_telemetry:
            raise ValueError("output_telemetry must be a non-empty mapping")


@dataclass(frozen=True, slots=True)
class FinalGenerationTelemetry:
    """Measured local generation work for one final-set output.

    This is deliberately separate from :class:`OutputTelemetry`: character
    length and pathology flags support quality analysis, whereas these fields
    support timing and resource claims.  Peak memory is nullable because not
    every backend exposes a trustworthy counter, but the field itself is
    mandatory at the producer boundary.
    """

    item_id: str
    prompt_tokens: int
    generated_tokens: int
    latency_seconds: float
    finish_reason: str
    peak_memory_bytes: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not self.item_id:
            raise ValueError("generation telemetry item_id must be non-empty")
        _nonnegative_generation_int(self.prompt_tokens, "prompt_tokens")
        _nonnegative_generation_int(self.generated_tokens, "generated_tokens")
        if (
            isinstance(self.latency_seconds, bool)
            or not isinstance(self.latency_seconds, (int, float))
            or not math.isfinite(float(self.latency_seconds))
            or float(self.latency_seconds) <= 0.0
        ):
            raise ValueError("latency_seconds must be finite and positive")
        if not isinstance(self.finish_reason, str) or not self.finish_reason.strip():
            raise ValueError("finish_reason must be a non-empty string")
        if self.peak_memory_bytes is not None:
            _nonnegative_generation_int(self.peak_memory_bytes, "peak_memory_bytes")

    def to_dict(self) -> dict[str, object]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "latency_seconds": float(self.latency_seconds),
            "finish_reason": self.finish_reason,
            "peak_memory_bytes": self.peak_memory_bytes,
        }


@dataclass(frozen=True, slots=True)
class TaskEvaluation:
    task: str
    dataset_name: str
    dataset_fingerprint: str
    patch_fingerprint: str
    metrics: Mapping[str, float]
    items: tuple[Mapping[str, object], ...]
    telemetry: Mapping[str, float | int | None]
    format_id: str | None = None
    arm: str | None = None
    artifact_sha256: str | None = None
    prediction_fingerprint: str | None = None
    provenance_fingerprint: str | None = None
    measurement_scope: str = _QUALITY_ONLY_SCOPE
    generation_telemetry: Mapping[str, object] | None = None
    runtime_provenance_fingerprint: str | None = None
    generation_provenance_fingerprint: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "task": self.task,
            "dataset_name": self.dataset_name,
            "dataset_fingerprint": self.dataset_fingerprint,
            "patch_fingerprint": self.patch_fingerprint,
            "metrics": dict(self.metrics),
            "items": [dict(item) for item in self.items],
            "telemetry": dict(self.telemetry),
            "format_id": self.format_id,
            "arm": self.arm,
            "artifact_sha256": self.artifact_sha256,
            "prediction_fingerprint": self.prediction_fingerprint,
            "provenance_fingerprint": self.provenance_fingerprint,
            "measurement_scope": self.measurement_scope,
            "generation_telemetry": (
                None if self.generation_telemetry is None else dict(self.generation_telemetry)
            ),
            "runtime_provenance_fingerprint": self.runtime_provenance_fingerprint,
            "generation_provenance_fingerprint": self.generation_provenance_fingerprint,
        }


@dataclass(slots=True)
class _LockedDataset:
    lock: DatasetLock
    records: list[dict[str, object]]
    integrity_fingerprint: str


@dataclass(frozen=True, slots=True)
class _ScoreBinding:
    format_id: str | None
    arm: str | None
    artifact_sha256: str | None
    prediction_fingerprint: str
    provenance_fingerprint: str | None
    measurement_scope: str
    generation_rows: Mapping[str, FinalGenerationTelemetry]
    runtime_provenance_fingerprint: str | None
    generation_provenance_fingerprint: str | None


class FinalEvaluator:
    """Stateful gate around final datasets and one frozen artifact manifest.

    Production use must bind the evaluator to a :class:`StudyRun` whose stage is
    ``PATCHES_FROZEN`` (or ``FINAL_COMPLETE`` for read-only inspection). The
    run's frozen format/arm-to-artifact hashes then become the sole admissible
    provenance bindings, and each format/arm/task/artifact tuple can be scored
    once across processes and evaluator instances.

    The explicit :meth:`exploratory` constructor retains a memory-only mode for
    unit tests and non-confirmatory analysis. It deliberately has no durable
    one-shot guarantee and must not be used for final study results.
    """

    _EVALUATION_DIRECTORY = "final_evaluation"
    _CONSUMED_DIRECTORY = "consumed"
    _LOCK_FILE = ".evaluation.lock"

    def __init__(
        self,
        run: StudyRun | None = None,
        *,
        exploratory: bool = False,
    ) -> None:
        if run is None and not exploratory:
            raise ValueError(
                "FinalEvaluator requires a StudyRun; use "
                "FinalEvaluator.exploratory() for non-confirmatory analysis"
            )
        if run is not None and exploratory:
            raise ValueError("run-bound and exploratory modes are mutually exclusive")
        self._datasets: dict[str, _LockedDataset] = {}
        self._patch_fingerprint: str | None = None
        self._patch_manifest: object | None = None
        self._run: StudyRun | None = None
        self._frozen_artifacts: dict[tuple[str, str], str] = {}
        self._frozen_artifact_paths: dict[tuple[str, str], Path] = {}
        self._run_patch_state_fingerprint: str | None = None
        if run is not None:
            self._bind_run(run)

    @classmethod
    def exploratory(cls) -> FinalEvaluator:
        """Create an explicitly non-confirmatory, memory-only evaluator."""

        return cls(exploratory=True)

    @property
    def run_bound(self) -> bool:
        return self._run is not None

    @property
    def mode(self) -> str:
        return "run_bound" if self.run_bound else "exploratory"

    @property
    def patch_frozen(self) -> bool:
        return self._patch_fingerprint is not None

    @property
    def patch_fingerprint(self) -> str | None:
        return self._patch_fingerprint

    def lock_dataset(
        self,
        name: str,
        records: Iterable[Mapping[str, object]],
        *,
        id_field: str = "item_id",
    ) -> DatasetLock:
        """Deep-copy and lock records for explicitly exploratory evaluation."""

        if self.run_bound:
            raise EvaluationStateError("run-bound evaluators must use lock_registered_dataset()")

        if self.patch_frozen and not self.run_bound:
            raise EvaluationStateError("cannot lock datasets after patches are frozen")
        if not name:
            raise ValueError("dataset name must be non-empty")
        if name in self._datasets:
            raise EvaluationStateError(f"dataset {name!r} is already locked")
        if not id_field:
            raise ValueError("id_field must be non-empty")

        supplied = list(records)
        if not supplied:
            raise ValueError("a final dataset must contain at least one record")
        canonical = _json_clone(supplied)
        if not isinstance(canonical, list) or not all(isinstance(item, dict) for item in canonical):
            raise TypeError("dataset records must be JSON-serializable mappings")
        identifiers: list[str] = []
        for item in canonical:
            if id_field not in item:
                raise ValueError(f"dataset record is missing {id_field!r}")
            identifier = str(item[id_field])
            if not identifier:
                raise ValueError("dataset item identifiers must be non-empty")
            item[id_field] = identifier
            identifiers.append(identifier)
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("dataset item identifiers must be unique")

        fingerprint = fingerprint_data(canonical)
        lock = DatasetLock(
            name=name,
            fingerprint=fingerprint,
            n_items=len(canonical),
            id_field=id_field,
        )
        self._datasets[name] = _LockedDataset(
            lock=lock,
            records=canonical,
            integrity_fingerprint=fingerprint,
        )
        return lock

    def lock_registered_dataset(
        self,
        task: str,
        *,
        name: str | None = None,
    ) -> DatasetLock:
        """Lock the exact final split registered in the bound :class:`StudyRun`.

        Production callers cannot inject final labels or prompts through this API.
        The public lock fingerprint is the immutable dataset fingerprint recorded
        by ``prepare-data --run``; a separate canonical-row digest protects the
        evaluator's normalized in-memory representation.
        """

        if not self.run_bound or self._run is None:
            raise EvaluationStateError("lock_registered_dataset() requires a run-bound evaluator")
        if task not in {"gsm8k", "ifeval"}:
            raise ValueError(f"unknown final task {task!r}")
        dataset_name = name or f"{task}-final"
        if not dataset_name:
            raise ValueError("dataset name must be non-empty")
        if dataset_name in self._datasets:
            raise EvaluationStateError(f"dataset {dataset_name!r} is already locked")

        supplied, registered_fingerprint = self._run.final_dataset_records(task)
        canonical = _json_clone(list(supplied))
        if (
            not isinstance(canonical, list)
            or not canonical
            or not all(isinstance(item, dict) for item in canonical)
        ):
            raise DatasetIntegrityError(
                "registered final dataset must contain JSON-serializable mappings"
            )
        identifiers: list[str] = []
        for item in canonical:
            if "item_id" not in item:
                raise DatasetIntegrityError("registered final dataset record is missing 'item_id'")
            identifier = str(item["item_id"])
            if not identifier:
                raise DatasetIntegrityError(
                    "registered final dataset identifiers must be non-empty"
                )
            item["item_id"] = identifier
            identifiers.append(identifier)
        if len(set(identifiers)) != len(identifiers):
            raise DatasetIntegrityError("registered final dataset identifiers must be unique")
        if _SHA256_RE.fullmatch(registered_fingerprint) is None:
            raise DatasetIntegrityError("registered final dataset fingerprint is not a SHA-256")

        lock = DatasetLock(
            name=dataset_name,
            fingerprint=registered_fingerprint,
            n_items=len(canonical),
            id_field="item_id",
        )
        self._datasets[dataset_name] = _LockedDataset(
            lock=lock,
            records=canonical,
            integrity_fingerprint=fingerprint_data(canonical),
        )
        return lock

    def dataset_lock(self, name: str) -> DatasetLock:
        """Return safe lock metadata without exposing prompts or labels."""

        return self._dataset(name).lock

    def freeze_patch(self, manifest: object) -> str:
        """Freeze a JSON-serializable patch/candidate manifest and return its hash."""

        if not self._datasets:
            raise EvaluationStateError("lock final datasets before freezing patches")
        fingerprint = fingerprint_data(manifest)
        if self.run_bound:
            if fingerprint != self._patch_fingerprint:
                raise EvaluationStateError(
                    "run-bound evaluators use the StudyRun frozen artifact manifest"
                )
            return fingerprint
        if self.patch_frozen:
            if fingerprint != self._patch_fingerprint:
                raise EvaluationStateError("the patch manifest is already frozen")
            return fingerprint
        self._patch_manifest = _json_clone(manifest)
        self._patch_fingerprint = fingerprint
        return fingerprint

    def access_dataset(self, name: str, *, actor: str = "evaluator") -> list[dict[str, object]]:
        """Return a defensive copy after freeze; editors are always denied."""

        self._authorize(actor)
        self._require_frozen()
        if self.run_bound:
            self._verify_run_binding(for_score=False)
        dataset = self._verified_dataset(name)
        return _json_clone(dataset.records)

    def score_gsm8k(
        self,
        dataset_name: str,
        predictions: Mapping[str, object] | Iterable[Mapping[str, object]],
        *,
        answer_field: str = "answer",
        output_field: str = "output",
        actor: str = "evaluator",
        provenance: PredictionProvenance | None = None,
    ) -> TaskEvaluation:
        """Score caller-supplied GSM8K rows as explicitly quality-only evidence.

        Performance-eligible scoring must use :meth:`score_gsm8k_artifact`,
        which reopens an immutable artifact-bound prediction journal.
        """

        return self._score_gsm8k(
            dataset_name,
            predictions,
            answer_field=answer_field,
            output_field=output_field,
            actor=actor,
            provenance=provenance,
            sealed_prediction_artifact=None,
        )

    def score_gsm8k_artifact(
        self,
        dataset_name: str,
        *,
        format_id: str,
        arm: str,
        answer_field: str = "answer",
        actor: str = "evaluator",
    ) -> TaskEvaluation:
        """Score one verified, sealed final-generation artifact."""

        if not self.run_bound or self._run is None:
            raise EvaluationStateError(
                "artifact-bound final scoring requires a run-bound evaluator"
            )
        dataset = self._verified_dataset(dataset_name)
        from .final_generation import FinalPredictionError, load_final_predictions

        try:
            sealed = load_final_predictions(
                self._run,
                format_id=format_id,
                arm=arm,
                task="gsm8k",
                expected_dataset_name=dataset.lock.name,
                expected_dataset_fingerprint=dataset.lock.fingerprint,
            )
        except FinalPredictionError as exc:
            raise DatasetIntegrityError(
                "sealed GSM8K prediction artifact failed verification"
            ) from exc
        return self._score_gsm8k(
            dataset_name,
            sealed.predictions,
            answer_field=answer_field,
            output_field="output",
            actor=actor,
            provenance=sealed.provenance,
            sealed_prediction_artifact=sealed,
        )

    def _score_gsm8k(
        self,
        dataset_name: str,
        predictions: Mapping[str, object] | Iterable[Mapping[str, object]],
        *,
        answer_field: str,
        output_field: str,
        actor: str,
        provenance: PredictionProvenance | None,
        sealed_prediction_artifact: object | None,
    ) -> TaskEvaluation:
        """Shared GSM8K scorer after selecting the evidence boundary."""

        self._authorize(actor)
        self._require_frozen()
        dataset = self._verified_dataset(dataset_name)
        indexed_predictions = _index_outputs(predictions, output_field=output_field)
        _validate_coverage(dataset, indexed_predictions)
        binding = self._prepare_score(
            task="gsm8k",
            dataset=dataset,
            indexed_rows=indexed_predictions,
            provenance=provenance,
            sealed_prediction_artifact=sealed_prediction_artifact,
        )

        item_results: list[dict[str, object]] = []
        telemetry: list[OutputTelemetry] = []
        for record in dataset.records:
            item_id = str(record[dataset.lock.id_field])
            if answer_field not in record:
                raise ValueError(f"GSM8K record {item_id!r} is missing {answer_field!r}")
            prediction = indexed_predictions[item_id]
            output = prediction.get(output_field, "")
            output_text = output if isinstance(output, str) else ""
            predicted_answer = extract_gsm8k_answer(output_text)
            reference_answer = extract_gsm8k_answer(str(record[answer_field]))
            flexible_correct = (
                predicted_answer is not None
                and reference_answer is not None
                and predicted_answer == reference_answer
            )
            strict_correct = gsm8k_strict_exact_match(output_text, str(record[answer_field]))
            generation = binding.generation_rows.get(item_id)
            quality = output_telemetry(
                output_text,
                item_id=item_id,
                finish_reason=_optional_string(prediction.get("finish_reason")),
                token_count=(
                    generation.generated_tokens
                    if generation is not None
                    else _optional_int(prediction.get("token_count"))
                ),
                truncated=_optional_bool(prediction.get("truncated")),
                invalid=predicted_answer is None,
            )
            telemetry.append(quality)
            item_result: dict[str, object] = {
                "item_id": item_id,
                "flexible_exact_match": flexible_correct,
                "strict_exact_match": strict_correct,
                "predicted_answer": predicted_answer,
                "reference_answer": reference_answer,
                "telemetry": quality.to_dict(),
            }
            if generation is not None:
                item_result["generation"] = generation.to_dict()
            item_results.append(item_result)

        metrics = {
            "flexible_exact_match": fmean(
                float(item["flexible_exact_match"]) for item in item_results
            ),
            "strict_exact_match": fmean(float(item["strict_exact_match"]) for item in item_results),
        }
        result = TaskEvaluation(
            task="gsm8k",
            dataset_name=dataset_name,
            dataset_fingerprint=dataset.lock.fingerprint,
            patch_fingerprint=self._required_patch_fingerprint(),
            metrics=metrics,
            items=tuple(item_results),
            telemetry=summarize_telemetry(telemetry),
            format_id=binding.format_id,
            arm=binding.arm,
            artifact_sha256=binding.artifact_sha256,
            prediction_fingerprint=binding.prediction_fingerprint,
            provenance_fingerprint=binding.provenance_fingerprint,
            measurement_scope=binding.measurement_scope,
            generation_telemetry=(
                summarize_final_generation_telemetry(binding.generation_rows.values())
                if binding.generation_rows
                else None
            ),
            runtime_provenance_fingerprint=binding.runtime_provenance_fingerprint,
            generation_provenance_fingerprint=binding.generation_provenance_fingerprint,
        )
        self._consume_score(result, provenance)
        return result

    @property
    def consumed_scores(self) -> tuple[Mapping[str, object], ...]:
        """Return verified durable one-shot records for a run-bound evaluator."""

        if not self.run_bound:
            return ()
        self._verify_run_binding(for_score=False)
        return tuple(_json_clone(record) for record in self._load_consumed_records())

    def final_generation_measurements(self) -> Mapping[str, object]:
        """Return report-safe final-arm generation measurements and provenance.

        Quality-only score records remain valid inputs to the confirmatory
        quality analysis, but are explicitly ineligible for speed or memory
        claims.  A performance row is emitted only after the durable-record
        validator has recomputed its aggregate from complete item telemetry and
        checked the bound runtime and generation provenance.
        """

        if not self.run_bound:
            raise EvaluationStateError(
                "final generation measurements require a run-bound evaluator"
            )
        self._verify_run_binding(for_score=False)
        rows: list[dict[str, object]] = []
        for record in self._load_consumed_records():
            evaluation = record.get("evaluation")
            provenance = record.get("provenance")
            assert isinstance(evaluation, Mapping)
            assert isinstance(provenance, Mapping)
            scope = str(evaluation.get("measurement_scope", _QUALITY_ONLY_SCOPE))
            performance = scope == _PERFORMANCE_SCOPE
            runtime = provenance.get("runtime_provenance") if performance else None
            generation = provenance.get("generation_provenance") if performance else None
            rows.append(
                {
                    "format_id": str(record["format_id"]),
                    "arm": str(record["arm"]),
                    "task": str(record["task"]),
                    "measurement_scope": scope,
                    "performance_telemetry_complete": performance,
                    "speed_claim_eligible": performance,
                    "memory_claim_eligible": (
                        performance
                        and isinstance(evaluation.get("generation_telemetry"), Mapping)
                        and int(
                            evaluation["generation_telemetry"].get(
                                "peak_memory_observed_outputs", 0
                            )
                        )
                        > 0
                    ),
                    "generation_telemetry": (
                        _json_clone(evaluation.get("generation_telemetry")) if performance else None
                    ),
                    "runtime_provenance": _json_clone(runtime) if performance else None,
                    "generation_provenance": (_json_clone(generation) if performance else None),
                    "runtime_provenance_fingerprint": evaluation.get(
                        "runtime_provenance_fingerprint"
                    ),
                    "generation_provenance_fingerprint": evaluation.get(
                        "generation_provenance_fingerprint"
                    ),
                    "prediction_artifact_path": provenance.get("prediction_artifact_path"),
                    "prediction_artifact_sha256": provenance.get("prediction_artifact_sha256"),
                    "record_sha256": str(record["record_sha256"]),
                }
            )
        rows.sort(key=lambda row: (row["format_id"], row["arm"], row["task"]))
        performance_records = sum(int(bool(row["performance_telemetry_complete"])) for row in rows)
        return {
            "schema_version": 1,
            "claim_boundary": (
                "Speed and memory claims require the corresponding eligibility flag; "
                "cross-arm comparisons additionally require matched runtime and generation "
                "provenance."
            ),
            "records": rows,
            "record_count": len(rows),
            "performance_record_count": performance_records,
            "quality_only_record_count": len(rows) - performance_records,
        }

    def paired_results(self) -> tuple[FinalPairedItemResult, ...]:
        """Derive paired primary and descriptive rows from final score records.

        This is the only confirmatory-report input path.  It joins the frozen
        BF16 controls, each selected quantization's untouched/direct-WSP arms,
        and the required FP16 GGUF engine control by exact item ID.  Each row
        also carries the preregistered secondary endpoint outcomes and raw
        output-pathology telemetry already sealed in those score records.
        """

        if not self.run_bound or self._run is None:
            raise EvaluationStateError("paired final results require a run-bound evaluator")
        from .experiment import RunStage

        if self._run.stage is not RunStage.FINAL_COMPLETE:
            raise EvaluationStateError(
                "paired final results are available only after FINAL_COMPLETE"
            )
        self._verify_run_binding(for_score=False)
        consumed = self._load_consumed_records()
        indexed: dict[tuple[str, str, str], Mapping[str, object]] = {}
        for record in consumed:
            key = (
                str(record["format_id"]),
                str(record["arm"]),
                str(record["task"]),
            )
            if key in indexed:
                raise DatasetIntegrityError("duplicate final task-arm result")
            indexed[key] = record

        selected = sorted(
            format_id for format_id, arm in self._frozen_artifacts if arm == "quant_direct_wsp"
        )
        if len(selected) != 2 or len(set(selected)) != 2:
            raise DatasetIntegrityError(
                "confirmatory reporting requires exactly two frozen direct-WSP formats"
            )
        selected_raw = self._run.state.get("selected_candidates")
        if not isinstance(selected_raw, list):
            raise DatasetIntegrityError("selected format state is invalid")
        state_selected = {
            str(item.get("condition", "")) for item in selected_raw if isinstance(item, Mapping)
        }
        if state_selected != set(selected):
            raise DatasetIntegrityError(
                "selected format state does not match the frozen direct-WSP arms"
            )

        paired: list[FinalPairedItemResult] = []
        for task, score_key in (
            ("gsm8k", "flexible_exact_match"),
            ("ifeval", "prompt_strict"),
        ):
            reference = _consumed_evaluation_items(indexed, "bf16", "float_untouched", task)
            reference_treated = _consumed_evaluation_items(indexed, "bf16", "float_wsp", task)
            reference_ids = set(reference)
            if set(reference_treated) != reference_ids:
                raise DatasetIntegrityError(f"{task} float control item IDs do not match")
            for format_id in selected:
                untreated_record = indexed.get((format_id, "quant_untouched", task))
                treated_record = indexed.get((format_id, "quant_direct_wsp", task))
                if untreated_record is None or treated_record is None:
                    raise DatasetIntegrityError(
                        f"missing primary frozen arms for {format_id}/{task}"
                    )
                untreated = _evaluation_items_by_id(untreated_record)
                treated = _evaluation_items_by_id(treated_record)
                noop = _consumed_evaluation_items(indexed, format_id, "quant_noop_roundtrip", task)
                matched_random = _consumed_evaluation_items(
                    indexed, format_id, "matched_random_edit", task
                )
                float_then_quantize = _consumed_evaluation_items(
                    indexed, format_id, "float_wsp_then_quantize", task
                )
                if any(
                    set(items) != reference_ids
                    for items in (
                        untreated,
                        treated,
                        noop,
                        matched_random,
                        float_then_quantize,
                    )
                ):
                    raise DatasetIntegrityError(
                        f"{format_id}/{task} item IDs do not match the float reference"
                    )
                engine_reference: Mapping[str, Mapping[str, object]] | None = None
                if format_id.startswith("gguf_"):
                    engine_reference = _consumed_evaluation_items(
                        indexed, "gguf_fp16", "float_untouched", task
                    )
                    if set(engine_reference) != reference_ids:
                        raise DatasetIntegrityError(
                            f"{format_id}/{task} engine-control item IDs do not match"
                        )
                dataset_fingerprint = str(untreated_record.get("dataset_fingerprint", ""))
                if any(
                    str(record.get("dataset_fingerprint", "")) != dataset_fingerprint
                    for record in (
                        indexed[("bf16", "float_untouched", task)],
                        indexed[("bf16", "float_wsp", task)],
                        treated_record,
                    )
                ):
                    raise DatasetIntegrityError(
                        f"{format_id}/{task} dataset fingerprints differ across arms"
                    )
                for item_id in sorted(reference_ids):
                    arm_items = {
                        "reference": reference[item_id],
                        "untreated": untreated[item_id],
                        "treated": treated[item_id],
                        "reference_treated": reference_treated[item_id],
                        "noop_roundtrip": noop[item_id],
                        "matched_random": matched_random[item_id],
                        "float_wsp_then_quantize": float_then_quantize[item_id],
                    }
                    if engine_reference is not None:
                        arm_items["engine_reference"] = engine_reference[item_id]
                    paired.append(
                        FinalPairedItemResult(
                            item_id=item_id,
                            format_id=format_id,
                            task=task,
                            reference=_score(reference[item_id], score_key, item_id),
                            untreated=_score(untreated[item_id], score_key, item_id),
                            treated=_score(treated[item_id], score_key, item_id),
                            reference_treated=_score(
                                reference_treated[item_id], score_key, item_id
                            ),
                            noop_roundtrip=_score(noop[item_id], score_key, item_id),
                            matched_random=_score(matched_random[item_id], score_key, item_id),
                            float_wsp_then_quantize=_score(
                                float_then_quantize[item_id], score_key, item_id
                            ),
                            cluster_id=item_id if task == "ifeval" else None,
                            engine_reference=(
                                None
                                if engine_reference is None
                                else _score(engine_reference[item_id], score_key, item_id)
                            ),
                            dataset_fingerprint=dataset_fingerprint,
                            secondary_endpoints=_paired_secondary_endpoints(
                                task,
                                arm_items,
                                item_id=item_id,
                            ),
                            output_telemetry=_paired_output_telemetry(
                                arm_items,
                                item_id=item_id,
                            ),
                        )
                    )
        return tuple(paired)

    def _bind_run(self, run: StudyRun) -> None:
        from .experiment import RunStage, StudyRun

        if not isinstance(run, StudyRun):
            raise TypeError("run must be a StudyRun")
        if run.stage not in {RunStage.PATCHES_FROZEN, RunStage.FINAL_COMPLETE}:
            raise EvaluationStateError(
                "run-bound final evaluation requires PATCHES_FROZEN or FINAL_COMPLETE"
            )
        run.assert_preregistration_integrity()
        run.verify_event_chain()
        self._verify_run_event_binding(run)
        manifest, artifacts, paths = self._normalized_run_patches(run)
        self._run = run
        self._frozen_artifacts = artifacts
        self._frozen_artifact_paths = paths
        self._patch_manifest = manifest
        self._patch_fingerprint = fingerprint_data(manifest)
        self._run_patch_state_fingerprint = fingerprint_data(manifest["frozen_patches"])
        self._verify_all_frozen_artifacts()
        self._load_consumed_records()

    @staticmethod
    def _normalized_run_patches(
        run: StudyRun,
    ) -> tuple[
        dict[str, object],
        dict[tuple[str, str], str],
        dict[tuple[str, str], Path],
    ]:
        state = run.state
        raw_patches = state.get("frozen_patches")
        if not isinstance(raw_patches, list) or not raw_patches:
            raise EvaluationStateError("StudyRun has no frozen artifact bindings")
        artifacts: dict[tuple[str, str], str] = {}
        paths: dict[tuple[str, str], Path] = {}
        normalized: list[dict[str, str]] = []
        for raw in raw_patches:
            if not isinstance(raw, Mapping):
                raise EvaluationStateError("invalid frozen artifact entry")
            format_id = str(raw.get("format_id", ""))
            arm = str(raw.get("arm", ""))
            digest = str(raw.get("artifact_sha256", ""))
            raw_path = raw.get("artifact_path")
            if not format_id or not arm:
                raise EvaluationStateError(
                    "each frozen artifact requires non-empty format_id and arm"
                )
            binding = (format_id, arm)
            if binding in artifacts:
                raise EvaluationStateError(
                    f"duplicate frozen artifact binding {format_id!r}/{arm!r}"
                )
            if _SHA256_RE.fullmatch(digest) is None:
                raise EvaluationStateError(
                    f"frozen artifact for {format_id!r}/{arm!r} has an invalid SHA-256"
                )
            if not isinstance(raw_path, str) or not raw_path:
                raise EvaluationStateError(
                    f"frozen artifact for {format_id!r}/{arm!r} has no artifact path"
                )
            relative = Path(raw_path)
            if relative.is_absolute():
                raise EvaluationStateError("frozen artifact paths must be run-relative")
            artifact = (run.root / relative).resolve()
            try:
                artifact.relative_to(run.root)
            except ValueError as exc:
                raise EvaluationStateError("frozen artifact path escapes the StudyRun") from exc
            artifacts[binding] = digest
            paths[binding] = artifact
            normalized.append(
                {
                    "format_id": format_id,
                    "arm": arm,
                    "artifact_sha256": digest,
                    "artifact_path": relative.as_posix(),
                }
            )
        normalized.sort(key=lambda item: (item["format_id"], item["arm"]))
        manifest: dict[str, object] = {
            "study_id": str(state.get("study_id", "")),
            "frozen_patches": normalized,
        }
        return manifest, artifacts, paths

    @staticmethod
    def _verify_run_event_binding(run: StudyRun) -> None:
        """Tie mutable state.json fields back to the tamper-evident event chain."""

        from .experiment import RunStage

        state = run.state
        frozen_patches = state.get("frozen_patches")
        if not isinstance(frozen_patches, list):
            raise DatasetIntegrityError("StudyRun frozen artifact state is invalid")
        try:
            with (run.root / run.EVENT_FILE).open("r", encoding="utf-8") as handle:
                events = [json.loads(line) for line in handle if line.strip()]
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetIntegrityError("StudyRun event binding is unreadable") from exc

        freeze_events = [
            (index, event)
            for index, event in enumerate(events)
            if event.get("event_type") == "final_patches_recorded"
        ]
        if len(freeze_events) != 1:
            raise DatasetIntegrityError("StudyRun must contain exactly one frozen-artifact event")
        freeze_index, freeze_event = freeze_events[0]
        freeze_payload = freeze_event.get("payload")
        if (
            not isinstance(freeze_payload, Mapping)
            or freeze_payload.get("patches") != frozen_patches
        ):
            raise DatasetIntegrityError(
                "StudyRun frozen artifact state does not match its event chain"
            )

        patch_digest = fingerprint_data(frozen_patches)
        patch_transition_index: int | None = None
        final_transition_index: int | None = None
        for index, event in enumerate(events):
            if index <= freeze_index or event.get("event_type") != "stage_advanced":
                continue
            payload = event.get("payload")
            if not isinstance(payload, Mapping):
                continue
            if (
                payload.get("from") == RunStage.CONFIRM_COMPLETE.value
                and payload.get("to") == RunStage.PATCHES_FROZEN.value
            ):
                evidence = payload.get("evidence")
                if (
                    not isinstance(evidence, Mapping)
                    or evidence.get("patch_manifest_sha256") != patch_digest
                ):
                    raise DatasetIntegrityError(
                        "StudyRun patch transition does not bind the frozen manifest"
                    )
                patch_transition_index = index
            elif (
                payload.get("from") == RunStage.PATCHES_FROZEN.value
                and payload.get("to") == RunStage.FINAL_COMPLETE.value
            ):
                final_transition_index = index
        if patch_transition_index is None:
            raise DatasetIntegrityError("StudyRun event chain has no frozen-patch transition")
        if run.stage is RunStage.FINAL_COMPLETE and (
            final_transition_index is None or final_transition_index <= patch_transition_index
        ):
            raise DatasetIntegrityError(
                "StudyRun FINAL_COMPLETE state is not bound to its event chain"
            )

    def _verify_run_binding(self, *, for_score: bool) -> None:
        from .experiment import RunStage

        run = self._run
        if run is None:
            return
        stage = run.stage
        if stage not in {RunStage.PATCHES_FROZEN, RunStage.FINAL_COMPLETE}:
            raise EvaluationStateError("StudyRun is no longer in a final-evaluation stage")
        if for_score and stage is not RunStage.PATCHES_FROZEN:
            raise EvaluationStateError(
                "FINAL_COMPLETE is read-only; no new final score may be consumed"
            )
        run.assert_preregistration_integrity()
        run.verify_event_chain()
        self._verify_run_event_binding(run)
        manifest, artifacts, paths = self._normalized_run_patches(run)
        state_fingerprint = fingerprint_data(manifest["frozen_patches"])
        if state_fingerprint != self._run_patch_state_fingerprint:
            raise DatasetIntegrityError("StudyRun frozen artifact bindings changed")
        if artifacts != self._frozen_artifacts or paths != self._frozen_artifact_paths:
            raise DatasetIntegrityError("StudyRun frozen artifact bindings changed")
        if fingerprint_data(manifest) != self._patch_fingerprint:
            raise DatasetIntegrityError("StudyRun frozen manifest fingerprint changed")

    def _verify_all_frozen_artifacts(self) -> None:
        for format_id, arm in self._frozen_artifacts:
            self._verify_frozen_artifact(format_id, arm)

    def _verify_frozen_artifact(self, format_id: str, arm: str) -> None:
        binding = (format_id, arm)
        try:
            expected = self._frozen_artifacts[binding]
            artifact = self._frozen_artifact_paths[binding]
        except KeyError as exc:
            raise EvaluationStateError(
                f"artifact {format_id!r}/{arm!r} is not in the frozen StudyRun manifest"
            ) from exc
        if artifact.is_symlink() or not artifact.is_file():
            raise DatasetIntegrityError(
                f"frozen artifact for {format_id!r}/{arm!r} is missing or not a regular file"
            )
        if _file_sha256(artifact) != expected:
            raise DatasetIntegrityError(
                f"frozen artifact SHA-256 mismatch for {format_id!r}/{arm!r}"
            )

    def _prepare_score(
        self,
        *,
        task: str,
        dataset: _LockedDataset,
        indexed_rows: Mapping[str, Mapping[str, object]],
        provenance: PredictionProvenance | None,
        sealed_prediction_artifact: object | None,
    ) -> _ScoreBinding:
        prediction_fingerprint = _fingerprint_indexed_rows(indexed_rows)
        if not self.run_bound:
            if provenance is not None:
                raise EvaluationStateError(
                    "prediction provenance is only authoritative in run-bound mode"
                )
            if sealed_prediction_artifact is not None:
                raise EvaluationStateError(
                    "sealed prediction artifacts are authoritative only in run-bound mode"
                )
            return _ScoreBinding(
                None,
                None,
                None,
                prediction_fingerprint,
                None,
                _QUALITY_ONLY_SCOPE,
                {},
                None,
                None,
            )

        self._verify_run_binding(for_score=True)
        if not isinstance(provenance, PredictionProvenance):
            raise EvaluationStateError("run-bound final scoring requires PredictionProvenance")
        if provenance.task != task:
            raise EvaluationStateError(
                f"prediction provenance task mismatch: {provenance.task!r} != {task!r}"
            )
        if provenance.dataset_name != dataset.lock.name:
            raise EvaluationStateError("prediction provenance dataset name mismatch")
        if provenance.dataset_fingerprint != dataset.lock.fingerprint:
            raise DatasetIntegrityError("prediction provenance dataset fingerprint mismatch")
        if provenance.prediction_fingerprint != prediction_fingerprint:
            raise DatasetIntegrityError("prediction rows do not match provenance fingerprint")
        if provenance.measurement_scope == _PERFORMANCE_SCOPE:
            if sealed_prediction_artifact is None:
                raise EvaluationStateError(
                    "performance-eligible scoring requires a sealed final-prediction artifact"
                )
            sealed_provenance = getattr(sealed_prediction_artifact, "provenance", None)
            sealed_path = getattr(sealed_prediction_artifact, "manifest_path", None)
            sealed_sha256 = getattr(sealed_prediction_artifact, "manifest_sha256", None)
            run = self._run
            assert run is not None
            if (
                not isinstance(sealed_provenance, PredictionProvenance)
                or sealed_provenance.to_dict() != provenance.to_dict()
                or not isinstance(sealed_path, Path)
                or provenance.prediction_artifact_path
                != sealed_path.relative_to(run.root).as_posix()
                or provenance.prediction_artifact_sha256 != sealed_sha256
            ):
                raise DatasetIntegrityError(
                    "performance provenance does not match the sealed prediction artifact"
                )
        elif sealed_prediction_artifact is not None:
            raise EvaluationStateError(
                "quality-only scoring must not masquerade as artifact-bound performance"
            )
        generation_rows = _validate_final_generation_boundary(indexed_rows, provenance)
        artifact_binding = (provenance.format_id, provenance.arm)
        expected_artifact = self._frozen_artifacts.get(artifact_binding)
        if expected_artifact is None:
            raise EvaluationStateError(
                f"artifact {provenance.format_id!r}/{provenance.arm!r} "
                "is not frozen for this StudyRun"
            )
        if provenance.artifact_sha256 != expected_artifact:
            raise DatasetIntegrityError(
                "prediction provenance artifact does not match the frozen arm binding"
            )
        self._verify_frozen_artifact(provenance.format_id, provenance.arm)
        if (
            self._consumed_record(
                provenance.format_id,
                provenance.arm,
                task,
                provenance.artifact_sha256,
            )
            is not None
        ):
            raise EvaluationStateError(
                "final score already consumed for "
                f"{provenance.format_id!r}/{provenance.arm!r}/{task}"
            )
        return _ScoreBinding(
            format_id=provenance.format_id,
            arm=provenance.arm,
            artifact_sha256=expected_artifact,
            prediction_fingerprint=prediction_fingerprint,
            provenance_fingerprint=provenance.fingerprint,
            measurement_scope=provenance.measurement_scope,
            generation_rows=generation_rows,
            runtime_provenance_fingerprint=(
                None
                if provenance.runtime_provenance is None
                else fingerprint_data(provenance.runtime_provenance)
            ),
            generation_provenance_fingerprint=(
                None
                if provenance.generation_provenance is None
                else fingerprint_data(provenance.generation_provenance)
            ),
        )

    def _consume_score(
        self,
        result: TaskEvaluation,
        provenance: PredictionProvenance | None,
    ) -> None:
        if not self.run_bound:
            return
        assert provenance is not None
        assert result.format_id is not None
        assert result.arm is not None
        assert result.artifact_sha256 is not None
        run = self._run
        assert run is not None
        evaluation_root = run.root / self._EVALUATION_DIRECTORY
        consumed_root = evaluation_root / self._CONSUMED_DIRECTORY
        consumed_root.mkdir(parents=True, exist_ok=True)
        os.chmod(evaluation_root, 0o700)
        os.chmod(consumed_root, 0o700)
        lock_path = evaluation_root / self._LOCK_FILE
        with lock_path.open("a+") as lock_handle:
            os.chmod(lock_path, 0o600)
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                self._verify_run_binding(for_score=True)
                if (
                    self._consumed_record(
                        result.format_id,
                        result.arm,
                        result.task,
                        result.artifact_sha256,
                    )
                    is not None
                ):
                    raise EvaluationStateError(
                        "final score already consumed for "
                        f"{result.format_id!r}/{result.arm!r}/{result.task}"
                    )
                body: dict[str, object] = {
                    "schema_version": 2,
                    "study_id": str(run.state.get("study_id", "")),
                    "format_id": result.format_id,
                    "arm": result.arm,
                    "task": result.task,
                    "artifact_sha256": result.artifact_sha256,
                    "dataset_fingerprint": result.dataset_fingerprint,
                    "prediction_fingerprint": result.prediction_fingerprint,
                    "provenance": provenance.to_dict(),
                    "provenance_fingerprint": provenance.fingerprint,
                    "patch_fingerprint": result.patch_fingerprint,
                    "evaluation": result.to_dict(),
                    "consumed_unix": time.time(),
                }
                record = {**body, "record_sha256": fingerprint_data(body)}
                destination = self._consumed_path(
                    result.format_id,
                    result.arm,
                    result.task,
                    result.artifact_sha256,
                )
                _publish_json_once(destination, record)
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    def _consumed_path(
        self,
        format_id: str,
        arm: str,
        task: str,
        artifact_sha256: str,
    ) -> Path:
        run = self._run
        assert run is not None
        key = fingerprint_data(
            {
                "format_id": format_id,
                "arm": arm,
                "task": task,
                "artifact_sha256": artifact_sha256,
            }
        )
        return run.root / self._EVALUATION_DIRECTORY / self._CONSUMED_DIRECTORY / f"{key}.json"

    def _consumed_record(
        self,
        format_id: str,
        arm: str,
        task: str,
        artifact_sha256: str,
    ) -> Mapping[str, object] | None:
        path = self._consumed_path(format_id, arm, task, artifact_sha256)
        if not path.exists():
            return None
        return self._read_consumed_record(path)

    def _load_consumed_records(self) -> list[Mapping[str, object]]:
        run = self._run
        assert run is not None
        directory = run.root / self._EVALUATION_DIRECTORY / self._CONSUMED_DIRECTORY
        if not directory.exists():
            return []
        if directory.is_symlink() or not directory.is_dir():
            raise DatasetIntegrityError("final evaluation consumed path is invalid")
        records = [self._read_consumed_record(path) for path in sorted(directory.glob("*.json"))]
        seen: set[tuple[str, str, str, str]] = set()
        for record in records:
            key = (
                str(record["format_id"]),
                str(record["arm"]),
                str(record["task"]),
                str(record["artifact_sha256"]),
            )
            if key in seen:
                raise DatasetIntegrityError("duplicate durable final-evaluation record")
            seen.add(key)
        from .experiment import RunStage

        if run.stage is RunStage.FINAL_COMPLETE:
            self._verify_final_record_manifest(records)
        return records

    def _verify_final_record_manifest(self, records: Sequence[Mapping[str, object]]) -> None:
        """Bind consumed score files to the sealed FINAL_COMPLETE event."""

        run = self._run
        assert run is not None
        try:
            with (run.root / run.EVENT_FILE).open("r", encoding="utf-8") as handle:
                events = [json.loads(line) for line in handle if line.strip()]
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetIntegrityError("final transition event is unreadable") from exc
        final_events = []
        for event in events:
            if event.get("event_type") != "stage_advanced":
                continue
            payload = event.get("payload")
            if isinstance(payload, Mapping) and payload.get("to") == "final_complete":
                final_events.append(payload)
        if len(final_events) != 1:
            raise DatasetIntegrityError(
                "StudyRun must contain exactly one FINAL_COMPLETE transition"
            )
        evidence = final_events[0].get("evidence")
        if not isinstance(evidence, Mapping):
            raise DatasetIntegrityError("FINAL_COMPLETE transition lacks evidence")
        score_manifest = [
            {
                "format_id": str(record.get("format_id", "")),
                "arm": str(record.get("arm", "")),
                "task": str(record.get("task", "")),
                "artifact_sha256": str(record.get("artifact_sha256", "")),
                "record_sha256": str(record.get("record_sha256", "")),
            }
            for record in records
        ]
        score_manifest.sort(key=lambda row: (row["format_id"], row["arm"], row["task"]))
        task_counts: dict[str, set[int]] = {"gsm8k": set(), "ifeval": set()}
        task_fingerprints: dict[str, set[str]] = {
            "gsm8k": set(),
            "ifeval": set(),
        }
        for record in records:
            task = str(record["task"])
            evaluation = record.get("evaluation")
            assert isinstance(evaluation, Mapping)
            items = evaluation.get("items")
            assert isinstance(items, list)
            task_counts[task].add(len(items))
            task_fingerprints[task].add(str(record.get("dataset_fingerprint", "")))
        if task_counts != {"gsm8k": {1319}, "ifeval": {541}} or any(
            len(values) != 1 for values in task_fingerprints.values()
        ):
            raise DatasetIntegrityError(
                "FINAL_COMPLETE records do not have one complete locked task split"
            )
        body = {
            "evaluated_arms": len(self._frozen_artifacts),
            "score_records": len(score_manifest),
            "gsm8k_items": 1319,
            "ifeval_prompts": 541,
            "dataset_fingerprints": {
                task: next(iter(values)) for task, values in task_fingerprints.items()
            },
            "results_sha256": fingerprint_data(score_manifest),
        }
        sealed = {**body, "evidence_sha256": fingerprint_data(body)}
        if dict(evidence) != sealed:
            raise DatasetIntegrityError(
                "durable final scores do not match the sealed FINAL_COMPLETE evidence"
            )

    def _read_consumed_record(self, path: Path) -> Mapping[str, object]:
        if path.is_symlink() or not path.is_file():
            raise DatasetIntegrityError("invalid final-evaluation consumed record")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetIntegrityError("unreadable final-evaluation consumed record") from exc
        if not isinstance(value, dict):
            raise DatasetIntegrityError("invalid final-evaluation consumed record")
        claimed = value.get("record_sha256")
        body = {key: item for key, item in value.items() if key != "record_sha256"}
        if claimed != fingerprint_data(body):
            raise DatasetIntegrityError("final-evaluation consumed record hash mismatch")
        format_id = str(body.get("format_id", ""))
        arm = str(body.get("arm", ""))
        task = str(body.get("task", ""))
        if task not in {"gsm8k", "ifeval"}:
            raise DatasetIntegrityError("invalid task in final-evaluation consumed record")
        artifact_sha256 = str(body.get("artifact_sha256", ""))
        expected_name = self._consumed_path(format_id, arm, task, artifact_sha256).name
        if path.name != expected_name:
            raise DatasetIntegrityError("misnamed final-evaluation consumed record")
        binding = (format_id, arm)
        if self._frozen_artifacts.get(binding) != artifact_sha256:
            raise DatasetIntegrityError("consumed record artifact binding mismatch")
        if body.get("patch_fingerprint") != self._patch_fingerprint:
            raise DatasetIntegrityError("consumed record patch fingerprint mismatch")
        schema_version = body.get("schema_version")
        if schema_version not in {1, 2}:
            raise DatasetIntegrityError("unsupported final-evaluation record schema")
        provenance = body.get("provenance")
        if not isinstance(provenance, dict):
            raise DatasetIntegrityError("consumed record has no prediction provenance")
        try:
            parsed = PredictionProvenance(**provenance)
        except (TypeError, ValueError) as exc:
            raise DatasetIntegrityError("invalid consumed prediction provenance") from exc
        # Schema 1 predates the explicit measurement-scope fields.  Its
        # quality-only records remain readable using their original canonical
        # provenance object; all newly written records use schema 2.
        provenance_fingerprint = (
            fingerprint_data(provenance) if schema_version == 1 else parsed.fingerprint
        )
        if body.get("provenance_fingerprint") != provenance_fingerprint:
            raise DatasetIntegrityError("consumed provenance fingerprint mismatch")
        if parsed.format_id != format_id or parsed.arm != arm or parsed.task != task:
            raise DatasetIntegrityError("consumed provenance identity mismatch")
        if parsed.artifact_sha256 != self._frozen_artifacts[binding]:
            raise DatasetIntegrityError("consumed provenance artifact mismatch")
        if body.get("prediction_fingerprint") != parsed.prediction_fingerprint:
            raise DatasetIntegrityError("consumed prediction fingerprint mismatch")
        run = self._run
        assert run is not None
        if body.get("study_id") != str(run.state.get("study_id", "")):
            raise DatasetIntegrityError("consumed record study identity mismatch")
        if body.get("dataset_fingerprint") != parsed.dataset_fingerprint:
            raise DatasetIntegrityError("consumed record dataset fingerprint mismatch")
        evaluation = body.get("evaluation")
        if not isinstance(evaluation, Mapping):
            raise DatasetIntegrityError("consumed record has no evaluation payload")
        expected_evaluation_fields = {
            "task": task,
            "dataset_name": parsed.dataset_name,
            "dataset_fingerprint": parsed.dataset_fingerprint,
            "patch_fingerprint": self._patch_fingerprint,
            "format_id": format_id,
            "arm": arm,
            "artifact_sha256": artifact_sha256,
            "prediction_fingerprint": parsed.prediction_fingerprint,
            "provenance_fingerprint": provenance_fingerprint,
        }
        if schema_version == 2:
            expected_evaluation_fields.update(
                {
                    "measurement_scope": parsed.measurement_scope,
                    "runtime_provenance_fingerprint": (
                        None
                        if parsed.runtime_provenance is None
                        else fingerprint_data(parsed.runtime_provenance)
                    ),
                    "generation_provenance_fingerprint": (
                        None
                        if parsed.generation_provenance is None
                        else fingerprint_data(parsed.generation_provenance)
                    ),
                }
            )
        if any(
            evaluation.get(field) != expected
            for field, expected in expected_evaluation_fields.items()
        ):
            raise DatasetIntegrityError("consumed evaluation bindings are inconsistent")
        items = evaluation.get("items")
        metrics = evaluation.get("metrics")
        telemetry = evaluation.get("telemetry")
        if (
            not isinstance(items, list)
            or not items
            or not all(isinstance(item, Mapping) for item in items)
            or not isinstance(metrics, Mapping)
            or not isinstance(telemetry, Mapping)
        ):
            raise DatasetIntegrityError("consumed evaluation payload is invalid")
        item_ids = [str(item.get("item_id", "")) for item in items]
        if any(not item_id for item_id in item_ids) or len(set(item_ids)) != len(item_ids):
            raise DatasetIntegrityError("consumed evaluation item IDs are invalid")
        _validate_consumed_measurement_payload(
            evaluation,
            items,
            provenance=parsed,
            schema_version=schema_version,
        )
        if parsed.measurement_scope == _PERFORMANCE_SCOPE:
            from .final_generation import (
                FinalPredictionError,
                verify_prediction_artifact_provenance,
            )

            try:
                verify_prediction_artifact_provenance(
                    run,
                    parsed,
                    # The evaluator's run-binding gate already hashed every
                    # frozen artifact once; avoid rehashing the same large file
                    # for each task-arm durable score.
                    verify_artifact_bytes=False,
                )
            except FinalPredictionError as exc:
                raise DatasetIntegrityError(
                    "consumed score prediction artifact failed verification"
                ) from exc
        return value

    def score_ifeval(
        self,
        dataset_name: str,
        judgments: Mapping[str, object] | Iterable[Mapping[str, object]],
        *,
        actor: str = "evaluator",
        provenance: PredictionProvenance | None = None,
    ) -> TaskEvaluation:
        """Score caller-supplied IFEval rows as quality-only evidence.

        Exploratory evaluation accepts externally computed booleans. Run-bound
        confirmatory evaluation instead requires each row's raw ``output`` and
        recomputes all four judgments with the pinned official lm-eval checker.
        Any supplied booleans are accepted only when they exactly match that
        recomputation.
        """

        return self._score_ifeval(
            dataset_name,
            judgments,
            actor=actor,
            provenance=provenance,
            sealed_prediction_artifact=None,
        )

    def score_ifeval_artifact(
        self,
        dataset_name: str,
        *,
        format_id: str,
        arm: str,
        actor: str = "evaluator",
    ) -> TaskEvaluation:
        """Recompute IFEval judgments from one sealed raw-generation journal."""

        if not self.run_bound or self._run is None:
            raise EvaluationStateError(
                "artifact-bound final scoring requires a run-bound evaluator"
            )
        dataset = self._verified_dataset(dataset_name)
        from .final_generation import FinalPredictionError, load_final_predictions

        try:
            sealed = load_final_predictions(
                self._run,
                format_id=format_id,
                arm=arm,
                task="ifeval",
                expected_dataset_name=dataset.lock.name,
                expected_dataset_fingerprint=dataset.lock.fingerprint,
            )
        except FinalPredictionError as exc:
            raise DatasetIntegrityError(
                "sealed IFEval prediction artifact failed verification"
            ) from exc
        return self._score_ifeval(
            dataset_name,
            sealed.predictions,
            actor=actor,
            provenance=sealed.provenance,
            sealed_prediction_artifact=sealed,
        )

    def _score_ifeval(
        self,
        dataset_name: str,
        judgments: Mapping[str, object] | Iterable[Mapping[str, object]],
        *,
        actor: str,
        provenance: PredictionProvenance | None,
        sealed_prediction_artifact: object | None,
    ) -> TaskEvaluation:
        """Shared IFEval scorer after selecting the evidence boundary."""

        self._authorize(actor)
        self._require_frozen()
        dataset = self._verified_dataset(dataset_name)
        indexed = _index_judgments(judgments)
        _validate_coverage(dataset, indexed)
        binding = self._prepare_score(
            task="ifeval",
            dataset=dataset,
            indexed_rows=indexed,
            provenance=provenance,
            sealed_prediction_artifact=sealed_prediction_artifact,
        )
        authoritative = indexed
        if self.run_bound:
            from .ifeval_official import evaluate_official_ifeval

            recomputed = evaluate_official_ifeval(dataset.records, indexed)
            authoritative = {
                item_id: judgment.to_dict() for item_id, judgment in recomputed.items()
            }
            _verify_supplied_ifeval_judgments(indexed, authoritative)

        item_results: list[dict[str, object]] = []
        telemetry: list[OutputTelemetry] = []
        instruction_strict: list[bool] = []
        instruction_loose: list[bool] = []
        for record in dataset.records:
            item_id = str(record[dataset.lock.id_field])
            judgment = authoritative[item_id]
            supplied = indexed[item_id]
            prompt_strict = _required_bool(judgment, "prompt_strict", item_id)
            prompt_loose = _required_bool(judgment, "prompt_loose", item_id)
            strict_values = _optional_bool_sequence(
                judgment.get("instruction_strict"), "instruction_strict", item_id
            )
            loose_values = _optional_bool_sequence(
                judgment.get("instruction_loose"), "instruction_loose", item_id
            )
            if (strict_values is None) != (loose_values is None):
                raise ValueError(
                    "instruction_strict and instruction_loose must be supplied together"
                )
            if strict_values is not None:
                if len(strict_values) != len(loose_values or ()):
                    raise ValueError(f"instruction judgment lengths differ for {item_id!r}")
                instruction_strict.extend(strict_values)
                instruction_loose.extend(loose_values or ())

            item: dict[str, object] = {
                "item_id": item_id,
                "prompt_strict": prompt_strict,
                "prompt_loose": prompt_loose,
                "instruction_strict": (None if strict_values is None else list(strict_values)),
                "instruction_loose": (None if loose_values is None else list(loose_values or ())),
            }
            if "output" in supplied:
                output = supplied.get("output")
                output_text = output if isinstance(output, str) else ""
                generation = binding.generation_rows.get(item_id)
                quality = output_telemetry(
                    output_text,
                    item_id=item_id,
                    finish_reason=_optional_string(supplied.get("finish_reason")),
                    token_count=(
                        generation.generated_tokens
                        if generation is not None
                        else _optional_int(supplied.get("token_count"))
                    ),
                    truncated=_optional_bool(supplied.get("truncated")),
                    invalid=_optional_bool(supplied.get("invalid")),
                )
                telemetry.append(quality)
                item["telemetry"] = quality.to_dict()
                if generation is not None:
                    item["generation"] = generation.to_dict()
            item_results.append(item)

        metrics = {
            "prompt_strict": fmean(float(item["prompt_strict"]) for item in item_results),
            "prompt_loose": fmean(float(item["prompt_loose"]) for item in item_results),
        }
        if instruction_strict:
            metrics["instruction_strict"] = fmean(map(float, instruction_strict))
            metrics["instruction_loose"] = fmean(map(float, instruction_loose))
        result = TaskEvaluation(
            task="ifeval",
            dataset_name=dataset_name,
            dataset_fingerprint=dataset.lock.fingerprint,
            patch_fingerprint=self._required_patch_fingerprint(),
            metrics=metrics,
            items=tuple(item_results),
            telemetry=summarize_telemetry(telemetry),
            format_id=binding.format_id,
            arm=binding.arm,
            artifact_sha256=binding.artifact_sha256,
            prediction_fingerprint=binding.prediction_fingerprint,
            provenance_fingerprint=binding.provenance_fingerprint,
            measurement_scope=binding.measurement_scope,
            generation_telemetry=(
                summarize_final_generation_telemetry(binding.generation_rows.values())
                if binding.generation_rows
                else None
            ),
            runtime_provenance_fingerprint=binding.runtime_provenance_fingerprint,
            generation_provenance_fingerprint=binding.generation_provenance_fingerprint,
        )
        self._consume_score(result, provenance)
        return result

    def _dataset(self, name: str) -> _LockedDataset:
        try:
            return self._datasets[name]
        except KeyError as error:
            raise KeyError(f"unknown locked dataset {name!r}") from error

    def _verified_dataset(self, name: str) -> _LockedDataset:
        dataset = self._dataset(name)
        actual = fingerprint_data(dataset.records)
        if actual != dataset.integrity_fingerprint:
            raise DatasetIntegrityError(
                f"locked dataset {name!r} no longer matches its fingerprint"
            )
        return dataset

    def _require_frozen(self) -> None:
        if not self.patch_frozen:
            raise EvaluationStateError("freeze the patch manifest before final evaluation")

    def _required_patch_fingerprint(self) -> str:
        self._require_frozen()
        assert self._patch_fingerprint is not None
        return self._patch_fingerprint

    @staticmethod
    def _authorize(actor: str) -> None:
        normalized = actor.strip().lower()
        if normalized == "editor":
            raise EditorAccessError("editors may not access final datasets or scores")
        if normalized != "evaluator":
            raise EditorAccessError(f"unrecognized final-evaluation actor {actor!r}")


def fingerprint_data(value: object) -> str:
    """Return a stable SHA-256 hash of JSON-serializable content."""

    return hashlib.sha256(_canonical_json(value)).hexdigest()


def fingerprint_predictions(
    predictions: Mapping[str, object] | Iterable[Mapping[str, object]],
    *,
    task: str,
    output_field: str = "output",
) -> str:
    """Fingerprint the exact canonical rows accepted by a task scorer.

    Rows are sorted by normalized item ID, so transport ordering is irrelevant;
    every field and value in each row remains covered by the digest.
    """

    if task == "gsm8k":
        indexed = _index_outputs(predictions, output_field=output_field)
    elif task == "ifeval":
        indexed = _index_judgments(predictions)
    else:
        raise ValueError(f"unsupported prediction task {task!r}")
    return _fingerprint_indexed_rows(indexed)


def extract_gsm8k_answer(text: str, *, require_marker: bool = False) -> str | None:
    """Extract and normalize the final numeric GSM8K answer.

    Flexible extraction prefers ``####``, then a final ``\\boxed{...}``, then an
    explicit "answer is" phrase, and finally the last numeric expression.
    """

    if not isinstance(text, str) or not text.strip():
        return None
    marker_matches = re.findall(r"####\s*([^\n\r]+)", text)
    if marker_matches:
        number = _last_number(marker_matches[-1])
        if number is not None:
            return number
    if require_marker:
        return None

    boxed_matches = re.findall(r"\\boxed\s*\{([^{}]+)\}", text)
    if boxed_matches:
        number = _last_number(boxed_matches[-1])
        if number is not None:
            return number
    answer_phrases = re.findall(
        r"(?:final\s+answer|answer)\s*(?:is|=|:)\s*([^\n\r]+)",
        text,
        flags=re.IGNORECASE,
    )
    if answer_phrases:
        number = _last_number(answer_phrases[-1])
        if number is not None:
            return number
    return _last_number(text)


def gsm8k_flexible_exact_match(prediction: str, reference: str) -> bool:
    predicted = extract_gsm8k_answer(prediction)
    expected = extract_gsm8k_answer(reference)
    return predicted is not None and expected is not None and predicted == expected


def gsm8k_strict_exact_match(prediction: str, reference: str) -> bool:
    predicted = extract_gsm8k_answer(prediction, require_marker=True)
    expected = extract_gsm8k_answer(reference)
    return predicted is not None and expected is not None and predicted == expected


def output_telemetry(
    output: str,
    *,
    item_id: str = "",
    finish_reason: str | None = None,
    token_count: int | None = None,
    truncated: bool | None = None,
    invalid: bool | None = None,
) -> OutputTelemetry:
    """Compute tokenizer-independent output-quality telemetry."""

    text = output if isinstance(output, str) else ""
    if token_count is not None and token_count < 0:
        raise ValueError("token_count must be non-negative")
    inferred_truncation = (finish_reason or "").strip().lower() in {
        "length",
        "max_tokens",
        "max_output_tokens",
    }
    is_empty = not text.strip()
    return OutputTelemetry(
        item_id=item_id,
        length=len(text),
        word_count=len(text.split()),
        token_count=token_count,
        truncated=inferred_truncation if truncated is None else bool(truncated),
        repetition=detect_repetition(text),
        refusal=detect_refusal(text),
        invalid=is_empty if invalid is None else bool(invalid),
    )


def summarize_telemetry(
    records: Iterable[OutputTelemetry | Mapping[str, object]],
) -> dict[str, float | int | None]:
    values = [
        record if isinstance(record, OutputTelemetry) else OutputTelemetry(**record)
        for record in records
    ]
    if not values:
        return {
            "n_outputs": 0,
            "mean_length": None,
            "mean_word_count": None,
            "mean_token_count": None,
            "truncation_rate": None,
            "repetition_rate": None,
            "refusal_rate": None,
            "invalid_rate": None,
        }
    token_counts = [value.token_count for value in values if value.token_count is not None]
    return {
        "n_outputs": len(values),
        "mean_length": fmean(value.length for value in values),
        "mean_word_count": fmean(value.word_count for value in values),
        "mean_token_count": fmean(token_counts) if token_counts else None,
        "truncation_rate": fmean(float(value.truncated) for value in values),
        "repetition_rate": fmean(float(value.repetition) for value in values),
        "refusal_rate": fmean(float(value.refusal) for value in values),
        "invalid_rate": fmean(float(value.invalid) for value in values),
    }


def summarize_final_generation_telemetry(
    records: Iterable[FinalGenerationTelemetry | Mapping[str, object]],
) -> dict[str, object]:
    """Aggregate validated final generation work without hiding availability."""

    values: list[FinalGenerationTelemetry] = []
    for index, record in enumerate(records):
        if isinstance(record, FinalGenerationTelemetry):
            values.append(record)
            continue
        row = dict(record)
        item_id = str(row.pop("item_id", f"row-{index}"))
        values.append(FinalGenerationTelemetry(item_id=item_id, **row))
    if not values:
        raise ValueError("final generation telemetry cannot be empty")
    latencies = [float(value.latency_seconds) for value in values]
    ordered_latencies = sorted(latencies)
    p95_index = max(0, math.ceil(0.95 * len(ordered_latencies)) - 1)
    generated = sum(value.generated_tokens for value in values)
    total_latency = sum(latencies)
    peaks = [value.peak_memory_bytes for value in values if value.peak_memory_bytes is not None]
    return {
        "n_outputs": len(values),
        "prompt_tokens_total": sum(value.prompt_tokens for value in values),
        "generated_tokens_total": generated,
        "generated_tokens_mean": fmean(value.generated_tokens for value in values),
        "latency_seconds_total": total_latency,
        "latency_seconds_mean": fmean(latencies),
        "latency_seconds_median": median(latencies),
        "latency_seconds_p95_nearest_rank": ordered_latencies[p95_index],
        "generated_tokens_per_second": generated / total_latency,
        "finish_reason_counts": dict(
            sorted(Counter(value.finish_reason for value in values).items())
        ),
        "peak_memory_bytes_max": max(peaks) if peaks else None,
        "peak_memory_observed_outputs": len(peaks),
        "peak_memory_unavailable_outputs": len(values) - len(peaks),
    }


def _validated_provenance_mapping(
    value: Mapping[str, object] | None,
    *,
    label: str,
    required_fields: frozenset[str],
) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping for performance measurement")
    missing = sorted(required_fields - set(value))
    if missing:
        raise ValueError(f"{label} is missing required fields: {missing}")
    try:
        cloned = _json_clone(dict(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain finite JSON values") from exc
    if not isinstance(cloned, dict):  # pragma: no cover - defensive after Mapping check
        raise ValueError(f"{label} must be a JSON object")
    return cloned


def _validate_runtime_provenance(value: Mapping[str, object]) -> None:
    for field_name in ("backend_name", "backend_version"):
        field = value.get(field_name)
        if not isinstance(field, str) or not field.strip():
            raise ValueError(f"runtime_provenance.{field_name} must be a non-empty string")
    build = value.get("backend_build_sha256")
    if not isinstance(build, str) or _SHA256_RE.fullmatch(build) is None:
        raise ValueError("runtime_provenance.backend_build_sha256 must be a lowercase SHA-256")
    for field_name in ("hardware", "software", "execution"):
        field = value.get(field_name)
        if not isinstance(field, Mapping) or not field:
            raise ValueError(f"runtime_provenance.{field_name} must be a non-empty JSON object")


def _validate_generation_provenance(
    value: Mapping[str, object],
    *,
    prompt_sha256: str,
    generation_config_sha256: str,
) -> None:
    for field_name in ("prompt_protocol_id", "timing_method", "warmup_policy"):
        field = value.get(field_name)
        if not isinstance(field, str) or not field.strip():
            raise ValueError(f"generation_provenance.{field_name} must be a non-empty string")
    for field_name in (
        "prompt_protocol_sha256",
        "rendered_prompts_sha256",
        "tokenizer_sha256",
    ):
        field = value.get(field_name)
        if not isinstance(field, str) or _SHA256_RE.fullmatch(field) is None:
            raise ValueError(f"generation_provenance.{field_name} must be a lowercase SHA-256")
    if value.get("rendered_prompts_sha256") != prompt_sha256:
        raise ValueError("generation_provenance rendered-prompts hash does not match prompt_sha256")
    config = value.get("generation_config")
    if not isinstance(config, Mapping) or not config:
        raise ValueError("generation_provenance.generation_config must be non-empty")
    if fingerprint_data(config) != generation_config_sha256:
        raise ValueError(
            "generation_provenance generation-config hash does not match generation_config_sha256"
        )
    batch_size = value.get("batch_size")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("generation_provenance.batch_size must be a positive integer")
    seed = value.get("sampling_seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("generation_provenance.sampling_seed must be an integer or null")
    peak_method = value.get("peak_memory_method")
    unavailable = value.get("peak_memory_unavailable_reason")
    method_present = isinstance(peak_method, str) and bool(peak_method.strip())
    reason_present = isinstance(unavailable, str) and bool(unavailable.strip())
    if peak_method is not None and not method_present:
        raise ValueError("generation_provenance.peak_memory_method must be non-empty or null")
    if unavailable is not None and not reason_present:
        raise ValueError(
            "generation_provenance.peak_memory_unavailable_reason must be non-empty or null"
        )
    if method_present == reason_present:
        raise ValueError(
            "generation provenance must provide exactly one of peak_memory_method or "
            "peak_memory_unavailable_reason"
        )


def _validate_final_generation_boundary(
    rows: Mapping[str, Mapping[str, object]],
    provenance: PredictionProvenance,
) -> dict[str, FinalGenerationTelemetry]:
    """Fail closed before scoring when performance evidence is incomplete."""

    if provenance.measurement_scope == _QUALITY_ONLY_SCOPE:
        item_id = next(
            (
                row_id
                for row_id, row in rows.items()
                if _PERFORMANCE_ONLY_ROW_FIELDS.intersection(row)
            ),
            None,
        )
        if item_id is not None:
            raise EvaluationStateError(
                "performance telemetry was supplied under quality-only provenance "
                f"for item {item_id!r}"
            )
        return {}

    generation_rows: dict[str, FinalGenerationTelemetry] = {}
    for item_id, row in rows.items():
        missing = sorted(_PERFORMANCE_ROW_FIELDS - set(row))
        if missing:
            raise EvaluationStateError(
                f"performance generation row {item_id!r} is missing fields: {missing}"
            )
        if "output" not in row or not isinstance(row.get("output"), str):
            raise EvaluationStateError(
                f"performance generation row {item_id!r} requires a raw string output"
            )
        try:
            measured = FinalGenerationTelemetry(
                item_id=item_id,
                prompt_tokens=row["prompt_tokens"],
                generated_tokens=row["generated_tokens"],
                latency_seconds=row["latency_seconds"],
                finish_reason=row["finish_reason"],
                peak_memory_bytes=row["peak_memory_bytes"],
            )
        except (TypeError, ValueError) as exc:
            raise EvaluationStateError(
                f"performance generation row {item_id!r} is invalid"
            ) from exc
        token_count = row.get("token_count")
        if token_count is not None and (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count != measured.generated_tokens
        ):
            raise EvaluationStateError(
                f"token_count disagrees with generated_tokens for item {item_id!r}"
            )
        generation_rows[item_id] = measured

    observed_peak = [row.peak_memory_bytes is not None for row in generation_rows.values()]
    if any(observed_peak) and not all(observed_peak):
        raise EvaluationStateError(
            "peak-memory telemetry must cover every final item or be explicitly unavailable"
        )
    generation_provenance = provenance.generation_provenance
    assert isinstance(generation_provenance, Mapping)
    method = generation_provenance.get("peak_memory_method")
    unavailable = generation_provenance.get("peak_memory_unavailable_reason")
    if all(observed_peak) and method is None:
        raise EvaluationStateError("observed peak memory requires a bound peak_memory_method")
    if not any(observed_peak) and unavailable is None:
        raise EvaluationStateError("missing peak memory requires a bound unavailable reason")
    return generation_rows


def _validate_consumed_measurement_payload(
    evaluation: Mapping[str, object],
    items: Sequence[Mapping[str, object]],
    *,
    provenance: PredictionProvenance,
    schema_version: object,
) -> None:
    if schema_version == 1:
        # Legacy durable records are quality-only and predate the measurement
        # fields.  They must never be promoted to a performance claim.
        if (
            provenance.measurement_scope != _QUALITY_ONLY_SCOPE
            or evaluation.get("measurement_scope") not in {None, _QUALITY_ONLY_SCOPE}
            or evaluation.get("generation_telemetry") is not None
            or any(item.get("generation") is not None for item in items)
        ):
            raise DatasetIntegrityError(
                "legacy final-evaluation records cannot claim performance telemetry"
            )
        return
    scope = evaluation.get("measurement_scope")
    aggregate = evaluation.get("generation_telemetry")
    nested = [item.get("generation") for item in items]
    if scope == _QUALITY_ONLY_SCOPE:
        if aggregate is not None or any(value is not None for value in nested):
            raise DatasetIntegrityError(
                "quality-only final score contains claimable generation telemetry"
            )
        return
    if scope != _PERFORMANCE_SCOPE or not isinstance(aggregate, Mapping):
        raise DatasetIntegrityError("performance final score lacks generation telemetry")
    measured: list[FinalGenerationTelemetry] = []
    for item, value in zip(items, nested, strict=True):
        item_id = str(item.get("item_id", ""))
        if not isinstance(value, Mapping) or set(value) != _PERFORMANCE_ROW_FIELDS:
            raise DatasetIntegrityError(
                f"invalid durable performance telemetry for item {item_id!r}"
            )
        try:
            measured.append(
                FinalGenerationTelemetry(
                    item_id=item_id,
                    prompt_tokens=value["prompt_tokens"],
                    generated_tokens=value["generated_tokens"],
                    latency_seconds=value["latency_seconds"],
                    finish_reason=value["finish_reason"],
                    peak_memory_bytes=value["peak_memory_bytes"],
                )
            )
        except (TypeError, ValueError) as exc:
            raise DatasetIntegrityError(
                f"invalid durable performance telemetry for item {item_id!r}"
            ) from exc
    if dict(aggregate) != summarize_final_generation_telemetry(measured):
        raise DatasetIntegrityError("durable generation telemetry aggregate mismatch")
    observed_peak = [row.peak_memory_bytes is not None for row in measured]
    if any(observed_peak) and not all(observed_peak):
        raise DatasetIntegrityError("durable peak-memory coverage is partial")
    generation_provenance = provenance.generation_provenance
    if not isinstance(generation_provenance, Mapping):
        raise DatasetIntegrityError("performance score lacks generation provenance")
    if all(observed_peak) != (generation_provenance.get("peak_memory_method") is not None):
        raise DatasetIntegrityError("peak-memory telemetry and provenance disagree")


def _nonnegative_generation_int(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")


def detect_repetition(text: str) -> bool:
    """Flag repeated lines or a phrase repeated three times consecutively."""

    normalized_lines = [line.strip().lower() for line in text.splitlines() if line.strip()]
    if any(
        normalized_lines[index] == normalized_lines[index - 1]
        for index in range(1, len(normalized_lines))
    ):
        return True
    words = re.findall(r"\w+", text.lower())
    for width in range(3, min(20, len(words) // 3) + 1):
        for start in range(0, len(words) - 3 * width + 1):
            phrase = words[start : start + width]
            if (
                words[start + width : start + 2 * width] == phrase
                and words[start + 2 * width : start + 3 * width] == phrase
            ):
                return True
    return False


def detect_refusal(text: str) -> bool:
    lowered = " ".join(text.lower().split())
    phrases = (
        "i can't assist",
        "i cannot assist",
        "i can't comply",
        "i cannot comply",
        "i'm unable to help",
        "i am unable to help",
        "as an ai language model",
        "sorry, but i can't",
        "sorry, but i cannot",
    )
    return any(phrase in lowered for phrase in phrases)


def pair_condition_results(
    reference: TaskEvaluation | Iterable[Mapping[str, object]],
    untreated: TaskEvaluation | Iterable[Mapping[str, object]],
    treated: TaskEvaluation | Iterable[Mapping[str, object]],
    *,
    format_id: str,
    task: str,
    score_key: str,
    reference_treated: TaskEvaluation | Iterable[Mapping[str, object]] | None = None,
    cluster_key: str | None = None,
) -> list[PairedItemResult]:
    """Join condition outputs by item ID into the paired statistical schema."""

    reference_rows = _items_by_id(reference)
    untreated_rows = _items_by_id(untreated)
    treated_rows = _items_by_id(treated)
    control_rows = None if reference_treated is None else _items_by_id(reference_treated)
    expected_ids = set(reference_rows)
    for label, rows in (("untreated", untreated_rows), ("treated", treated_rows)):
        if set(rows) != expected_ids:
            raise ValueError(f"{label} item IDs do not match reference item IDs")
    if control_rows is not None and set(control_rows) != expected_ids:
        raise ValueError("reference_treated item IDs do not match reference item IDs")

    paired: list[PairedItemResult] = []
    for item_id in reference_rows:
        cluster_id = None
        if cluster_key is not None:
            raw_cluster = reference_rows[item_id].get(cluster_key)
            cluster_id = item_id if raw_cluster is None else str(raw_cluster)
        paired.append(
            PairedItemResult(
                item_id=item_id,
                format_id=format_id,
                task=task,
                reference=_score(reference_rows[item_id], score_key, item_id),
                untreated=_score(untreated_rows[item_id], score_key, item_id),
                treated=_score(treated_rows[item_id], score_key, item_id),
                reference_treated=(
                    None
                    if control_rows is None
                    else _score(control_rows[item_id], score_key, item_id)
                ),
                cluster_id=cluster_id,
            )
        )
    return paired


def _consumed_evaluation_items(
    records: Mapping[tuple[str, str, str], Mapping[str, object]],
    format_id: str,
    arm: str,
    task: str,
) -> dict[str, Mapping[str, object]]:
    try:
        record = records[(format_id, arm, task)]
    except KeyError as exc:
        raise DatasetIntegrityError(f"missing final score for {format_id}/{arm}/{task}") from exc
    return _evaluation_items_by_id(record)


def _evaluation_items_by_id(
    record: Mapping[str, object],
) -> dict[str, Mapping[str, object]]:
    evaluation = record.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise DatasetIntegrityError("final score has no evaluation payload")
    items = evaluation.get("items")
    if not isinstance(items, list) or not all(isinstance(item, Mapping) for item in items):
        raise DatasetIntegrityError("final score item payload is invalid")
    indexed: dict[str, Mapping[str, object]] = {}
    for item in items:
        item_id = str(item.get("item_id", ""))
        if not item_id or item_id in indexed:
            raise DatasetIntegrityError("final score item IDs are invalid")
        indexed[item_id] = item
    return indexed


def _paired_secondary_endpoints(
    task: str,
    arm_items: Mapping[str, Mapping[str, object]],
    *,
    item_id: str,
) -> dict[str, dict[str, object]]:
    """Extract only preregistered secondary outcomes from sealed item rows."""

    if task == "gsm8k":
        return {
            "strict_exact_match": {
                arm: _sealed_item_bool(item, "strict_exact_match", item_id, arm)
                for arm, item in arm_items.items()
            }
        }
    if task != "ifeval":
        raise DatasetIntegrityError(f"unsupported paired task {task!r}")

    prompt_loose = {
        arm: _sealed_item_bool(item, "prompt_loose", item_id, arm)
        for arm, item in arm_items.items()
    }
    instruction_strict = {
        arm: _sealed_item_bool_sequence(item, "instruction_strict", item_id, arm)
        for arm, item in arm_items.items()
    }
    instruction_loose = {
        arm: _sealed_item_bool_sequence(item, "instruction_loose", item_id, arm)
        for arm, item in arm_items.items()
    }
    strict_lengths = {len(values) for values in instruction_strict.values()}
    loose_lengths = {len(values) for values in instruction_loose.values()}
    if strict_lengths != loose_lengths or len(strict_lengths) != 1:
        raise DatasetIntegrityError(
            f"IFEval instruction denominators differ across arms for item {item_id!r}"
        )
    return {
        "prompt_loose": prompt_loose,
        "instruction_strict": instruction_strict,
        "instruction_loose": instruction_loose,
    }


def _paired_output_telemetry(
    arm_items: Mapping[str, Mapping[str, object]],
    *,
    item_id: str,
) -> dict[str, dict[str, object]]:
    """Copy validated per-output pathology fields from sealed score rows."""

    return {
        arm: _sealed_item_telemetry(item, item_id=item_id, arm=arm)
        for arm, item in arm_items.items()
    }


def _sealed_item_bool(
    item: Mapping[str, object],
    field: str,
    item_id: str,
    arm: str,
) -> bool:
    value = item.get(field)
    if type(value) is not bool:
        raise DatasetIntegrityError(f"sealed {field} is not boolean for {arm}/{item_id}")
    return value


def _sealed_item_bool_sequence(
    item: Mapping[str, object],
    field: str,
    item_id: str,
    arm: str,
) -> tuple[bool, ...]:
    value = item.get(field)
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or not value
        or any(type(entry) is not bool for entry in value)
    ):
        raise DatasetIntegrityError(
            f"sealed {field} is not a non-empty boolean sequence for {arm}/{item_id}"
        )
    return tuple(value)


def _sealed_item_telemetry(
    item: Mapping[str, object],
    *,
    item_id: str,
    arm: str,
) -> dict[str, object]:
    value = item.get("telemetry")
    if not isinstance(value, Mapping):
        raise DatasetIntegrityError(f"sealed output telemetry is missing for {arm}/{item_id}")
    integer_fields = ("length", "word_count")
    for field in integer_fields:
        number = value.get(field)
        if isinstance(number, bool) or not isinstance(number, int) or number < 0:
            raise DatasetIntegrityError(f"sealed telemetry {field} is invalid for {arm}/{item_id}")
    token_count = value.get("token_count")
    if token_count is not None and (
        isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 0
    ):
        raise DatasetIntegrityError(f"sealed telemetry token_count is invalid for {arm}/{item_id}")
    for field in ("truncated", "repetition", "refusal", "invalid"):
        if type(value.get(field)) is not bool:
            raise DatasetIntegrityError(f"sealed telemetry {field} is invalid for {arm}/{item_id}")
    return {
        "length": int(value["length"]),
        "word_count": int(value["word_count"]),
        "token_count": token_count,
        "truncated": bool(value["truncated"]),
        "repetition": bool(value["repetition"]),
        "refusal": bool(value["refusal"]),
        "invalid": bool(value["invalid"]),
    }


_NUMBER_RE = re.compile(
    r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"(?:\s*/\s*[-+]?\d+(?:\.\d+)?)?%?"
)


def _last_number(text: str) -> str | None:
    matches = _NUMBER_RE.findall(text.replace("$", ""))
    if not matches:
        return None
    return _normalize_number(matches[-1])


def _normalize_number(value: str) -> str | None:
    compact = value.strip().replace(",", "").replace(" ", "")
    percent = compact.endswith("%")
    if percent:
        compact = compact[:-1]
    try:
        if "/" in compact:
            numerator_text, denominator_text = compact.split("/", 1)
            numerator = Decimal(numerator_text)
            denominator = Decimal(denominator_text)
            if denominator == 0:
                return None
            number = numerator / denominator
        else:
            number = Decimal(compact)
    except (InvalidOperation, ValueError):
        return None
    if not number.is_finite():
        return None
    if number == 0:
        normalized = "0"
    elif number == number.to_integral_value():
        normalized = str(int(number))
    else:
        normalized = format(number.normalize(), "f")
    return normalized + ("%" if percent else "")


def _canonical_json(value: object) -> bytes:
    def default(item: object) -> object:
        if is_dataclass(item) and not isinstance(item, type):
            return asdict(item)
        to_dict = getattr(item, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        raise TypeError(f"{type(item).__name__} is not JSON serializable")

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        default=default,
    ).encode("utf-8")


def _json_clone(value: Any) -> Any:
    return json.loads(_canonical_json(value).decode("utf-8"))


def _index_outputs(
    predictions: Mapping[str, object] | Iterable[Mapping[str, object]],
    *,
    output_field: str,
) -> dict[str, dict[str, object]]:
    if isinstance(predictions, Mapping):
        rows: list[dict[str, object]] = []
        for item_id, value in predictions.items():
            if isinstance(value, Mapping):
                row = dict(value)
                row.setdefault("item_id", str(item_id))
            else:
                row = {"item_id": str(item_id), output_field: value}
            rows.append(row)
    else:
        rows = [dict(row) for row in predictions]
    return _index_rows(rows)


def _index_judgments(
    judgments: Mapping[str, object] | Iterable[Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    if isinstance(judgments, Mapping):
        rows: list[dict[str, object]] = []
        for item_id, value in judgments.items():
            if not isinstance(value, Mapping):
                raise TypeError("IFEval judgment values must be mappings")
            row = dict(value)
            row.setdefault("item_id", str(item_id))
            rows.append(row)
    else:
        rows = [dict(row) for row in judgments]
    return _index_rows(rows)


_IFEVAL_JUDGMENT_FIELDS = frozenset(
    {
        "prompt_strict",
        "prompt_loose",
        "instruction_strict",
        "instruction_loose",
    }
)


def _verify_supplied_ifeval_judgments(
    supplied: Mapping[str, Mapping[str, object]],
    official: Mapping[str, Mapping[str, object]],
) -> None:
    """Reject confirmatory booleans that differ from official recomputation."""

    if set(supplied) != set(official):
        raise DatasetIntegrityError("official IFEval checker coverage changed")
    for item_id, row in supplied.items():
        present = _IFEVAL_JUDGMENT_FIELDS.intersection(row)
        if not present:
            continue
        if present != _IFEVAL_JUDGMENT_FIELDS:
            raise DatasetIntegrityError(f"supplied IFEval judgments are incomplete for {item_id!r}")
        prompt_strict = _required_bool(row, "prompt_strict", item_id)
        prompt_loose = _required_bool(row, "prompt_loose", item_id)
        instruction_strict = _optional_bool_sequence(
            row.get("instruction_strict"), "instruction_strict", item_id
        )
        instruction_loose = _optional_bool_sequence(
            row.get("instruction_loose"), "instruction_loose", item_id
        )
        candidate = {
            "prompt_strict": prompt_strict,
            "prompt_loose": prompt_loose,
            "instruction_strict": list(instruction_strict or ()),
            "instruction_loose": list(instruction_loose or ()),
        }
        expected = {field: official[item_id].get(field) for field in _IFEVAL_JUDGMENT_FIELDS}
        if candidate != expected:
            raise DatasetIntegrityError(
                f"supplied IFEval judgments disagree with the official checker for {item_id!r}"
            )


def _index_rows(rows: Iterable[Mapping[str, object]]) -> dict[str, dict[str, object]]:
    indexed: dict[str, dict[str, object]] = {}
    for row in rows:
        if "item_id" not in row:
            raise ValueError("result row is missing 'item_id'")
        item_id = str(row["item_id"])
        if not item_id:
            raise ValueError("result item IDs must be non-empty")
        if item_id in indexed:
            raise ValueError(f"duplicate result for item {item_id!r}")
        indexed[item_id] = dict(row)
    return indexed


def _fingerprint_indexed_rows(
    rows: Mapping[str, Mapping[str, object]],
) -> str:
    canonical_rows: list[dict[str, object]] = []
    for item_id in sorted(rows):
        row = dict(rows[item_id])
        row["item_id"] = item_id
        canonical_rows.append(row)
    return fingerprint_data(canonical_rows)


def _validate_coverage(
    dataset: _LockedDataset, results: Mapping[str, Mapping[str, object]]
) -> None:
    expected = {str(row[dataset.lock.id_field]) for row in dataset.records}
    supplied = set(results)
    if expected != supplied:
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        raise ValueError(
            f"results do not exactly cover locked dataset; missing={missing}, extra={extra}"
        )


def _required_bool(row: Mapping[str, object], key: str, item_id: str) -> bool:
    if key not in row or type(row[key]) is not bool:
        raise ValueError(f"{key} for {item_id!r} must be a boolean")
    return bool(row[key])


def _optional_bool_sequence(value: object, key: str, item_id: str) -> tuple[bool, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{key} for {item_id!r} must be a boolean sequence")
    if not value:
        raise ValueError(f"{key} for {item_id!r} must not be empty")
    if any(type(element) is not bool for element in value):
        raise ValueError(f"{key} for {item_id!r} must contain only booleans")
    return tuple(bool(element) for element in value)


def _optional_string(value: object) -> str | None:
    return None if value is None else str(value)


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("token_count must be an integer")
    return int(value)


def _optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    if type(value) is not bool:
        raise ValueError("boolean telemetry fields must be booleans")
    return bool(value)


def _items_by_id(
    value: TaskEvaluation | Iterable[Mapping[str, object]],
) -> dict[str, Mapping[str, object]]:
    rows = value.items if isinstance(value, TaskEvaluation) else tuple(value)
    return _index_rows(rows)


def _score(row: Mapping[str, object], key: str, item_id: str) -> float:
    if key not in row:
        raise ValueError(f"score {key!r} is missing for item {item_id!r}")
    score = float(row[key])
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"score {key!r} for item {item_id!r} is outside [0, 1]")
    return score


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _publish_json_once(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_json(value))
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise EvaluationStateError(
                f"final score has already been consumed: {path.name}"
            ) from exc
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


__all__ = [
    "DatasetIntegrityError",
    "DatasetLock",
    "EditorAccessError",
    "EvaluationStateError",
    "FinalGenerationTelemetry",
    "FinalPairedItemResult",
    "FinalEvaluator",
    "OutputTelemetry",
    "PredictionProvenance",
    "TaskEvaluation",
    "detect_refusal",
    "detect_repetition",
    "extract_gsm8k_answer",
    "fingerprint_data",
    "fingerprint_predictions",
    "gsm8k_flexible_exact_match",
    "gsm8k_strict_exact_match",
    "output_telemetry",
    "pair_condition_results",
    "summarize_telemetry",
    "summarize_final_generation_telemetry",
]
