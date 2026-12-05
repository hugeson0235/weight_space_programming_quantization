"""Write-once, recomputable evidence for hidden-development checkpoints.

This module is deliberately separate from the editor loop.  It opens only the
two registered hidden-development files, never a final benchmark file, and its
public scoring entry points reject the ``editor`` actor.  Every persisted score
is recomputed from the registered item, raw prediction, and synthetic checker
when a record is validated.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import stat
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any, Literal

from .config import canonical_sha256, file_sha256
from .datasets import Example, fingerprint_examples, read_jsonl, score_synthetic_ifeval
from .evaluation import gsm8k_flexible_exact_match, output_telemetry
from .harness import (
    FINALIZATION_ACTION,
    HarnessError,
    finalization_restore_applied,
)
from .inference import ChatMessage, GenerationResult, GenerationSettings, LocalBackend

_TASKS = ("gsm8k", "ifeval_synthetic")
_DATASET_KEYS = {
    "gsm8k": "gsm8k_hidden",
    "ifeval_synthetic": "ifeval_synthetic_hidden",
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_PRODUCER = re.compile(r"^[A-Za-z0-9_.:/+ -]{1,200}$")
_ACTORS = frozenset({"evaluator", "reporter"})
_GSM8K_PROTOCOL_ID = "lm-eval==0.4.9:gsm8k_cot:8shot"
_IFEVAL_PROTOCOL_ID = "wsp.synthetic-ifeval:zero-shot:v1"
_IFEVAL_PROTOCOL_SPEC = {
    "schema_version": 1,
    "task": "ifeval_synthetic_hidden",
    "messages": [{"role": "user", "content": "<registered-example-prompt>"}],
    "num_fewshot": 0,
}
_EVIDENCE_SCHEMA_VERSION = 2
_EVIDENCE_KEYS = frozenset(
    {
        "schema_version",
        "study_id",
        "config_fingerprint",
        "checkpoint",
        "artifact",
        "native_editability_gate",
        "lineage",
        "datasets",
        "generation",
        "tasks",
        "metrics",
        "comparisons",
        "edit_audit",
        "api",
        "final_data_opened",
        "evidence_id",
    }
)


class CheckpointEvidenceError(RuntimeError):
    """A checkpoint measurement is incomplete, inconsistent, or mutable."""


class CheckpointEvidenceAccessError(PermissionError):
    """An editor attempted to receive hidden-development material or scores."""


@dataclasses.dataclass(frozen=True, slots=True)
class HiddenPrompt:
    """Target-free prompt view supplied to an evaluator-owned prompt builder."""

    item_id: str
    prompt: str


ConversationBuilder = Callable[[str, HiddenPrompt], Sequence[ChatMessage]]


@dataclasses.dataclass(frozen=True, slots=True)
class TaskGenerationPlan:
    """Exact deterministic generation protocol for one hidden task."""

    task: Literal["gsm8k", "ifeval_synthetic"]
    prompt_protocol_id: str
    prompt_protocol_sha256: str
    settings: GenerationSettings
    conversation_builder: ConversationBuilder

    def __post_init__(self) -> None:
        if self.task not in _TASKS:
            raise ValueError(f"unsupported checkpoint task: {self.task}")
        _require_text(self.prompt_protocol_id, "prompt_protocol_id")
        _require_sha256(self.prompt_protocol_sha256, "prompt_protocol_sha256")
        if not callable(self.conversation_builder):
            raise TypeError("conversation_builder must be callable")


@dataclasses.dataclass(frozen=True, slots=True)
class CheckpointPrediction:
    """Raw model output and generation telemetry for one registered item."""

    item_id: str
    prediction: str
    prompt_sha256: str
    prompt_tokens: int
    generated_tokens: int
    latency_seconds: float
    finish_reason: str
    peak_memory_bytes: int | None = None

    def __post_init__(self) -> None:
        _require_text(self.item_id, "item_id")
        if not isinstance(self.prediction, str):
            raise TypeError("prediction must be a string")
        _require_sha256(self.prompt_sha256, "prompt_sha256")
        _nonnegative_int(self.prompt_tokens, "prompt_tokens")
        _nonnegative_int(self.generated_tokens, "generated_tokens")
        if (
            isinstance(self.latency_seconds, bool)
            or not isinstance(self.latency_seconds, (int, float))
            or not math.isfinite(float(self.latency_seconds))
            or self.latency_seconds < 0
        ):
            raise ValueError("latency_seconds must be finite and non-negative")
        _require_text(self.finish_reason, "finish_reason")
        if self.peak_memory_bytes is not None:
            _nonnegative_int(self.peak_memory_bytes, "peak_memory_bytes")

    @classmethod
    def from_result(
        cls,
        item_id: str,
        prompt_sha256: str,
        result: GenerationResult,
    ) -> CheckpointPrediction:
        return cls(
            item_id=item_id,
            prediction=result.text,
            prompt_sha256=prompt_sha256,
            prompt_tokens=result.prompt_tokens,
            generated_tokens=result.generated_tokens,
            latency_seconds=result.latency_seconds,
            finish_reason=result.finish_reason,
            peak_memory_bytes=result.peak_memory_bytes,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class TaskGenerations:
    """Complete raw generations for exactly one locked hidden task."""

    task: Literal["gsm8k", "ifeval_synthetic"]
    prompt_protocol_id: str
    prompt_protocol_sha256: str
    settings: GenerationSettings
    predictions: tuple[CheckpointPrediction, ...]

    def __post_init__(self) -> None:
        if self.task not in _TASKS:
            raise ValueError(f"unsupported checkpoint task: {self.task}")
        _require_text(self.prompt_protocol_id, "prompt_protocol_id")
        _require_sha256(self.prompt_protocol_sha256, "prompt_protocol_sha256")
        if not self.predictions:
            raise ValueError("task generations cannot be empty")

    @property
    def generation_config(self) -> Mapping[str, Any]:
        return dataclasses.asdict(self.settings)

    @property
    def generation_config_sha256(self) -> str:
        return canonical_sha256(self.generation_config)

    @property
    def rendered_prompts_sha256(self) -> str:
        return canonical_sha256(
            [
                {"item_id": row.item_id, "prompt_sha256": row.prompt_sha256}
                for row in self.predictions
            ]
        )


@dataclasses.dataclass(frozen=True, slots=True)
class CheckpointGenerationBundle:
    """Artifact-bound generations for both preregistered hidden tasks."""

    artifact_store_token: str
    backend_name: str
    producer: str
    producer_version: str
    tasks: tuple[TaskGenerations, ...]

    def __post_init__(self) -> None:
        _require_sha256(self.artifact_store_token, "artifact_store_token")
        for field_name in ("backend_name", "producer", "producer_version"):
            value = getattr(self, field_name)
            _require_text(value, field_name)
            if _SAFE_PRODUCER.fullmatch(value) is None:
                raise ValueError(f"{field_name} contains unsupported characters")
        if {task.task for task in self.tasks} != set(_TASKS) or len(self.tasks) != len(_TASKS):
            raise ValueError("generation bundle must contain each hidden task exactly once")


@dataclasses.dataclass(frozen=True, slots=True)
class _HiddenDataset:
    key: str
    path: Path
    examples: tuple[Example, ...]
    fingerprint: Mapping[str, Any]
    file_sha256: str


@dataclasses.dataclass(frozen=True, slots=True)
class _HiddenDatasets:
    manifest_path: Path
    manifest_sha256: str
    datasets: Mapping[str, _HiddenDataset]


def generate_checkpoint_bundle(
    run: Any,
    checkpoint_record: str | Path,
    backend: LocalBackend,
    store: Any,
    plans: Sequence[TaskGenerationPlan],
    *,
    producer: str,
    producer_version: str,
    actor: str = "evaluator",
) -> CheckpointGenerationBundle:
    """Generate both hidden sets from the exact checkpoint-bound local model.

    Packed stores require the version-aware backend/store identity protocol.
    Live BF16 evaluation instead requires that the backend and TensorStore own
    the same in-memory model object.  The prompt builder receives no target or
    scoring metadata.
    """

    _require_actor(actor, scoring=True)
    checkpoint = _load_validated_checkpoint(run, checkpoint_record)
    hidden = _load_hidden_datasets(run)
    normalized_plans = {plan.task: plan for plan in plans}
    if set(normalized_plans) != set(_TASKS) or len(plans) != len(_TASKS):
        raise CheckpointEvidenceError("generation requires one plan per hidden task")
    _assert_registered_generation_contract(run, normalized_plans.values())

    expected_token = checkpoint["artifact"]["store_token"]
    observed_token, packed = _store_token(store)
    if observed_token != expected_token:
        raise CheckpointEvidenceError("evaluator store does not match the checkpoint artifact")
    _assert_backend_binding_before_generation(backend, store, packed=packed)

    task_outputs: list[TaskGenerations] = []
    for task in _TASKS:
        plan = normalized_plans[task]
        dataset = hidden.datasets[task]
        conversations: list[tuple[ChatMessage, ...]] = []
        prompt_hashes: list[str] = []
        for example in dataset.examples:
            raw_conversation = plan.conversation_builder(
                task, HiddenPrompt(example.example_id, example.prompt)
            )
            conversation = _normalize_conversation(raw_conversation)
            conversations.append(conversation)
            prompt_hashes.append(
                canonical_sha256([dataclasses.asdict(message) for message in conversation])
            )
        results = backend.generate(conversations, plan.settings)
        if len(results) != len(dataset.examples):
            raise CheckpointEvidenceError(
                f"backend returned {len(results)} {task} outputs for "
                f"{len(dataset.examples)} prompts"
            )
        predictions = tuple(
            CheckpointPrediction.from_result(example.example_id, prompt_hash, result)
            for example, prompt_hash, result in zip(
                dataset.examples, prompt_hashes, results, strict=True
            )
        )
        task_outputs.append(
            TaskGenerations(
                task=task,  # type: ignore[arg-type]
                prompt_protocol_id=plan.prompt_protocol_id,
                prompt_protocol_sha256=plan.prompt_protocol_sha256,
                settings=plan.settings,
                predictions=predictions,
            )
        )

    final_token, _ = _store_token(store)
    if final_token != expected_token:
        raise CheckpointEvidenceError("artifact changed during hidden generation")
    _assert_backend_binding_after_generation(backend, store, packed=packed, token=expected_token)
    return CheckpointGenerationBundle(
        artifact_store_token=expected_token,
        backend_name=str(backend.name),
        producer=producer,
        producer_version=producer_version,
        tasks=tuple(task_outputs),
    )


def publish_checkpoint_evidence(
    run: Any,
    checkpoint_record: str | Path,
    generations: CheckpointGenerationBundle,
    *,
    actor: str = "evaluator",
) -> Path:
    """Score and atomically publish one first-crossing checkpoint record."""

    _require_actor(actor, scoring=True)
    state = run.state
    if not isinstance(state, Mapping) or state.get("final_opened") is not False:
        raise CheckpointEvidenceError(
            "hidden checkpoint evidence must be published while final data remain sealed"
        )
    checkpoint = _load_validated_checkpoint(run, checkpoint_record)
    _validate_checkpoint_horizon(run, checkpoint)
    if generations.artifact_store_token != checkpoint["artifact"]["store_token"]:
        raise CheckpointEvidenceError("generations are bound to a different artifact token")

    hidden = _load_hidden_datasets(run)
    task_generations = {task.task: task for task in generations.tasks}
    _assert_registered_generation_contract(run, task_generations.values())
    _assert_rendered_prompt_hashes(run, hidden, task_generations.values())
    task_records = {
        task: _build_task_record(hidden.datasets[task], task_generations[task]) for task in _TASKS
    }
    metrics = _primary_metrics(task_records)
    lineage, reference_payloads = _lineage_for_publication(run, checkpoint)
    comparisons = _comparisons(
        checkpoint,
        metrics,
        task_records,
        reference_payloads,
        threshold=float(run.config.checkpoint_measurements.recovery_loss_threshold),
    )
    checkpoint_path = Path(checkpoint["_record_path"])
    checkpoint_reference = {
        "checkpoint_id": checkpoint["checkpoint_id"],
        "record_path": str(checkpoint_path.relative_to(run.root)),
        "record_sha256": file_sha256(checkpoint_path),
        "trajectory_id": checkpoint["trajectory_id"],
        "session_id": checkpoint["session_id"],
        "phase": checkpoint["phase"],
        "condition": checkpoint["condition"],
        "replicate": checkpoint["replicate"],
        "run_id": checkpoint["run_id"],
        "round_target": checkpoint["round_target"],
        "evaluation_binding": _json_copy(checkpoint["evaluation_binding"]),
    }
    dataset_records = {
        task: {
            **dict(hidden.datasets[task].fingerprint),
            "path": str(hidden.datasets[task].path.relative_to(run.root)),
            "file_sha256": hidden.datasets[task].file_sha256,
        }
        for task in _TASKS
    }
    generation_record = {
        "artifact_store_token": generations.artifact_store_token,
        "backend_name": generations.backend_name,
        "producer": generations.producer,
        "producer_version": generations.producer_version,
        "tasks": {task: _generation_metadata(task_generations[task]) for task in _TASKS},
    }
    core = {
        "schema_version": _EVIDENCE_SCHEMA_VERSION,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "checkpoint": checkpoint_reference,
        "artifact": _json_copy(checkpoint["artifact"]),
        "native_editability_gate": _native_gate_binding(run, checkpoint),
        "lineage": lineage,
        "datasets": {
            "manifest_path": str(hidden.manifest_path.relative_to(run.root)),
            "manifest_sha256": hidden.manifest_sha256,
            "tasks": dataset_records,
        },
        "generation": generation_record,
        "tasks": task_records,
        "metrics": metrics,
        "comparisons": comparisons,
        "edit_audit": _edit_audit(checkpoint),
        "api": _api_evidence(checkpoint),
        "final_data_opened": False,
    }
    payload = {**core, "evidence_id": canonical_sha256(core)}
    destination = _evidence_destination(run, checkpoint)
    _assert_first_crossing_is_unique(run, checkpoint, ignore=None)
    _write_once_json(destination, payload)
    try:
        validate_checkpoint_evidence(run, destination, actor="evaluator")
    except Exception:
        # The path is intentionally not deleted: publication is write-once and
        # a failed post-publication audit must remain visible for investigation.
        raise
    return destination


def validate_checkpoint_evidence(
    run: Any,
    record_path: str | Path,
    *,
    actor: str = "evaluator",
) -> Mapping[str, Any]:
    """Recompute item scores, aggregates, comparisons, and every binding."""

    _require_actor(actor, scoring=False)
    return _validate_evidence_internal(run, record_path, stack=set(), cache={})


def checkpoint_report_rows(
    run: Any,
    *,
    actor: str = "reporter",
) -> tuple[Mapping[str, Any], ...]:
    """Return aggregate-only learning-curve rows for report generation."""

    _require_actor(actor, scoring=False)
    root = run.root / "checkpoint_evaluations"
    if not root.exists():
        return ()
    if root.is_symlink() or not root.is_dir():
        raise CheckpointEvidenceError("checkpoint evaluation directory is invalid")
    paths = sorted(root.iterdir())
    if any(path.is_symlink() or not path.is_file() or path.suffix != ".json" for path in paths):
        raise CheckpointEvidenceError("checkpoint evaluation directory has an unknown entry")
    rows: list[Mapping[str, Any]] = []
    for path in paths:
        record = validate_checkpoint_evidence(run, path, actor=actor)
        checkpoint = record["checkpoint"]
        comparisons = record["comparisons"]
        audit = record["edit_audit"]["summary"]
        gate_evidence = record["native_editability_gate"]["record"].get("evidence")
        editable_logical_weights = (
            gate_evidence.get("editable_logical_weights")
            if isinstance(gate_evidence, Mapping)
            else None
        )
        if editable_logical_weights is not None:
            editable_logical_weights = _nonnegative_int(
                editable_logical_weights, "editable logical weights"
            )
            if editable_logical_weights == 0:
                raise CheckpointEvidenceError("editable logical weight count is invalid")
        logical_edit_fraction = (
            None
            if editable_logical_weights is None
            else audit["effective_logical_edits_conservative"] / editable_logical_weights
        )
        api = record["api"]
        hidden_telemetry = {task: _json_copy(record["tasks"][task]["telemetry"]) for task in _TASKS}
        rows.append(
            {
                "condition": checkpoint["condition"],
                "replicate": checkpoint["replicate"],
                "run_id": checkpoint["run_id"],
                "trajectory_id": checkpoint["trajectory_id"],
                "round": checkpoint["round_target"],
                "wsp_estimable": True,
                "structural_missing_reason": None,
                "gsm8k": record["metrics"]["gsm8k"],
                "ifeval_synthetic": record["metrics"]["ifeval_synthetic"],
                "macro": record["metrics"]["macro"],
                "metrics": _json_copy(record["metrics"]),
                "delta_from_round_zero": comparisons["delta_from_round_zero"],
                "bf16_delta_from_round_zero": comparisons["bf16_delta_from_round_zero"],
                "difference_in_differences_vs_bf16": comparisons[
                    "difference_in_differences_vs_bf16"
                ],
                "one_sided_regression_from_round_zero": comparisons[
                    "one_sided_regression_from_round_zero"
                ],
                "one_sided_quantization_regression_vs_bf16": (
                    _report_quantization_regression_vs_bf16(run, record)
                ),
                "baseline_loss_vs_bf16": comparisons["baseline_loss_vs_bf16"],
                "recovery_ratio": comparisons["recovery_ratio"],
                "excess_vs_bf16": comparisons["excess_vs_bf16"],
                "hidden_checkpoint_generation_telemetry": hidden_telemetry,
                "bf16_matched_horizon_evaluation": record["lineage"][
                    "bf16_matched_horizon_evaluation"
                ],
                "unique_logical_weights": audit["unique_logical_weights"],
                "touched_blocks_cumulative": audit["touched_blocks_cumulative"],
                "edit_audit_summary": {
                    **_json_copy(audit),
                    "editable_logical_weights": editable_logical_weights,
                    "logical_edit_fraction": logical_edit_fraction,
                },
                "edit_audit_hashes": {
                    "toolbox_state_sha256": record["edit_audit"]["toolbox_state_sha256"],
                    "tool_audit_sha256": record["edit_audit"]["tool_audit_sha256"],
                    "committed_edit_audit_sha256": record["edit_audit"][
                        "committed_edit_audit_sha256"
                    ],
                },
                "segment_cost_usd": api["segment"]["cost_usd"],
                "cumulative_cost_usd": api["cumulative"]["cost_usd"],
                "segment_api_usage": _json_copy(api["segment"]["usage"]),
                "cumulative_api_usage": _json_copy(api["cumulative"]["usage"]),
                "segment_api_requests": api["segment"]["requests"],
                "cumulative_api_requests": api["cumulative"]["requests"],
                "segment_tool_rounds": api["segment"]["tool_rounds"],
                "cumulative_tool_rounds": api["cumulative"]["tool_rounds"],
                "checkpoint_id": checkpoint["checkpoint_id"],
                "checkpoint_sha256": checkpoint["record_sha256"],
                "artifact_store_token": record["artifact"]["store_token"],
                "native_gate_status": record["native_editability_gate"]["record"]["gate"]["status"],
                "native_gate_record_id": record["native_editability_gate"]["record"]["record_id"],
                "hidden_checkpoint_provenance": {
                    "study_id": record["study_id"],
                    "config_fingerprint": record["config_fingerprint"],
                    "dataset_manifest_sha256": record["datasets"]["manifest_sha256"],
                    "datasets": _json_copy(record["datasets"]["tasks"]),
                    "generation": _json_copy(record["generation"]),
                    "artifact": _json_copy(record["artifact"]),
                },
                "evidence_id": record["evidence_id"],
                "evidence_sha256": file_sha256(path),
            }
        )
    rows.sort(key=lambda row: (str(row["condition"]), int(row["replicate"]), int(row["round"])))
    return tuple(rows)


def checkpoint_uncertainty_rows(
    run: Any,
    *,
    actor: str = "reporter",
) -> tuple[Mapping[str, Any], ...]:
    """Aggregate independent editor trajectories without pseudo-replication.

    The sample standard deviation is across independently started trajectories
    for one condition and horizon.  It is deliberately ``None`` when only one
    trajectory is available.  Benchmark-item uncertainty belongs to the paired
    final analysis and is not replaced by this editor-variability summary.
    """

    _require_actor(actor, scoring=False)
    grouped: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for row in checkpoint_report_rows(run, actor=actor):
        if (
            row.get("wsp_estimable", True) is not True
            or row.get("structural_missing_reason") is not None
        ):
            raise CheckpointEvidenceError(
                "structurally missing checkpoints cannot enter uncertainty aggregates"
            )
        grouped.setdefault((str(row["condition"]), int(row["round"])), []).append(row)

    result: list[Mapping[str, Any]] = []
    for (condition, horizon), rows in sorted(grouped.items()):
        rows.sort(key=lambda row: (int(row["replicate"]), int(row["run_id"])))
        identities = [(int(row["replicate"]), int(row["run_id"])) for row in rows]
        if len(set(identities)) != len(identities):
            raise CheckpointEvidenceError(
                "checkpoint uncertainty group contains a duplicate trajectory"
            )
        result.append(
            {
                "condition": condition,
                "round": horizon,
                "wsp_estimable": True,
                "structural_missing_reason": None,
                "trajectory_count": len(rows),
                "trajectory_identities": [
                    {"replicate": replicate, "run_id": run_id} for replicate, run_id in identities
                ],
                "metrics": _aggregate_checkpoint_mapping(rows, "metrics"),
                "delta_from_round_zero": _aggregate_checkpoint_mapping(
                    rows, "delta_from_round_zero"
                ),
                "baseline_loss_vs_bf16": _aggregate_checkpoint_mapping(
                    rows, "baseline_loss_vs_bf16"
                ),
                "difference_in_differences_vs_bf16": _aggregate_checkpoint_mapping(
                    rows, "difference_in_differences_vs_bf16"
                ),
                "one_sided_regression_from_round_zero": _aggregate_checkpoint_mapping(
                    rows, "one_sided_regression_from_round_zero"
                ),
                "one_sided_quantization_regression_vs_bf16": (
                    _aggregate_checkpoint_mapping(rows, "one_sided_quantization_regression_vs_bf16")
                ),
                "recovery_ratio": _aggregate_checkpoint_mapping(
                    rows, "recovery_ratio", nullable=True
                ),
                "excess_vs_bf16": _aggregate_checkpoint_mapping(rows, "excess_vs_bf16"),
                "cumulative_cost_usd": _sample_summary(
                    [float(Decimal(str(row["cumulative_cost_usd"]))) for row in rows]
                ),
            }
        )
    return tuple(result)


def visible_baseline_report_rows(
    run: Any,
    *,
    actor: str = "reporter",
) -> tuple[Mapping[str, Any], ...]:
    """Return report-safe rows derived from validated visible-baseline items.

    This is intentionally separate from hidden-checkpoint telemetry.  All
    scores, paired BF16 differences, timing, and token summaries are recomputed
    from the validated per-item baseline rows; aggregate fields in the source
    file are never accepted as the sole evidence.
    """

    _require_actor(actor, scoring=False)
    try:
        from .artifacts import ARTIFACT_MANIFESTS
        from .production import (
            BASELINE_CONDITIONS,
            CONDITION_TO_ARTIFACT,
            _load_existing_baseline,
            load_visible_probe_data,
        )
    except ImportError as exc:
        raise CheckpointEvidenceError("visible-baseline validator is unavailable") from exc

    root = run.root / "baselines"
    if not root.exists():
        return ()
    if root.is_symlink() or not root.is_dir():
        raise CheckpointEvidenceError("visible baseline directory is invalid")
    expected = set(BASELINE_CONDITIONS)
    paths = sorted(root.iterdir())
    if any(
        path.is_symlink()
        or not path.is_file()
        or path.suffix != ".json"
        or path.stem not in expected
        for path in paths
    ):
        raise CheckpointEvidenceError("visible baseline directory has an unknown entry")
    if not paths:
        return ()
    if paths and not (root / "bf16.json").is_file():
        raise CheckpointEvidenceError("visible baseline comparisons require the BF16 baseline")

    visible = load_visible_probe_data(run)
    payloads: dict[str, Mapping[str, Any]] = {}
    for path in paths:
        condition = path.stem
        artifact_id = CONDITION_TO_ARTIFACT[condition]
        manifest = ARTIFACT_MANIFESTS[artifact_id]
        if len(manifest.files) != 1 or manifest.files[0].expected_sha256 is None:
            raise CheckpointEvidenceError(f"baseline artifact manifest is invalid: {condition}")
        try:
            payloads[condition] = _load_existing_baseline(
                path,
                condition,
                manifest.files[0].expected_sha256,
                run=run,
                visible=visible,
            )
        except Exception as exc:
            raise CheckpointEvidenceError(
                f"visible baseline failed validation: {condition}"
            ) from exc
    if not payloads:
        return ()

    reference = payloads["bf16"]
    rows = [
        _visible_baseline_report_row(
            payload,
            reference,
            record_path=root / f"{condition}.json",
            run=run,
        )
        for condition, payload in payloads.items()
    ]
    rows.sort(key=lambda row: BASELINE_CONDITIONS.index(str(row["condition"])))
    return tuple(rows)


def visible_baseline_completeness(
    run: Any,
    *,
    actor: str = "reporter",
) -> Mapping[str, Any]:
    """Count only fully validated, immutable visible-baseline records."""

    _require_actor(actor, scoring=False)
    try:
        from .production import BASELINE_CONDITIONS
    except ImportError as exc:
        raise CheckpointEvidenceError("visible-baseline registry is unavailable") from exc
    rows = visible_baseline_report_rows(run, actor=actor)
    progress_rows = visible_baseline_progress_rows(run, actor=actor)
    observed = [str(row["condition"]) for row in rows]
    if len(observed) != len(set(observed)):
        raise CheckpointEvidenceError("visible baseline report contains duplicate conditions")
    missing = [condition for condition in BASELINE_CONDITIONS if condition not in observed]
    progress_by_condition = {str(row["condition"]): row for row in progress_rows}
    if len(progress_by_condition) != len(progress_rows):
        raise CheckpointEvidenceError("visible baseline progress contains duplicate conditions")
    return {
        "complete": not missing,
        "expected_total": len(BASELINE_CONDITIONS),
        "validated_total": len(observed),
        "missing_total": len(missing),
        "validated_conditions": observed,
        "missing_conditions": missing,
        "active_progress_total": sum(
            1 for condition in progress_by_condition if condition not in observed
        ),
        "progress": list(progress_rows),
    }


def visible_baseline_progress_rows(
    run: Any,
    *,
    actor: str = "reporter",
) -> tuple[Mapping[str, Any], ...]:
    """Validate resumable journals and return count-only progress summaries."""

    _require_actor(actor, scoring=False)
    try:
        from .artifacts import ARTIFACT_MANIFESTS
        from .production import (
            _BASELINE_PROGRESS_HEADER_TYPE,
            _BASELINE_PROGRESS_ITEM_TYPE,
            _BASELINE_PROGRESS_SCHEMA_VERSION,
            _TASK_LIMITS,
            BASELINE_CONDITIONS,
            CONDITION_TO_ARTIFACT,
            SAFETENSORS_ARTIFACTS,
            _load_owner_only_progress_json,
            _validate_visible_baseline_item,
            load_auxiliary_spec,
            load_visible_probe_data,
        )
    except ImportError as exc:
        raise CheckpointEvidenceError("visible-baseline progress validator is unavailable") from exc

    root = run.root / "baseline_progress"
    if not root.exists():
        return ()
    _require_owner_only_directory(root, "visible baseline progress root")
    condition_directories = sorted(root.iterdir())
    expected_conditions = set(BASELINE_CONDITIONS)
    if any(
        path.name not in expected_conditions or path.is_symlink() or not path.is_dir()
        for path in condition_directories
    ):
        raise CheckpointEvidenceError("visible baseline progress root has an unknown entry")
    if not condition_directories:
        return ()

    visible = load_visible_probe_data(run)
    cases = visible.cases
    workload = [
        {
            "index": index,
            "item_id": case.case_id,
            "task": case.task,
            "messages": [dataclasses.asdict(message) for message in case.messages],
        }
        for index, case in enumerate(cases)
    ]
    workload_sha256 = canonical_sha256(workload)
    completed = {path.stem for path in (run.root / "baselines").glob("*.json")}
    rows: list[Mapping[str, Any]] = []
    for directory in condition_directories:
        _require_owner_only_directory(directory, f"{directory.name} progress directory")
        entries = {path.name: path for path in directory.iterdir()}
        if set(entries) != {"header.json", "items", ".staging"}:
            raise CheckpointEvidenceError(
                f"visible baseline progress directory has an unknown entry: {directory.name}"
            )
        _require_owner_only_directory(entries["items"], f"{directory.name} progress items")
        _require_owner_only_directory(entries[".staging"], f"{directory.name} progress staging")
        try:
            header = _load_owner_only_progress_json(
                entries["header.json"], "visible baseline progress header"
            )
        except Exception as exc:
            raise CheckpointEvidenceError(
                f"visible baseline progress header is invalid: {directory.name}"
            ) from exc
        expected_header_keys = {
            "schema_version",
            "record_type",
            "study_id",
            "config_fingerprint",
            "condition",
            "artifact_id",
            "artifact_sha256",
            "artifact_size",
            "auxiliary_manifest_sha256",
            "runtime_id",
            "runtime",
            "generation",
            "datasets",
            "prompt_protocol_sha256",
            "tokenizer",
            "total_items",
            "workload_sha256",
            "final_data_opened",
            "journal_id",
        }
        artifact_id = CONDITION_TO_ARTIFACT[directory.name]
        manifest = ARTIFACT_MANIFESTS[artifact_id]
        artifact_file = manifest.files[0] if len(manifest.files) == 1 else None
        expected_auxiliary = (
            load_auxiliary_spec(run, artifact_id).manifest_sha256
            if artifact_id in SAFETENSORS_ARTIFACTS
            else None
        )
        runtime = header.get("runtime")
        tokenizer = header.get("tokenizer")
        auxiliary = header.get("auxiliary_manifest_sha256")
        header_core = {key: value for key, value in header.items() if key != "journal_id"}
        if (
            set(header) != expected_header_keys
            or header.get("schema_version") != _BASELINE_PROGRESS_SCHEMA_VERSION
            or header.get("record_type") != _BASELINE_PROGRESS_HEADER_TYPE
            or header.get("study_id") != run.config.study_id
            or header.get("config_fingerprint") != run.config.fingerprint
            or header.get("condition") != directory.name
            or header.get("artifact_id") != artifact_id
            or artifact_file is None
            or artifact_file.expected_sha256 is None
            or header.get("artifact_sha256") != artifact_file.expected_sha256
            or header.get("artifact_size") != artifact_file.expected_size
            or auxiliary != expected_auxiliary
            or not isinstance(runtime, Mapping)
            or header.get("runtime_id") != canonical_sha256(runtime)
            or header.get("generation")
            != {"decoding": "greedy", "task_max_new_tokens": dict(_TASK_LIMITS)}
            or header.get("datasets") != dict(visible.dataset_fingerprints)
            or header.get("prompt_protocol_sha256") != visible.prompt_protocol_sha256
            or not isinstance(tokenizer, Mapping)
            or tokenizer.get("cases") != len(cases)
            or _SHA256_RE.fullmatch(str(tokenizer.get("sha256", ""))) is None
            or header.get("total_items") != len(cases)
            or header.get("workload_sha256") != workload_sha256
            or header.get("final_data_opened") is not False
            or header.get("journal_id") != canonical_sha256(header_core)
        ):
            raise CheckpointEvidenceError(
                f"visible baseline progress binding is invalid: {directory.name}"
            )

        item_paths = sorted(entries["items"].iterdir())
        if len(item_paths) > len(cases):
            raise CheckpointEvidenceError(
                f"visible baseline progress has too many items: {directory.name}"
            )
        previous_sha256 = str(header["journal_id"])
        for index, path in enumerate(item_paths):
            if path.name != f"{index:06d}.json":
                raise CheckpointEvidenceError(
                    f"visible baseline progress is not contiguous: {directory.name}"
                )
            try:
                record = _load_owner_only_progress_json(
                    path, f"visible baseline progress item {index}"
                )
            except Exception as exc:
                raise CheckpointEvidenceError(
                    f"visible baseline progress item is invalid: {directory.name}/{index}"
                ) from exc
            expected_record_keys = {
                "schema_version",
                "record_type",
                "journal_id",
                "index",
                "previous_record_sha256",
                "item",
                "record_sha256",
            }
            body = {key: value for key, value in record.items() if key != "record_sha256"}
            item = record.get("item")
            if (
                set(record) != expected_record_keys
                or record.get("schema_version") != _BASELINE_PROGRESS_SCHEMA_VERSION
                or record.get("record_type") != _BASELINE_PROGRESS_ITEM_TYPE
                or record.get("journal_id") != header["journal_id"]
                or record.get("index") != index
                or record.get("previous_record_sha256") != previous_sha256
                or record.get("record_sha256") != canonical_sha256(body)
                or not isinstance(item, Mapping)
            ):
                raise CheckpointEvidenceError(
                    f"visible baseline progress hash chain is invalid: {directory.name}/{index}"
                )
            try:
                _validate_visible_baseline_item(item, cases[index], condition=directory.name)
            except Exception as exc:
                raise CheckpointEvidenceError(
                    f"visible baseline progress item score is invalid: {directory.name}/{index}"
                ) from exc
            previous_sha256 = str(record["record_sha256"])

        count = len(item_paths)
        status = (
            "completed"
            if directory.name in completed
            else "complete_journal_pending_baseline"
            if count == len(cases)
            else "in_progress"
        )
        rows.append(
            {
                "condition": directory.name,
                "status": status,
                "completed_items": count,
                "total_items": len(cases),
                "remaining_items": len(cases) - count,
                "completion_fraction": count / len(cases),
                "artifact_id": artifact_id,
                "artifact_sha256": header["artifact_sha256"],
                "runtime_id": header["runtime_id"],
                "journal_id": header["journal_id"],
                "chain_tip_sha256": previous_sha256,
            }
        )
    rows.sort(key=lambda row: BASELINE_CONDITIONS.index(str(row["condition"])))
    return tuple(rows)


def runtime_manifest_rows(
    run: Any,
    *,
    actor: str = "reporter",
) -> tuple[Mapping[str, Any], ...]:
    """Inventory owner-only runtime manifests without exposing their contents."""

    _require_actor(actor, scoring=False)
    root = run.root / "runtime_manifests"
    if not root.exists():
        return ()
    _require_owner_only_directory(root, "runtime manifest root")
    allowed = {"host_environment.json", "llama_cpp_cuda.json"}
    paths = sorted(root.iterdir())
    if any(path.name not in allowed for path in paths):
        raise CheckpointEvidenceError("runtime manifest directory has an unknown entry")
    rows: list[Mapping[str, Any]] = []
    for path in paths:
        if path.is_symlink() or not path.exists():
            raise CheckpointEvidenceError("runtime manifest is missing or a symlink")
        info = path.stat(follow_symlinks=False)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o600
        ):
            raise CheckpointEvidenceError("runtime manifest is not an owner-only regular file")
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointEvidenceError("runtime manifest is invalid JSON") from exc
        if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
            raise CheckpointEvidenceError("runtime manifest schema is invalid")
        rows.append(
            {
                "name": path.stem,
                "record_path": str(path.relative_to(run.root)),
                "record_sha256": file_sha256(path),
                "size_bytes": info.st_size,
            }
        )
    return tuple(rows)


def _require_owner_only_directory(path: Path, label: str) -> None:
    if path.is_symlink() or not path.exists():
        raise CheckpointEvidenceError(f"{label} is missing or a symlink")
    info = path.stat(follow_symlinks=False)
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise CheckpointEvidenceError(f"{label} is not an owner-only directory")


def _visible_baseline_report_row(
    payload: Mapping[str, Any],
    reference: Mapping[str, Any],
    *,
    record_path: Path,
    run: Any,
) -> Mapping[str, Any]:
    condition = payload.get("condition")
    if not isinstance(condition, str) or not condition:
        raise CheckpointEvidenceError("visible baseline condition is invalid")
    current = _visible_baseline_items_by_task(payload)
    bf16 = _visible_baseline_items_by_task(reference)
    if payload.get("datasets") != reference.get("datasets"):
        raise CheckpointEvidenceError("visible baseline dataset fingerprints differ from BF16")

    metrics: dict[str, float] = {}
    reference_metrics: dict[str, float] = {}
    losses: dict[str, float] = {}
    negative_flips: dict[str, float] = {}
    positive_flips: dict[str, float] = {}
    uncertainty: dict[str, Mapping[str, Any]] = {}
    score_uncertainty: dict[str, Mapping[str, Any]] = {}
    performance: dict[str, Mapping[str, Any]] = {}
    for task in ("gsm8k", "ifeval"):
        current_rows = current[task]
        reference_rows = bf16[task]
        indexed_current = {str(row["item_id"]): row for row in current_rows}
        indexed_reference = {str(row["item_id"]): row for row in reference_rows}
        if len(indexed_current) != len(current_rows) or set(indexed_current) != set(
            indexed_reference
        ):
            raise CheckpointEvidenceError(
                f"visible baseline item IDs differ from BF16: {condition}/{task}"
            )
        ordered_ids = sorted(indexed_reference)
        reference_scores = [float(indexed_reference[item_id]["correct"]) for item_id in ordered_ids]
        current_scores = [float(indexed_current[item_id]["correct"]) for item_id in ordered_ids]
        differences = [
            reference_score - current_score
            for reference_score, current_score in zip(reference_scores, current_scores, strict=True)
        ]
        metrics[task] = fmean(current_scores)
        successes = sum(int(score) for score in current_scores)
        score_uncertainty[task] = {
            "n_items": len(current_scores),
            "successes": successes,
            "wilson_95_ci": list(_wilson_interval(successes, len(current_scores))),
        }
        reference_metrics[task] = fmean(reference_scores)
        losses[task] = fmean(differences)
        negative_flips[task] = fmean(
            float(reference_score == 1.0 and current_score == 0.0)
            for reference_score, current_score in zip(reference_scores, current_scores, strict=True)
        )
        positive_flips[task] = fmean(
            float(reference_score == 0.0 and current_score == 1.0)
            for reference_score, current_score in zip(reference_scores, current_scores, strict=True)
        )
        standard_error = _sample_standard_error(differences)
        uncertainty[task] = {
            "n_items": len(differences),
            "paired_standard_error": standard_error,
            "paired_normal_95_ci": (
                None
                if standard_error is None
                else [
                    losses[task] - 1.959963984540054 * standard_error,
                    losses[task] + 1.959963984540054 * standard_error,
                ]
            ),
        }
        performance[task] = _visible_generation_performance(current_rows)

    metrics["macro"] = fmean(metrics.values())
    reference_metrics["macro"] = fmean(reference_metrics.values())
    losses["macro"] = fmean(losses.values())
    negative_flips["macro"] = fmean(negative_flips.values())
    positive_flips["macro"] = fmean(positive_flips.values())
    performance["all"] = _visible_generation_performance(current["gsm8k"] + current["ifeval"])

    source_metrics = payload.get("metrics")
    if (
        not isinstance(source_metrics, Mapping)
        or any(
            float(source_metrics.get(task, math.nan)) != metrics[task]
            for task in ("gsm8k", "ifeval")
        )
        or float(payload.get("macro_accuracy", math.nan)) != metrics["macro"]
    ):
        raise CheckpointEvidenceError("visible baseline aggregate metrics are inconsistent")

    artifact_size = _nonnegative_int(payload.get("artifact_size"), "artifact_size")
    reference_size = _nonnegative_int(reference.get("artifact_size"), "BF16 artifact_size")
    if artifact_size == 0 or reference_size == 0:
        raise CheckpointEvidenceError("visible baseline artifact size must be positive")
    try:
        relative_path = str(record_path.resolve(strict=True).relative_to(run.root))
    except (OSError, ValueError) as exc:
        raise CheckpointEvidenceError("visible baseline record is not run-owned") from exc
    return {
        "condition": condition,
        "metrics": metrics,
        "task_score_uncertainty": score_uncertainty,
        "reference_bf16_metrics": reference_metrics,
        "comparison_vs_bf16": {
            "untreated_loss": losses,
            "negative_flip_rate": negative_flips,
            "positive_flip_rate": positive_flips,
            "paired_item_uncertainty": uncertainty,
        },
        "visible_baseline_generation_performance": performance,
        "visible_baseline_quality_telemetry": _json_copy(payload.get("telemetry")),
        "artifact_size_bytes": artifact_size,
        "relative_size_vs_bf16": artifact_size / reference_size,
        "compression_factor_vs_bf16": reference_size / artifact_size,
        "editor_api_cost_usd": "0",
        "provenance": {
            "study_id": payload.get("study_id"),
            "config_fingerprint": payload.get("config_fingerprint"),
            "artifact_id": payload.get("artifact_id"),
            "artifact_sha256": payload.get("artifact_sha256"),
            "auxiliary_manifest_sha256": payload.get("auxiliary_manifest_sha256"),
            "runtime_id": payload.get("runtime_id"),
            "runtime": _json_copy(payload.get("runtime")),
            "datasets": _json_copy(payload.get("datasets")),
            "prompt_protocol_sha256": payload.get("prompt_protocol_sha256"),
            "tokenizer": _json_copy(payload.get("tokenizer")),
            "generation": _json_copy(payload.get("generation")),
            "record_path": relative_path,
            "record_sha256": file_sha256(record_path),
        },
    }


def _visible_baseline_items_by_task(
    payload: Mapping[str, Any],
) -> dict[str, list[Mapping[str, Any]]]:
    raw_items = payload.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise CheckpointEvidenceError("visible baseline item evidence is invalid")
    result: dict[str, list[Mapping[str, Any]]] = {"gsm8k": [], "ifeval": []}
    seen: set[str] = set()
    for row in raw_items:
        if not isinstance(row, Mapping):
            raise CheckpointEvidenceError("visible baseline item evidence is invalid")
        item_id = row.get("item_id")
        task = row.get("task")
        if (
            not isinstance(item_id, str)
            or not item_id
            or item_id in seen
            or task not in result
            or type(row.get("correct")) is not bool
        ):
            raise CheckpointEvidenceError("visible baseline item identity is invalid")
        _nonnegative_int(row.get("prompt_tokens"), "visible prompt tokens")
        _nonnegative_int(row.get("generated_tokens"), "visible generated tokens")
        latency = row.get("latency_seconds")
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or not math.isfinite(float(latency))
            or float(latency) < 0
        ):
            raise CheckpointEvidenceError("visible baseline item latency is invalid")
        peak = row.get("peak_memory_bytes")
        if peak is not None:
            _nonnegative_int(peak, "visible peak memory")
        if not isinstance(row.get("finish_reason"), str):
            raise CheckpointEvidenceError("visible baseline finish reason is invalid")
        seen.add(item_id)
        result[str(task)].append(row)
    if any(not rows for rows in result.values()):
        raise CheckpointEvidenceError("visible baseline task coverage is incomplete")
    return result


def _visible_generation_performance(
    rows: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    if not rows:
        raise CheckpointEvidenceError("cannot summarize empty visible generation rows")
    prompt_tokens = [int(row["prompt_tokens"]) for row in rows]
    generated_tokens = [int(row["generated_tokens"]) for row in rows]
    latencies = [float(row["latency_seconds"]) for row in rows]
    peaks = [int(row["peak_memory_bytes"]) for row in rows if row["peak_memory_bytes"] is not None]
    total_latency = sum(latencies)
    ordered_latency = sorted(latencies)
    p95_index = max(0, math.ceil(0.95 * len(ordered_latency)) - 1)
    return {
        "n_outputs": len(rows),
        "prompt_tokens_total": sum(prompt_tokens),
        "generated_tokens_total": sum(generated_tokens),
        "generated_tokens_mean": fmean(generated_tokens),
        "latency_seconds_total": total_latency,
        "latency_seconds_mean": fmean(latencies),
        "latency_seconds_median": median(latencies),
        "latency_seconds_p95_nearest_rank": ordered_latency[p95_index],
        "generated_tokens_per_second": (
            None if total_latency == 0 else sum(generated_tokens) / total_latency
        ),
        "peak_memory_bytes_max": max(peaks) if peaks else None,
        "finish_reason_counts": dict(
            sorted(Counter(str(row["finish_reason"]) for row in rows).items())
        ),
    }


def _report_quantization_regression_vs_bf16(
    run: Any,
    record: Mapping[str, Any],
) -> Mapping[str, float]:
    checkpoint = record.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise CheckpointEvidenceError("checkpoint report identity is invalid")
    if checkpoint.get("condition") == "bf16":
        return {task: 0.0 for task in _TASKS + ("macro",)}
    lineage = record.get("lineage")
    if not isinstance(lineage, Mapping):
        raise CheckpointEvidenceError("checkpoint report lineage is invalid")
    round_zero = (
        record
        if checkpoint.get("round_target") == 0
        else _report_reference_record(run, lineage.get("round_zero_evaluation"))
    )
    bf16_zero = _report_reference_record(run, lineage.get("bf16_round_zero_evaluation"))
    return _one_sided_regression(round_zero["tasks"], bf16_zero["tasks"])


def _report_reference_record(run: Any, reference: Any) -> Mapping[str, Any]:
    if not isinstance(reference, Mapping) or reference.get("kind") != "record":
        raise CheckpointEvidenceError("checkpoint report reference is invalid")
    return validate_checkpoint_evidence(
        run, str(reference.get("record_path", "")), actor="reporter"
    )


def _aggregate_checkpoint_mapping(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    *,
    nullable: bool = False,
) -> Mapping[str, Any]:
    task_keys = _TASKS + ("macro",)
    result: dict[str, Any] = {}
    for task in task_keys:
        values: list[float] = []
        for row in rows:
            mapping = row.get(key)
            if not isinstance(mapping, Mapping) or task not in mapping:
                raise CheckpointEvidenceError(f"checkpoint report field is invalid: {key}")
            value = mapping[task]
            if value is None and nullable:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise CheckpointEvidenceError(f"checkpoint report scalar is invalid: {key}/{task}")
            values.append(float(value))
        summary = _sample_summary(values)
        if nullable:
            summary = {**summary, "defined_count": len(values), "total_count": len(rows)}
        result[task] = summary
    return result


def _sample_summary(values: Sequence[float]) -> Mapping[str, float | int | None]:
    if any(not math.isfinite(float(value)) for value in values):
        raise CheckpointEvidenceError("uncertainty input is not finite")
    if not values:
        return {"n": 0, "mean": None, "sample_standard_deviation": None, "min": None, "max": None}
    normalized = [float(value) for value in values]
    return {
        "n": len(normalized),
        "mean": fmean(normalized),
        "sample_standard_deviation": stdev(normalized) if len(normalized) >= 2 else None,
        "min": min(normalized),
        "max": max(normalized),
    }


def _sample_standard_error(values: Sequence[float]) -> float | None:
    if not values:
        raise CheckpointEvidenceError("cannot estimate uncertainty from an empty sample")
    if len(values) < 2:
        return None
    return stdev(float(value) for value in values) / math.sqrt(len(values))


def _wilson_interval(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if (
        isinstance(successes, bool)
        or not isinstance(successes, int)
        or isinstance(total, bool)
        or not isinstance(total, int)
        or total <= 0
        or not 0 <= successes <= total
        or not math.isfinite(z)
        or z <= 0
    ):
        raise CheckpointEvidenceError("Wilson interval inputs are invalid")
    proportion = successes / total
    z_squared = z * z
    denominator = 1.0 + z_squared / total
    center = (proportion + z_squared / (2.0 * total)) / denominator
    half_width = (
        z
        * math.sqrt(proportion * (1.0 - proportion) / total + z_squared / (4.0 * total * total))
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _telemetry_generated_tokens_per_second(value: Any) -> float | None:
    if not isinstance(value, Mapping):
        raise CheckpointEvidenceError("checkpoint generation telemetry is invalid")
    generated = value.get("generated_tokens_total")
    latency = value.get("latency_seconds_total")
    if (
        isinstance(generated, bool)
        or not isinstance(generated, int)
        or generated < 0
        or isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(float(latency))
        or float(latency) < 0
    ):
        raise CheckpointEvidenceError("checkpoint generation telemetry is invalid")
    return None if float(latency) == 0 else generated / float(latency)


def _optional_fixed(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CheckpointEvidenceError("uncertainty summary is invalid")
    return f"{float(value):.4f}"


def checkpoint_measurement_completeness(
    run: Any,
    *,
    actor: str = "reporter",
) -> Mapping[str, Any]:
    """Summarize registered versus validated checkpoint measurements.

    Confirmation identities cannot be known until the screen survivors are
    recorded. Their preregistered count is nevertheless included, so an
    unresolved selection can never make an incomplete run appear complete.

    A planned identity whose validated native gate failed remains part of the
    preregistered total, but is classified as design-determined structural
    missingness. It is never counted as an estimable expectation, an ordinary
    missing measurement, or a zero-valued outcome. The result contains
    aggregate identities only and never hidden examples, predictions, or
    scores.
    """

    _require_actor(actor, scoring=False)
    rows = checkpoint_report_rows(run, actor=actor)
    if any(
        row.get("wsp_estimable", True) is not True
        or row.get("structural_missing_reason") is not None
        for row in rows
    ):
        raise CheckpointEvidenceError(
            "structural checkpoint rows cannot be represented as observed measurements"
        )
    failed_gates = {
        str(row["condition"]): row
        for row in native_editability_gate_rows(run, actor=actor)
        if row.get("status") == "fail"
    }
    known_expected: set[tuple[str, int, int, int]] = set()
    estimable_expected: set[tuple[str, int, int, int]] = set()
    structural_expected: set[tuple[str, int, int, int]] = set()
    structural_rows: list[Mapping[str, Any]] = []
    planned_by_horizon = {
        int(horizon): 0 for horizon in run.config.checkpoint_measurements.horizons
    }
    estimable_planned_by_horizon = dict.fromkeys(planned_by_horizon, 0)
    structural_by_horizon = dict.fromkeys(planned_by_horizon, 0)

    def register_plan(plan: Any, horizon: int) -> None:
        normalized_horizon = int(horizon)
        if normalized_horizon not in planned_by_horizon:
            raise CheckpointEvidenceError("preregistered checkpoint horizon is unsupported")
        identity = (plan.condition, plan.replicate, plan.run_id, normalized_horizon)
        if identity in known_expected:
            raise CheckpointEvidenceError(
                "preregistered checkpoint measurement identity is duplicated"
            )
        known_expected.add(identity)
        planned_by_horizon[normalized_horizon] += 1
        failed_gate = failed_gates.get(str(plan.condition))
        if failed_gate is None:
            estimable_expected.add(identity)
            estimable_planned_by_horizon[normalized_horizon] += 1
            return
        if failed_gate.get("editor_eligible") is not False:
            raise CheckpointEvidenceError("failed native gate cannot be editor eligible")
        structural_expected.add(identity)
        structural_by_horizon[normalized_horizon] += 1
        structural_rows.append(
            {
                "phase": str(plan.phase),
                "condition": str(plan.condition),
                "replicate": int(plan.replicate),
                "run_id": int(plan.run_id),
                "session_id": str(plan.session_id),
                "trajectory_id": str(plan.trajectory_id),
                "round": normalized_horizon,
                "wsp_estimable": False,
                "structural_missing_reason": "native_gate_failed",
                "native_gate_status": "fail",
                "native_gate_record_id": str(failed_gate["record_id"]),
                "native_gate_record_sha256": str(failed_gate["record_sha256"]),
            }
        )

    for phase in ("pilot", "screen"):
        for plan in run.session_plan(phase):
            for horizon in plan.required_measurement_rounds:
                register_plan(plan, int(horizon))

    confirm_config = run.config.phase("confirm")
    expected_confirm = confirm_config.replicates * (
        confirm_config.selection_count + int(confirm_config.include_bf16_control)
    )
    selected = run.state.get("selected_candidates", [])
    selected_conditions = (
        [str(item.get("condition", "")) for item in selected]
        if isinstance(selected, list) and all(isinstance(item, Mapping) for item in selected)
        else []
    )
    unresolved_expected = expected_confirm
    if (
        len(selected_conditions) == confirm_config.selection_count
        and len(set(selected_conditions)) == len(selected_conditions)
        and all(selected_conditions)
    ):
        confirm_plans = run.session_plan("confirm", selected_conditions=selected_conditions)
        unresolved_expected = 0
        for plan in confirm_plans:
            for horizon in plan.required_measurement_rounds:
                register_plan(plan, int(horizon))
    else:
        final_horizon = int(run.config.checkpoint_measurements.horizons[-1])
        planned_by_horizon[final_horizon] += expected_confirm
        # Confirmatory identities are unresolved, but the selector can only
        # admit WSP-estimable survivors plus the BF16 control. They therefore
        # remain estimable expectations, not structural absences.
        estimable_planned_by_horizon[final_horizon] += expected_confirm

    observed = {
        (
            str(row["condition"]),
            int(row["replicate"]),
            int(row["run_id"]),
            int(row["round"]),
        )
        for row in rows
    }
    if len(observed) != len(rows):
        raise CheckpointEvidenceError("checkpoint report contains duplicate measurement identities")
    matched = observed & estimable_expected
    observed_structural = observed & structural_expected
    unexpected = observed - estimable_expected
    expected_by_horizon = {
        str(horizon): planned_by_horizon[horizon] for horizon in sorted(planned_by_horizon)
    }
    observed_by_horizon = {
        str(horizon): sum(1 for identity in observed if identity[3] == horizon)
        for horizon in sorted(planned_by_horizon)
    }
    estimable_observed_by_horizon = {
        horizon: sum(1 for identity in matched if identity[3] == horizon)
        for horizon in sorted(planned_by_horizon)
    }
    missing_by_horizon = {
        str(horizon): (
            estimable_planned_by_horizon[horizon] - estimable_observed_by_horizon[horizon]
        )
        for horizon in sorted(planned_by_horizon)
    }
    unexpected_by_horizon = {
        str(horizon): sum(1 for identity in unexpected if identity[3] == horizon)
        for horizon in sorted(planned_by_horizon)
    }
    missing_total = sum(missing_by_horizon.values())
    result: dict[str, Any] = {
        "complete": missing_total == 0 and not unexpected and unresolved_expected == 0,
        "expected_total": sum(planned_by_horizon.values()),
        "observed_total": len(observed),
        "missing_total": missing_total,
        "unexpected_total": len(unexpected),
        "unresolved_expected": unresolved_expected,
        "expected_by_horizon": expected_by_horizon,
        "observed_by_horizon": observed_by_horizon,
        "missing_by_horizon": missing_by_horizon,
        "unexpected_by_horizon": unexpected_by_horizon,
    }
    if structural_expected:
        structural_rows.sort(
            key=lambda row: (
                str(row["condition"]),
                int(row["replicate"]),
                int(row["run_id"]),
                int(row["round"]),
                str(row["phase"]),
            )
        )
        estimable_expected_by_horizon = {
            str(horizon): estimable_planned_by_horizon[horizon]
            for horizon in sorted(planned_by_horizon)
        }
        result.update(
            {
                "estimable_expected_total": sum(estimable_planned_by_horizon.values()),
                "estimable_observed_total": len(matched),
                "ordinary_missing_total": missing_total,
                "structural_missing_total": len(structural_expected),
                "structural_observed_total": len(observed_structural),
                "estimable_expected_by_horizon": estimable_expected_by_horizon,
                "estimable_observed_by_horizon": {
                    str(horizon): estimable_observed_by_horizon[horizon]
                    for horizon in sorted(planned_by_horizon)
                },
                "ordinary_missing_by_horizon": dict(missing_by_horizon),
                "structural_missing_by_horizon": {
                    str(horizon): structural_by_horizon[horizon]
                    for horizon in sorted(planned_by_horizon)
                },
                "structural_observed_by_horizon": {
                    str(horizon): sum(
                        1 for identity in observed_structural if identity[3] == horizon
                    )
                    for horizon in sorted(planned_by_horizon)
                },
                "structural_missing": structural_rows,
            }
        )
        if result["expected_total"] != (
            result["estimable_expected_total"] + result["structural_missing_total"]
        ):
            raise CheckpointEvidenceError(
                "checkpoint estimability counts do not reconcile to preregistration"
            )
    return result


def checkpoint_report_markdown(
    run: Any,
    *,
    actor: str = "reporter",
) -> str:
    """Render the aggregate learning curve without exposing hidden item rows."""

    baseline_completeness = visible_baseline_completeness(run, actor=actor)
    baseline_rows = visible_baseline_report_rows(run, actor=actor)
    runtime_rows = runtime_manifest_rows(run, actor=actor)
    completeness = checkpoint_measurement_completeness(run, actor=actor)
    gate_rows = native_editability_gate_rows(run, actor=actor)
    rows = checkpoint_report_rows(run, actor=actor)
    uncertainty_rows = checkpoint_uncertainty_rows(run, actor=actor)
    header = (
        "| Condition | Rep | Round | GSM8K | Synthetic IFEval | Macro | "
        "Delta | BF16-adjusted Delta | WSP negative flips | Quant. negative flips | "
        "Recovery | Excess vs BF16 | Cumulative USD |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines: list[str] = [
        "### Visible baseline completeness",
        "",
        ("Status: **complete**" if baseline_completeness["complete"] else "Status: **incomplete**"),
        "",
        "Validated: {validated}/{expected}; missing: {missing}.".format(
            validated=baseline_completeness["validated_total"],
            expected=baseline_completeness["expected_total"],
            missing=baseline_completeness["missing_total"],
        ),
        "",
    ]
    if baseline_rows:
        lines.extend(
            [
                "| Condition | GSM8K [Wilson 95% CI] | Visible IFEval [Wilson 95% CI] | "
                "Macro | Loss vs BF16 | "
                "Negative flips | Size/BF16 | Generated tok/s | Mean latency (s) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in baseline_rows:
            metrics = row["metrics"]
            score_uncertainty = row["task_score_uncertainty"]
            comparison = row["comparison_vs_bf16"]
            performance = row["visible_baseline_generation_performance"]["all"]
            throughput = performance["generated_tokens_per_second"]
            gsm_ci = score_uncertainty["gsm8k"]["wilson_95_ci"]
            ifeval_ci = score_uncertainty["ifeval"]["wilson_95_ci"]
            lines.append(
                "| {condition} | {gsm:.4f} [{gsm_low:.4f}, {gsm_high:.4f}] | "
                "{ifeval:.4f} [{ifeval_low:.4f}, {ifeval_high:.4f}] | {macro:.4f} | "
                "{loss:+.4f} | {negative:.4f} | {size:.4f} | {throughput} | "
                "{latency:.4f} |".format(
                    condition=row["condition"],
                    gsm=metrics["gsm8k"],
                    gsm_low=gsm_ci[0],
                    gsm_high=gsm_ci[1],
                    ifeval=metrics["ifeval"],
                    ifeval_low=ifeval_ci[0],
                    ifeval_high=ifeval_ci[1],
                    macro=metrics["macro"],
                    loss=comparison["untreated_loss"]["macro"],
                    negative=comparison["negative_flip_rate"]["macro"],
                    size=row["relative_size_vs_bf16"],
                    throughput=("—" if throughput is None else f"{throughput:.2f}"),
                    latency=performance["latency_seconds_mean"],
                )
            )
        lines.append("")
    progress_rows = baseline_completeness["progress"]
    if progress_rows:
        lines.extend(
            [
                "#### Resumable baseline progress",
                "",
                "| Condition | Status | Completed items | Total items | Completion |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for row in progress_rows:
            lines.append(
                "| {condition} | {status} | {completed_items} | {total_items} | "
                "{percent:.2%} |".format(**row, percent=row["completion_fraction"])
            )
        lines.append("")
    if runtime_rows:
        lines.extend(
            [
                "### Runtime manifest inventory",
                "",
                "| Name | Run-relative path | SHA-256 | Size (bytes) |",
                "|---|---|---|---:|",
            ]
        )
        for row in runtime_rows:
            lines.append(
                "| {name} | `{record_path}` | `{record_sha256}` | {size_bytes} |".format(**row)
            )
        lines.append("")
    lines.extend(["### Hidden-checkpoint completeness", ""])
    structural_total = int(completeness.get("structural_missing_total", 0))
    if structural_total:
        lines.extend(
            [
                "Status: **complete**" if completeness["complete"] else "Status: **incomplete**",
                "",
                "| Round | Preregistered | WSP estimable | Structural | "
                "Estimable observed | Ordinary missing | Unexpected |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
    else:
        lines.extend(
            [
                "Status: **complete**" if completeness["complete"] else "Status: **incomplete**",
                "",
                "| Round | Expected | Observed | Missing | Unexpected |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
    for horizon in run.config.checkpoint_measurements.horizons:
        key = str(horizon)
        if structural_total:
            lines.append(
                "| {round} | {expected} | {estimable} | {structural} | {observed} | "
                "{missing} | {unexpected} |".format(
                    round=horizon,
                    expected=completeness["expected_by_horizon"][key],
                    estimable=completeness["estimable_expected_by_horizon"][key],
                    structural=completeness["structural_missing_by_horizon"][key],
                    observed=completeness["estimable_observed_by_horizon"][key],
                    missing=completeness["ordinary_missing_by_horizon"][key],
                    unexpected=completeness["unexpected_by_horizon"][key],
                )
            )
        else:
            lines.append(
                "| {round} | {expected} | {observed} | {missing} | {unexpected} |".format(
                    round=horizon,
                    expected=completeness["expected_by_horizon"][key],
                    observed=completeness["observed_by_horizon"][key],
                    missing=completeness["missing_by_horizon"][key],
                    unexpected=completeness["unexpected_by_horizon"][key],
                )
            )
    lines.extend(
        [
            "",
            f"Unresolved confirmation identities: {completeness['unresolved_expected']}",
            "",
        ]
    )
    if structural_total:
        structural = completeness["structural_missing"]
        structural_groups = Counter(
            (str(row["condition"]), int(row["round"])) for row in structural
        )
        lines.extend(
            [
                "#### Structurally non-estimable WSP checkpoints",
                "",
                (
                    f"{structural_total} preregistered checkpoint measurements are "
                    "design-determined absences because their exact native editability gate "
                    "failed. They are not zero-valued outcomes, are not missing at random "
                    "(MAR), and are excluded from ordinary-missing and uncertainty counts."
                ),
                "",
                "| Condition | Round | Planned structural rows | WSP estimable | Reason |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for (condition, horizon), count in sorted(structural_groups.items()):
            lines.append(f"| {condition} | {horizon} | {count} | false | native_gate_failed |")
        lines.append("")
    if gate_rows:
        lines.extend(
            [
                "### Native editability gates",
                "",
                "| Condition | Status | Editor eligible | Artifact SHA-256 | Codec | Stage |",
                "|---|---|---:|---|---|---|",
            ]
        )
        for row in gate_rows:
            lines.append(
                "| {condition} | {status} | {eligible} | `{artifact}` | {codec} | {stage} |".format(
                    condition=row["condition"],
                    status=row["status"],
                    eligible=str(row["editor_eligible"]).lower(),
                    artifact=row["artifact"]["sha256"],
                    codec=row["provenance"].get("codec_id") or "—",
                    stage=row["diagnostics"].get("stage") or "—",
                )
            )
        lines.extend(["", "### Checkpoint learning curves", ""])
    lines.append(header)
    for row in rows:
        delta = row["delta_from_round_zero"]["macro"]
        did = row["difference_in_differences_vs_bf16"]["macro"]
        regression = row["one_sided_regression_from_round_zero"]["macro"]
        quantization_regression = row["one_sided_quantization_regression_vs_bf16"]["macro"]
        recovery = row["recovery_ratio"]["macro"]
        excess = row["excess_vs_bf16"]["macro"]
        lines.append(
            "| {condition} | {replicate} | {round} | {gsm8k:.4f} | "
            "{ifeval_synthetic:.4f} | {macro:.4f} | {delta:+.4f} | {did:+.4f} | "
            "{regression:.4f} | {quantization_regression:.4f} | {recovery} | "
            "{excess:+.4f} | {cost} |".format(
                **row,
                delta=delta,
                did=did,
                regression=regression,
                quantization_regression=quantization_regression,
                recovery="—" if recovery is None else f"{recovery:.4f}",
                excess=excess,
                cost=row["cumulative_cost_usd"],
            )
        )
    if rows:
        lines.extend(
            [
                "",
                "### Hidden-checkpoint generation and API telemetry",
                "",
                "| Condition | Rep | Round | GSM latency (s) | GSM generated tok/s | "
                "IFEval latency (s) | IFEval generated tok/s | API input tokens | "
                "API output tokens | Cumulative USD |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            telemetry = row["hidden_checkpoint_generation_telemetry"]
            gsm = telemetry["gsm8k"]
            ifeval = telemetry["ifeval_synthetic"]
            gsm_rate = _telemetry_generated_tokens_per_second(gsm)
            ifeval_rate = _telemetry_generated_tokens_per_second(ifeval)
            usage = row["cumulative_api_usage"]
            lines.append(
                "| {condition} | {replicate} | {round} | {gsm_latency:.4f} | "
                "{gsm_rate} | {ifeval_latency:.4f} | {ifeval_rate} | {input_tokens} | "
                "{output_tokens} | {cost} |".format(
                    **row,
                    gsm_latency=gsm["latency_seconds_mean"],
                    gsm_rate="—" if gsm_rate is None else f"{gsm_rate:.2f}",
                    ifeval_latency=ifeval["latency_seconds_mean"],
                    ifeval_rate="—" if ifeval_rate is None else f"{ifeval_rate:.2f}",
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    cost=row["cumulative_cost_usd"],
                )
            )
    if uncertainty_rows:
        lines.extend(
            [
                "",
                "### Across-trajectory variation",
                "",
                "Sample SD is across independent editor starts and is unavailable for N=1.",
                "",
                "| Condition | Round | N | Macro mean | Macro SD | Delta mean | Delta SD | "
                "Regression mean | Regression SD |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in uncertainty_rows:
            macro = row["metrics"]["macro"]
            delta = row["delta_from_round_zero"]["macro"]
            regression = row["one_sided_regression_from_round_zero"]["macro"]
            lines.append(
                "| {condition} | {round} | {n} | {macro_mean:.4f} | {macro_sd} | "
                "{delta_mean:+.4f} | {delta_sd} | {regression_mean:.4f} | "
                "{regression_sd} |".format(
                    condition=row["condition"],
                    round=row["round"],
                    n=row["trajectory_count"],
                    macro_mean=macro["mean"],
                    macro_sd=_optional_fixed(macro["sample_standard_deviation"]),
                    delta_mean=delta["mean"],
                    delta_sd=_optional_fixed(delta["sample_standard_deviation"]),
                    regression_mean=regression["mean"],
                    regression_sd=_optional_fixed(regression["sample_standard_deviation"]),
                )
            )
    return "\n".join(lines) + "\n"


def native_editability_gate_rows(
    run: Any,
    *,
    actor: str = "reporter",
) -> tuple[Mapping[str, Any], ...]:
    """Validate and return report-safe native gate evidence for every recorded condition."""

    _require_actor(actor, scoring=False)
    root = run.root / "native_editability_gates"
    if not root.exists():
        return ()
    if root.is_symlink() or not root.is_dir():
        raise CheckpointEvidenceError("native editability gate directory is invalid")
    try:
        from .production import BASELINE_CONDITIONS, load_native_gate_record
    except ImportError as exc:
        raise CheckpointEvidenceError("native editability gate loader is unavailable") from exc
    expected = set(BASELINE_CONDITIONS)
    observed_paths = sorted(root.iterdir())
    if any(
        path.is_symlink()
        or not path.is_file()
        or path.suffix != ".json"
        or path.stem not in expected
        for path in observed_paths
    ):
        raise CheckpointEvidenceError("native editability gate directory has an unknown entry")
    rows = []
    for path in observed_paths:
        try:
            record = load_native_gate_record(run, path.stem)
        except Exception as exc:
            raise CheckpointEvidenceError(
                f"native editability gate failed validation: {path.stem}"
            ) from exc
        rows.append(
            {
                "condition": record["condition"],
                "status": record["gate"]["status"],
                "native_layout_verified": record["gate"]["native_layout_verified"],
                "noop_gate_verified": record["gate"]["noop_gate_verified"],
                "editor_eligible": record["gate"]["editor_eligible"],
                "artifact": _json_copy(record["artifact"]),
                "provenance": _json_copy(record["provenance"]),
                "diagnostics": _json_copy(record["diagnostics"]),
                "evidence": _json_copy(record["evidence"]),
                "record_id": record["record_id"],
                "record_path": str(path.relative_to(run.root)),
                "record_sha256": file_sha256(path),
            }
        )
    rows.sort(key=lambda row: str(row["condition"]))
    return tuple(rows)


def registered_checkpoint_generation_plans(run: Any) -> tuple[TaskGenerationPlan, ...]:
    """Build the preregistered GSM8K/IFEval prompt and decoding plans.

    The GSM8K demonstration text and its protocol hash come from the exact
    pinned ``lm-eval==0.4.9`` task YAML also used by the production visible
    probes.  This function performs no model load and opens no benchmark row.
    """

    try:
        from .production import gsm8k_lm_eval_messages, load_gsm8k_prompt_protocol

        demonstrations, gsm8k_protocol_sha256 = load_gsm8k_prompt_protocol()
        seed = int(run.config.seed)
    except Exception as exc:
        raise CheckpointEvidenceError(
            "registered checkpoint prompt protocol is unavailable"
        ) from exc

    def gsm8k_builder(task: str, example: HiddenPrompt) -> Sequence[ChatMessage]:
        if task != "gsm8k":
            raise CheckpointEvidenceError("GSM8K prompt builder received a different task")
        return gsm8k_lm_eval_messages(example.prompt, demonstrations)

    def ifeval_builder(task: str, example: HiddenPrompt) -> Sequence[ChatMessage]:
        if task != "ifeval_synthetic":
            raise CheckpointEvidenceError("IFEval prompt builder received a different task")
        return (ChatMessage("user", example.prompt),)

    return (
        TaskGenerationPlan(
            task="gsm8k",
            prompt_protocol_id=_GSM8K_PROTOCOL_ID,
            prompt_protocol_sha256=gsm8k_protocol_sha256,
            settings=GenerationSettings(max_new_tokens=768, seed=seed),
            conversation_builder=gsm8k_builder,
        ),
        TaskGenerationPlan(
            task="ifeval_synthetic",
            prompt_protocol_id=_IFEVAL_PROTOCOL_ID,
            prompt_protocol_sha256=canonical_sha256(_IFEVAL_PROTOCOL_SPEC),
            settings=GenerationSettings(max_new_tokens=1280, seed=seed),
            conversation_builder=ifeval_builder,
        ),
    )


def _assert_registered_generation_contract(
    run: Any, generations: Sequence[TaskGenerationPlan | TaskGenerations] | Any
) -> None:
    expected = {
        plan.task: {
            "prompt_protocol_id": plan.prompt_protocol_id,
            "prompt_protocol_sha256": plan.prompt_protocol_sha256,
            "generation_config": dataclasses.asdict(plan.settings),
        }
        for plan in registered_checkpoint_generation_plans(run)
    }
    observed = {
        item.task: {
            "prompt_protocol_id": item.prompt_protocol_id,
            "prompt_protocol_sha256": item.prompt_protocol_sha256,
            "generation_config": dataclasses.asdict(item.settings),
        }
        for item in generations
    }
    if observed != expected:
        raise CheckpointEvidenceError(
            "checkpoint generations do not use the preregistered prompt/decoding protocol"
        )


def _assert_rendered_prompt_hashes(
    run: Any,
    hidden: _HiddenDatasets,
    generations: Sequence[TaskGenerations] | Any,
) -> None:
    """Re-render every registered prompt and verify each stored item hash."""

    plans = {plan.task: plan for plan in registered_checkpoint_generation_plans(run)}
    observed_generations = {generation.task: generation for generation in generations}
    if set(plans) != set(_TASKS) or set(observed_generations) != set(_TASKS):
        raise CheckpointEvidenceError("checkpoint prompt provenance is incomplete")
    for task in _TASKS:
        dataset = hidden.datasets[task]
        expected: dict[str, str] = {}
        for example in dataset.examples:
            conversation = _normalize_conversation(
                plans[task].conversation_builder(
                    task, HiddenPrompt(example.example_id, example.prompt)
                )
            )
            expected[example.example_id] = canonical_sha256(
                [dataclasses.asdict(message) for message in conversation]
            )
        observed = {
            prediction.item_id: prediction.prompt_sha256
            for prediction in observed_generations[task].predictions
        }
        if len(observed) != len(observed_generations[task].predictions) or observed != expected:
            raise CheckpointEvidenceError(
                f"{task} rendered prompt hashes do not match the registered prompt builder"
            )


def _require_actor(actor: str, *, scoring: bool) -> None:
    normalized = str(actor).strip().lower()
    allowed = {"evaluator"} if scoring else _ACTORS
    if normalized not in allowed:
        raise CheckpointEvidenceAccessError(
            "hidden checkpoint predictions and scores are evaluator/reporting-only"
        )


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _json_copy(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise CheckpointEvidenceError("evidence source is not strict JSON") from exc


def _normalize_conversation(value: Sequence[ChatMessage]) -> tuple[ChatMessage, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise CheckpointEvidenceError("conversation builder returned no messages")
    result: list[ChatMessage] = []
    for message in value:
        if not isinstance(message, ChatMessage):
            raise CheckpointEvidenceError("conversation builder must return ChatMessage values")
        if message.role not in {"system", "user", "assistant"} or not message.content:
            raise CheckpointEvidenceError("conversation contains an invalid message")
        result.append(message)
    return tuple(result)


def _store_token(store: Any) -> tuple[str, bool]:
    path = getattr(store, "current_path", None)
    token = getattr(store, "current_version_token", None)
    if path is not None or token is not None:
        if path is None:
            raise CheckpointEvidenceError("packed store path/token contract is incomplete")
        _require_sha256(token, "store current_version_token")
        source = Path(path).expanduser().resolve(strict=True)
        if not source.is_file() or file_sha256(source) != token:
            raise CheckpointEvidenceError("packed store token does not match its current file")
        return token, True
    evidence = getattr(store, "current_state_evidence", None)
    if not callable(evidence):
        raise CheckpointEvidenceError("store cannot attest its current model state")
    value = evidence()
    if not isinstance(value, Mapping):
        raise CheckpointEvidenceError("live store state evidence is invalid")
    token = value.get("store_token")
    _require_sha256(token, "live store token")
    return token, False


def _assert_backend_binding_before_generation(
    backend: LocalBackend, store: Any, *, packed: bool
) -> None:
    if packed:
        from .versioned_probes import VERSIONED_BACKEND_PROTOCOL

        if (
            getattr(backend, "versioned_artifact_protocol", None) != VERSIONED_BACKEND_PROTOCOL
            or getattr(backend, "artifact_store", None) is not store
        ):
            raise CheckpointEvidenceError(
                "packed checkpoint evaluation requires the version-aware backend on this store"
            )
        return
    if getattr(store, "model", None) is None or getattr(backend, "model", None) is not store.model:
        raise CheckpointEvidenceError(
            "BF16 checkpoint evaluation requires the exact live model owned by the store"
        )


def _assert_backend_binding_after_generation(
    backend: LocalBackend, store: Any, *, packed: bool, token: str
) -> None:
    if not packed:
        _assert_backend_binding_before_generation(backend, store, packed=False)
        return
    snapshot = getattr(backend, "loaded_snapshot", None)
    if (
        snapshot is None
        or getattr(snapshot, "version_token", None) != token
        or getattr(backend, "artifact_store", None) is not store
    ):
        raise CheckpointEvidenceError("backend did not prove the expected packed artifact binding")


def _load_validated_checkpoint(run: Any, record: str | Path) -> dict[str, Any]:
    from .session import SessionError, _load_checkpoint_record

    path = Path(record).expanduser()
    if not path.is_absolute():
        path = run.root / path
    try:
        return _load_checkpoint_record(run, path.resolve(strict=True))
    except (OSError, SessionError) as exc:
        raise CheckpointEvidenceError("checkpoint record failed validation") from exc


def _owned_file(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise CheckpointEvidenceError(f"{label} path is invalid")
    raw = Path(relative)
    if raw.is_absolute() or any(part in {"", ".", ".."} for part in raw.parts):
        raise CheckpointEvidenceError(f"{label} path must be normalized and run-relative")
    cursor = root
    for part in raw.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise CheckpointEvidenceError(f"{label} path may not traverse symlinks")
    try:
        resolved = cursor.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise CheckpointEvidenceError(f"{label} must be a run-owned file") from exc
    if resolved != cursor or not resolved.is_file():
        raise CheckpointEvidenceError(f"{label} must be a regular non-symlink file")
    return resolved


def _load_hidden_datasets(run: Any) -> _HiddenDatasets:
    try:
        run.verify_event_chain()
        state = run.state
        manifest_record = state.get("dataset_manifest")
    except Exception as exc:
        raise CheckpointEvidenceError("run dataset registration is unavailable") from exc
    if not isinstance(manifest_record, Mapping):
        raise CheckpointEvidenceError("no registered dataset manifest")
    manifest_path = _owned_file(
        run.root, manifest_record.get("path"), "registered dataset manifest"
    )
    manifest_hash = file_sha256(manifest_path)
    if manifest_hash != manifest_record.get("sha256"):
        raise CheckpointEvidenceError("registered dataset manifest hash changed")
    registrations: list[Mapping[str, Any]] = []
    try:
        with (run.root / run.EVENT_FILE).open("r", encoding="utf-8") as handle:
            for line in handle:
                event = json.loads(line)
                if event.get("event_type") == "dataset_manifest_registered" and isinstance(
                    event.get("payload"), Mapping
                ):
                    registrations.append(event["payload"])
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointEvidenceError("registered dataset evidence is unreadable") from exc
    if registrations != [manifest_record]:
        raise CheckpointEvidenceError("dataset registration does not match the event chain")
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("files"), Mapping):
        raise CheckpointEvidenceError("registered dataset manifest schema is invalid")

    expected_counts = {
        "gsm8k": run.config.checkpoint_measurements.gsm8k_hidden_items,
        "ifeval_synthetic": run.config.checkpoint_measurements.ifeval_synthetic_hidden_items,
    }
    result: dict[str, _HiddenDataset] = {}
    for task, key in _DATASET_KEYS.items():
        file_record = manifest["files"].get(key)
        if not isinstance(file_record, Mapping):
            raise CheckpointEvidenceError(f"dataset manifest lacks {key}")
        raw_relative = file_record.get("path")
        if not isinstance(raw_relative, str) or Path(raw_relative).is_absolute():
            raise CheckpointEvidenceError(f"dataset manifest path is invalid: {key}")
        relative = manifest_path.parent.relative_to(run.root) / raw_relative
        dataset_path = _owned_file(run.root, relative.as_posix(), f"hidden dataset {key}")
        try:
            examples = tuple(read_jsonl(dataset_path))
            observed = fingerprint_examples(key, "hidden", examples)
        except Exception as exc:
            raise CheckpointEvidenceError(f"registered hidden dataset is invalid: {key}") from exc
        expected = dataclasses.asdict(observed)
        if (
            observed.count != expected_counts[task]
            or any(file_record.get(field) != value for field, value in expected.items())
            or any(not example.example_id for example in examples)
        ):
            raise CheckpointEvidenceError(f"registered hidden dataset fingerprint mismatch: {key}")
        if task == "gsm8k" and any(example.target is None for example in examples):
            raise CheckpointEvidenceError("hidden GSM8K contains a missing reference")
        result[task] = _HiddenDataset(
            key=key,
            path=dataset_path,
            examples=examples,
            fingerprint=expected,
            file_sha256=file_sha256(dataset_path),
        )
    return _HiddenDatasets(manifest_path, manifest_hash, result)


def _generation_metadata(generation: TaskGenerations) -> Mapping[str, Any]:
    return {
        "prompt_protocol_id": generation.prompt_protocol_id,
        "prompt_protocol_sha256": generation.prompt_protocol_sha256,
        "rendered_prompts_sha256": generation.rendered_prompts_sha256,
        "generation_config": dict(generation.generation_config),
        "generation_config_sha256": generation.generation_config_sha256,
    }


def _native_gate_binding(run: Any, checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    condition = checkpoint.get("condition")
    if not isinstance(condition, str) or not condition:
        raise CheckpointEvidenceError("checkpoint condition is invalid")
    try:
        from .production import load_native_gate_record

        record = load_native_gate_record(run, condition)
    except Exception as exc:
        raise CheckpointEvidenceError(
            f"native editability gate is unavailable for {condition}"
        ) from exc
    if not isinstance(record, Mapping):
        raise CheckpointEvidenceError("native editability gate loader returned invalid evidence")
    path = run.root / "native_editability_gates" / f"{condition}.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise CheckpointEvidenceError("native editability gate file is not owner-only")
    gate = record.get("gate")
    artifact = record.get("artifact")
    checkpoint_artifact = checkpoint.get("artifact")
    if (
        not isinstance(gate, Mapping)
        or not isinstance(artifact, Mapping)
        or not isinstance(checkpoint_artifact, Mapping)
        or record.get("condition") != condition
        or artifact.get("sha256") != checkpoint_artifact.get("source_sha256")
    ):
        raise CheckpointEvidenceError("checkpoint and native gate artifact bindings differ")
    status = gate.get("status")
    eligible = gate.get("editor_eligible")
    if condition == "bf16":
        if status != "not_applicable" or eligible is not False:
            raise CheckpointEvidenceError("BF16 native gate must be native-not-applicable")
    elif status != "pass" or eligible is not True:
        raise CheckpointEvidenceError(
            f"checkpoint condition is not native-editor eligible: {condition} ({status})"
        )
    return {
        "record_path": str(path.relative_to(run.root)),
        "record_sha256": file_sha256(path),
        "record": _json_copy(record),
    }


def _prediction_row(prediction: CheckpointPrediction) -> Mapping[str, Any]:
    return {
        "item_id": prediction.item_id,
        "prediction": prediction.prediction,
        "prompt_sha256": prediction.prompt_sha256,
        "generation": {
            "prompt_tokens": prediction.prompt_tokens,
            "generated_tokens": prediction.generated_tokens,
            "latency_seconds": float(prediction.latency_seconds),
            "finish_reason": prediction.finish_reason,
            "peak_memory_bytes": prediction.peak_memory_bytes,
        },
    }


def _build_task_record(dataset: _HiddenDataset, generation: TaskGenerations) -> Mapping[str, Any]:
    indexed = {row.item_id: row for row in generation.predictions}
    expected_ids = [example.example_id for example in dataset.examples]
    if len(indexed) != len(generation.predictions) or set(indexed) != set(expected_ids):
        raise CheckpointEvidenceError(f"{generation.task} generation coverage is not exact")
    items: list[Mapping[str, Any]] = []
    for example in dataset.examples:
        prediction = indexed[example.example_id]
        row = dict(_prediction_row(prediction))
        if generation.task == "gsm8k":
            assert example.target is not None
            score = gsm8k_flexible_exact_match(prediction.prediction, example.target)
            invalid = not score and not _gsm8k_has_answer(prediction.prediction)
            row.update({"reference": example.target, "score": score})
        else:
            constraints = _json_copy(example.metadata.get("constraints"))
            judgment = score_synthetic_ifeval(example, prediction.prediction)
            scores = [bool(value) for value in judgment["instruction_strict"]]
            invalid = not prediction.prediction.strip()
            row.update(
                {
                    "reference": {"constraints": constraints},
                    "score": {
                        "prompt_strict": bool(judgment["prompt_strict"]),
                        "instruction_strict": scores,
                    },
                }
            )
        telemetry = output_telemetry(
            prediction.prediction,
            item_id=prediction.item_id,
            finish_reason=prediction.finish_reason,
            token_count=prediction.generated_tokens,
            invalid=invalid,
        )
        row["quality"] = telemetry.to_dict()
        items.append(row)
    metrics = _task_metrics(generation.task, items)
    return {
        "dataset_key": dataset.key,
        "primary_metric": (
            "exact_match_flexible" if generation.task == "gsm8k" else "prompt_strict_accuracy"
        ),
        "items": items,
        "metrics": metrics,
        "telemetry": _aggregate_telemetry(items),
    }


def _gsm8k_has_answer(output: str) -> bool:
    from .evaluation import extract_gsm8k_answer

    return extract_gsm8k_answer(output) is not None


def _task_metrics(task: str, items: Sequence[Mapping[str, Any]]) -> Mapping[str, float]:
    if not items:
        raise CheckpointEvidenceError("cannot aggregate an empty checkpoint task")
    if task == "gsm8k":
        return {"exact_match_flexible": fmean(float(bool(row["score"])) for row in items)}
    prompt = [bool(row["score"]["prompt_strict"]) for row in items]
    instructions = [bool(value) for row in items for value in row["score"]["instruction_strict"]]
    if not instructions:
        raise CheckpointEvidenceError("synthetic IFEval has no instruction judgments")
    return {
        "prompt_strict_accuracy": fmean(float(value) for value in prompt),
        "instruction_strict_accuracy": fmean(float(value) for value in instructions),
    }


def _aggregate_telemetry(items: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    count = len(items)
    generated = [int(row["generation"]["generated_tokens"]) for row in items]
    prompts = [int(row["generation"]["prompt_tokens"]) for row in items]
    latencies = [float(row["generation"]["latency_seconds"]) for row in items]
    quality = [row["quality"] for row in items]
    peaks = [
        int(row["generation"]["peak_memory_bytes"])
        for row in items
        if row["generation"]["peak_memory_bytes"] is not None
    ]
    return {
        "items": count,
        "prompt_tokens_total": sum(prompts),
        "generated_tokens_total": sum(generated),
        "generated_tokens_mean": fmean(generated),
        "latency_seconds_total": sum(latencies),
        "latency_seconds_mean": fmean(latencies),
        "peak_memory_bytes_max": max(peaks) if peaks else None,
        "output_characters_mean": fmean(int(row["length"]) for row in quality),
        "output_words_mean": fmean(int(row["word_count"]) for row in quality),
        "truncation_rate": fmean(float(bool(row["truncated"])) for row in quality),
        "repetition_rate": fmean(float(bool(row["repetition"])) for row in quality),
        "refusal_rate": fmean(float(bool(row["refusal"])) for row in quality),
        "invalid_rate": fmean(float(bool(row["invalid"])) for row in quality),
    }


def _primary_metrics(tasks: Mapping[str, Mapping[str, Any]]) -> Mapping[str, float]:
    gsm8k = float(tasks["gsm8k"]["metrics"]["exact_match_flexible"])
    ifeval = float(tasks["ifeval_synthetic"]["metrics"]["prompt_strict_accuracy"])
    return {"gsm8k": gsm8k, "ifeval_synthetic": ifeval, "macro": (gsm8k + ifeval) / 2}


def _validate_checkpoint_horizon(run: Any, checkpoint: Mapping[str, Any]) -> None:
    horizons = tuple(run.config.checkpoint_measurements.horizons)
    target = checkpoint.get("round_target")
    if target not in horizons:
        raise CheckpointEvidenceError("checkpoint target is not a registered horizon")
    position = horizons.index(target)
    expected_start = 0 if position == 0 else horizons[position - 1]
    expected_increment = 0 if position == 0 else target - expected_start
    if (
        checkpoint.get("round_start") != expected_start
        or checkpoint.get("incremental_rounds") != expected_increment
    ):
        raise CheckpointEvidenceError("checkpoint does not represent a first horizon crossing")
    parent = checkpoint.get("parent")
    if target == 0:
        if parent is not None:
            raise CheckpointEvidenceError("round-zero checkpoint cannot have a parent")
    elif not isinstance(parent, Mapping) or parent.get("round_target") != expected_start:
        raise CheckpointEvidenceError("checkpoint parent is not the previous registered horizon")


def _evidence_destination(run: Any, checkpoint: Mapping[str, Any]) -> Path:
    binding = checkpoint.get("evaluation_binding")
    if not isinstance(binding, Mapping):
        raise CheckpointEvidenceError("checkpoint lacks an evaluation binding")
    destination = run.root / str(binding.get("record_path", ""))
    expected = run.root / "checkpoint_evaluations" / f"{checkpoint['checkpoint_id']}.json"
    if destination != expected or binding.get("final_data_opened") is not False:
        raise CheckpointEvidenceError("checkpoint evaluation destination is invalid")
    return destination


def _read_evidence_basic(run: Any, path: str | Path) -> tuple[Path, dict[str, Any]]:
    raw_path = Path(path)
    if not raw_path.is_absolute():
        raw_path = run.root / raw_path
    root = (run.root / "checkpoint_evaluations").resolve()
    if raw_path.is_symlink():
        raise CheckpointEvidenceError("checkpoint evidence may not be a symlink")
    try:
        resolved = raw_path.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise CheckpointEvidenceError("checkpoint evidence must be run-owned") from exc
    if not resolved.is_file() or resolved.parent != root:
        raise CheckpointEvidenceError("checkpoint evidence must be a direct regular file")
    if resolved.stat().st_mode & 0o077:
        raise CheckpointEvidenceError("checkpoint evidence must be owner-only")
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointEvidenceError("checkpoint evidence is invalid JSON") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != _EVIDENCE_SCHEMA_VERSION
        or set(payload) != _EVIDENCE_KEYS
    ):
        raise CheckpointEvidenceError("checkpoint evidence schema is invalid")
    evidence_id = payload.get("evidence_id")
    core = {key: value for key, value in payload.items() if key != "evidence_id"}
    if (
        not isinstance(evidence_id, str)
        or _SHA256_RE.fullmatch(evidence_id) is None
        or evidence_id != canonical_sha256(core)
    ):
        raise CheckpointEvidenceError("checkpoint evidence identity hash mismatch")
    checkpoint = payload.get("checkpoint")
    if (
        not isinstance(checkpoint, Mapping)
        or resolved.name != f"{checkpoint.get('checkpoint_id')}.json"
    ):
        raise CheckpointEvidenceError("checkpoint evidence filename binding is invalid")
    return resolved, payload


def _iter_evidence_basic(run: Any) -> Sequence[tuple[Path, dict[str, Any]]]:
    root = run.root / "checkpoint_evaluations"
    if not root.exists():
        return ()
    result = []
    for path in sorted(root.glob("*.json")):
        result.append(_read_evidence_basic(run, path))
    return tuple(result)


def _find_evidence(
    run: Any,
    *,
    condition: str | None = None,
    trajectory_id: str | None = None,
    replicate: int | None = None,
    run_id: int | None = None,
    horizon: int,
) -> tuple[Path, dict[str, Any]]:
    matches = []
    for path, record in _iter_evidence_basic(run):
        checkpoint = record["checkpoint"]
        if checkpoint.get("round_target") != horizon:
            continue
        if condition is not None and checkpoint.get("condition") != condition:
            continue
        if trajectory_id is not None and checkpoint.get("trajectory_id") != trajectory_id:
            continue
        if replicate is not None and checkpoint.get("replicate") != replicate:
            continue
        if run_id is not None and checkpoint.get("run_id") != run_id:
            continue
        matches.append((path, record))
    if len(matches) != 1:
        raise CheckpointEvidenceError(
            f"expected exactly one referenced horizon-{horizon} evaluation, found {len(matches)}"
        )
    return matches[0]


def _record_reference(path: Path, record: Mapping[str, Any], run: Any) -> Mapping[str, Any]:
    return {
        "kind": "record",
        "evidence_id": record["evidence_id"],
        "record_path": str(path.relative_to(run.root)),
        "record_sha256": file_sha256(path),
        "checkpoint_id": record["checkpoint"]["checkpoint_id"],
        "trajectory_id": record["checkpoint"]["trajectory_id"],
        "round_target": record["checkpoint"]["round_target"],
    }


def _lineage_for_publication(
    run: Any, checkpoint: Mapping[str, Any]
) -> tuple[Mapping[str, Any], Mapping[str, Mapping[str, Any]]]:
    target = int(checkpoint["round_target"])
    references: dict[str, Mapping[str, Any]] = {}
    parent_ref: Mapping[str, Any] | None = None
    parent = checkpoint.get("parent")
    if parent is not None:
        parent_path = run.root / f"checkpoint_evaluations/{parent['checkpoint_id']}.json"
        parent_record = validate_checkpoint_evidence(run, parent_path, actor="evaluator")
        parent_ref = _record_reference(parent_path, parent_record, run)
        references["parent"] = parent_record

    if target == 0:
        round_zero_ref: Mapping[str, Any] = {"kind": "self"}
    else:
        path, record = _find_evidence(
            run, trajectory_id=str(checkpoint["trajectory_id"]), horizon=0
        )
        record = validate_checkpoint_evidence(run, path, actor="evaluator")
        round_zero_ref = _record_reference(path, record, run)
        references["round_zero"] = record

    if checkpoint["condition"] == "bf16" and target == 0:
        bf16_ref: Mapping[str, Any] = {"kind": "self"}
    else:
        path, record = _find_evidence(
            run,
            condition="bf16",
            replicate=int(checkpoint["replicate"]),
            run_id=int(checkpoint["run_id"]),
            horizon=0,
        )
        record = validate_checkpoint_evidence(run, path, actor="evaluator")
        bf16_ref = _record_reference(path, record, run)
        references["bf16_round_zero"] = record

    if checkpoint["condition"] == "bf16":
        bf16_matched_ref: Mapping[str, Any] = {"kind": "self"}
    else:
        path, record = _find_evidence(
            run,
            condition="bf16",
            replicate=int(checkpoint["replicate"]),
            run_id=int(checkpoint["run_id"]),
            horizon=target,
        )
        record = validate_checkpoint_evidence(run, path, actor="evaluator")
        bf16_matched_ref = _record_reference(path, record, run)
        references["bf16_matched_horizon"] = record
    return {
        "parent_evaluation": parent_ref,
        "round_zero_evaluation": round_zero_ref,
        "bf16_round_zero_evaluation": bf16_ref,
        "bf16_matched_horizon_evaluation": bf16_matched_ref,
    }, references


def _comparisons(
    checkpoint: Mapping[str, Any],
    current: Mapping[str, float],
    current_tasks: Mapping[str, Mapping[str, Any]],
    references: Mapping[str, Mapping[str, Any]],
    *,
    threshold: float,
) -> Mapping[str, Any]:
    target = int(checkpoint["round_target"])
    condition = str(checkpoint["condition"])
    round_zero = current if target == 0 else references["round_zero"]["metrics"]
    bf16 = (
        current if condition == "bf16" and target == 0 else references["bf16_round_zero"]["metrics"]
    )
    bf16_matched = current if condition == "bf16" else references["bf16_matched_horizon"]["metrics"]
    round_zero_tasks = current_tasks if target == 0 else references["round_zero"]["tasks"]
    delta = {key: float(current[key]) - float(round_zero[key]) for key in _TASKS + ("macro",)}
    bf16_delta = {key: float(bf16_matched[key]) - float(bf16[key]) for key in _TASKS + ("macro",)}
    difference_in_differences = {key: delta[key] - bf16_delta[key] for key in _TASKS + ("macro",)}
    loss = {key: float(bf16[key]) - float(round_zero[key]) for key in _TASKS + ("macro",)}
    excess = {key: float(current[key]) - float(bf16[key]) for key in _TASKS + ("macro",)}
    recovery: dict[str, float | None] = {}
    for key in _TASKS + ("macro",):
        recovery[key] = (
            None if condition == "bf16" or loss[key] < threshold else delta[key] / loss[key]
        )
    return {
        "recovery_loss_threshold": threshold,
        "delta_from_round_zero": delta,
        "bf16_delta_from_round_zero": bf16_delta,
        "difference_in_differences_vs_bf16": difference_in_differences,
        "one_sided_regression_from_round_zero": _one_sided_regression(
            current_tasks, round_zero_tasks
        ),
        "baseline_loss_vs_bf16": loss,
        "recovery_ratio": recovery,
        "excess_vs_bf16": excess,
    }


def _primary_item_scores(
    tasks: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, Mapping[str, float]]:
    """Return prompt-level primary scores keyed by registered item ID."""

    result: dict[str, Mapping[str, float]] = {}
    if set(tasks) != set(_TASKS):
        raise CheckpointEvidenceError("checkpoint primary-score task coverage is incomplete")
    for task in _TASKS:
        task_record = tasks.get(task)
        rows = task_record.get("items") if isinstance(task_record, Mapping) else None
        if not isinstance(rows, list) or not rows:
            raise CheckpointEvidenceError(f"{task} primary-score rows are invalid")
        scores: dict[str, float] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                raise CheckpointEvidenceError(f"{task} primary-score row is invalid")
            item_id = row.get("item_id")
            raw_score = row.get("score")
            if task == "ifeval_synthetic":
                raw_score = (
                    raw_score.get("prompt_strict") if isinstance(raw_score, Mapping) else None
                )
            if (
                not isinstance(item_id, str)
                or not item_id
                or item_id in scores
                or type(raw_score) is not bool
            ):
                raise CheckpointEvidenceError(f"{task} primary-score row is invalid")
            scores[item_id] = float(raw_score)
        result[task] = scores
    return result


def _one_sided_regression(
    current_tasks: Mapping[str, Mapping[str, Any]],
    round_zero_tasks: Mapping[str, Mapping[str, Any]],
) -> Mapping[str, float]:
    """Mean positive primary-score drop; for booleans, the negative-flip rate."""

    current = _primary_item_scores(current_tasks)
    baseline = _primary_item_scores(round_zero_tasks)
    rates: dict[str, float] = {}
    for task in _TASKS:
        if set(current[task]) != set(baseline[task]):
            raise CheckpointEvidenceError(
                f"{task} round-zero and current primary-score items differ"
            )
        item_ids = sorted(current[task])
        rates[task] = fmean(
            max(0.0, baseline[task][item_id] - current[task][item_id]) for item_id in item_ids
        )
    rates["macro"] = fmean(rates[task] for task in _TASKS)
    return rates


def _usage(value: Any, label: str) -> Mapping[str, int]:
    if not isinstance(value, Mapping):
        raise CheckpointEvidenceError(f"{label} usage is invalid")
    expected = (
        "input_tokens",
        "cached_input_tokens",
        "cache_write_tokens",
        "output_tokens",
    )
    normalized = {key: _nonnegative_int(value.get(key), f"{label}.{key}") for key in expected}
    if set(value) != set(expected):
        raise CheckpointEvidenceError(f"{label} usage schema is invalid")
    if (
        normalized["cached_input_tokens"] + normalized["cache_write_tokens"]
        > normalized["input_tokens"]
    ):
        raise CheckpointEvidenceError(f"{label} usage categories exceed total input")
    return normalized


def _cost(value: Any, label: str) -> str:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise CheckpointEvidenceError(f"{label} cost is invalid") from exc
    if not result.is_finite() or result < 0:
        raise CheckpointEvidenceError(f"{label} cost is invalid")
    return str(result)


def _api_evidence(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    api = checkpoint.get("api")
    if (
        not isinstance(api, Mapping)
        or set(api) != {"segment", "continuation", "cumulative"}
        or not isinstance(api.get("segment"), Mapping)
    ):
        raise CheckpointEvidenceError("checkpoint API evidence is invalid")
    segment = api["segment"]
    cumulative = api.get("cumulative")
    if (
        set(segment)
        != {
            "usage",
            "cost_usd",
            "requests",
            "tool_rounds",
            "credential_source",
            "output_text",
            "transcript",
            "started_from_response_id",
        }
        or not isinstance(cumulative, Mapping)
        or set(cumulative) != {"usage", "cost_usd", "requests", "tool_rounds"}
    ):
        raise CheckpointEvidenceError("checkpoint cumulative API evidence is invalid")
    output_text = segment.get("output_text")
    transcript = segment.get("transcript")
    credential_source = segment.get("credential_source")
    started_from_response_id = segment.get("started_from_response_id")
    if not isinstance(output_text, str) or not isinstance(transcript, list):
        raise CheckpointEvidenceError("checkpoint segment output evidence is invalid")
    if credential_source is not None and not isinstance(credential_source, str):
        raise CheckpointEvidenceError("checkpoint credential source is invalid")
    if started_from_response_id is not None and not isinstance(started_from_response_id, str):
        raise CheckpointEvidenceError("checkpoint continuation source is invalid")
    normalized = {
        "segment": {
            "usage": _usage(segment.get("usage"), "segment"),
            "cost_usd": _cost(segment.get("cost_usd"), "segment"),
            "requests": _nonnegative_int(segment.get("requests"), "segment.requests"),
            "tool_rounds": _nonnegative_int(segment.get("tool_rounds"), "segment.tool_rounds"),
            "credential_source": credential_source,
            "started_from_response_id": started_from_response_id,
            "output_text_sha256": hashlib.sha256(output_text.encode("utf-8")).hexdigest(),
            "transcript_sha256": canonical_sha256(transcript),
        },
        "cumulative": {
            "usage": _usage(cumulative.get("usage"), "cumulative"),
            "cost_usd": _cost(cumulative.get("cost_usd"), "cumulative"),
            "requests": _nonnegative_int(cumulative.get("requests"), "cumulative.requests"),
            "tool_rounds": _nonnegative_int(
                cumulative.get("tool_rounds"), "cumulative.tool_rounds"
            ),
        },
    }
    target = checkpoint.get("round_target")
    continuation = api.get("continuation")
    zero_usage = {key: 0 for key in normalized["segment"]["usage"]}
    if target == 0:
        if (
            continuation is not None
            or checkpoint.get("resumable_editor") is not False
            or normalized["segment"]["usage"] != zero_usage
            or normalized["cumulative"]["usage"] != zero_usage
            or normalized["segment"]["cost_usd"] != "0"
            or normalized["cumulative"]["cost_usd"] != "0"
            or normalized["segment"]["requests"] != 0
            or normalized["cumulative"]["requests"] != 0
            or normalized["segment"]["tool_rounds"] != 0
            or normalized["cumulative"]["tool_rounds"] != 0
            or normalized["segment"]["credential_source"] is not None
            or normalized["segment"]["started_from_response_id"] is not None
            or output_text
            or transcript
        ):
            raise CheckpointEvidenceError("round-zero API evidence is not exactly zero")
    elif not isinstance(continuation, Mapping) or checkpoint.get("resumable_editor") is not True:
        raise CheckpointEvidenceError("nonzero checkpoint lacks resumable API evidence")
    return normalized


def _edit_audit(checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
    toolbox = checkpoint.get("toolbox_state")
    audit = checkpoint.get("tool_audit")
    if not isinstance(toolbox, Mapping) or not isinstance(audit, Mapping):
        raise CheckpointEvidenceError("checkpoint edit audit is invalid")
    counters = toolbox.get("quota_counters")
    entries = audit.get("committed_edits")
    if not isinstance(counters, Mapping) or not isinstance(entries, list):
        raise CheckpointEvidenceError("checkpoint edit audit schema is invalid")
    toolbox_audit = toolbox.get("audit")
    if (
        not isinstance(toolbox_audit, Mapping)
        or set(toolbox_audit) != {"sha256", "entries"}
        or toolbox_audit.get("entries") != entries
    ):
        raise CheckpointEvidenceError("toolbox and summary audit trails differ")
    encoded_entries = json.dumps(
        entries, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    expected_entry_hash = hashlib.sha256(encoded_entries).hexdigest()
    if (
        toolbox_audit.get("sha256") != expected_entry_hash
        or audit.get("audit_sha256") != expected_entry_hash
    ):
        raise CheckpointEvidenceError("checkpoint committed-edit audit hash is invalid")
    touched: set[tuple[str, int]] = set()
    changed_codes = 0
    changed_scales = 0
    collateral = 0
    restores = 0
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise CheckpointEvidenceError("checkpoint edit audit entry is invalid")
        if entry.get("action") == FINALIZATION_ACTION:
            try:
                restores += int(finalization_restore_applied(entry))
            except HarnessError as exc:
                raise CheckpointEvidenceError(
                    "checkpoint finalization audit entry is invalid"
                ) from exc
            continue
        if entry.get("action") == "restore_last_commit":
            restores += 1
            continue
        tensor = entry.get("tensor")
        blocks = entry.get("touched_blocks", [])
        if tensor is not None:
            if not isinstance(tensor, str) or not isinstance(blocks, list):
                raise CheckpointEvidenceError("checkpoint touched-block evidence is invalid")
            for block in blocks:
                touched.add((tensor, _nonnegative_int(block, "touched block")))
        for field, accumulator in (
            ("changed_codes", "codes"),
            ("changed_scales", "scales"),
            ("collateral_count", "collateral"),
        ):
            value = entry.get(field, 0)
            value = _nonnegative_int(value, field)
            if accumulator == "codes":
                changed_codes += value
            elif accumulator == "scales":
                changed_scales += value
            else:
                collateral += value
    summary_fields = (
        "probe_rounds",
        "probe_sequences",
        "analysis_calls",
        "commits",
        "effective_logical_edits_conservative",
        "unique_logical_weights",
    )
    summary = {field: _nonnegative_int(audit.get(field), field) for field in summary_fields}
    expected_counters = {
        "probe_rounds": summary["probe_rounds"],
        "probe_sequences": summary["probe_sequences"],
        "analysis_calls": summary["analysis_calls"],
        "commits": summary["commits"],
        "effective_edits": summary["effective_logical_edits_conservative"],
    }
    if any(counters.get(key) != value for key, value in expected_counters.items()):
        raise CheckpointEvidenceError("checkpoint quota counters and audit summary differ")
    unique_edited = counters.get("unique_edited")
    if (
        not isinstance(unique_edited, list)
        or len(unique_edited) != summary["unique_logical_weights"]
    ):
        raise CheckpointEvidenceError("checkpoint unique-edit audit is inconsistent")
    summary.update(
        {
            "touched_blocks_cumulative": len(touched),
            "changed_codes_cumulative": changed_codes,
            "changed_scales_cumulative": changed_scales,
            "collateral_values_cumulative": collateral,
            "restore_actions": restores,
            "active_logical_values": checkpoint["artifact"].get("changed_logical_values"),
            "artifact_version_number": checkpoint["artifact"].get("version_number"),
            "regression_drift": None,
        }
    )
    audit_digest = audit.get("audit_sha256")
    _require_sha256(audit_digest, "tool audit SHA-256")
    return {
        "toolbox_state": _json_copy(toolbox),
        "tool_audit": _json_copy(audit),
        "toolbox_state_sha256": canonical_sha256(toolbox),
        "tool_audit_sha256": canonical_sha256(audit),
        "committed_edit_audit_sha256": audit_digest,
        "summary": summary,
    }


def _write_once_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists() or path.is_symlink():
        raise CheckpointEvidenceError(f"checkpoint evidence already exists: {path}")
    encoded = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    published = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary_name, 0o400)
        try:
            os.link(temporary_name, path)
        except FileExistsError as exc:
            raise CheckpointEvidenceError(f"checkpoint evidence already exists: {path}") from exc
        published = True
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        if not published and path.exists():
            # Only remove a path if this call linked it; an existing destination
            # belongs to a prior immutable publication and must never be removed.
            pass


def _assert_first_crossing_is_unique(
    run: Any, checkpoint: Mapping[str, Any], *, ignore: Path | None
) -> None:
    matches = 0
    for path, record in _iter_evidence_basic(run):
        if ignore is not None and path == ignore:
            continue
        bound = record["checkpoint"]
        if bound.get("trajectory_id") == checkpoint.get("trajectory_id") and bound.get(
            "round_target"
        ) == checkpoint.get("round_target"):
            matches += 1
    if matches:
        raise CheckpointEvidenceError("trajectory already has a measurement at this horizon")


def _validate_reference(
    run: Any,
    value: Any,
    *,
    stack: set[Path],
    cache: dict[Path, Mapping[str, Any]],
) -> tuple[Path, Mapping[str, Any]]:
    if not isinstance(value, Mapping) or value.get("kind") != "record":
        raise CheckpointEvidenceError("evaluation lineage reference is invalid")
    path, basic = _read_evidence_basic(run, value.get("record_path", ""))
    if (
        value.get("record_sha256") != file_sha256(path)
        or value.get("evidence_id") != basic.get("evidence_id")
        or value.get("checkpoint_id") != basic["checkpoint"].get("checkpoint_id")
        or value.get("trajectory_id") != basic["checkpoint"].get("trajectory_id")
        or value.get("round_target") != basic["checkpoint"].get("round_target")
    ):
        raise CheckpointEvidenceError("evaluation lineage reference hash mismatch")
    record = _validate_evidence_internal(run, path, stack=stack, cache=cache)
    return path, record


def _validate_evidence_internal(
    run: Any,
    record_path: str | Path,
    *,
    stack: set[Path],
    cache: dict[Path, Mapping[str, Any]],
) -> Mapping[str, Any]:
    path, payload = _read_evidence_basic(run, record_path)
    if path in cache:
        return cache[path]
    if path in stack:
        raise CheckpointEvidenceError("checkpoint evaluation lineage contains a cycle")
    stack.add(path)
    try:
        checkpoint_ref = payload.get("checkpoint")
        if not isinstance(checkpoint_ref, Mapping):
            raise CheckpointEvidenceError("checkpoint binding is invalid")
        checkpoint_path = _owned_file(
            run.root, checkpoint_ref.get("record_path"), "checkpoint record"
        )
        checkpoint = _load_validated_checkpoint(run, checkpoint_path)
        _validate_checkpoint_horizon(run, checkpoint)
        expected_checkpoint_ref = {
            "checkpoint_id": checkpoint["checkpoint_id"],
            "record_path": str(checkpoint_path.relative_to(run.root)),
            "record_sha256": file_sha256(checkpoint_path),
            "trajectory_id": checkpoint["trajectory_id"],
            "session_id": checkpoint["session_id"],
            "phase": checkpoint["phase"],
            "condition": checkpoint["condition"],
            "replicate": checkpoint["replicate"],
            "run_id": checkpoint["run_id"],
            "round_target": checkpoint["round_target"],
            "evaluation_binding": _json_copy(checkpoint["evaluation_binding"]),
        }
        if checkpoint_ref != expected_checkpoint_ref:
            raise CheckpointEvidenceError("checkpoint record binding changed")
        if (
            payload.get("study_id") != run.config.study_id
            or payload.get("config_fingerprint") != run.config.fingerprint
        ):
            raise CheckpointEvidenceError("checkpoint evidence preregistration mismatch")
        if payload.get("artifact") != checkpoint.get("artifact"):
            raise CheckpointEvidenceError("checkpoint evidence artifact mismatch")
        if payload.get("native_editability_gate") != _native_gate_binding(run, checkpoint):
            raise CheckpointEvidenceError("checkpoint native-editability gate binding changed")
        if payload.get("final_data_opened") is not False:
            raise CheckpointEvidenceError("checkpoint evidence claims final-data access")
        _assert_first_crossing_is_unique(run, checkpoint, ignore=path)

        hidden = _load_hidden_datasets(run)
        expected_datasets = {
            "manifest_path": str(hidden.manifest_path.relative_to(run.root)),
            "manifest_sha256": hidden.manifest_sha256,
            "tasks": {
                task: {
                    **dict(hidden.datasets[task].fingerprint),
                    "path": str(hidden.datasets[task].path.relative_to(run.root)),
                    "file_sha256": hidden.datasets[task].file_sha256,
                }
                for task in _TASKS
            },
        }
        if payload.get("datasets") != expected_datasets:
            raise CheckpointEvidenceError("hidden dataset binding changed")

        generation = payload.get("generation")
        if (
            not isinstance(generation, Mapping)
            or generation.get("artifact_store_token") != checkpoint["artifact"]["store_token"]
        ):
            raise CheckpointEvidenceError("generation artifact binding is invalid")
        for name in ("backend_name", "producer", "producer_version"):
            value = generation.get(name)
            if not isinstance(value, str) or _SAFE_PRODUCER.fullmatch(value) is None:
                raise CheckpointEvidenceError(f"generation {name} is invalid")
        generation_tasks = generation.get("tasks")
        tasks = payload.get("tasks")
        if not isinstance(generation_tasks, Mapping) or set(generation_tasks) != set(_TASKS):
            raise CheckpointEvidenceError("generation task provenance is incomplete")
        if not isinstance(tasks, Mapping) or set(tasks) != set(_TASKS):
            raise CheckpointEvidenceError("checkpoint task evidence is incomplete")

        rebuilt_tasks: dict[str, Mapping[str, Any]] = {}
        rebuilt_generations: list[TaskGenerations] = []
        for task in _TASKS:
            task_record = tasks[task]
            if not isinstance(task_record, Mapping) or not isinstance(
                task_record.get("items"), list
            ):
                raise CheckpointEvidenceError(f"{task} item evidence is invalid")
            provenance = generation_tasks[task]
            if not isinstance(provenance, Mapping):
                raise CheckpointEvidenceError(f"{task} generation provenance is invalid")
            settings = provenance.get("generation_config")
            try:
                generation_settings = GenerationSettings(**dict(settings))
            except Exception as exc:
                raise CheckpointEvidenceError(f"{task} generation config is invalid") from exc
            predictions = tuple(_prediction_from_row(row) for row in task_record["items"])
            task_generation = TaskGenerations(
                task=task,  # type: ignore[arg-type]
                prompt_protocol_id=str(provenance.get("prompt_protocol_id", "")),
                prompt_protocol_sha256=str(provenance.get("prompt_protocol_sha256", "")),
                settings=generation_settings,
                predictions=predictions,
            )
            if provenance != _generation_metadata(task_generation):
                raise CheckpointEvidenceError(f"{task} generation provenance hash mismatch")
            rebuilt_generations.append(task_generation)
            rebuilt = _build_task_record(hidden.datasets[task], task_generation)
            if task_record != rebuilt:
                raise CheckpointEvidenceError(f"{task} item scores or telemetry changed")
            rebuilt_tasks[task] = rebuilt
        _assert_registered_generation_contract(run, rebuilt_generations)
        _assert_rendered_prompt_hashes(run, hidden, rebuilt_generations)

        metrics = _primary_metrics(rebuilt_tasks)
        if payload.get("metrics") != metrics:
            raise CheckpointEvidenceError("checkpoint aggregate metrics changed")
        if payload.get("api") != _api_evidence(checkpoint):
            raise CheckpointEvidenceError("checkpoint API evidence changed")
        if payload.get("edit_audit") != _edit_audit(checkpoint):
            raise CheckpointEvidenceError("checkpoint edit/audit evidence changed")

        lineage = payload.get("lineage")
        if not isinstance(lineage, Mapping) or set(lineage) != {
            "parent_evaluation",
            "round_zero_evaluation",
            "bf16_round_zero_evaluation",
            "bf16_matched_horizon_evaluation",
        }:
            raise CheckpointEvidenceError("checkpoint evaluation lineage is invalid")
        reference_payloads: dict[str, Mapping[str, Any]] = {}
        parent = checkpoint.get("parent")
        parent_ref = lineage.get("parent_evaluation")
        if parent is None:
            if parent_ref is not None:
                raise CheckpointEvidenceError("root evaluation cannot have a parent")
        else:
            _, parent_record = _validate_reference(run, parent_ref, stack=stack, cache=cache)
            parent_checkpoint = parent_record["checkpoint"]
            if (
                parent_checkpoint["checkpoint_id"] != parent["checkpoint_id"]
                or parent_checkpoint["round_target"] != parent["round_target"]
                or parent_checkpoint["trajectory_id"] != checkpoint["trajectory_id"]
            ):
                raise CheckpointEvidenceError("parent evaluation does not match the checkpoint")
            reference_payloads["parent"] = parent_record

        target = checkpoint["round_target"]
        round_zero_ref = lineage.get("round_zero_evaluation")
        if target == 0:
            if round_zero_ref != {"kind": "self"}:
                raise CheckpointEvidenceError("round-zero self reference is invalid")
        else:
            _, record = _validate_reference(run, round_zero_ref, stack=stack, cache=cache)
            if (
                record["checkpoint"]["trajectory_id"] != checkpoint["trajectory_id"]
                or record["checkpoint"]["round_target"] != 0
            ):
                raise CheckpointEvidenceError("round-zero evaluation reference is mismatched")
            reference_payloads["round_zero"] = record

        bf16_ref = lineage.get("bf16_round_zero_evaluation")
        if checkpoint["condition"] == "bf16" and target == 0:
            if bf16_ref != {"kind": "self"}:
                raise CheckpointEvidenceError("BF16 round-zero self reference is invalid")
        else:
            _, record = _validate_reference(run, bf16_ref, stack=stack, cache=cache)
            ref_checkpoint = record["checkpoint"]
            if (
                ref_checkpoint["condition"] != "bf16"
                or ref_checkpoint["round_target"] != 0
                or ref_checkpoint["replicate"] != checkpoint["replicate"]
                or ref_checkpoint["run_id"] != checkpoint["run_id"]
            ):
                raise CheckpointEvidenceError("matched BF16 baseline reference is mismatched")
            reference_payloads["bf16_round_zero"] = record

        bf16_matched_ref = lineage.get("bf16_matched_horizon_evaluation")
        if checkpoint["condition"] == "bf16":
            if bf16_matched_ref != {"kind": "self"}:
                raise CheckpointEvidenceError("BF16 matched-horizon self reference is invalid")
        else:
            _, record = _validate_reference(run, bf16_matched_ref, stack=stack, cache=cache)
            ref_checkpoint = record["checkpoint"]
            if (
                ref_checkpoint["condition"] != "bf16"
                or ref_checkpoint["round_target"] != checkpoint["round_target"]
                or ref_checkpoint["replicate"] != checkpoint["replicate"]
                or ref_checkpoint["run_id"] != checkpoint["run_id"]
            ):
                raise CheckpointEvidenceError("matched-horizon BF16 evaluation is mismatched")
            reference_payloads["bf16_matched_horizon"] = record
        expected_comparisons = _comparisons(
            checkpoint,
            metrics,
            rebuilt_tasks,
            reference_payloads,
            threshold=float(run.config.checkpoint_measurements.recovery_loss_threshold),
        )
        if payload.get("comparisons") != expected_comparisons:
            raise CheckpointEvidenceError("checkpoint comparison metrics changed")
        cache[path] = payload
        return payload
    finally:
        stack.remove(path)


def _prediction_from_row(value: Any) -> CheckpointPrediction:
    if not isinstance(value, Mapping) or not isinstance(value.get("generation"), Mapping):
        raise CheckpointEvidenceError("checkpoint prediction row is invalid")
    generation = value["generation"]
    try:
        return CheckpointPrediction(
            item_id=value.get("item_id"),
            prediction=value.get("prediction"),
            prompt_sha256=value.get("prompt_sha256"),
            prompt_tokens=generation.get("prompt_tokens"),
            generated_tokens=generation.get("generated_tokens"),
            latency_seconds=generation.get("latency_seconds"),
            finish_reason=generation.get("finish_reason"),
            peak_memory_bytes=generation.get("peak_memory_bytes"),
        )
    except (TypeError, ValueError) as exc:
        raise CheckpointEvidenceError("checkpoint prediction row is invalid") from exc


__all__ = [
    "CheckpointEvidenceAccessError",
    "CheckpointEvidenceError",
    "CheckpointGenerationBundle",
    "CheckpointPrediction",
    "HiddenPrompt",
    "TaskGenerationPlan",
    "TaskGenerations",
    "checkpoint_measurement_completeness",
    "checkpoint_report_markdown",
    "checkpoint_report_rows",
    "checkpoint_uncertainty_rows",
    "generate_checkpoint_bundle",
    "native_editability_gate_rows",
    "publish_checkpoint_evidence",
    "registered_checkpoint_generation_plans",
    "runtime_manifest_rows",
    "validate_checkpoint_evidence",
    "visible_baseline_completeness",
    "visible_baseline_progress_rows",
    "visible_baseline_report_rows",
]
