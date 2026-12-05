"""Artifact-bound, crash-resumable final prediction generation.

Importing this module does not open final data or load a model.  The explicit
``run_final_predictions`` entry point is the sole production path: it resolves
one frozen arm, asks the canonical backend loader to bind those exact bytes,
prepares every registered prompt once, and submits those exact hashed token IDs
while publishing owner-only immutable journal records. A sealed manifest can
then be consumed by :class:`FinalEvaluator`; raw caller-supplied rows are never
performance-eligible.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import canonical_sha256, file_sha256
from .evaluation import (
    FinalGenerationTelemetry,
    PredictionProvenance,
    fingerprint_predictions,
)
from .experiment import RunStage, StudyRun
from .inference import (
    ChatMessage,
    GenerationResult,
    GenerationSettings,
    LocalBackend,
    PreparedPrompt,
)

_SCHEMA_VERSION = 1
_PREDICTION_SCHEMA_VERSION = 2
_HEADER_TYPE = "final_prediction_journal_header"
_ITEM_TYPE = "final_prediction_journal_item"
_PRODUCER = "wsp_quant.final_generation"
_PRODUCER_VERSION = "1"
_BACKEND_LOADER_ID = "wsp_quant.production.build_final_prediction_backend/v1"
_TASK_SETTINGS = {
    "gsm8k": GenerationSettings(max_new_tokens=768),
    "ifeval": GenerationSettings(max_new_tokens=1280),
}
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ITEM_TEMPORARY_RE = re.compile(r"^\.\d{6}\.json\.[A-Za-z0-9_-]+$")
_PROMPT_BINDING_KEYS = frozenset(
    {"item_id", "rendered_prompt_sha256", "token_sha256", "prompt_tokens"}
)
_HEADER_KEYS = frozenset(
    {
        "schema_version",
        "prediction_schema_version",
        "record_type",
        "study_id",
        "config_fingerprint",
        "format_id",
        "arm",
        "task",
        "artifact",
        "dataset",
        "prompts",
        "prompt_sha256",
        "tokenizer_sha256",
        "generation_config_sha256",
        "runtime_provenance",
        "runtime_provenance_sha256",
        "generation_provenance",
        "generation_provenance_sha256",
        "auxiliary_manifest_sha256",
        "backend_loader",
        "journal_id",
    }
)
_ITEM_RECORD_KEYS = frozenset(
    {
        "schema_version",
        "prediction_schema_version",
        "record_type",
        "journal_id",
        "index",
        "previous_record_sha256",
        "prediction",
        "record_sha256",
    }
)
_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "prediction_schema_version",
        "study_id",
        "config_fingerprint",
        "format_id",
        "arm",
        "task",
        "artifact",
        "dataset",
        "journal_id",
        "header_sha256",
        "record_count",
        "records_sha256",
        "prediction_fingerprint",
        "producer",
        "producer_version",
        "backend_loader",
        "prompt_sha256",
        "tokenizer_sha256",
        "generation_config_sha256",
        "auxiliary_manifest_sha256",
        "runtime_provenance",
        "runtime_provenance_sha256",
        "generation_provenance",
        "generation_provenance_sha256",
        "manifest_sha256",
    }
)


class FinalPredictionError(RuntimeError):
    """Final prediction evidence is incomplete, mutable, or misbound."""


@dataclasses.dataclass(frozen=True, slots=True)
class FrozenFinalArtifact:
    format_id: str
    arm: str
    path: Path
    sha256: str
    size: int


@dataclasses.dataclass(frozen=True, slots=True)
class _PromptPlan:
    item_id: str
    prepared: PreparedPrompt
    rendered_prompt_sha256: str
    token_sha256: str
    prompt_tokens: int

    def public_binding(self) -> Mapping[str, object]:
        return {
            "item_id": self.item_id,
            "rendered_prompt_sha256": self.rendered_prompt_sha256,
            "token_sha256": self.token_sha256,
            "prompt_tokens": self.prompt_tokens,
        }


@dataclasses.dataclass(frozen=True, slots=True)
class SealedFinalPredictions:
    """Verified predictions loaded from one sealed journal manifest."""

    manifest_path: Path
    manifest_sha256: str
    format_id: str
    arm: str
    task: str
    dataset_name: str
    dataset_fingerprint: str
    predictions: tuple[Mapping[str, object], ...]
    provenance: PredictionProvenance


def final_prediction_manifest_path(
    run: StudyRun,
    *,
    format_id: str,
    arm: str,
    task: str,
) -> Path:
    """Return the deterministic run-owned manifest path without opening data."""

    for label, value in (("format_id", format_id), ("arm", arm), ("task", task)):
        if (
            not isinstance(value, str)
            or value in {".", ".."}
            or _SAFE_COMPONENT.fullmatch(value) is None
        ):
            raise FinalPredictionError(f"unsafe final-prediction {label}")
    if task not in _TASK_SETTINGS:
        raise FinalPredictionError(f"unsupported final task: {task}")
    return run.root / "final_predictions" / format_id / arm / task / "manifest.json"


def run_final_predictions(
    run: StudyRun,
    *,
    format_id: str,
    arm: str,
    task: str,
) -> Path:
    """Generate or resume one frozen task-arm journal and seal its manifest.

    This function is intentionally explicit and stateful.  Callers must already
    have advanced the run to ``PATCHES_FROZEN``.  It always uses the canonical
    built-in loader, which independently verifies and loads the exact frozen
    artifact; there is no caller-injectable authoritative producer path.
    """

    if not isinstance(run, StudyRun):
        raise TypeError("final prediction generation requires a StudyRun")
    run.assert_preregistration_integrity()
    run.verify_event_chain()
    if run.stage is not RunStage.PATCHES_FROZEN:
        raise FinalPredictionError("final generation requires the patches_frozen stage")
    artifact = _resolve_frozen_artifact(run, format_id=format_id, arm=arm)
    manifest_path = final_prediction_manifest_path(
        run,
        format_id=format_id,
        arm=arm,
        task=task,
    )
    if manifest_path.exists() or manifest_path.is_symlink():
        load_final_predictions(
            run,
            format_id=format_id,
            arm=arm,
            task=task,
        )
        return manifest_path

    records, dataset_fingerprint = run.final_dataset_records(task)
    dataset_name = f"{task}-final"
    item_ids = _registered_item_ids(records)
    conversations, protocol_id, protocol_sha256 = _registered_conversations(task, records)
    if tuple(item_id for item_id, _ in conversations) != item_ids:
        raise FinalPredictionError("registered prompt order changed while planning generation")

    backend: LocalBackend | None = None
    try:
        backend, runtime_provenance, auxiliary_sha256 = _canonical_backend_loader(run, artifact)
        _verify_canonical_backend_binding(backend, artifact)
        prompt_plans = _render_prompt_plans(backend, conversations)
        settings = _TASK_SETTINGS[task]
        prompt_sha256 = canonical_sha256(
            [
                {
                    "item_id": item.item_id,
                    "rendered_prompt_sha256": item.rendered_prompt_sha256,
                }
                for item in prompt_plans
            ]
        )
        tokenizer_sha256 = canonical_sha256(
            [{"item_id": item.item_id, "token_sha256": item.token_sha256} for item in prompt_plans]
        )
        generation_config = {
            **dataclasses.asdict(settings),
            "decoding": "greedy",
            "do_sample": False,
            "input_mode": "exact_prepared_token_ids",
            "stop_policy": "backend_model_eog_or_max_new_tokens",
        }
        generation_config_sha256 = canonical_sha256(generation_config)
        generation_provenance = _generation_provenance(
            task=task,
            protocol_id=protocol_id,
            protocol_sha256=protocol_sha256,
            prompt_sha256=prompt_sha256,
            tokenizer_sha256=tokenizer_sha256,
            generation_config=generation_config,
            runtime_provenance=runtime_provenance,
        )
        header = _journal_header(
            run,
            artifact,
            task=task,
            dataset_name=dataset_name,
            dataset_fingerprint=dataset_fingerprint,
            prompt_plans=prompt_plans,
            runtime_provenance=runtime_provenance,
            generation_provenance=generation_provenance,
            generation_config_sha256=generation_config_sha256,
            prompt_sha256=prompt_sha256,
            tokenizer_sha256=tokenizer_sha256,
            auxiliary_manifest_sha256=auxiliary_sha256,
        )
        progress_root = manifest_path.parent
        rows, record_hashes, previous_hash = _load_or_create_progress(
            progress_root,
            header,
        )
        for index, prompt in enumerate(prompt_plans[len(rows) :], start=len(rows)):
            generate_prepared = getattr(backend, "generate_prepared", None)
            if not callable(generate_prepared):
                raise FinalPredictionError("final backend does not expose generate_prepared")
            generated = generate_prepared([prompt.prepared], settings)
            if len(generated) != 1:
                raise FinalPredictionError("final backend returned the wrong generation count")
            row = _prediction_row(prompt, generated[0], generation_provenance)
            record_hash = _append_prediction_record(
                progress_root,
                journal_id=str(header["journal_id"]),
                index=index,
                previous_record_sha256=previous_hash,
                row=row,
            )
            rows.append(row)
            record_hashes.append(record_hash)
            previous_hash = record_hash

        if len(rows) != len(prompt_plans):
            raise FinalPredictionError("final prediction journal is incomplete")
        if file_sha256(artifact.path) != artifact.sha256:
            raise FinalPredictionError("frozen artifact changed during final generation")
        manifest = _sealed_manifest(
            run,
            artifact,
            task=task,
            dataset_name=dataset_name,
            dataset_fingerprint=dataset_fingerprint,
            header=header,
            rows=rows,
            record_hashes=record_hashes,
        )
        _write_owner_only_json_once(manifest_path, manifest)
        load_final_predictions(run, format_id=format_id, arm=arm, task=task)
        return manifest_path
    finally:
        if backend is not None:
            close = getattr(backend, "close", None)
            if callable(close):
                close()


def load_final_predictions(
    run: StudyRun,
    *,
    format_id: str,
    arm: str,
    task: str,
    expected_dataset_name: str | None = None,
    expected_dataset_fingerprint: str | None = None,
    verify_artifact_bytes: bool = True,
) -> SealedFinalPredictions:
    """Load and fully verify a sealed final-prediction journal."""

    if not isinstance(run, StudyRun):
        raise TypeError("final prediction loading requires a StudyRun")
    run.assert_preregistration_integrity()
    run.verify_event_chain()
    if run.stage not in {RunStage.PATCHES_FROZEN, RunStage.FINAL_COMPLETE}:
        raise FinalPredictionError("sealed final predictions require a final-evaluation stage")
    artifact = _resolve_frozen_artifact(
        run,
        format_id=format_id,
        arm=arm,
        verify_bytes=verify_artifact_bytes,
    )
    manifest_path = final_prediction_manifest_path(
        run,
        format_id=format_id,
        arm=arm,
        task=task,
    )
    _require_final_prediction_tree(manifest_path.parent)
    manifest = _read_owner_only_json(manifest_path, "final prediction manifest")
    if set(manifest) != _MANIFEST_KEYS:
        raise FinalPredictionError("final prediction manifest schema mismatch")
    manifest_body_sha256 = str(manifest.get("manifest_sha256", ""))
    manifest_body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if manifest_body_sha256 != canonical_sha256(manifest_body):
        raise FinalPredictionError("final prediction manifest hash mismatch")
    manifest_file_sha256 = file_sha256(manifest_path)
    if (
        manifest.get("schema_version") != _SCHEMA_VERSION
        or manifest.get("prediction_schema_version") != _PREDICTION_SCHEMA_VERSION
        or manifest.get("study_id") != run.config.study_id
        or manifest.get("config_fingerprint") != run.config.fingerprint
        or manifest.get("format_id") != format_id
        or manifest.get("arm") != arm
        or manifest.get("task") != task
        or manifest.get("producer") != _PRODUCER
        or manifest.get("producer_version") != _PRODUCER_VERSION
        or manifest.get("backend_loader") != _BACKEND_LOADER_ID
    ):
        raise FinalPredictionError("final prediction manifest identity mismatch")
    _verify_manifest_artifact(manifest.get("artifact"), artifact, run)

    records, dataset_fingerprint = run.final_dataset_records(task)
    dataset_name = f"{task}-final"
    expected_ids = _registered_item_ids(records)
    if expected_dataset_name is not None and expected_dataset_name != dataset_name:
        raise FinalPredictionError("final prediction dataset name mismatch")
    if (
        expected_dataset_fingerprint is not None
        and expected_dataset_fingerprint != dataset_fingerprint
    ):
        raise FinalPredictionError("final prediction dataset fingerprint mismatch")
    dataset = manifest.get("dataset")
    if not isinstance(dataset, Mapping) or dataset != {
        "name": dataset_name,
        "fingerprint": dataset_fingerprint,
        "item_count": len(expected_ids),
        "item_ids_sha256": canonical_sha256(list(expected_ids)),
    }:
        raise FinalPredictionError("final prediction dataset binding mismatch")

    header = _read_owner_only_json(manifest_path.parent / "header.json", "journal header")
    if set(header) != _HEADER_KEYS:
        raise FinalPredictionError("final prediction journal header schema mismatch")
    if canonical_sha256(header) != manifest.get("header_sha256"):
        raise FinalPredictionError("final prediction header binding mismatch")
    for field_name in (
        "study_id",
        "config_fingerprint",
        "format_id",
        "arm",
        "task",
        "artifact",
        "dataset",
        "prompt_sha256",
        "tokenizer_sha256",
        "generation_config_sha256",
        "auxiliary_manifest_sha256",
        "backend_loader",
        "runtime_provenance",
        "runtime_provenance_sha256",
        "generation_provenance",
        "generation_provenance_sha256",
    ):
        if header.get(field_name) != manifest.get(field_name):
            raise FinalPredictionError(f"final prediction header/manifest {field_name} mismatch")
    if header.get("journal_id") != manifest.get("journal_id"):
        raise FinalPredictionError("final prediction manifest journal ID mismatch")
    _validate_prompt_bindings(header)
    prompts = header["prompts"]
    assert isinstance(prompts, list)
    if tuple(str(prompt["item_id"]) for prompt in prompts) != expected_ids:
        raise FinalPredictionError("final prediction prompt coverage mismatch")
    rows, record_hashes, _ = _load_progress(manifest_path.parent, header)
    if tuple(str(row.get("item_id", "")) for row in rows) != expected_ids:
        raise FinalPredictionError("final prediction item coverage mismatch")
    record_manifest = [
        {
            "index": index,
            "item_id": str(row["item_id"]),
            "rendered_prompt_sha256": str(row["rendered_prompt_sha256"]),
            "record_sha256": record_hash,
        }
        for index, (row, record_hash) in enumerate(zip(rows, record_hashes, strict=True))
    ]
    if len(rows) != manifest.get("record_count") or canonical_sha256(
        record_manifest
    ) != manifest.get("records_sha256"):
        raise FinalPredictionError("final prediction record manifest mismatch")
    predictions = tuple(dict(row) for row in rows)
    prediction_fingerprint = fingerprint_predictions(predictions, task=task)
    if prediction_fingerprint != manifest.get("prediction_fingerprint"):
        raise FinalPredictionError("final prediction fingerprint mismatch")

    runtime = manifest.get("runtime_provenance")
    generation = manifest.get("generation_provenance")
    if not isinstance(runtime, Mapping) or not isinstance(generation, Mapping):
        raise FinalPredictionError("final prediction provenance is missing")
    if canonical_sha256(runtime) != manifest.get("runtime_provenance_sha256") or canonical_sha256(
        generation
    ) != manifest.get("generation_provenance_sha256"):
        raise FinalPredictionError("final prediction provenance hash mismatch")
    _validate_canonical_runtime_binding(
        runtime,
        artifact,
        auxiliary_manifest_sha256=manifest.get("auxiliary_manifest_sha256"),
    )
    provenance = PredictionProvenance(
        format_id=format_id,
        arm=arm,
        artifact_sha256=artifact.sha256,
        task=task,
        dataset_name=dataset_name,
        dataset_fingerprint=dataset_fingerprint,
        prediction_fingerprint=prediction_fingerprint,
        producer=str(manifest.get("producer", "")),
        producer_version=str(manifest.get("producer_version", "")),
        prompt_sha256=str(manifest.get("prompt_sha256", "")),
        generation_config_sha256=str(manifest.get("generation_config_sha256", "")),
        measurement_scope="quality_and_performance",
        runtime_provenance=runtime,
        generation_provenance=generation,
        prediction_artifact_path=manifest_path.relative_to(run.root).as_posix(),
        prediction_artifact_sha256=manifest_file_sha256,
    )
    return SealedFinalPredictions(
        manifest_path=manifest_path,
        manifest_sha256=manifest_file_sha256,
        format_id=format_id,
        arm=arm,
        task=task,
        dataset_name=dataset_name,
        dataset_fingerprint=dataset_fingerprint,
        predictions=predictions,
        provenance=provenance,
    )


def verify_prediction_artifact_provenance(
    run: StudyRun,
    provenance: PredictionProvenance,
    *,
    verify_artifact_bytes: bool = False,
) -> SealedFinalPredictions:
    """Reopen the sealed journal named by performance provenance."""

    if provenance.measurement_scope != "quality_and_performance":
        raise FinalPredictionError("quality-only provenance has no prediction artifact")
    loaded = load_final_predictions(
        run,
        format_id=provenance.format_id,
        arm=provenance.arm,
        task=provenance.task,
        expected_dataset_name=provenance.dataset_name,
        expected_dataset_fingerprint=provenance.dataset_fingerprint,
        verify_artifact_bytes=verify_artifact_bytes,
    )
    expected_path = loaded.manifest_path.relative_to(run.root).as_posix()
    if (
        provenance.prediction_artifact_path != expected_path
        or provenance.prediction_artifact_sha256 != loaded.manifest_sha256
        or provenance.to_dict() != loaded.provenance.to_dict()
    ):
        raise FinalPredictionError("prediction provenance does not match the sealed artifact")
    return loaded


def _canonical_backend_loader(
    run: StudyRun,
    artifact: FrozenFinalArtifact,
) -> tuple[LocalBackend, Mapping[str, Any], str | None]:
    from .production import build_final_prediction_backend

    return build_final_prediction_backend(
        run,
        format_id=artifact.format_id,
        arm=artifact.arm,
        artifact_path=artifact.path,
        artifact_sha256=artifact.sha256,
    )


def _resolve_frozen_artifact(
    run: StudyRun,
    *,
    format_id: str,
    arm: str,
    verify_bytes: bool = True,
) -> FrozenFinalArtifact:
    raw = run.state.get("frozen_patches")
    matches = [item for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []
    matches = [
        item for item in matches if item.get("format_id") == format_id and item.get("arm") == arm
    ]
    if len(matches) != 1:
        raise FinalPredictionError("requested final artifact arm is not frozen exactly once")
    item = matches[0]
    digest = item.get("artifact_sha256")
    raw_path = item.get("artifact_path")
    if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest) is None:
        raise FinalPredictionError("frozen final artifact hash is invalid")
    if not isinstance(raw_path, str) or not raw_path:
        raise FinalPredictionError("frozen final artifact path is invalid")
    relative = Path(raw_path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise FinalPredictionError("frozen final artifact path is invalid")
    candidate = run.root / relative
    cursor = run.root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise FinalPredictionError("frozen final artifact path may not traverse a symlink")
    try:
        path = candidate.resolve(strict=True)
        path.relative_to(run.root)
    except (OSError, ValueError) as exc:
        raise FinalPredictionError("frozen final artifact is unavailable") from exc
    if not path.is_file():
        raise FinalPredictionError("frozen final artifact must be a regular run-owned file")
    if verify_bytes and file_sha256(path) != digest:
        raise FinalPredictionError("frozen final artifact hash mismatch")
    return FrozenFinalArtifact(format_id, arm, path, digest, path.stat().st_size)


def _registered_item_ids(records: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    identifiers = tuple(str(row.get("item_id", "")) for row in records)
    if not identifiers or any(not item_id for item_id in identifiers):
        raise FinalPredictionError("registered final records contain invalid item IDs")
    if len(set(identifiers)) != len(identifiers):
        raise FinalPredictionError("registered final item IDs are not unique")
    return identifiers


def _registered_conversations(
    task: str,
    records: Sequence[Mapping[str, Any]],
) -> tuple[tuple[tuple[str, tuple[ChatMessage, ...]], ...], str, str]:
    if task == "gsm8k":
        from .production import gsm8k_lm_eval_messages, load_gsm8k_prompt_protocol

        demonstrations, protocol_sha256 = load_gsm8k_prompt_protocol()
        conversations = []
        for row in records:
            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise FinalPredictionError("registered GSM8K prompt is invalid")
            conversations.append(
                (
                    str(row["item_id"]),
                    gsm8k_lm_eval_messages(prompt, demonstrations),
                )
            )
        return (
            tuple(conversations),
            "lm-eval==0.4.9:gsm8k_cot:8shot",
            protocol_sha256,
        )
    if task == "ifeval":
        protocol = {
            "schema_version": 1,
            "task": "ifeval_final",
            "messages": [{"role": "user", "content": "<registered-prompt>"}],
            "num_fewshot": 0,
        }
        conversations = []
        for row in records:
            prompt = row.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise FinalPredictionError("registered IFEval prompt is invalid")
            conversations.append((str(row["item_id"]), (ChatMessage("user", prompt),)))
        return (
            tuple(conversations),
            "lm-eval==0.4.9:ifeval:zero-shot",
            canonical_sha256(protocol),
        )
    raise FinalPredictionError(f"unsupported final task: {task}")


def _render_prompt_plans(
    backend: LocalBackend,
    conversations: Sequence[tuple[str, tuple[ChatMessage, ...]]],
) -> tuple[_PromptPlan, ...]:
    prepare = getattr(backend, "prepare_chat", None)
    if not callable(prepare):
        raise FinalPredictionError("final backend does not expose deterministic prepare_chat")
    plans: list[_PromptPlan] = []
    for item_id, messages in conversations:
        prepared = prepare(messages)
        if not isinstance(prepared, PreparedPrompt):
            raise FinalPredictionError("final backend returned an invalid prepared prompt")
        rendered = prepared.rendered
        tokens = prepared.token_ids
        plans.append(
            _PromptPlan(
                item_id=item_id,
                prepared=prepared,
                rendered_prompt_sha256=hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
                token_sha256=canonical_sha256(tokens),
                prompt_tokens=len(tokens),
            )
        )
    return tuple(plans)


def _verify_canonical_backend_binding(
    backend: LocalBackend,
    artifact: FrozenFinalArtifact,
) -> None:
    from .versioned_probes import (
        VERSIONED_BACKEND_PROTOCOL,
        VersionAwareLocalBackend,
        is_trusted_canonical_loader,
    )

    if (
        type(backend) is not VersionAwareLocalBackend
        or backend.versioned_artifact_protocol != VERSIONED_BACKEND_PROTOCOL
        or not is_trusted_canonical_loader(backend.artifact_loader)
    ):
        raise FinalPredictionError("final prediction backend is not the canonical trusted loader")
    store = getattr(backend, "artifact_store", None)
    if store is None:
        raise FinalPredictionError("canonical final backend exposes no artifact store binding")
    try:
        path = Path(store.current_path).resolve(strict=True)
        token = store.current_version_token
    except Exception as exc:
        raise FinalPredictionError("canonical final backend binding is unreadable") from exc
    if path != artifact.path or token != artifact.sha256:
        raise FinalPredictionError("canonical final backend is bound to a different artifact")


def _generation_provenance(
    *,
    task: str,
    protocol_id: str,
    protocol_sha256: str,
    prompt_sha256: str,
    tokenizer_sha256: str,
    generation_config: Mapping[str, Any],
    runtime_provenance: Mapping[str, Any],
) -> Mapping[str, Any]:
    execution = runtime_provenance.get("execution")
    backend_execution = (
        execution.get("backend_execution") if isinstance(execution, Mapping) else None
    )
    effective_backend = (
        backend_execution.get("effective_backend")
        if isinstance(backend_execution, Mapping)
        else None
    )
    peak_method = (
        effective_backend.get("peak_memory_method")
        if isinstance(effective_backend, Mapping)
        else None
    )
    peak_unavailable = (
        effective_backend.get("peak_memory_unavailable_reason")
        if isinstance(effective_backend, Mapping)
        else None
    )
    if peak_method is None and peak_unavailable is None:
        hardware = runtime_provenance.get("hardware")
        cuda_available = isinstance(hardware, Mapping) and hardware.get("cuda_available") is True
        backend_name = str(runtime_provenance.get("backend_name", ""))
        peak_available = cuda_available and "llama" not in backend_name.lower()
        peak_method = "torch.cuda.max_memory_allocated" if peak_available else None
        peak_unavailable = (
            None
            if peak_available
            else f"{task} backend does not expose trustworthy per-generation peak memory"
        )
    return {
        "prompt_protocol_id": protocol_id,
        "prompt_protocol_sha256": protocol_sha256,
        "rendered_prompts_sha256": prompt_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "generation_config": dict(generation_config),
        "batch_size": 1,
        "timing_method": "backend_synchronized_prepared_prompt_wall_clock_per_item",
        "warmup_policy": "none",
        "sampling_seed": int(generation_config["seed"]),
        "peak_memory_method": peak_method,
        "peak_memory_unavailable_reason": peak_unavailable,
    }


def _validate_canonical_runtime_binding(
    runtime: Mapping[str, Any],
    artifact: FrozenFinalArtifact,
    *,
    auxiliary_manifest_sha256: object,
) -> None:
    from .versioned_probes import (
        TRUSTED_ARTIFACT_LOADER_PROTOCOL,
        VERSIONED_BACKEND_PROTOCOL,
    )

    if auxiliary_manifest_sha256 is not None and (
        not isinstance(auxiliary_manifest_sha256, str)
        or _SHA256_RE.fullmatch(auxiliary_manifest_sha256) is None
    ):
        raise FinalPredictionError("final prediction auxiliary-manifest hash is invalid")
    execution = runtime.get("execution")
    backend_execution = (
        execution.get("backend_execution") if isinstance(execution, Mapping) else None
    )
    effective = (
        backend_execution.get("effective_backend")
        if isinstance(backend_execution, Mapping)
        else None
    )
    expected_loader = (
        "canonical-gguf" if artifact.format_id.startswith("gguf_") else "canonical-safetensors"
    )
    if (
        not isinstance(execution, Mapping)
        or execution.get("artifact_sha256") != artifact.sha256
        or execution.get("artifact_size") != artifact.size
        or execution.get("auxiliary_manifest_sha256") != auxiliary_manifest_sha256
        or not isinstance(backend_execution, Mapping)
        or backend_execution.get("versioned_backend_protocol") != VERSIONED_BACKEND_PROTOCOL
        or backend_execution.get("canonical_loader_protocol") != TRUSTED_ARTIFACT_LOADER_PROTOCOL
        or backend_execution.get("loader_name") != expected_loader
        or not isinstance(backend_execution.get("loader_config"), Mapping)
        or not backend_execution["loader_config"]
        or backend_execution.get("loaded_snapshot_sha256") != artifact.sha256
        or backend_execution.get("loaded_snapshot_size") != artifact.size
        or not isinstance(effective, Mapping)
        or not effective
    ):
        raise FinalPredictionError("final prediction canonical runtime binding mismatch")


def _journal_header(
    run: StudyRun,
    artifact: FrozenFinalArtifact,
    *,
    task: str,
    dataset_name: str,
    dataset_fingerprint: str,
    prompt_plans: Sequence[_PromptPlan],
    runtime_provenance: Mapping[str, Any],
    generation_provenance: Mapping[str, Any],
    generation_config_sha256: str,
    prompt_sha256: str,
    tokenizer_sha256: str,
    auxiliary_manifest_sha256: str | None,
) -> Mapping[str, Any]:
    body: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "prediction_schema_version": _PREDICTION_SCHEMA_VERSION,
        "record_type": _HEADER_TYPE,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "format_id": artifact.format_id,
        "arm": artifact.arm,
        "task": task,
        "artifact": _artifact_mapping(run, artifact),
        "dataset": {
            "name": dataset_name,
            "fingerprint": dataset_fingerprint,
            "item_count": len(prompt_plans),
            "item_ids_sha256": canonical_sha256([item.item_id for item in prompt_plans]),
        },
        "prompts": [dict(item.public_binding()) for item in prompt_plans],
        "prompt_sha256": prompt_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "generation_config_sha256": generation_config_sha256,
        "runtime_provenance": dict(runtime_provenance),
        "runtime_provenance_sha256": canonical_sha256(runtime_provenance),
        "generation_provenance": dict(generation_provenance),
        "generation_provenance_sha256": canonical_sha256(generation_provenance),
        "auxiliary_manifest_sha256": auxiliary_manifest_sha256,
        "backend_loader": _BACKEND_LOADER_ID,
    }
    body["journal_id"] = canonical_sha256(body)
    return body


def _prediction_row(
    prompt: _PromptPlan,
    result: GenerationResult,
    generation_provenance: Mapping[str, Any],
) -> Mapping[str, Any]:
    try:
        telemetry = FinalGenerationTelemetry(
            item_id=prompt.item_id,
            prompt_tokens=result.prompt_tokens,
            generated_tokens=result.generated_tokens,
            latency_seconds=result.latency_seconds,
            finish_reason=result.finish_reason,
            peak_memory_bytes=result.peak_memory_bytes,
        )
    except (TypeError, ValueError) as exc:
        raise FinalPredictionError("final backend returned invalid generation telemetry") from exc
    if telemetry.prompt_tokens != prompt.prompt_tokens:
        raise FinalPredictionError("generation prompt-token count differs from rendered prompt")
    peak_method = generation_provenance.get("peak_memory_method")
    if (telemetry.peak_memory_bytes is not None) != (peak_method is not None):
        raise FinalPredictionError("generation peak-memory value disagrees with provenance")
    if not isinstance(result.text, str):
        raise FinalPredictionError("final backend returned a non-text output")
    return {
        "item_id": prompt.item_id,
        "rendered_prompt_sha256": prompt.rendered_prompt_sha256,
        "output": result.text,
        **telemetry.to_dict(),
    }


def _load_or_create_progress(
    root: Path,
    expected_header: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], list[str], str]:
    _ensure_final_prediction_tree(root)
    _ensure_owner_only_directory(root / "items")
    header_path = root / "header.json"
    if header_path.exists() or header_path.is_symlink():
        observed = _read_owner_only_json(header_path, "final prediction journal header")
        if observed != expected_header:
            raise FinalPredictionError("existing final prediction journal header mismatch")
    else:
        _write_owner_only_json_once(header_path, expected_header)
    return _load_progress(root, expected_header)


def _load_progress(
    root: Path,
    header: Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], list[str], str]:
    if header.get("record_type") != _HEADER_TYPE:
        raise FinalPredictionError("final prediction journal header type mismatch")
    if set(header) != _HEADER_KEYS:
        raise FinalPredictionError("final prediction journal header schema mismatch")
    body = {key: value for key, value in header.items() if key != "journal_id"}
    if header.get("journal_id") != canonical_sha256(body):
        raise FinalPredictionError("final prediction journal ID mismatch")
    _validate_prompt_bindings(header)
    prompts = header["prompts"]
    assert isinstance(prompts, list)
    generation_provenance = header.get("generation_provenance")
    if not isinstance(generation_provenance, Mapping):
        raise FinalPredictionError("final prediction generation provenance is invalid")
    peak_expected = generation_provenance.get("peak_memory_method") is not None
    items_root = root / "items"
    _require_owner_only_directory(root)
    _require_owner_only_directory(items_root)
    entries: list[Path] = []
    for path in items_root.iterdir():
        if _ITEM_TEMPORARY_RE.fullmatch(path.name) is not None:
            # ``_write_owner_only_json_once`` publishes with a hard link only
            # after fsync.  A process kill can therefore leave an unlinked or
            # already-linked mkstemp name behind.  It is unpublished scratch,
            # not evidence; validate its ownership/type but exclude it from
            # the immutable contiguous record sequence on resume.
            _require_owner_only_regular_file(path, "orphaned journal temporary")
            continue
        entries.append(path)
    entries.sort()
    rows: list[Mapping[str, Any]] = []
    hashes: list[str] = []
    previous = str(header["journal_id"])
    for index, path in enumerate(entries):
        if path.name != f"{index:06d}.json":
            raise FinalPredictionError("final prediction journal has a gap or extra file")
        record = _read_owner_only_json(path, "final prediction journal item")
        if set(record) != _ITEM_RECORD_KEYS:
            raise FinalPredictionError("final prediction journal item schema mismatch")
        claimed = record.get("record_sha256")
        record_body = {key: value for key, value in record.items() if key != "record_sha256"}
        if claimed != canonical_sha256(record_body):
            raise FinalPredictionError("final prediction journal record hash mismatch")
        if (
            record.get("schema_version") != _SCHEMA_VERSION
            or record.get("prediction_schema_version") != _PREDICTION_SCHEMA_VERSION
            or record.get("record_type") != _ITEM_TYPE
            or record.get("journal_id") != header.get("journal_id")
            or record.get("index") != index
            or record.get("previous_record_sha256") != previous
        ):
            raise FinalPredictionError("final prediction journal chain mismatch")
        row = record.get("prediction")
        if not isinstance(row, Mapping):
            raise FinalPredictionError("final prediction journal row is invalid")
        _validate_prediction_row(row, prompts[index] if index < len(prompts) else None)
        if (row.get("peak_memory_bytes") is not None) != peak_expected:
            raise FinalPredictionError(
                "final prediction peak-memory row disagrees with journal provenance"
            )
        rows.append(dict(row))
        hashes.append(str(claimed))
        previous = str(claimed)
    if len(rows) > len(prompts):
        raise FinalPredictionError("final prediction journal has too many records")
    return rows, hashes, previous


def _validate_prompt_bindings(header: Mapping[str, Any]) -> None:
    prompts = header.get("prompts")
    if (
        not isinstance(prompts, list)
        or not prompts
        or not all(
            isinstance(item, Mapping) and set(item) == _PROMPT_BINDING_KEYS for item in prompts
        )
    ):
        raise FinalPredictionError("final prediction prompt bindings are invalid")
    identifiers: list[str] = []
    for prompt in prompts:
        item_id = prompt.get("item_id")
        rendered_sha = prompt.get("rendered_prompt_sha256")
        token_sha = prompt.get("token_sha256")
        prompt_tokens = prompt.get("prompt_tokens")
        if (
            not isinstance(item_id, str)
            or not item_id
            or not isinstance(rendered_sha, str)
            or _SHA256_RE.fullmatch(rendered_sha) is None
            or not isinstance(token_sha, str)
            or _SHA256_RE.fullmatch(token_sha) is None
            or isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or prompt_tokens <= 0
        ):
            raise FinalPredictionError("final prediction prompt binding is invalid")
        identifiers.append(item_id)
    if len(set(identifiers)) != len(identifiers):
        raise FinalPredictionError("final prediction prompt IDs are not unique")
    prompt_sha256 = canonical_sha256(
        [
            {
                "item_id": prompt["item_id"],
                "rendered_prompt_sha256": prompt["rendered_prompt_sha256"],
            }
            for prompt in prompts
        ]
    )
    tokenizer_sha256 = canonical_sha256(
        [
            {"item_id": prompt["item_id"], "token_sha256": prompt["token_sha256"]}
            for prompt in prompts
        ]
    )
    generation = header.get("generation_provenance")
    if (
        header.get("prompt_sha256") != prompt_sha256
        or header.get("tokenizer_sha256") != tokenizer_sha256
        or not isinstance(generation, Mapping)
        or generation.get("rendered_prompts_sha256") != prompt_sha256
        or generation.get("tokenizer_sha256") != tokenizer_sha256
    ):
        raise FinalPredictionError("final prediction prompt/tokenizer aggregate mismatch")


def _validate_prediction_row(
    row: Mapping[str, Any],
    prompt: Mapping[str, Any] | None,
) -> None:
    expected_keys = {
        "item_id",
        "rendered_prompt_sha256",
        "output",
        "prompt_tokens",
        "generated_tokens",
        "latency_seconds",
        "finish_reason",
        "peak_memory_bytes",
    }
    if set(row) != expected_keys or prompt is None:
        raise FinalPredictionError("final prediction row schema is invalid")
    if (
        row.get("item_id") != prompt.get("item_id")
        or row.get("rendered_prompt_sha256") != prompt.get("rendered_prompt_sha256")
        or row.get("prompt_tokens") != prompt.get("prompt_tokens")
        or not isinstance(row.get("output"), str)
    ):
        raise FinalPredictionError("final prediction row prompt binding mismatch")
    try:
        FinalGenerationTelemetry(
            item_id=str(row["item_id"]),
            prompt_tokens=row["prompt_tokens"],
            generated_tokens=row["generated_tokens"],
            latency_seconds=row["latency_seconds"],
            finish_reason=row["finish_reason"],
            peak_memory_bytes=row["peak_memory_bytes"],
        )
    except (TypeError, ValueError) as exc:
        raise FinalPredictionError("final prediction row telemetry is invalid") from exc


def _append_prediction_record(
    root: Path,
    *,
    journal_id: str,
    index: int,
    previous_record_sha256: str,
    row: Mapping[str, Any],
) -> str:
    body: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "prediction_schema_version": _PREDICTION_SCHEMA_VERSION,
        "record_type": _ITEM_TYPE,
        "journal_id": journal_id,
        "index": index,
        "previous_record_sha256": previous_record_sha256,
        "prediction": dict(row),
    }
    record_sha256 = canonical_sha256(body)
    _write_owner_only_json_once(
        root / "items" / f"{index:06d}.json",
        {**body, "record_sha256": record_sha256},
    )
    return record_sha256


def _sealed_manifest(
    run: StudyRun,
    artifact: FrozenFinalArtifact,
    *,
    task: str,
    dataset_name: str,
    dataset_fingerprint: str,
    header: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    record_hashes: Sequence[str],
) -> Mapping[str, Any]:
    record_manifest = [
        {
            "index": index,
            "item_id": str(row["item_id"]),
            "rendered_prompt_sha256": str(row["rendered_prompt_sha256"]),
            "record_sha256": digest,
        }
        for index, (row, digest) in enumerate(zip(rows, record_hashes, strict=True))
    ]
    body: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "prediction_schema_version": _PREDICTION_SCHEMA_VERSION,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "format_id": artifact.format_id,
        "arm": artifact.arm,
        "task": task,
        "artifact": _artifact_mapping(run, artifact),
        "dataset": {
            "name": dataset_name,
            "fingerprint": dataset_fingerprint,
            "item_count": len(rows),
            "item_ids_sha256": canonical_sha256([str(row["item_id"]) for row in rows]),
        },
        "journal_id": header["journal_id"],
        "header_sha256": canonical_sha256(header),
        "record_count": len(rows),
        "records_sha256": canonical_sha256(record_manifest),
        "prediction_fingerprint": fingerprint_predictions(rows, task=task),
        "producer": _PRODUCER,
        "producer_version": _PRODUCER_VERSION,
        "backend_loader": header["backend_loader"],
        "prompt_sha256": header["prompt_sha256"],
        "tokenizer_sha256": header["tokenizer_sha256"],
        "generation_config_sha256": header["generation_config_sha256"],
        "auxiliary_manifest_sha256": header["auxiliary_manifest_sha256"],
        "runtime_provenance": header["runtime_provenance"],
        "runtime_provenance_sha256": header["runtime_provenance_sha256"],
        "generation_provenance": header["generation_provenance"],
        "generation_provenance_sha256": header["generation_provenance_sha256"],
    }
    return {**body, "manifest_sha256": canonical_sha256(body)}


def _artifact_mapping(run: StudyRun, artifact: FrozenFinalArtifact) -> Mapping[str, Any]:
    return {
        "path": artifact.path.relative_to(run.root).as_posix(),
        "sha256": artifact.sha256,
        "size": artifact.size,
    }


def _verify_manifest_artifact(
    value: object,
    artifact: FrozenFinalArtifact,
    run: StudyRun,
) -> None:
    if not isinstance(value, Mapping) or dict(value) != _artifact_mapping(run, artifact):
        raise FinalPredictionError("final prediction artifact binding mismatch")


def _ensure_owner_only_directory(path: Path) -> None:
    if path.is_symlink():
        raise FinalPredictionError("final prediction directory may not be a symlink")
    if not path.exists():
        path.mkdir(parents=True, mode=0o700)
        path.chmod(0o700)
    _require_owner_only_directory(path)


def _require_owner_only_directory(path: Path) -> None:
    try:
        info = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise FinalPredictionError("final prediction directory is unavailable") from exc
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise FinalPredictionError("final prediction directory must be owner-only")


def _read_owner_only_json(path: Path, label: str) -> Mapping[str, Any]:
    _require_owner_only_directory(path.parent)
    _require_owner_only_regular_file(path, label)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FinalPredictionError(f"{label} is unreadable") from exc
    if not isinstance(payload, Mapping):
        raise FinalPredictionError(f"{label} must be a JSON object")
    return payload


def _require_owner_only_regular_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise FinalPredictionError(f"{label} may not be a symlink")
    try:
        info = path.stat(follow_symlinks=False)
    except OSError as exc:
        raise FinalPredictionError(f"{label} is unavailable") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise FinalPredictionError(f"{label} must be an owner-only regular file")


def _ensure_final_prediction_tree(path: Path) -> None:
    chain: list[Path] = []
    cursor = path
    while True:
        chain.append(cursor)
        if cursor.name == "final_predictions":
            break
        parent = cursor.parent
        if parent == cursor:
            raise FinalPredictionError("final prediction path is outside its evidence root")
        cursor = parent
    for directory in reversed(chain):
        _ensure_owner_only_directory(directory)


def _require_final_prediction_tree(path: Path) -> None:
    cursor = path
    while True:
        _require_owner_only_directory(cursor)
        if cursor.name == "final_predictions":
            return
        parent = cursor.parent
        if parent == cursor:
            raise FinalPredictionError("final prediction path is outside its evidence root")
        cursor = parent


def _write_owner_only_json_once(path: Path, payload: Mapping[str, Any]) -> None:
    _ensure_owner_only_directory(path.parent)
    if path.exists() or path.is_symlink():
        raise FinalPredictionError(f"refusing to overwrite immutable evidence: {path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Published evidence is read-only for the owner as an additional guard
        # against accidental in-place mutation. The writer never reopens it;
        # resume appends a new, independently published record instead.
        temporary.chmod(0o400)
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise FinalPredictionError(f"immutable evidence already exists: {path}") from exc
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = [
    "FinalPredictionError",
    "FrozenFinalArtifact",
    "SealedFinalPredictions",
    "final_prediction_manifest_path",
    "load_final_predictions",
    "run_final_predictions",
    "verify_prediction_artifact_provenance",
]
