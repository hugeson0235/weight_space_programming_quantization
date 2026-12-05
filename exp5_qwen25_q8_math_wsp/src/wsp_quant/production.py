"""Production-local model factory and visible-development baseline runner.

This module is the only built-in path from a registered study run to a paid
editor toolbox.  It resolves exact run-owned inputs, opens only the visible
development splits, and binds inference to the same artifact/store that sparse
edits mutate.  Importing the module performs no downloads, model loads, or API
requests.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import importlib.metadata
import importlib.resources
import importlib.util
import inspect
import json
import math
import os
import platform
import re
import stat
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from statistics import fmean
from typing import Any

import yaml

from .artifacts import (
    ARTIFACT_MANIFESTS,
    ArtifactVerificationError,
    resolve_checksum_artifact_path,
    validate_checksum_record_identity,
)
from .config import canonical_json, canonical_sha256, file_sha256, load_model_config
from .data_prep import LMEVAL_IFEVAL_VERSION
from .datasets import Example, fingerprint_examples, read_jsonl, score_synthetic_ifeval
from .evaluation import OutputTelemetry, output_telemetry, summarize_telemetry
from .experiment import RunStage, StudyRun
from .harness import EditorToolbox, ToolQuota, primary_tensor_eligible
from .inference import ChatMessage, GenerationSettings, LocalBackend
from .probes import BalancedProbeRunner, ProbeCase, extract_gsm8k_number, gsm8k_score_function
from .session import EditorFactoryResult


class ProductionSetupError(RuntimeError):
    """A run-owned production input or local runtime is unavailable or unsafe."""


CONDITION_TO_ARTIFACT: Mapping[str, str] = {
    "bf16": "bf16",
    "gguf_q2_k": "gguf_q2_k",
    "gguf_q3_k_m": "gguf_q3_k_m",
    "gguf_q4_k_m": "gguf_q4_k_m",
    "gguf_q5_k_m": "gguf_q5_k_m",
    "gguf_q6_k": "gguf_q6_k",
    "gguf_q8_0": "gguf_q8_0",
    "gguf_fp16": "gguf_fp16",
    "awq_int4": "awq",
    "gptq_int4": "gptq_int4",
    "gptq_int8": "gptq_int8",
}
BASELINE_CONDITIONS = tuple(CONDITION_TO_ARTIFACT)
EDITOR_CONDITIONS = tuple(name for name in BASELINE_CONDITIONS if name != "gguf_fp16")
NATIVE_GATE_CONDITIONS = BASELINE_CONDITIONS
EDITABLE_PACKED_CONDITIONS = tuple(
    name for name in BASELINE_CONDITIONS if name not in {"bf16", "gguf_fp16"}
)
SAFETENSORS_ARTIFACTS = frozenset({"bf16", "awq", "gptq_int4", "gptq_int8"})

_PACKAGE_VERSIONS = {
    "transformers": "4.51.3",
    "autoawq": "0.2.9",
    "auto-gptq": "0.7.1",
    "llama-cpp-python": "0.3.38",
}
_AUXILIARY_FILENAMES = frozenset(
    {
        "added_tokens.json",
        "config.json",
        "generation_config.json",
        "merges.txt",
        "quant_config.json",
        "quantize_config.json",
        "special_tokens_map.json",
        "spiece.model",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
        "vocab.txt",
    }
)
_TOKENIZER_PAYLOADS = frozenset(
    {"tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json", "vocab.txt"}
)
_ARTIFACT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TASK_LIMITS = {"gsm8k": 768, "ifeval": 1280}
_VISIBLE_BASELINE_ITEM_COUNT = 2048
_BASELINE_PROGRESS_INTERVAL = 64
_BASELINE_PROGRESS_SCHEMA_VERSION = 1
_BASELINE_PROGRESS_HEADER_TYPE = "visible_baseline_progress_header"
_BASELINE_PROGRESS_ITEM_TYPE = "visible_baseline_progress_item"
_LLAMA_CPP_RUNTIME_SCHEMA_VERSION = 1
_LLAMA_CPP_BUILD_MANIFEST_ENV = "WSP_LLAMA_CPP_BUILD_MANIFEST"
_LLAMA_CPP_BUILD_MANIFEST_MAX_BYTES = 1024 * 1024
_LLAMA_CPP_NATIVE_LIBRARY_RE = re.compile(
    r"^(?:lib)?(?:llama|mtmd|ggml(?:-[A-Za-z0-9_+-]+)?)"
    r"(?:\.so(?:\.\d+)*|(?:\.\d+)*\.dylib|\.dll)$"
)
_BASELINE_ITEM_KEYS = frozenset(
    {
        "item_id",
        "task",
        "correct",
        "output",
        "prompt_tokens",
        "generated_tokens",
        "latency_seconds",
        "finish_reason",
        "peak_memory_bytes",
        "telemetry",
    }
)
_GGUF_LOADER_SETTINGS = {
    "n_ctx": 8192,
    "n_gpu_layers": -1,
    "n_threads": 16,
    "n_threads_batch": 16,
}
_AUTO_GPTQ_TORCH_FORWARD_SHA256 = "4d860830f20b3fd7799a17632c5a7e7125cc1bb94d991aa911b4ec40359596fb"


@dataclasses.dataclass(frozen=True, slots=True)
class VerifiedArtifact:
    condition: str
    artifact_id: str
    path: Path
    sha256: str
    size: int


@dataclasses.dataclass(frozen=True, slots=True)
class AuxiliarySpec:
    artifact_id: str
    directory: Path
    files: Mapping[str, str]
    manifest_sha256: str


@dataclasses.dataclass(frozen=True, slots=True)
class VisibleProbeData:
    gsm8k: tuple[ProbeCase, ...]
    ifeval: tuple[ProbeCase, ...]
    dataset_fingerprints: Mapping[str, str]
    prompt_protocol_sha256: str

    @property
    def cases(self) -> tuple[ProbeCase, ...]:
        return self.gsm8k + self.ifeval


@dataclasses.dataclass(frozen=True, slots=True)
class _StaticArtifactStore:
    current_path: Path
    current_version_token: str


def production_toolbox_factory(
    *,
    run: StudyRun,
    phase: str,
    condition: str,
    replicate: int,
) -> EditorFactoryResult:
    """Build the exact production toolbox consumed by ``wspq run-editor``."""

    return _production_toolbox_factory(
        run=run,
        phase=phase,
        condition=condition,
        replicate=replicate,
        packed_work_directory=None,
    )


def production_checkpoint_evaluation_toolbox_factory(
    *,
    run: StudyRun,
    phase: str,
    condition: str,
    replicate: int,
) -> EditorFactoryResult:
    """Build a checkpoint evaluator without reusing paid-session packed work files.

    Packed checkpoint restore uses deterministic version filenames.  Restoring into
    ``editor_work/<session>`` would therefore collide with the immutable files left
    by the paid session.  Give each standalone evaluation a fresh owner-only
    workspace and arrange for it to be removed only after its backend is closed.
    The paid-session workspace and published checkpoint/evaluation evidence are
    outside this temporary directory and remain untouched.
    """

    if condition == "bf16":
        return production_toolbox_factory(
            run=run,
            phase=phase,
            condition=condition,
            replicate=replicate,
        )

    root = run.root / "checkpoint_evaluation_work"
    _ensure_owner_only_directory(root)
    temporary = tempfile.TemporaryDirectory(prefix="checkpoint-", dir=root)
    work_directory = Path(temporary.name)
    try:
        _ensure_owner_only_directory(work_directory)
        result = _production_toolbox_factory(
            run=run,
            phase=phase,
            condition=condition,
            replicate=replicate,
            packed_work_directory=work_directory,
        )
    except Exception:
        temporary.cleanup()
        raise
    return dataclasses.replace(result, cleanup=temporary.cleanup)


def _production_toolbox_factory(
    *,
    run: StudyRun,
    phase: str,
    condition: str,
    replicate: int,
    packed_work_directory: Path | None,
) -> EditorFactoryResult:
    """Shared production builder with an optional isolated packed workspace."""

    if condition not in EDITOR_CONDITIONS:
        raise ProductionSetupError(f"Condition has no paid-editor toolbox: {condition}")
    plans = [
        item
        for item in run.session_plan(phase)
        if item.condition == condition and item.replicate == replicate
    ]
    if len(plans) != 1:
        raise ProductionSetupError("Requested editor path is not preregistered")
    plan = plans[0]
    if packed_work_directory is not None:
        try:
            packed_work_directory.resolve(strict=True).relative_to(run.root)
        except (OSError, ValueError) as exc:
            raise ProductionSetupError(
                "Checkpoint evaluation workspace must be an existing run-owned directory"
            ) from exc
        _ensure_owner_only_directory(packed_work_directory)
        if any(packed_work_directory.iterdir()):
            raise ProductionSetupError("Checkpoint evaluation workspace must start empty")
    _assert_run_integrity(run)
    artifact = verified_artifact(run, condition)
    if condition != "bf16":
        gate = load_native_gate_record(run, condition)
        if gate["gate"]["status"] != "pass":
            raise ProductionSetupError(
                f"Condition {condition} is baseline-only: native editability gate "
                f"status={gate['gate']['status']}"
            )
    visible = load_visible_probe_data(run)
    model_config = load_model_config(run.root / "preregistration" / "models.yaml")
    _preflight_runtime(condition)

    backend: LocalBackend | None = None
    try:
        if condition == "bf16":
            backend, _auxiliary = _canonical_safetensors_backend(run, artifact)
            from .torch_store import TorchModelTensorStore

            store = TorchModelTensorStore(
                backend.model,  # type: ignore[attr-defined]
                source_artifact_path=str(artifact.path),
            )
            probes = BalancedProbeRunner(
                backend,
                visible.gsm8k,
                visible.ifeval,
                task_max_new_tokens=_TASK_LIMITS,
            )
        elif condition.startswith("gguf_"):
            from .formats.ggml_native import GGMLBridge, GGUFNativeTensorStore
            from .versioned_probes import CanonicalGGUFBackendLoader

            store = GGUFNativeTensorStore(
                artifact.path,
                GGMLBridge(_default_ggml_bridge_path()),
                packed_work_directory or _editor_work_directory(run, plan.session_id),
                artifact_id=artifact.artifact_id,
            )
            loader = CanonicalGGUFBackendLoader(**_GGUF_LOADER_SETTINGS)
            probes = _packed_probe_runner(store, loader, visible)
            backend = probes.backend
        else:
            auxiliary = load_auxiliary_spec(run, artifact.artifact_id)
            work_directory = packed_work_directory or _editor_work_directory(run, plan.session_id)
            raw_quantization = model_config[condition].get("quantization")
            if not isinstance(raw_quantization, Mapping):
                raise ProductionSetupError(f"Missing pinned quantization config: {condition}")
            quantization_config = auxiliary.directory / "config.json"
            if condition == "awq_int4":
                from .formats.safetensors_native_store import AWQNativeTensorStore

                store = AWQNativeTensorStore(
                    artifact.path,
                    work_directory,
                    quant_config=quantization_config,
                )
            else:
                from .formats.safetensors_native_store import GPTQNativeTensorStore

                store = GPTQNativeTensorStore(
                    artifact.path,
                    work_directory,
                    quant_config=quantization_config,
                    bits=int(raw_quantization["bits"]),
                )
            loader = _canonical_safetensors_loader(run, auxiliary, dtype="auto")
            probes = _packed_probe_runner(store, loader, visible)
            backend = probes.backend

        descriptors = tuple(store.descriptors())
        eligible_weights = sum(
            descriptor.size
            for descriptor in descriptors
            if descriptor.editable and primary_tensor_eligible(descriptor.name)
        )
        if eligible_weights <= 0:
            raise ProductionSetupError("Production store exposes no eligible projection weights")
        editor = run.config.editor
        quota = ToolQuota(
            max_probe_rounds=plan.rounds,
            max_sequences_per_round=editor.max_sequences_per_round,
            total_sequence_multiplier=editor.total_sequence_multiplier,
            max_analysis_calls=editor.tensor_analysis_call_cap,
            max_commits=editor.edit_commit_cap,
            max_logical_edit_fraction=editor.logical_edit_fraction_cap,
            strict_analysis_fraction=editor.strict_analysis_fraction,
            max_sparse_entries_per_call=editor.sparse_entries_per_call_cap,
            require_balanced_probe_pairs=True,
        )
        toolbox = EditorToolbox(
            store,
            probes,
            quota,
            total_non_embedding_weights=eligible_weights,
        )
        baseline_metrics = load_visible_baseline_metrics(
            run,
            condition,
            artifact.sha256,
            visible=visible,
        )
        return EditorFactoryResult(
            toolbox=toolbox,
            quantization=_quantization_metadata(
                condition,
                model_config[condition],
                artifact,
                auxiliary=(
                    None
                    if condition.startswith("gguf_")
                    else load_auxiliary_spec(run, artifact.artifact_id)
                ),
            ),
            baseline_metrics=baseline_metrics,
        )
    except Exception:
        if backend is not None:
            close = getattr(backend, "close", None)
            if callable(close):
                close()
        raise


def run_visible_baselines(
    run: StudyRun,
    *,
    conditions: Sequence[str] | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Generate resumable, write-once visible baselines with one live model at a time."""

    _assert_run_integrity(run)
    if run.stage is not RunStage.ARTIFACTS_VERIFIED:
        raise ProductionSetupError(
            "Visible baselines require the artifacts_verified stage and sealed final locks"
        )
    selected = tuple(conditions or BASELINE_CONDITIONS)
    if not selected or len(set(selected)) != len(selected):
        raise ProductionSetupError("Baseline conditions must be nonempty and unique")
    unknown = sorted(set(selected).difference(BASELINE_CONDITIONS))
    if unknown:
        raise ProductionSetupError(f"Unknown baseline conditions: {', '.join(unknown)}")
    ordered = tuple(name for name in BASELINE_CONDITIONS if name in selected)
    visible = load_visible_probe_data(run)
    if len(visible.cases) != _VISIBLE_BASELINE_ITEM_COUNT:
        raise ProductionSetupError(
            "Visible baseline workload must contain exactly 2,048 registered items"
        )

    # Resolve every dependency before loading a model or publishing a partial
    # result. GPTQ therefore fails immediately on an unresolved local runtime.
    artifacts = {name: verified_artifact(run, name) for name in ordered}
    auxiliaries = {
        name: load_auxiliary_spec(run, artifacts[name].artifact_id)
        for name in ordered
        if artifacts[name].artifact_id in SAFETENSORS_ARTIFACTS
    }
    for name in ordered:
        _preflight_runtime(name)

    baseline_root = run.root / "baselines"
    baseline_root.mkdir(parents=True, exist_ok=True)
    progress_root = run.root / "baseline_progress"
    existing: dict[str, Mapping[str, Any]] = {}
    for name in ordered:
        path = baseline_root / f"{name}.json"
        if path.exists() or path.is_symlink():
            existing[name] = _load_existing_baseline(
                path,
                name,
                artifacts[name].sha256,
                run=run,
                visible=visible,
            )

    reference_tokenizer = None
    bf16_path = baseline_root / "bf16.json"
    if "bf16" in existing:
        reference_tokenizer = _baseline_tokenizer_sha(existing["bf16"])
    elif "bf16" not in ordered and bf16_path.is_file() and not bf16_path.is_symlink():
        payload = _load_existing_baseline(
            bf16_path,
            "bf16",
            ARTIFACT_MANIFESTS["bf16"].files[0].expected_sha256 or "",
            run=run,
            visible=visible,
        )
        reference_tokenizer = _baseline_tokenizer_sha(payload)
    elif "bf16" not in ordered:
        raise ProductionSetupError(
            "Generate the BF16 visible baseline before a condition-only parity run"
        )

    results: list[Mapping[str, Any]] = []
    for condition in ordered:
        if condition in existing:
            payload = existing[condition]
            if condition != "bf16" and reference_tokenizer is not None:
                if _baseline_tokenizer_sha(payload) != reference_tokenizer:
                    raise ProductionSetupError(
                        f"Existing tokenizer parity evidence differs for {condition}"
                    )
            results.append(payload)
            continue

        backend: LocalBackend | None = None
        try:
            _ensure_owner_only_directory(progress_root)
            backend, auxiliary_sha = _build_baseline_backend(
                run,
                condition,
                artifacts[condition],
                auxiliaries.get(condition),
            )
            tokenizer_sha = _tokenizer_fingerprint(backend, visible.cases)
            if condition == "bf16":
                reference_tokenizer = tokenizer_sha
            elif reference_tokenizer is None or tokenizer_sha != reference_tokenizer:
                raise ProductionSetupError(f"Tokenizer/chat-template parity failed for {condition}")
            payload = _evaluate_visible_baseline(
                run,
                condition,
                artifacts[condition],
                backend,
                visible,
                tokenizer_sha256=tokenizer_sha,
                auxiliary_manifest_sha256=auxiliary_sha,
                progress_directory=progress_root / condition,
            )
            items = payload.get("items")
            if not isinstance(items, list) or len(items) != _VISIBLE_BASELINE_ITEM_COUNT:
                raise ProductionSetupError(
                    f"Refusing to publish incomplete visible baseline: {condition}"
                )
            _write_json_once(baseline_root / f"{condition}.json", payload)
            results.append(payload)
        finally:
            if backend is not None:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:  # pragma: no cover - required by model extras
                pass
    return tuple(results)


def run_native_editability_gates(
    run: StudyRun,
    *,
    conditions: Sequence[str] | None = None,
) -> tuple[Mapping[str, Any], ...]:
    """Execute and seal exact source-specific native no-op gates sequentially."""

    _assert_run_integrity(run)
    if run.stage is not RunStage.ARTIFACTS_VERIFIED:
        raise ProductionSetupError(
            "Native editability gates must run at the artifacts_verified stage"
        )
    selected = tuple(conditions or NATIVE_GATE_CONDITIONS)
    if not selected or len(set(selected)) != len(selected):
        raise ProductionSetupError("Native-gate conditions must be nonempty and unique")
    unknown = sorted(set(selected).difference(NATIVE_GATE_CONDITIONS))
    if unknown:
        raise ProductionSetupError(f"Unknown native-gate conditions: {', '.join(unknown)}")
    ordered = tuple(name for name in NATIVE_GATE_CONDITIONS if name in selected)
    artifacts = {condition: verified_artifact(run, condition) for condition in ordered}
    model_config = load_model_config(run.root / "preregistration" / "models.yaml")
    root = run.root / "native_editability_gates"
    if root.is_symlink():
        raise ProductionSetupError("Native-gate evidence directory may not be a symlink")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.chmod(0o700)

    records: list[Mapping[str, Any]] = []
    for condition in ordered:
        destination = root / f"{condition}.json"
        if destination.exists() or destination.is_symlink():
            records.append(load_native_gate_record(run, condition))
            continue
        record = _evaluate_native_gate(
            run,
            condition,
            artifacts[condition],
            model_config[condition],
        )
        _write_owner_only_json_once(destination, record)
        records.append(load_native_gate_record(run, condition))
    return tuple(records)


def load_native_gate_record(run: StudyRun, condition: str) -> Mapping[str, Any]:
    """Load one canonical, owner-only gate record and reverify its artifact binding."""

    if condition not in NATIVE_GATE_CONDITIONS:
        raise ProductionSetupError(f"Unknown native-gate condition: {condition}")
    path = run.root / "native_editability_gates" / f"{condition}.json"
    payload = _load_json_object(path, f"{condition} native editability gate")
    if stat.S_IMODE(path.stat().st_mode) & 0o077:
        raise ProductionSetupError(f"Native-gate record is not owner-only: {condition}")
    expected_keys = {
        "schema_version",
        "study_id",
        "config_fingerprint",
        "condition",
        "artifact",
        "gate",
        "provenance",
        "diagnostics",
        "evidence",
        "record_id",
    }
    if set(payload) != expected_keys:
        raise ProductionSetupError(f"Native-gate record schema is invalid: {condition}")
    body = {key: value for key, value in payload.items() if key != "record_id"}
    if (
        payload.get("schema_version") != 1
        or payload.get("study_id") != run.config.study_id
        or payload.get("config_fingerprint") != run.config.fingerprint
        or payload.get("condition") != condition
        or payload.get("record_id") != canonical_sha256(body)
    ):
        raise ProductionSetupError(f"Native-gate record identity is invalid: {condition}")
    artifact = verified_artifact(run, condition)
    if payload.get("artifact") != _native_gate_artifact(run, artifact):
        raise ProductionSetupError(f"Native-gate artifact binding is invalid: {condition}")
    gate = payload.get("gate")
    provenance = payload.get("provenance")
    diagnostics = payload.get("diagnostics")
    evidence = payload.get("evidence")
    if (
        not isinstance(gate, Mapping)
        or set(gate)
        != {
            "name",
            "status",
            "native_layout_verified",
            "noop_gate_verified",
            "editor_eligible",
        }
        or gate.get("name") != "source-specific-native-editability/v1"
        or gate.get("status") not in {"pass", "fail", "error", "not_applicable"}
        or not isinstance(provenance, Mapping)
        or not isinstance(diagnostics, Mapping)
        or set(diagnostics) != {"stage", "error_type", "message"}
        or not isinstance(evidence, Mapping)
        or set(evidence)
        != {
            "source_sha256_before",
            "source_sha256_after",
            "source_size_before",
            "source_size_after",
            "source_unchanged",
            "noop_verification",
            "codec_audit",
            "editable_tensor_count",
            "editable_logical_weights",
        }
    ):
        raise ProductionSetupError(f"Native-gate record content is invalid: {condition}")
    status = str(gate["status"])
    expected_pass = status == "pass"
    if (
        gate.get("editor_eligible") is not expected_pass
        or (gate.get("native_layout_verified") is True) is not expected_pass
        or (gate.get("noop_gate_verified") is True) is not expected_pass
        or evidence.get("source_sha256_before") != artifact.sha256
        or evidence.get("source_sha256_after") != artifact.sha256
        or evidence.get("source_size_before") != artifact.size
        or evidence.get("source_size_after") != artifact.size
        or evidence.get("source_unchanged") is not True
    ):
        raise ProductionSetupError(f"Native-gate outcome is inconsistent: {condition}")
    if expected_pass:
        verification = evidence.get("noop_verification")
        if (
            not isinstance(verification, Mapping)
            or verification.get("source_sha256") != artifact.sha256
            or verification.get("roundtrip_sha256") != artifact.sha256
            or verification.get("bit_identical") is not True
            or not isinstance(evidence.get("codec_audit"), Mapping)
            or not isinstance(evidence.get("editable_tensor_count"), int)
            or int(evidence["editable_tensor_count"]) <= 0
            or not isinstance(evidence.get("editable_logical_weights"), int)
            or int(evidence["editable_logical_weights"]) <= 0
        ):
            raise ProductionSetupError(f"Passing native-gate evidence is incomplete: {condition}")
    elif status == "not_applicable":
        if condition not in {"bf16", "gguf_fp16"}:
            raise ProductionSetupError("Only float controls may be native-gate not_applicable")
    elif condition not in EDITABLE_PACKED_CONDITIONS:
        raise ProductionSetupError("A float control may not have a failed native gate")
    return payload


def _evaluate_native_gate(
    run: StudyRun,
    condition: str,
    artifact: VerifiedArtifact,
    model: Mapping[str, Any],
) -> Mapping[str, Any]:
    artifact_record = _native_gate_artifact(run, artifact)
    before_size = artifact.path.stat().st_size
    before_sha = file_sha256(artifact.path)
    provenance: dict[str, Any] = {
        "store_type": None,
        "codec_type": None,
        "codec_id": None,
        "quantization": _native_gate_quantization_provenance(run, artifact, model),
        "bridge": None,
        "runtime": _native_gate_runtime(),
    }
    diagnostics: dict[str, Any] = {
        "stage": "not_applicable",
        "error_type": None,
        "message": None,
    }
    verification: Mapping[str, Any] | None = None
    codec_audit: Mapping[str, Any] | None = None
    editable_tensor_count: int | None = None
    editable_logical_weights: int | None = None
    status = "not_applicable"
    codec: Any | None = None

    if condition in EDITABLE_PACKED_CONDITIONS:
        diagnostics["stage"] = "codec_initialization"
        try:
            codec, adapter, store_type, bridge = _native_gate_codec(
                run,
                condition,
                artifact,
            )
            provenance.update(
                {
                    "store_type": store_type,
                    "codec_type": type(codec).__name__,
                    "codec_id": codec.codec_id,
                    "bridge": bridge,
                }
            )
            diagnostics["stage"] = "native_noop_roundtrip"
            verified = adapter.verify_noop_roundtrip(artifact.path)
            verification_body = verified.to_dict()
            verification_body["source_path"] = artifact_record["path"]
            verification = verification_body
            diagnostics["stage"] = "editable_layout_inventory"
            layouts = _native_editable_layouts(condition, codec, artifact.path)
            editable_tensor_count = len(layouts)
            editable_logical_weights = sum(_native_layout_size(item) for item in layouts)
            if editable_tensor_count <= 0 or editable_logical_weights <= 0:
                from .formats.base import SafetyGateError

                raise SafetyGateError("native codec exposes no editable projection weights")
            status = "pass"
            diagnostics["stage"] = "complete"
        except Exception as exc:
            from .formats.base import OptionalDependencyError, PackedFormatError

            status = (
                "fail"
                if isinstance(exc, PackedFormatError)
                and not isinstance(exc, OptionalDependencyError)
                else "error"
            )
            diagnostics["error_type"] = f"{type(exc).__module__}.{type(exc).__qualname__}"
            diagnostics["message"] = str(exc)
        finally:
            if codec is not None:
                audit = codec.audit_metadata()
                codec_audit = dict(audit) if isinstance(audit, Mapping) else None
    else:
        diagnostics["message"] = (
            "live BF16 tensors do not use a packed native codec"
            if condition == "bf16"
            else "GGUF FP16 is an engine-matched baseline control, not an editable quantization"
        )

    after_size = artifact.path.stat().st_size
    after_sha = file_sha256(artifact.path)
    source_unchanged = before_size == after_size and before_sha == after_sha == artifact.sha256
    if not source_unchanged:
        status = "fail"
        diagnostics.update(
            {
                "stage": "source_immutability_check",
                "error_type": "wsp_quant.production.SourceMutation",
                "message": "native gate changed the exact source artifact",
            }
        )
    passed = status == "pass"
    body: dict[str, Any] = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "condition": condition,
        "artifact": artifact_record,
        "gate": {
            "name": "source-specific-native-editability/v1",
            "status": status,
            "native_layout_verified": passed if status in {"pass", "fail"} else None,
            "noop_gate_verified": passed if status in {"pass", "fail"} else None,
            "editor_eligible": passed,
        },
        "provenance": provenance,
        "diagnostics": diagnostics,
        "evidence": {
            "source_sha256_before": before_sha,
            "source_sha256_after": after_sha,
            "source_size_before": before_size,
            "source_size_after": after_size,
            "source_unchanged": source_unchanged,
            "noop_verification": verification,
            "codec_audit": codec_audit,
            "editable_tensor_count": editable_tensor_count,
            "editable_logical_weights": editable_logical_weights,
        },
    }
    return {**body, "record_id": canonical_sha256(body)}


def _native_gate_codec(
    run: StudyRun,
    condition: str,
    artifact: VerifiedArtifact,
) -> tuple[Any, Any, str, Mapping[str, Any] | None]:
    if condition.startswith("gguf_"):
        from .formats.ggml_native import GGMLBridge, GGUFNativeCodec
        from .formats.gguf import GGUFAdapter

        bridge = GGMLBridge(_default_ggml_bridge_path())
        codec = GGUFNativeCodec(bridge)
        return codec, GGUFAdapter(codec), "GGUFNativeTensorStore", bridge.metadata()
    if condition == "awq_int4":
        from .formats.awq_native import AWQNativeCodec
        from .formats.safetensors_quant import AWQAdapter

        auxiliary = load_auxiliary_spec(run, artifact.artifact_id)
        codec = AWQNativeCodec(auxiliary.directory / "config.json")
        return codec, AWQAdapter(codec), "AWQNativeTensorStore", None
    if condition in {"gptq_int4", "gptq_int8"}:
        from .formats.gptq_native import GPTQNativeCodec
        from .formats.safetensors_quant import GPTQAdapter

        bits = 4 if condition == "gptq_int4" else 8
        auxiliary = load_auxiliary_spec(run, artifact.artifact_id)
        codec = GPTQNativeCodec(auxiliary.directory / "config.json", bits=bits)
        return codec, GPTQAdapter(codec), "GPTQNativeTensorStore", None
    raise ProductionSetupError(f"Condition has no native packed codec: {condition}")


def _native_gate_quantization_provenance(
    run: StudyRun,
    artifact: VerifiedArtifact,
    model: Mapping[str, Any],
) -> Mapping[str, Any] | str:
    raw = model.get("quantization")
    preregistered: Mapping[str, Any] | str = (
        dict(raw)
        if isinstance(raw, Mapping)
        else ARTIFACT_MANIFESTS[artifact.artifact_id].quantization
    )
    if artifact.artifact_id not in {"awq", "gptq_int4", "gptq_int8"}:
        return preregistered
    auxiliary = load_auxiliary_spec(run, artifact.artifact_id)
    return {
        "preregistered": preregistered,
        "config_path": (auxiliary.directory / "config.json").relative_to(run.root).as_posix(),
        "config_sha256": auxiliary.files["config.json"],
        "auxiliary_manifest_sha256": auxiliary.manifest_sha256,
    }


def _native_editable_layouts(condition: str, codec: Any, source: Path) -> tuple[Any, ...]:
    if condition.startswith("gguf_"):
        return tuple(codec.tensor_layouts(source, editable_only=True))
    return tuple(codec.logical_tensor_layouts(source))


def _native_layout_size(layout: Any) -> int:
    size = getattr(layout, "n_elements", None)
    if size is None:
        shape = getattr(layout, "shape", ())
        result = 1
        for dimension in shape:
            result *= int(dimension)
        size = result
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ProductionSetupError("Native editable layout has an invalid logical size")
    return size


def _native_gate_artifact(run: StudyRun, artifact: VerifiedArtifact) -> Mapping[str, Any]:
    manifest = ARTIFACT_MANIFESTS[artifact.artifact_id]
    primary = manifest.files[0]
    return {
        "artifact_id": artifact.artifact_id,
        "repo_id": manifest.repo_id,
        "revision": manifest.revision,
        "filename": primary.filename,
        "path": artifact.path.relative_to(run.root).as_posix(),
        "size": artifact.size,
        "sha256": artifact.sha256,
    }


def _native_gate_runtime() -> Mapping[str, Any]:
    packages: dict[str, str] = {}
    for package in ("numpy", "gguf", "safetensors", "llama-cpp-python"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"python": sys.version.split()[0], "packages": packages}


def _default_ggml_bridge_path() -> Path:
    configured = os.environ.get("GGML_WSP_BRIDGE")
    if configured:
        return Path(configured).expanduser().resolve()
    commit = "f5e6915c28f10330885fcb9243a93ae98d3115ab"
    candidate = (
        Path(__file__).resolve().parents[2]
        / "build"
        / f"ggml-wsp-{commit}"
        / "libggml_wsp_bridge.so"
    )
    if not candidate.is_file():
        raise ProductionSetupError(
            "Pinned GGML bridge is unavailable; set GGML_WSP_BRIDGE to its exact local build"
        )
    return candidate


def verified_artifact(run: StudyRun, condition: str) -> VerifiedArtifact:
    """Resolve and independently reverify one checksum-registered model payload."""

    try:
        artifact_id = CONDITION_TO_ARTIFACT[condition]
        manifest = ARTIFACT_MANIFESTS[artifact_id]
    except KeyError as exc:
        raise ProductionSetupError(f"Unknown model condition: {condition}") from exc
    if manifest.artifact_id != artifact_id or not _ARTIFACT_ID_RE.fullmatch(artifact_id):
        raise ProductionSetupError(f"Artifact manifest identity is invalid: {artifact_id}")
    if len(manifest.files) != 1:
        raise ProductionSetupError(f"Expected one primary payload for {artifact_id}")
    record_path = run.root / "artifacts" / "checksums.json"
    payload = _load_json_object(record_path, "artifact checksum record")
    records = payload.get("records")
    if (
        set(payload) != {"schema_version", "records"}
        or payload.get("schema_version") != 1
        or not isinstance(records, list)
        or not all(isinstance(record, Mapping) for record in records)
    ):
        raise ProductionSetupError("Artifact checksum record schema is invalid")
    expected_file = manifest.files[0]
    matches = [
        record
        for record in records
        if isinstance(record, Mapping)
        and record.get("artifact_id") == artifact_id
        and record.get("filename") == expected_file.filename
    ]
    if len(matches) != 1:
        raise ProductionSetupError(f"Expected one verified checksum row for {artifact_id}")
    record = matches[0]
    expected_sha = expected_file.expected_sha256
    if expected_sha is None:
        raise ProductionSetupError(f"Pinned artifact lacks a SHA-256: {artifact_id}")
    try:
        raw_path = validate_checksum_record_identity(record, manifest, expected_file)
    except ArtifactVerificationError as exc:
        raise ProductionSetupError(f"Verified artifact identity mismatch: {artifact_id}") from exc

    try:
        path = resolve_checksum_artifact_path(
            run.root,
            raw_path,
            artifact_id=artifact_id,
            filename=expected_file.filename,
        )
    except ArtifactVerificationError as exc:
        raise ProductionSetupError(f"{artifact_id} artifact path is invalid: {exc}") from exc
    if path.stat().st_size != expected_file.expected_size or file_sha256(path) != expected_sha:
        raise ProductionSetupError(f"Verified artifact identity mismatch: {artifact_id}")
    return VerifiedArtifact(condition, artifact_id, path, expected_sha, expected_file.expected_size)


def write_auxiliary_manifest(run: StudyRun, artifact_id: str) -> Path:
    """Hash the safe tokenizer/config subset downloaded beside one weight file."""

    if artifact_id not in SAFETENSORS_ARTIFACTS:
        raise ProductionSetupError("Auxiliary manifests apply only to safetensors artifacts")
    _assert_run_integrity(run)
    condition = "awq_int4" if artifact_id == "awq" else artifact_id
    verified_artifact(run, condition)
    manifest = ARTIFACT_MANIFESTS[artifact_id]
    directory = run.root / "artifacts" / artifact_id
    try:
        resolved = directory.resolve(strict=True)
        resolved.relative_to(run.root)
    except (OSError, ValueError) as exc:
        raise ProductionSetupError(f"Missing run-owned auxiliary directory: {directory}") from exc
    if resolved != directory or not resolved.is_dir():
        raise ProductionSetupError("Auxiliary directory may not be a symlink")

    files: dict[str, str] = {}
    for path in sorted(resolved.iterdir()):
        if path.name not in _AUXILIARY_FILENAMES:
            continue
        if path.is_symlink() or not path.is_file():
            raise ProductionSetupError(f"Auxiliary input must be a regular file: {path}")
        files[path.name] = file_sha256(path)
    _validate_auxiliary_names(files)
    destination = run.root / "artifacts" / artifact_id / "auxiliary-manifest.json"
    payload = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "artifact_id": artifact_id,
        "repo_id": manifest.repo_id,
        "revision": manifest.revision,
        "directory": ".",
        "files": files,
    }
    _write_json_once(destination, payload)
    return destination


def load_auxiliary_spec(run: StudyRun, artifact_id: str) -> AuxiliarySpec:
    if artifact_id not in SAFETENSORS_ARTIFACTS:
        raise ProductionSetupError(f"Artifact does not use safetensors auxiliaries: {artifact_id}")
    manifest = ARTIFACT_MANIFESTS[artifact_id]
    path = run.root / "artifacts" / artifact_id / "auxiliary-manifest.json"
    payload = _load_json_object(path, f"{artifact_id} auxiliary manifest")
    if (
        payload.get("schema_version") != 1
        or payload.get("study_id") != run.config.study_id
        or payload.get("config_fingerprint") != run.config.fingerprint
        or payload.get("artifact_id") != artifact_id
        or payload.get("repo_id") != manifest.repo_id
        or payload.get("revision") != manifest.revision
        or payload.get("directory") != "."
    ):
        raise ProductionSetupError(f"Auxiliary manifest provenance mismatch: {artifact_id}")
    files = payload.get("files")
    if not isinstance(files, Mapping) or not all(
        isinstance(name, str) and isinstance(digest, str) for name, digest in files.items()
    ):
        raise ProductionSetupError(f"Auxiliary manifest file map is invalid: {artifact_id}")
    normalized = {str(name): str(digest) for name, digest in files.items()}
    _validate_auxiliary_names(normalized)
    raw_directory = path.parent
    directory = raw_directory.resolve()
    try:
        directory.relative_to(run.root)
    except ValueError as exc:
        raise ProductionSetupError("Auxiliary directory escapes the study run") from exc
    if raw_directory.is_symlink() or directory != raw_directory or not directory.is_dir():
        raise ProductionSetupError(f"Auxiliary directory is unavailable: {artifact_id}")
    for relative, expected in normalized.items():
        source = directory / relative
        if source.is_symlink() or not source.is_file() or file_sha256(source) != expected:
            raise ProductionSetupError(f"Auxiliary file hash mismatch: {artifact_id}/{relative}")
    return AuxiliarySpec(artifact_id, directory, normalized, file_sha256(path))


def load_visible_probe_data(run: StudyRun) -> VisibleProbeData:
    """Load only registered visible development files; never resolve hidden/final paths."""

    if run.state.get("final_opened") is not False:
        raise ProductionSetupError("Visible development loading requires sealed final data")
    state_record = run.state.get("dataset_manifest")
    if not isinstance(state_record, Mapping) or not isinstance(state_record.get("path"), str):
        raise ProductionSetupError("The run has no registered dataset manifest")
    manifest_path = _owned_regular_file(
        run.root,
        str(run.root / str(state_record["path"])),
        "registered dataset manifest",
    )
    if state_record.get("sha256") != file_sha256(manifest_path):
        raise ProductionSetupError("Registered dataset manifest was modified")
    manifest = _load_json_object(manifest_path, "registered dataset manifest")
    sources = manifest.get("sources")
    expected_sources = {
        "gsm8k": run.config.raw["data"]["gsm8k"],
        "ifeval": run.config.raw["data"]["ifeval_final"],
    }
    if not isinstance(sources, Mapping) or any(
        not isinstance(sources.get(name), Mapping)
        or any(sources[name].get(key) != expected[key] for key in ("repo_id", "revision"))
        for name, expected in expected_sources.items()
    ):
        raise ProductionSetupError("Registered dataset source pins do not match the study")
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ProductionSetupError("Registered dataset manifest lacks file records")
    examples: dict[str, list[Example]] = {}
    fingerprints: dict[str, str] = {}
    for key, task in (
        ("gsm8k_visible", "gsm8k"),
        ("ifeval_synthetic_visible", "ifeval"),
    ):
        record = files.get(key)
        if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
            raise ProductionSetupError(f"Registered dataset manifest lacks {key}")
        path = _owned_regular_file(
            run.root,
            str(manifest_path.parent / str(record["path"])),
            key,
        )
        loaded = read_jsonl(path)
        observed = fingerprint_examples(key, "visible", loaded)
        if (
            observed.count != 1024
            or record.get("split") != "visible"
            or record.get("count") != observed.count
            or record.get("sha256") != observed.sha256
            or record.get("id_sha256") != observed.id_sha256
        ):
            raise ProductionSetupError(f"Visible dataset fingerprint mismatch: {key}")
        examples[task] = loaded
        fingerprints[task] = observed.sha256

    demonstrations, protocol_sha = load_gsm8k_prompt_protocol()
    gsm_cases = tuple(_gsm8k_probe_case(item, demonstrations) for item in examples["gsm8k"])
    ifeval_cases = tuple(_ifeval_probe_case(item) for item in examples["ifeval"])
    return VisibleProbeData(gsm_cases, ifeval_cases, fingerprints, protocol_sha)


def load_visible_baseline_metrics(
    run: StudyRun,
    condition: str,
    artifact_sha256: str,
    *,
    visible: VisibleProbeData | None = None,
) -> dict[str, float]:
    registered = visible or load_visible_probe_data(run)
    payload = _load_existing_baseline(
        run.root / "baselines" / f"{condition}.json",
        condition,
        artifact_sha256,
        run=run,
        visible=registered,
    )
    metrics = payload["metrics"]
    assert isinstance(metrics, Mapping)
    return {task: float(metrics[task]) for task in ("gsm8k", "ifeval")}


def _assert_run_integrity(run: StudyRun) -> None:
    if not isinstance(run, StudyRun):
        raise TypeError("production operations require a StudyRun")
    run.assert_preregistration_integrity()
    run.verify_event_chain()
    # Attempt archives are custom event-bound evidence.  Revalidate their
    # manifests and every archived byte before any later production operation.
    from .editor_attempt_archive import validate_editor_attempt_archives

    validate_editor_attempt_archives(run)


def load_gsm8k_prompt_protocol() -> tuple[tuple[tuple[str, str], ...], str]:
    """Return the exact pinned lm-eval GSM8K CoT demonstrations and YAML hash."""

    if importlib.util.find_spec("lm_eval") is None:
        raise ProductionSetupError("Exact GSM8K prompts require lm-eval==0.4.9")
    try:
        version = importlib.metadata.version("lm_eval")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ProductionSetupError("lm-eval package metadata is unavailable") from exc
    if version != LMEVAL_IFEVAL_VERSION:
        raise ProductionSetupError(
            f"Exact GSM8K prompts require lm-eval=={LMEVAL_IFEVAL_VERSION}; found {version}"
        )
    resource = importlib.resources.files("lm_eval.tasks.gsm8k").joinpath("gsm8k-cot.yaml")
    try:
        raw = resource.read_text(encoding="utf-8")
        payload = yaml.safe_load(raw)
        samples = payload["fewshot_config"]["samples"]
        demos = tuple((str(item["question"]), str(item["target"])) for item in samples)
    except (KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        raise ProductionSetupError("Installed gsm8k_cot prompt schema is incompatible") from exc
    if (
        payload.get("task") != "gsm8k_cot"
        or payload.get("num_fewshot") != 8
        or payload.get("doc_to_text") != "Q: {{question}}\nA:"
        or payload.get("output_type") != "generate_until"
        or payload.get("fewshot_config", {}).get("sampler") != "first_n"
        or payload.get("generation_kwargs", {}).get("do_sample") is not False
        or len(demos) != 8
        or len({question for question, _ in demos}) != 8
        or any(not question.strip() or not target.strip() for question, target in demos)
    ):
        raise ProductionSetupError("Expected exactly eight fixed gsm8k_cot demonstrations")
    return demos, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def gsm8k_lm_eval_messages(
    prompt: str,
    demonstrations: Sequence[tuple[str, str]],
) -> tuple[ChatMessage, ...]:
    """Build the target-free one-turn chat input for exact lm-eval 8-shot GSM8K."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ProductionSetupError("GSM8K prompt must be a nonempty string")
    if len(demonstrations) != 8:
        raise ProductionSetupError("GSM8K conversation requires exactly eight demonstrations")
    context = "".join(f"Q: {question}\nA: {target}\n\n" for question, target in demonstrations)
    return (ChatMessage("user", f"{context}Q: {prompt}\nA:"),)


def _gsm8k_probe_case(
    example: Example,
    demonstrations: Sequence[tuple[str, str]],
) -> ProbeCase:
    if example.target is None:
        raise ProductionSetupError(f"Visible GSM8K example has no target: {example.example_id}")
    expected = extract_gsm8k_number(example.target)
    return ProbeCase(
        example.example_id,
        "gsm8k",
        gsm8k_lm_eval_messages(example.prompt, demonstrations),
        gsm8k_score_function(example.target),
        None if expected is None else str(expected),
    )


def _ifeval_probe_case(example: Example) -> ProbeCase:
    from .inference import ChatMessage

    def score(response: str) -> bool:
        return bool(score_synthetic_ifeval(example, response)["prompt_strict"])

    return ProbeCase(
        example.example_id,
        "ifeval",
        (ChatMessage("user", example.prompt),),
        score,
    )


def _canonical_safetensors_loader(
    run: StudyRun,
    auxiliary: AuxiliarySpec,
    *,
    dtype: str,
) -> Any:
    from .versioned_probes import CanonicalSafetensorsBackendLoader

    view_parent = run.root / "runtime_model_views"
    view_parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return CanonicalSafetensorsBackendLoader(
        auxiliary.directory,
        auxiliary.files,
        view_parent=view_parent,
        dtype=dtype,
        device_map="auto",
    )


def _canonical_safetensors_backend(
    run: StudyRun,
    artifact: VerifiedArtifact,
) -> tuple[LocalBackend, AuxiliarySpec]:
    from .versioned_probes import VersionAwareLocalBackend

    auxiliary = load_auxiliary_spec(run, artifact.artifact_id)
    loader = _canonical_safetensors_loader(
        run,
        auxiliary,
        dtype="bfloat16" if artifact.condition == "bf16" else "auto",
    )
    backend = VersionAwareLocalBackend(
        _StaticArtifactStore(artifact.path, artifact.sha256),
        loader,
    )
    return backend, auxiliary


def _packed_probe_runner(store: Any, loader: Any, visible: VisibleProbeData) -> BalancedProbeRunner:
    from .versioned_probes import build_version_aware_probe_runner

    return build_version_aware_probe_runner(
        store,
        loader,
        visible.gsm8k,
        visible.ifeval,
        task_max_new_tokens=_TASK_LIMITS,
    )


def _editor_work_directory(run: StudyRun, session_id: str) -> Path:
    path = run.root / "editor_work" / session_id
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def _quantization_metadata(
    condition: str,
    model: Mapping[str, Any],
    artifact: VerifiedArtifact,
    *,
    auxiliary: AuxiliarySpec | None,
) -> Mapping[str, Any]:
    raw = model.get("quantization")
    quantization = dict(raw) if isinstance(raw, Mapping) else {}
    metadata: dict[str, Any] = {
        "condition": condition,
        "storage_format": ARTIFACT_MANIFESTS[artifact.artifact_id].storage_format,
        "manifest_quantization": ARTIFACT_MANIFESTS[artifact.artifact_id].quantization,
        "parameters": quantization,
        "source_sha256": artifact.sha256,
        "auxiliary_manifest_sha256": (None if auxiliary is None else auxiliary.manifest_sha256),
    }
    if condition.startswith("gguf_"):
        metadata["canonical_loader"] = {
            "backend": "llama-cpp-python",
            **_GGUF_LOADER_SETTINGS,
        }
    return metadata


def _build_baseline_backend(
    run: StudyRun,
    condition: str,
    artifact: VerifiedArtifact,
    auxiliary: AuxiliarySpec | None,
) -> tuple[LocalBackend, str | None]:
    from .versioned_probes import (
        CanonicalGGUFBackendLoader,
        VersionAwareLocalBackend,
    )

    store = _StaticArtifactStore(artifact.path, artifact.sha256)
    if condition.startswith("gguf_"):
        loader = CanonicalGGUFBackendLoader(**_GGUF_LOADER_SETTINGS)
        return VersionAwareLocalBackend(store, loader), None
    if auxiliary is None:
        raise ProductionSetupError(f"Missing auxiliary manifest for {condition}")
    loader = _canonical_safetensors_loader(
        run,
        auxiliary,
        dtype="bfloat16" if condition == "bf16" else "auto",
    )
    return VersionAwareLocalBackend(store, loader), auxiliary.manifest_sha256


def build_final_prediction_backend(
    run: StudyRun,
    *,
    format_id: str,
    arm: str,
    artifact_path: Path,
    artifact_sha256: str,
) -> tuple[LocalBackend, Mapping[str, Any], str | None]:
    """Load the exact frozen artifact for the final-prediction journal.

    The caller supplies the binding resolved from frozen run state, and this
    function independently checks that state and the artifact bytes before
    constructing the canonical local backend.  It performs no generation.
    """

    _assert_run_integrity(run)
    if format_id not in CONDITION_TO_ARTIFACT:
        raise ProductionSetupError(f"Unknown frozen format: {format_id}")
    try:
        resolved = artifact_path.resolve(strict=True)
        resolved.relative_to(run.root)
    except (OSError, ValueError) as exc:
        raise ProductionSetupError(
            "Frozen final artifact is unavailable or outside the run"
        ) from exc
    if artifact_path.is_symlink() or not resolved.is_file() or resolved != artifact_path.resolve():
        raise ProductionSetupError("Frozen final artifact must be a regular non-symlink file")
    if not _SHA256_RE.fullmatch(artifact_sha256) or file_sha256(resolved) != artifact_sha256:
        raise ProductionSetupError("Frozen final artifact SHA-256 mismatch")
    matches = [
        item
        for item in run.state.get("frozen_patches", [])
        if isinstance(item, Mapping)
        and item.get("format_id") == format_id
        and item.get("arm") == arm
    ]
    expected_relative = resolved.relative_to(run.root).as_posix()
    if (
        len(matches) != 1
        or matches[0].get("artifact_sha256") != artifact_sha256
        or matches[0].get("artifact_path") != expected_relative
    ):
        raise ProductionSetupError("Final artifact does not match the frozen arm binding")

    artifact_id = CONDITION_TO_ARTIFACT[format_id]
    artifact = VerifiedArtifact(
        condition=format_id,
        artifact_id=artifact_id,
        path=resolved,
        sha256=artifact_sha256,
        size=resolved.stat().st_size,
    )
    _preflight_runtime(format_id)
    auxiliary = (
        load_auxiliary_spec(run, artifact_id) if artifact_id in SAFETENSORS_ARTIFACTS else None
    )
    backend, auxiliary_sha = _build_baseline_backend(run, format_id, artifact, auxiliary)
    runtime = _final_runtime_provenance(
        backend,
        format_id,
        artifact,
        auxiliary_manifest_sha256=auxiliary_sha,
    )
    return backend, runtime, auxiliary_sha


def _final_runtime_provenance(
    backend: LocalBackend,
    condition: str,
    artifact: VerifiedArtifact,
    *,
    auxiliary_manifest_sha256: str | None,
) -> Mapping[str, Any]:
    describe_execution = getattr(backend, "runtime_execution_metadata", None)
    if not callable(describe_execution):
        raise ProductionSetupError("Final backend exposes no effective runtime metadata")
    backend_execution = describe_execution()
    if not isinstance(backend_execution, Mapping) or not backend_execution:
        raise ProductionSetupError("Final backend returned invalid effective runtime metadata")
    runtime = dict(_runtime_metadata(backend, condition))
    packages = runtime.get("packages")
    software = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": dict(packages) if isinstance(packages, Mapping) else {},
    }
    hardware: dict[str, Any] = {
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
    }
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        hardware["cuda_available"] = cuda_available
        hardware["cuda_runtime"] = getattr(torch.version, "cuda", None)
        hardware["device_count"] = torch.cuda.device_count() if cuda_available else 0
        hardware["devices"] = (
            [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "capability": list(torch.cuda.get_device_capability(index)),
                }
                for index in range(torch.cuda.device_count())
            ]
            if cuda_available
            else []
        )
    except ImportError:
        hardware.update(cuda_available=False, cuda_runtime=None, device_count=0, devices=[])
    execution = {
        "condition": condition,
        "artifact_sha256": artifact.sha256,
        "artifact_size": artifact.size,
        "auxiliary_manifest_sha256": auxiliary_manifest_sha256,
        "runtime": runtime,
        "backend_execution": dict(backend_execution),
    }
    build_identity = {
        "backend": backend.name,
        "software": software,
        "execution_runtime": runtime,
    }
    package_name = "llama-cpp-python" if condition.startswith("gguf_") else "transformers"
    backend_version = str(software["packages"].get(package_name, "unknown"))
    return {
        "backend_name": backend.name,
        "backend_version": backend_version,
        "backend_build_sha256": canonical_sha256(build_identity),
        "hardware": hardware,
        "software": software,
        "execution": execution,
    }


def _evaluate_visible_baseline(
    run: StudyRun,
    condition: str,
    artifact: VerifiedArtifact,
    backend: LocalBackend,
    visible: VisibleProbeData,
    *,
    tokenizer_sha256: str,
    auxiliary_manifest_sha256: str | None,
    progress_directory: Path | None = None,
) -> Mapping[str, Any]:
    runtime = _runtime_metadata(backend, condition)
    header = _baseline_progress_header(
        run,
        condition,
        artifact,
        visible,
        tokenizer_sha256=tokenizer_sha256,
        auxiliary_manifest_sha256=auxiliary_manifest_sha256,
        runtime=runtime,
    )
    if progress_directory is None:
        rows: list[Mapping[str, Any]] = []
        previous_record_sha256 = str(header["journal_id"])
    else:
        rows, previous_record_sha256 = _load_or_create_baseline_progress(
            progress_directory,
            header,
            visible.cases,
        )
        if rows:
            print(
                f"[visible-baseline] {condition}: resumed {len(rows)}/{len(visible.cases)}",
                file=sys.stderr,
                flush=True,
            )

    for index, case in enumerate(visible.cases[len(rows) :], start=len(rows)):
        row = _generate_visible_baseline_item(backend, case)
        _validate_visible_baseline_item(row, case, condition=condition)
        if progress_directory is not None:
            previous_record_sha256 = _append_baseline_progress_item(
                progress_directory,
                journal_id=str(header["journal_id"]),
                index=index,
                previous_record_sha256=previous_record_sha256,
                row=row,
            )
        rows.append(row)
        completed = index + 1
        if progress_directory is not None and (
            completed % _BASELINE_PROGRESS_INTERVAL == 0 or completed == len(visible.cases)
        ):
            print(
                f"[visible-baseline] {condition}: {completed}/{len(visible.cases)}",
                file=sys.stderr,
                flush=True,
            )
    return _visible_baseline_payload(header, rows, visible.cases)


def _baseline_progress_header(
    run: StudyRun,
    condition: str,
    artifact: VerifiedArtifact,
    visible: VisibleProbeData,
    *,
    tokenizer_sha256: str,
    auxiliary_manifest_sha256: str | None,
    runtime: Mapping[str, Any],
) -> Mapping[str, Any]:
    generation = {
        "decoding": "greedy",
        "task_max_new_tokens": dict(_TASK_LIMITS),
    }
    workload = [
        {
            "index": index,
            "item_id": case.case_id,
            "task": case.task,
            "messages": [dataclasses.asdict(message) for message in case.messages],
        }
        for index, case in enumerate(visible.cases)
    ]
    body: dict[str, Any] = {
        "schema_version": _BASELINE_PROGRESS_SCHEMA_VERSION,
        "record_type": _BASELINE_PROGRESS_HEADER_TYPE,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "condition": condition,
        "artifact_id": artifact.artifact_id,
        "artifact_sha256": artifact.sha256,
        "artifact_size": artifact.size,
        "auxiliary_manifest_sha256": auxiliary_manifest_sha256,
        "runtime_id": canonical_sha256(runtime),
        "runtime": dict(runtime),
        "generation": generation,
        "datasets": dict(visible.dataset_fingerprints),
        "prompt_protocol_sha256": visible.prompt_protocol_sha256,
        "tokenizer": {"cases": len(visible.cases), "sha256": tokenizer_sha256},
        "total_items": len(visible.cases),
        "workload_sha256": canonical_sha256(workload),
        "final_data_opened": False,
    }
    body["journal_id"] = canonical_sha256(body)
    return body


def _generate_visible_baseline_item(
    backend: LocalBackend,
    case: ProbeCase,
) -> Mapping[str, Any]:
    generated = backend.generate(
        [case.messages],
        GenerationSettings(max_new_tokens=_TASK_LIMITS[case.task]),
    )
    if len(generated) != 1:
        raise ProductionSetupError("Local baseline backend returned the wrong output count")
    result = generated[0]
    passed = bool(case.score(result.text))
    quality = output_telemetry(
        result.text,
        item_id=case.case_id,
        finish_reason=result.finish_reason,
        token_count=result.generated_tokens,
    )
    return {
        "item_id": case.case_id,
        "task": case.task,
        "correct": passed,
        "output": result.text,
        "prompt_tokens": result.prompt_tokens,
        "generated_tokens": result.generated_tokens,
        "latency_seconds": result.latency_seconds,
        "finish_reason": result.finish_reason,
        "peak_memory_bytes": result.peak_memory_bytes,
        "telemetry": quality.to_dict(),
    }


def _validate_visible_baseline_item(
    row: Mapping[str, Any],
    case: ProbeCase,
    *,
    condition: str,
) -> tuple[bool, OutputTelemetry]:
    if set(row) != _BASELINE_ITEM_KEYS:
        raise ProductionSetupError(f"Visible baseline item schema is invalid: {condition}")
    output = row.get("output")
    finish_reason = row.get("finish_reason")
    generated_tokens = row.get("generated_tokens")
    prompt_tokens = row.get("prompt_tokens")
    latency = row.get("latency_seconds")
    peak_memory = row.get("peak_memory_bytes")
    if (
        row.get("item_id") != case.case_id
        or row.get("task") != case.task
        or not isinstance(output, str)
        or not isinstance(finish_reason, str)
        or isinstance(generated_tokens, bool)
        or not isinstance(generated_tokens, int)
        or generated_tokens < 0
        or isinstance(prompt_tokens, bool)
        or not isinstance(prompt_tokens, int)
        or prompt_tokens < 0
        or isinstance(latency, bool)
        or not isinstance(latency, (int, float))
        or not math.isfinite(float(latency))
        or float(latency) < 0
        or (
            peak_memory is not None
            and (
                isinstance(peak_memory, bool) or not isinstance(peak_memory, int) or peak_memory < 0
            )
        )
    ):
        raise ProductionSetupError(f"Visible baseline generation row is invalid: {condition}")
    passed = bool(case.score(output))
    if row.get("correct") is not passed:
        raise ProductionSetupError(f"Visible baseline item score is invalid: {condition}")
    quality = output_telemetry(
        output,
        item_id=case.case_id,
        finish_reason=finish_reason,
        token_count=generated_tokens,
    )
    if row.get("telemetry") != quality.to_dict():
        raise ProductionSetupError(f"Visible baseline item telemetry is invalid: {condition}")
    return passed, quality


def _ensure_owner_only_directory(path: Path) -> None:
    if path.is_symlink():
        raise ProductionSetupError(f"Baseline progress directory may not be a symlink: {path}")
    if not path.exists():
        path.mkdir(parents=True, mode=0o700)
        path.chmod(0o700)
    info = path.stat(follow_symlinks=False)
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise ProductionSetupError(f"Baseline progress directory is not owner-only: {path}")


def _load_owner_only_progress_json(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.exists():
        raise ProductionSetupError(f"Missing {label}: {path}")
    info = path.stat(follow_symlinks=False)
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o600
    ):
        raise ProductionSetupError(f"{label} is not an owner-only regular file: {path}")
    return _load_json_object(path, label)


def _write_owner_only_progress_json_once(
    path: Path,
    payload: Mapping[str, Any],
    *,
    staging_directory: Path,
) -> None:
    _ensure_owner_only_directory(path.parent)
    _ensure_owner_only_directory(staging_directory)
    if path.exists() or path.is_symlink():
        raise ProductionSetupError(f"Refusing to overwrite baseline progress: {path}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=staging_directory,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise ProductionSetupError(f"Refusing to overwrite baseline progress: {path}") from exc
        path.chmod(0o600)
        directory_descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def _load_or_create_baseline_progress(
    progress_directory: Path,
    expected_header: Mapping[str, Any],
    cases: Sequence[ProbeCase],
) -> tuple[list[Mapping[str, Any]], str]:
    _ensure_owner_only_directory(progress_directory)
    items_directory = progress_directory / "items"
    staging_directory = progress_directory / ".staging"
    _ensure_owner_only_directory(items_directory)
    _ensure_owner_only_directory(staging_directory)
    header_path = progress_directory / "header.json"
    if not header_path.exists() and not header_path.is_symlink():
        _write_owner_only_progress_json_once(
            header_path,
            expected_header,
            staging_directory=staging_directory,
        )
    observed_header = _load_owner_only_progress_json(
        header_path,
        "visible baseline progress header",
    )
    if observed_header != expected_header:
        raise ProductionSetupError("Visible baseline progress binding does not match this run")

    paths: list[Path] = []
    for path in items_directory.iterdir():
        if re.fullmatch(r"\d{6}\.json", path.name) is None:
            raise ProductionSetupError(f"Unexpected visible baseline progress entry: {path.name}")
        paths.append(path)
    paths.sort(key=lambda path: path.name)
    if len(paths) > len(cases):
        raise ProductionSetupError("Visible baseline progress contains too many items")

    rows: list[Mapping[str, Any]] = []
    previous_record_sha256 = str(expected_header["journal_id"])
    journal_id = str(expected_header["journal_id"])
    for index, path in enumerate(paths):
        if path.name != f"{index:06d}.json":
            raise ProductionSetupError("Visible baseline progress is not a contiguous prefix")
        record = _load_owner_only_progress_json(
            path,
            f"visible baseline progress item {index}",
        )
        expected_keys = {
            "schema_version",
            "record_type",
            "journal_id",
            "index",
            "previous_record_sha256",
            "item",
            "record_sha256",
        }
        if set(record) != expected_keys:
            raise ProductionSetupError(f"Visible baseline progress item schema is invalid: {index}")
        body = {key: value for key, value in record.items() if key != "record_sha256"}
        if (
            record.get("schema_version") != _BASELINE_PROGRESS_SCHEMA_VERSION
            or record.get("record_type") != _BASELINE_PROGRESS_ITEM_TYPE
            or record.get("journal_id") != journal_id
            or record.get("index") != index
            or record.get("previous_record_sha256") != previous_record_sha256
            or record.get("record_sha256") != canonical_sha256(body)
            or not isinstance(record.get("item"), Mapping)
        ):
            raise ProductionSetupError(f"Visible baseline progress hash chain is invalid: {index}")
        row = dict(record["item"])
        _validate_visible_baseline_item(
            row,
            cases[index],
            condition=str(expected_header["condition"]),
        )
        rows.append(row)
        previous_record_sha256 = str(record["record_sha256"])
    return rows, previous_record_sha256


def _append_baseline_progress_item(
    progress_directory: Path,
    *,
    journal_id: str,
    index: int,
    previous_record_sha256: str,
    row: Mapping[str, Any],
) -> str:
    body: dict[str, Any] = {
        "schema_version": _BASELINE_PROGRESS_SCHEMA_VERSION,
        "record_type": _BASELINE_PROGRESS_ITEM_TYPE,
        "journal_id": journal_id,
        "index": index,
        "previous_record_sha256": previous_record_sha256,
        "item": dict(row),
    }
    record_sha256 = canonical_sha256(body)
    body["record_sha256"] = record_sha256
    _write_owner_only_progress_json_once(
        progress_directory / "items" / f"{index:06d}.json",
        body,
        staging_directory=progress_directory / ".staging",
    )
    return record_sha256


def _visible_baseline_payload(
    header: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    cases: Sequence[ProbeCase],
) -> Mapping[str, Any]:
    if len(rows) != len(cases) or len(rows) != header.get("total_items"):
        raise ProductionSetupError("Visible baseline progress is incomplete")
    correct: dict[str, list[bool]] = {"gsm8k": [], "ifeval": []}
    telemetry: dict[str, list[OutputTelemetry]] = {"gsm8k": [], "ifeval": []}
    for row, case in zip(rows, cases, strict=True):
        passed, quality = _validate_visible_baseline_item(
            row,
            case,
            condition=str(header["condition"]),
        )
        correct[case.task].append(passed)
        telemetry[case.task].append(quality)
    if any(not values for values in correct.values()):
        raise ProductionSetupError("Visible baseline must include both registered tasks")
    metrics = {task: fmean(map(float, values)) for task, values in correct.items()}
    return {
        "schema_version": 1,
        "study_id": header["study_id"],
        "config_fingerprint": header["config_fingerprint"],
        "condition": header["condition"],
        "artifact_id": header["artifact_id"],
        "artifact_sha256": header["artifact_sha256"],
        "artifact_size": header["artifact_size"],
        "auxiliary_manifest_sha256": header["auxiliary_manifest_sha256"],
        "runtime_id": header["runtime_id"],
        "runtime": header["runtime"],
        "generation": header["generation"],
        "datasets": header["datasets"],
        "prompt_protocol_sha256": header["prompt_protocol_sha256"],
        "tokenizer": header["tokenizer"],
        "metrics": metrics,
        "macro_accuracy": fmean(metrics.values()),
        "telemetry": {task: summarize_telemetry(values) for task, values in telemetry.items()},
        "items": list(rows),
        "final_data_opened": False,
    }


def _tokenizer_fingerprint(backend: LocalBackend, cases: Sequence[ProbeCase]) -> str:
    digest = hashlib.sha256()
    digest.update(b"wsp-visible-tokenizer-parity/v1\0")
    for case in cases:
        tokens = backend.tokenize_chat(case.messages)
        if not isinstance(tokens, list) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in tokens
        ):
            raise ProductionSetupError("Tokenizer returned a non-integer token sequence")
        digest.update(canonical_json({"id": case.case_id, "tokens": tokens}).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _runtime_metadata(backend: LocalBackend, condition: str) -> Mapping[str, Any]:
    packages = {}
    for package in ("torch", "transformers", "autoawq", "auto-gptq", "llama-cpp-python"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    runtime: dict[str, Any] = {
        "backend": backend.name,
        "condition": condition,
        "packages": packages,
    }
    if condition.startswith("gguf_"):
        loader = getattr(backend, "artifact_loader", None)
        n_gpu_layers = getattr(loader, "n_gpu_layers", None)
        thread_settings = {
            "n_threads": getattr(loader, "n_threads", None),
            "n_threads_batch": getattr(loader, "n_threads_batch", None),
        }
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in thread_settings.values()
        ):
            raise ProductionSetupError("Canonical GGUF runtime lacks pinned thread counts")
        native_runtime = _llama_cpp_runtime_provenance()
        from .versioned_probes import is_trusted_canonical_loader

        if (
            n_gpu_layers == -1
            and is_trusted_canonical_loader(loader)
            and native_runtime["gpu_offload_supported"] is not True
        ):
            raise ProductionSetupError(
                "Canonical GGUF runtime requests full GPU offload but the loaded "
                "llama.cpp build is CPU-only"
            )
        runtime["llama_cpp"] = {
            "n_ctx": getattr(loader, "n_ctx", None),
            "n_gpu_layers": n_gpu_layers,
            **thread_settings,
            "native_runtime": native_runtime,
        }
    if condition.startswith("gptq_"):
        runtime["gptq_execution"] = _gptq_runtime_provenance(condition)
    return runtime


def _llama_cpp_runtime_provenance() -> Mapping[str, Any]:
    """Fingerprint the effective llama.cpp native build without storing its path.

    ``llama-cpp-python`` can report the same Python package version for CPU-only
    and accelerator-enabled wheels.  The visible-baseline journal therefore
    binds both the exported GPU-offload capability and the bytes of the native
    build that supplies the loaded ``libllama`` handle.
    """

    try:
        import llama_cpp
        from llama_cpp import llama_cpp as llama_cpp_native
    except (ImportError, OSError, RuntimeError) as exc:
        raise ProductionSetupError(
            "Could not import the pinned llama-cpp-python native runtime"
        ) from exc

    supports_gpu_offload = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    if not callable(supports_gpu_offload):
        raise ProductionSetupError("llama-cpp-python does not expose llama_supports_gpu_offload")
    try:
        gpu_offload_supported = supports_gpu_offload()
    except Exception as exc:
        raise ProductionSetupError("llama-cpp-python GPU-offload capability probe failed") from exc
    if not isinstance(gpu_offload_supported, bool):
        raise ProductionSetupError("llama-cpp-python returned an invalid GPU-offload capability")

    native_handle = getattr(llama_cpp_native, "_lib", None)
    loaded_name = getattr(native_handle, "_name", None)
    if not isinstance(loaded_name, (str, os.PathLike)) or not os.fspath(loaded_name):
        raise ProductionSetupError("llama-cpp-python did not expose the loaded libllama path")
    loaded_library, native_build = _fingerprint_llama_cpp_native_build(Path(loaded_name))
    provenance: dict[str, Any] = {
        "schema_version": _LLAMA_CPP_RUNTIME_SCHEMA_VERSION,
        "gpu_offload_supported": gpu_offload_supported,
        "loaded_library": loaded_library,
        "native_build": native_build,
    }
    build_manifest = _llama_cpp_build_manifest_provenance()
    if build_manifest is not None:
        provenance["build_manifest"] = build_manifest
    return provenance


def _llama_cpp_build_manifest_provenance() -> Mapping[str, Any] | None:
    """Bind an optional owner-only local build manifest without recording its path."""

    raw_path = os.environ.get(_LLAMA_CPP_BUILD_MANIFEST_ENV)
    if raw_path is None:
        return None
    if not raw_path or not Path(raw_path).is_absolute():
        raise ProductionSetupError(
            f"{_LLAMA_CPP_BUILD_MANIFEST_ENV} must name an absolute file path"
        )
    path = Path(raw_path)
    try:
        before = path.lstat()
    except OSError as exc:
        raise ProductionSetupError("llama.cpp build manifest is not readable") from exc
    if (
        stat.S_ISLNK(before.st_mode)
        or not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_mode & 0o077
    ):
        raise ProductionSetupError(
            "llama.cpp build manifest must be an owner-owned, owner-only regular file"
        )
    if before.st_size <= 0 or before.st_size > _LLAMA_CPP_BUILD_MANIFEST_MAX_BYTES:
        raise ProductionSetupError("llama.cpp build manifest has an invalid size")
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    try:
        raw = path.read_bytes()
        after = path.lstat()
    except OSError as exc:
        raise ProductionSetupError("Could not read the llama.cpp build manifest") from exc
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if (
        identity_after != identity_before
        or stat.S_ISLNK(after.st_mode)
        or not stat.S_ISREG(after.st_mode)
    ):
        raise ProductionSetupError("llama.cpp build manifest changed while it was read")
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProductionSetupError("llama.cpp build manifest is not valid JSON") from exc
    if not isinstance(payload, Mapping):
        raise ProductionSetupError("llama.cpp build manifest must contain a JSON object")
    return {
        "size": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _fingerprint_llama_cpp_native_build(
    loaded_library_path: Path,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Return path-independent fingerprints for one loaded llama.cpp build."""

    try:
        loaded_library = loaded_library_path.resolve(strict=True)
    except OSError as exc:
        raise ProductionSetupError("Loaded libllama path is not readable") from exc
    library_directory = loaded_library.parent

    def candidate_entries() -> tuple[tuple[str, Path], ...]:
        try:
            candidates = sorted(
                (
                    entry
                    for entry in library_directory.iterdir()
                    if _LLAMA_CPP_NATIVE_LIBRARY_RE.fullmatch(entry.name) is not None
                ),
                key=lambda entry: entry.name,
            )
        except OSError as exc:
            raise ProductionSetupError(
                "Could not enumerate the llama-cpp-python native build"
            ) from exc
        entries: list[tuple[str, Path]] = []
        for candidate in candidates:
            try:
                entries.append((candidate.name, candidate.resolve(strict=True)))
            except OSError as exc:
                raise ProductionSetupError(
                    f"llama-cpp-python native library is unreadable: {candidate.name}"
                ) from exc
        return tuple(entries)

    entries_before = candidate_entries()
    if not entries_before:
        raise ProductionSetupError("llama-cpp-python native build contains no recognized libraries")

    aliases_by_target: dict[Path, list[str]] = {}
    for name, target in entries_before:
        aliases_by_target.setdefault(target, []).append(name)
    if loaded_library not in aliases_by_target:
        raise ProductionSetupError(
            "Loaded libllama is not part of the enumerated llama-cpp-python native build"
        )

    libraries: list[Mapping[str, Any]] = []
    loaded_record: Mapping[str, Any] | None = None
    for target, aliases in aliases_by_target.items():
        size, digest = _stable_native_library_fingerprint(target)
        record: Mapping[str, Any] = {
            "names": sorted(aliases),
            "size": size,
            "sha256": digest,
        }
        libraries.append(record)
        if target == loaded_library:
            loaded_record = record
    libraries.sort(key=lambda record: tuple(record["names"]))

    if candidate_entries() != entries_before:
        raise ProductionSetupError(
            "llama-cpp-python native build changed while it was fingerprinted"
        )
    if loaded_record is None:  # Defensive: membership was checked above.
        raise ProductionSetupError("Loaded libllama fingerprint is missing")
    build_body = {
        "schema_version": _LLAMA_CPP_RUNTIME_SCHEMA_VERSION,
        "libraries": libraries,
    }
    return dict(loaded_record), {
        **build_body,
        "sha256": canonical_sha256(build_body),
    }


def _stable_native_library_fingerprint(path: Path) -> tuple[int, str]:
    try:
        before = path.stat()
    except OSError as exc:
        raise ProductionSetupError("llama-cpp-python native library is not stat-able") from exc
    if not stat.S_ISREG(before.st_mode):
        raise ProductionSetupError("llama-cpp-python native library is not a regular file")
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    try:
        digest = file_sha256(path)
        after = path.stat()
    except OSError as exc:
        raise ProductionSetupError("Could not hash a llama-cpp-python native library") from exc
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if identity_after != identity_before or not stat.S_ISREG(after.st_mode):
        raise ProductionSetupError(
            "llama-cpp-python native library changed while it was fingerprinted"
        )
    return int(after.st_size), digest


def _preflight_runtime(condition: str) -> None:
    if condition.startswith("gguf_"):
        _require_package("llama-cpp-python")
        native_runtime = _llama_cpp_runtime_provenance()
        if (
            _GGUF_LOADER_SETTINGS["n_gpu_layers"] == -1
            and native_runtime["gpu_offload_supported"] is not True
        ):
            raise ProductionSetupError(
                "Canonical GGUF runtime requests full GPU offload but the loaded "
                "llama.cpp build is CPU-only"
            )
        return
    _require_package("transformers")
    if condition == "awq_int4":
        _require_package("autoawq")
        if importlib.util.find_spec("awq") is None:
            raise ProductionSetupError("AutoAWQ 0.2.9 is installed but its awq module is missing")
    elif condition.startswith("gptq_"):
        _require_package("auto-gptq")
        if importlib.util.find_spec("auto_gptq") is None:
            raise ProductionSetupError("The pinned AutoGPTQ module is unavailable")
        _gptq_runtime_provenance(condition)


def _gptq_runtime_provenance(condition: str) -> Mapping[str, Any]:
    """Admit only the inspected AutoGPTQ 0.7.1 Torch fallback used by this run."""

    bits = 4 if condition == "gptq_int4" else 8
    try:
        import torch
        from auto_gptq.nn_modules.qlinear import qlinear_cuda_old
        from auto_gptq.utils.import_utils import dynamically_import_QuantLinear
    except Exception as exc:
        raise ProductionSetupError(
            "GPTQ runtime is unresolved: AutoGPTQ Torch fallback cannot be imported"
        ) from exc
    selected = dynamically_import_QuantLinear(
        use_triton=False,
        desc_act=False,
        group_size=128,
        bits=bits,
        disable_exllama=True,
        disable_exllamav2=True,
        disable_marlin=True,
    )
    source_sha = hashlib.sha256(
        inspect.getsource(qlinear_cuda_old.QuantLinear.forward).encode("utf-8")
    ).hexdigest()
    compiled_available = bool(
        getattr(qlinear_cuda_old, "_autogptq_cuda_available", False)
        or getattr(qlinear_cuda_old, "autogptq_cuda_64", None) is not None
        or getattr(qlinear_cuda_old, "autogptq_cuda_256", None) is not None
    )
    if (
        selected is not qlinear_cuda_old.QuantLinear
        or source_sha != _AUTO_GPTQ_TORCH_FORWARD_SHA256
        or compiled_available
        or not torch.cuda.is_available()
    ):
        raise ProductionSetupError(
            "GPTQ runtime differs from the tested AutoGPTQ Torch dequantize/matmul fallback on CUDA"
        )
    return {
        "kernel": "auto_gptq_torch_dequant_matmul",
        "quant_linear_module": qlinear_cuda_old.QuantLinear.__module__,
        "forward_sha256": source_sha,
        "compiled_cuda_extension": False,
        "device": "cuda",
        "bits": bits,
    }


def _require_package(package: str) -> None:
    expected = _PACKAGE_VERSIONS[package]
    try:
        observed = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError as exc:
        raise ProductionSetupError(
            f"Required local runtime is missing: {package}=={expected}"
        ) from exc
    if observed != expected:
        raise ProductionSetupError(f"Local runtime must be {package}=={expected}; found {observed}")


def _load_existing_baseline(
    path: Path,
    condition: str,
    artifact_sha256: str,
    *,
    run: StudyRun,
    visible: VisibleProbeData,
) -> Mapping[str, Any]:
    payload = _load_json_object(path, f"{condition} visible baseline")
    metrics = payload.get("metrics")
    artifact_id = CONDITION_TO_ARTIFACT[condition]
    artifact_file = ARTIFACT_MANIFESTS[artifact_id].files[0]
    runtime = payload.get("runtime")
    tokenizer = payload.get("tokenizer")
    generation = payload.get("generation")
    expected_auxiliary_sha = (
        load_auxiliary_spec(run, artifact_id).manifest_sha256
        if artifact_id in SAFETENSORS_ARTIFACTS
        else None
    )
    if (
        payload.get("schema_version") != 1
        or payload.get("study_id") != run.config.study_id
        or payload.get("config_fingerprint") != run.config.fingerprint
        or payload.get("condition") != condition
        or payload.get("artifact_id") != artifact_id
        or payload.get("artifact_sha256") != artifact_sha256
        or payload.get("artifact_size") != artifact_file.expected_size
        or payload.get("auxiliary_manifest_sha256") != expected_auxiliary_sha
        or payload.get("final_data_opened") is not False
        or not isinstance(payload.get("runtime_id"), str)
        or not payload["runtime_id"]
        or not isinstance(runtime, Mapping)
        or payload.get("runtime_id") != canonical_sha256(runtime)
        or not isinstance(metrics, Mapping)
        or payload.get("datasets") != dict(visible.dataset_fingerprints)
        or payload.get("prompt_protocol_sha256") != visible.prompt_protocol_sha256
        or not isinstance(tokenizer, Mapping)
        or tokenizer.get("cases") != len(visible.cases)
        or not isinstance(generation, Mapping)
        or generation.get("decoding") != "greedy"
        or generation.get("task_max_new_tokens") != _TASK_LIMITS
    ):
        raise ProductionSetupError(f"Existing visible baseline is invalid: {condition}")
    for task in ("gsm8k", "ifeval"):
        value = metrics.get(task)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ProductionSetupError(f"Existing baseline metric is invalid: {condition}/{task}")
    _baseline_tokenizer_sha(payload)
    items = payload.get("items")
    if not isinstance(items, list) or len(items) != len(visible.cases):
        raise ProductionSetupError(f"Existing baseline item coverage is invalid: {condition}")
    if len({case.case_id for case in visible.cases}) != len(visible.cases):
        raise ProductionSetupError("Visible task item IDs overlap")
    correct: dict[str, list[bool]] = {"gsm8k": [], "ifeval": []}
    telemetry: dict[str, list[OutputTelemetry]] = {"gsm8k": [], "ifeval": []}
    for row, case in zip(items, visible.cases, strict=True):
        if not isinstance(row, Mapping):
            raise ProductionSetupError(f"Existing baseline item is invalid: {condition}")
        passed, quality = _validate_visible_baseline_item(
            row,
            case,
            condition=condition,
        )
        correct[case.task].append(passed)
        telemetry[case.task].append(quality)
    recomputed_metrics = {task: fmean(map(float, values)) for task, values in correct.items()}
    if (
        any(float(metrics[task]) != recomputed_metrics[task] for task in recomputed_metrics)
        or payload.get("macro_accuracy") != fmean(recomputed_metrics.values())
        or payload.get("telemetry")
        != {task: summarize_telemetry(values) for task, values in telemetry.items()}
    ):
        raise ProductionSetupError(f"Existing baseline aggregates are invalid: {condition}")
    return payload


def _baseline_tokenizer_sha(payload: Mapping[str, Any]) -> str:
    tokenizer = payload.get("tokenizer")
    digest = tokenizer.get("sha256") if isinstance(tokenizer, Mapping) else None
    if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
        raise ProductionSetupError("Baseline lacks valid tokenizer parity evidence")
    return digest


def _validate_auxiliary_names(files: Mapping[str, str]) -> None:
    if not files:
        raise ProductionSetupError("Auxiliary manifest may not be empty")
    for name, digest in files.items():
        pure = PurePosixPath(name)
        if (
            not name
            or pure.is_absolute()
            or len(pure.parts) != 1
            or name not in _AUXILIARY_FILENAMES
            or not isinstance(digest, str)
            or not _SHA256_RE.fullmatch(digest)
        ):
            raise ProductionSetupError(f"Unsafe auxiliary manifest entry: {name!r}")
    if not {"config.json", "tokenizer_config.json"}.issubset(files):
        raise ProductionSetupError("Auxiliary manifest requires config and tokenizer_config")
    if not _TOKENIZER_PAYLOADS.intersection(files):
        raise ProductionSetupError("Auxiliary manifest requires a tokenizer payload")


def _owned_regular_file(root: Path, raw_path: str, label: str) -> Path:
    try:
        resolved_root = Path(root).expanduser().resolve(strict=True)
    except (OSError, ValueError) as exc:
        raise ProductionSetupError("Study run root is unavailable") from exc
    if not resolved_root.is_dir():
        raise ProductionSetupError("Study run root is not a directory")

    candidate = Path(raw_path).expanduser()
    absolute = candidate if candidate.is_absolute() else resolved_root / candidate
    try:
        relative = absolute.relative_to(resolved_root)
    except ValueError as exc:
        raise ProductionSetupError(f"{label} is unavailable or outside the run") from exc
    if not relative.parts or ".." in relative.parts:
        raise ProductionSetupError(f"{label} contains an invalid traversal")

    cursor = resolved_root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ProductionSetupError(f"{label} may not traverse a symlink")
    try:
        resolved = absolute.resolve(strict=True)
        resolved.relative_to(resolved_root)
        metadata = absolute.lstat()
    except (OSError, ValueError) as exc:
        raise ProductionSetupError(f"{label} is unavailable or outside the run") from exc
    if resolved != absolute or not stat.S_ISREG(metadata.st_mode):
        raise ProductionSetupError(f"{label} must be a regular run-owned file")
    return resolved


def _load_json_object(path: Path, label: str) -> Mapping[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ProductionSetupError(f"Missing {label}: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProductionSetupError(f"Invalid {label}: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ProductionSetupError(f"{label} must be a JSON object")
    return payload


def _write_json_once(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise ProductionSetupError(f"Refusing to overwrite run evidence: {path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_owner_only_json_once(path: Path, payload: Mapping[str, Any]) -> None:
    if path.parent.is_symlink():
        raise ProductionSetupError("Owner-only evidence directory may not be a symlink")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    _write_json_once(path, payload)
    path.chmod(0o600)


__all__ = [
    "BASELINE_CONDITIONS",
    "EDITABLE_PACKED_CONDITIONS",
    "EDITOR_CONDITIONS",
    "NATIVE_GATE_CONDITIONS",
    "ProductionSetupError",
    "VisibleProbeData",
    "build_final_prediction_backend",
    "gsm8k_lm_eval_messages",
    "load_visible_baseline_metrics",
    "load_visible_probe_data",
    "load_gsm8k_prompt_protocol",
    "load_native_gate_record",
    "production_checkpoint_evaluation_toolbox_factory",
    "production_toolbox_factory",
    "run_native_editability_gates",
    "run_visible_baselines",
    "verified_artifact",
    "write_auxiliary_manifest",
]
