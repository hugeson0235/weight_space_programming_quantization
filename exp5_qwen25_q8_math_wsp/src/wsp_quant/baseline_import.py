"""Validated rebinding of deterministic visible-baseline records.

The visible baselines are deterministic local inference outputs.  A corrected
editor-only preregistration may reuse them only when every input that could
affect those outputs is identical.  This module deliberately imports no
progress journal, editor session, checkpoint, or evaluation record.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import production as production_module
from .config import canonical_sha256, file_sha256
from .experiment import RunStage, StudyRun
from .production import (
    BASELINE_CONDITIONS,
    SAFETENSORS_ARTIFACTS,
    _assert_run_integrity,
    _load_existing_baseline,
    load_auxiliary_spec,
    load_visible_probe_data,
    verified_artifact,
)


class BaselineImportError(RuntimeError):
    """Raised when visible baselines cannot be safely rebound."""


_IMPORT_SCHEMA_VERSION = 1
_IMPORT_METHOD = "validated-visible-baseline-rebind/v1"
_IMPORT_EVENT = "visible_baselines_imported"
_IMPORT_MANIFEST = Path("baseline_imports/visible-baselines-v1.json")
_SOURCE_ARCHIVE = Path("baseline_imports/source_records")
_RUNTIME_MANIFEST = Path("runtime_manifests/llama_cpp_cuda.json")
_LLAMA_BUILD_MANIFEST_ENV = "WSP_LLAMA_CPP_BUILD_MANIFEST"
_BASELINE_KEYS = {
    "schema_version",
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
    "metrics",
    "macro_accuracy",
    "telemetry",
    "items",
    "final_data_opened",
}
_FORBIDDEN_IMPORT_CATEGORIES = (
    "baseline_progress",
    "editor_sessions",
    "editor_checkpoints",
    "editor_checkpoint_artifacts",
    "editor_artifacts",
    "checkpoint_evaluations",
    "screen_evaluations",
    "selection_evidence",
    "final_predictions",
    "final_evaluation",
)


@dataclasses.dataclass(frozen=True, slots=True)
class _PreparedRecord:
    condition: str
    source_path: Path
    source_bytes: bytes
    source_sha256: str
    destination_path: Path
    payload: Mapping[str, Any]
    artifact_sha256: str
    runtime_id: str
    source_auxiliary_manifest_sha256: str | None
    destination_auxiliary_manifest_sha256: str | None


@dataclasses.dataclass(frozen=True, slots=True)
class _RuntimeBinding:
    active_manifest_bytes: bytes
    active_manifest_sha256: str
    active_manifest_size: int
    source_manifest_sha256: str
    live_llama_cpp_native_runtime: Mapping[str, Any]


def import_visible_baselines(
    source: StudyRun,
    destination: StudyRun,
    *,
    execute: bool = False,
) -> Mapping[str, Any]:
    """Validate and optionally rebind every visible baseline into ``destination``.

    Dry-run is the default.  Execution creates new owner-only files, validates
    them as destination records, writes a run-owned import manifest, and binds
    that manifest into the destination event hash chain.
    """

    if not isinstance(source, StudyRun) or not isinstance(destination, StudyRun):
        raise TypeError("baseline import requires source and destination StudyRun objects")
    if source.root.resolve() == destination.root.resolve():
        raise BaselineImportError("Source and destination runs must be distinct")

    # Keep the validated source snapshot stable while its records are read and
    # while fresh destination records are published.
    with source._locked():
        _preflight_runs(source, destination)
        runtime_binding = _runtime_binding(source, destination)
        equivalence = _execution_equivalence(source, destination, runtime_binding)
        prepared = _prepare_records(
            source,
            destination,
            equivalence,
            runtime_binding,
        )
        source_hashes = {record.source_path: record.source_sha256 for record in prepared}

        public_records = [
            {
                "condition": record.condition,
                "source_record_sha256": record.source_sha256,
                "source_record_archive_path": (
                    _SOURCE_ARCHIVE / f"{record.condition}.json"
                ).as_posix(),
                "artifact_sha256": record.artifact_sha256,
                "runtime_id": record.runtime_id,
                "source_auxiliary_manifest_sha256": (
                    record.source_auxiliary_manifest_sha256
                ),
                "destination_auxiliary_manifest_sha256": (
                    record.destination_auxiliary_manifest_sha256
                ),
            }
            for record in prepared
        ]
        summary: dict[str, Any] = {
            "schema_version": _IMPORT_SCHEMA_VERSION,
            "method": _IMPORT_METHOD,
            "eligible": True,
            "executed": False,
            "source": _run_identity(source),
            "destination": _run_identity(destination),
            "equivalence": equivalence,
            "record_count": len(prepared),
            "records": public_records,
            "runtime_manifest": _runtime_binding_identity(runtime_binding),
            "excluded_categories": list(_FORBIDDEN_IMPORT_CATEGORIES),
            "inference_requests": 0,
            "editor_api_calls": 0,
            "final_data_opened": False,
        }
        if not execute:
            _assert_source_unchanged(source_hashes)
            return summary

        with destination._locked():
            # Recheck mutable preconditions after taking the destination lock.
            _preflight_runs(source, destination)
            _assert_source_unchanged(source_hashes)
            event_head_before = _event_hashes(destination)[1]
            created: list[Path] = []
            event_appended = False
            try:
                runtime_root = destination.root / _RUNTIME_MANIFEST.parent
                _create_owner_only_directory(runtime_root)
                runtime_manifest_path = destination.root / _RUNTIME_MANIFEST
                _write_owner_only_bytes_once(
                    runtime_manifest_path,
                    runtime_binding.active_manifest_bytes,
                )
                created.append(runtime_manifest_path)
                if (
                    file_sha256(runtime_manifest_path)
                    != runtime_binding.active_manifest_sha256
                ):
                    raise BaselineImportError(
                        "Published destination runtime manifest changed"
                    )

                import_root = destination.root / _IMPORT_MANIFEST.parent
                _create_owner_only_directory(import_root)
                archive_root = destination.root / _SOURCE_ARCHIVE
                _create_owner_only_directory(archive_root)
                for record in prepared:
                    archive_path = archive_root / f"{record.condition}.json"
                    _write_owner_only_bytes_once(archive_path, record.source_bytes)
                    created.append(archive_path)
                    if file_sha256(archive_path) != record.source_sha256:
                        raise BaselineImportError(
                            f"Archived source baseline changed: {record.condition}"
                        )

                baseline_root = destination.root / "baselines"
                _create_owner_only_directory(baseline_root)
                for record in prepared:
                    _write_owner_only_json_once(record.destination_path, record.payload)
                    created.append(record.destination_path)

                _validate_destination_records(destination, prepared)
                destination_records = [
                    {
                        **public,
                        "destination_record_sha256": file_sha256(record.destination_path),
                    }
                    for public, record in zip(public_records, prepared, strict=True)
                ]
                manifest_body: dict[str, Any] = {
                    "schema_version": _IMPORT_SCHEMA_VERSION,
                    "method": _IMPORT_METHOD,
                    "source": _run_identity(source),
                    "destination": _run_identity(destination),
                    "equivalence": equivalence,
                    "runtime_manifest": _runtime_binding_identity(runtime_binding),
                    "records": destination_records,
                    "excluded_categories": list(_FORBIDDEN_IMPORT_CATEGORIES),
                    "event_head_before": event_head_before,
                }
                manifest_body["manifest_id"] = canonical_sha256(manifest_body)
                manifest_path = destination.root / _IMPORT_MANIFEST
                _write_owner_only_json_once(manifest_path, manifest_body)
                created.append(manifest_path)
                manifest_sha256 = file_sha256(manifest_path)
                event_payload = {
                    "schema_version": _IMPORT_SCHEMA_VERSION,
                    "method": _IMPORT_METHOD,
                    "source_study_id": source.config.study_id,
                    "source_config_fingerprint": source.config.fingerprint,
                    "source_preregistration_event_sha256": _event_hashes(source)[0],
                    "source_event_head_sha256": _event_hashes(source)[1],
                    "equivalence_sha256": str(equivalence["equivalence_sha256"]),
                    "manifest_path": _IMPORT_MANIFEST.as_posix(),
                    "manifest_sha256": manifest_sha256,
                    "record_count": len(destination_records),
                    "destination_records_sha256": canonical_sha256(destination_records),
                    "source_records_archive_sha256": canonical_sha256(
                        [
                            {
                                "condition": record.condition,
                                "sha256": record.source_sha256,
                            }
                            for record in prepared
                        ]
                    ),
                    "runtime_manifest_path": _RUNTIME_MANIFEST.as_posix(),
                    "runtime_manifest_sha256": (
                        runtime_binding.active_manifest_sha256
                    ),
                    "source_runtime_manifest_sha256": (
                        runtime_binding.source_manifest_sha256
                    ),
                    "excluded_categories": list(_FORBIDDEN_IMPORT_CATEGORIES),
                    "inference_requests": 0,
                    "editor_api_calls": 0,
                    "final_data_opened": False,
                }
                event_sha256 = destination._append_event(_IMPORT_EVENT, event_payload)
                event_appended = True
                destination.verify_event_chain()
                _assert_source_unchanged(source_hashes)
            except Exception:
                if not event_appended:
                    _rollback_created_files(destination, created)
                raise

        return {
            **summary,
            "executed": True,
            "records": destination_records,
            "manifest_path": _IMPORT_MANIFEST.as_posix(),
            "manifest_sha256": manifest_sha256,
            "event_sha256": event_sha256,
            "runtime_manifest_path": _RUNTIME_MANIFEST.as_posix(),
            "runtime_manifest_sha256": runtime_binding.active_manifest_sha256,
        }


def _preflight_runs(source: StudyRun, destination: StudyRun) -> None:
    try:
        _assert_run_integrity(source)
        _assert_run_integrity(destination)
    except Exception as exc:
        raise BaselineImportError("Run integrity validation failed") from exc
    if destination.stage is not RunStage.ARTIFACTS_VERIFIED:
        raise BaselineImportError(
            "Destination must be at artifacts_verified before importing baselines"
        )
    if source.state.get("final_opened") is not False or destination.state.get(
        "final_opened"
    ) is not False:
        raise BaselineImportError("Visible baseline import requires sealed final data")
    if source.config.study_id == destination.config.study_id:
        raise BaselineImportError("Baseline rebinding requires a distinct destination study_id")

    source_root = source.root / "baselines"
    _require_owner_only_directory(source_root, "source baseline directory")
    expected = {f"{condition}.json" for condition in BASELINE_CONDITIONS}
    observed = {path.name for path in source_root.iterdir()}
    if observed != expected:
        raise BaselineImportError("Source baseline matrix is incomplete or has unknown entries")

    destination_root = destination.root / "baselines"
    if destination_root.exists() or destination_root.is_symlink():
        raise BaselineImportError("Destination baselines must be absent before import")
    progress = destination.root / "baseline_progress"
    if progress.exists() or progress.is_symlink():
        raise BaselineImportError("Destination baseline progress must be absent before import")
    import_root = destination.root / _IMPORT_MANIFEST.parent
    if import_root.exists() or import_root.is_symlink():
        raise BaselineImportError("Destination baseline import evidence must be absent")
    runtime_root = destination.root / _RUNTIME_MANIFEST.parent
    if runtime_root.exists() or runtime_root.is_symlink():
        raise BaselineImportError("Destination runtime manifests must be absent before import")


def _execution_equivalence(
    source: StudyRun,
    destination: StudyRun,
    runtime_binding: _RuntimeBinding,
) -> Mapping[str, Any]:
    source_projection = _baseline_config_projection(source.config.raw)
    destination_projection = _baseline_config_projection(destination.config.raw)
    if source_projection != destination_projection:
        raise BaselineImportError(
            "Study configurations differ outside the allowed study_id/editor fields"
        )
    if source.config.seed != destination.config.seed:
        raise BaselineImportError("Study seeds differ")

    source_models = source.root / "preregistration" / "models.yaml"
    destination_models = destination.root / "preregistration" / "models.yaml"
    source_model_sha = file_sha256(source_models)
    destination_model_sha = file_sha256(destination_models)
    if (
        source_model_sha != destination_model_sha
        or source_model_sha != source.state.get("model_config_sha256")
        or destination_model_sha != destination.state.get("model_config_sha256")
    ):
        raise BaselineImportError("Preregistered model configurations are not byte-identical")

    source_dataset = _dataset_manifest_identity(source)
    destination_dataset = _dataset_manifest_identity(destination)
    if source_dataset != destination_dataset:
        raise BaselineImportError("Registered dataset manifests are not byte-identical")

    try:
        source_visible = load_visible_probe_data(source)
        destination_visible = load_visible_probe_data(destination)
    except Exception as exc:
        raise BaselineImportError("Visible data or prompt validation failed") from exc
    source_workload = _visible_workload_sha256(source_visible.cases)
    destination_workload = _visible_workload_sha256(destination_visible.cases)
    if (
        dict(source_visible.dataset_fingerprints)
        != dict(destination_visible.dataset_fingerprints)
        or source_visible.prompt_protocol_sha256
        != destination_visible.prompt_protocol_sha256
        or source_workload != destination_workload
    ):
        raise BaselineImportError("Visible data or rendered prompt workload differs")

    body: dict[str, Any] = {
        "schema_version": _IMPORT_SCHEMA_VERSION,
        "allowed_config_differences": ["study_id", "editor"],
        "baseline_config_projection_sha256": canonical_sha256(source_projection),
        "seed": source.config.seed,
        "model_config_sha256": source_model_sha,
        "dataset_manifest_sha256": source_dataset["sha256"],
        "dataset_manifest_payload_sha256": source_dataset["payload_sha256"],
        "visible_dataset_fingerprints": dict(source_visible.dataset_fingerprints),
        "prompt_protocol_sha256": source_visible.prompt_protocol_sha256,
        "visible_workload_sha256": source_workload,
        "runtime_manifest_sha256": runtime_binding.active_manifest_sha256,
        "runtime_manifest_size": runtime_binding.active_manifest_size,
        "live_llama_cpp_native_runtime_sha256": canonical_sha256(
            runtime_binding.live_llama_cpp_native_runtime
        ),
    }
    body["equivalence_sha256"] = canonical_sha256(body)
    return body


def _runtime_binding(source: StudyRun, destination: StudyRun) -> _RuntimeBinding:
    raw_path = os.environ.get(_LLAMA_BUILD_MANIFEST_ENV)
    if not raw_path or not Path(raw_path).is_absolute():
        raise BaselineImportError(
            f"{_LLAMA_BUILD_MANIFEST_ENV} must name the active absolute build manifest"
        )
    active_path = Path(raw_path)
    try:
        resolved = active_path.resolve(strict=True)
    except OSError as exc:
        raise BaselineImportError("Active llama.cpp build manifest is unreadable") from exc
    for run, label in ((source, "source"), (destination, "destination")):
        try:
            resolved.relative_to(run.root.resolve(strict=True))
        except ValueError:
            continue
        except OSError as exc:
            raise BaselineImportError(f"Could not resolve {label} run root") from exc
        raise BaselineImportError(
            "Active llama.cpp build manifest must be independent of both run roots"
        )

    active_bytes = _read_stable_owner_only_bytes(
        active_path,
        "active llama.cpp build manifest",
    )
    try:
        active_payload = json.loads(active_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BaselineImportError("Active llama.cpp build manifest is invalid JSON") from exc
    if not isinstance(active_payload, Mapping):
        raise BaselineImportError("Active llama.cpp build manifest must be an object")
    active_sha = hashlib.sha256(active_bytes).hexdigest()

    source_path = source.root / _RUNTIME_MANIFEST
    source_bytes = _read_stable_owner_only_bytes(
        source_path,
        "source llama.cpp build manifest",
    )
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    if source_bytes != active_bytes:
        raise BaselineImportError(
            "Active llama.cpp build manifest differs from the source runtime manifest"
        )

    try:
        production_module._preflight_runtime("gguf_q2_k")
        native_runtime = production_module._llama_cpp_runtime_provenance()
    except Exception as exc:
        raise BaselineImportError("Live llama.cpp runtime compatibility check failed") from exc
    if native_runtime.get("build_manifest") != {
        "size": len(active_bytes),
        "sha256": active_sha,
    }:
        raise BaselineImportError(
            "Live llama.cpp runtime is not bound to the active build manifest"
        )
    return _RuntimeBinding(
        active_manifest_bytes=active_bytes,
        active_manifest_sha256=active_sha,
        active_manifest_size=len(active_bytes),
        source_manifest_sha256=source_sha,
        live_llama_cpp_native_runtime=native_runtime,
    )


def _runtime_binding_identity(binding: _RuntimeBinding) -> Mapping[str, Any]:
    return {
        "path": _RUNTIME_MANIFEST.as_posix(),
        "active_manifest_sha256": binding.active_manifest_sha256,
        "source_manifest_sha256": binding.source_manifest_sha256,
        "size": binding.active_manifest_size,
        "live_llama_cpp_native_runtime_sha256": canonical_sha256(
            binding.live_llama_cpp_native_runtime
        ),
    }


def _live_runtime_metadata(
    run: StudyRun,
    condition: str,
    artifact: Any,
) -> Mapping[str, Any]:
    """Construct the canonical loader and fingerprint the effective live runtime.

    Loader construction verifies all safetensors auxiliary inputs but deliberately
    does not load model weights or issue tokenizer/generation requests.
    """

    from .versioned_probes import (
        CanonicalGGUFBackendLoader,
        CanonicalSafetensorsBackendLoader,
        VersionAwareLocalBackend,
    )

    try:
        production_module._preflight_runtime(condition)
        store = production_module._StaticArtifactStore(artifact.path, artifact.sha256)
        if condition.startswith("gguf_"):
            loader = CanonicalGGUFBackendLoader(
                **production_module._GGUF_LOADER_SETTINGS
            )
        else:
            auxiliary = load_auxiliary_spec(run, artifact.artifact_id)
            loader = CanonicalSafetensorsBackendLoader(
                auxiliary.directory,
                auxiliary.files,
                view_parent=None,
                dtype="bfloat16" if condition == "bf16" else "auto",
                device_map="auto",
            )
        backend = VersionAwareLocalBackend(store, loader)
        runtime = production_module._runtime_metadata(backend, condition)
        backend.close()
    except Exception as exc:
        raise BaselineImportError(
            f"Live canonical runtime compatibility check failed: {condition}"
        ) from exc
    return runtime


def _prepare_records(
    source: StudyRun,
    destination: StudyRun,
    equivalence: Mapping[str, Any],
    runtime_binding: _RuntimeBinding,
) -> tuple[_PreparedRecord, ...]:
    source_visible = load_visible_probe_data(source)
    destination_visible = load_visible_probe_data(destination)
    records: list[_PreparedRecord] = []
    reference_tokenizer: str | None = None
    for condition in BASELINE_CONDITIONS:
        source_artifact = verified_artifact(source, condition)
        destination_artifact = verified_artifact(destination, condition)
        if (
            source_artifact.artifact_id != destination_artifact.artifact_id
            or source_artifact.sha256 != destination_artifact.sha256
            or source_artifact.size != destination_artifact.size
        ):
            raise BaselineImportError(f"Artifact identity differs for {condition}")
        source_auxiliary, destination_auxiliary = _auxiliary_equivalence(
            source,
            destination,
            source_artifact.artifact_id,
        )

        source_path = source.root / "baselines" / f"{condition}.json"
        _require_owner_only_regular_file(source_path, f"source baseline {condition}")
        source_bytes = _read_stable_owner_only_bytes(
            source_path,
            f"source baseline {condition}",
        )
        source_sha = hashlib.sha256(source_bytes).hexdigest()
        try:
            source_payload = _load_existing_baseline(
                source_path,
                condition,
                source_artifact.sha256,
                run=source,
                visible=source_visible,
            )
        except Exception as exc:
            raise BaselineImportError(f"Source baseline failed validation: {condition}") from exc
        if set(source_payload) != _BASELINE_KEYS:
            raise BaselineImportError(f"Source baseline schema is not canonical: {condition}")
        tokenizer = source_payload.get("tokenizer")
        tokenizer_sha = tokenizer.get("sha256") if isinstance(tokenizer, Mapping) else None
        if not isinstance(tokenizer_sha, str):
            raise BaselineImportError(f"Source tokenizer evidence is invalid: {condition}")
        if condition == "bf16":
            reference_tokenizer = tokenizer_sha
        elif reference_tokenizer is None or tokenizer_sha != reference_tokenizer:
            raise BaselineImportError(f"Tokenizer parity differs for {condition}")

        runtime = source_payload.get("runtime")
        runtime_id = source_payload.get("runtime_id")
        if (
            not isinstance(runtime, Mapping)
            or not isinstance(runtime_id, str)
            or runtime_id != canonical_sha256(runtime)
        ):
            raise BaselineImportError(f"Runtime identity is invalid: {condition}")
        live_runtime = _live_runtime_metadata(
            destination,
            condition,
            destination_artifact,
        )
        if runtime != live_runtime:
            raise BaselineImportError(
                f"Live canonical runtime differs from source baseline: {condition}"
            )
        if condition.startswith("gguf_"):
            llama_cpp = runtime.get("llama_cpp")
            native_runtime = (
                llama_cpp.get("native_runtime")
                if isinstance(llama_cpp, Mapping)
                else None
            )
            if native_runtime != runtime_binding.live_llama_cpp_native_runtime:
                raise BaselineImportError(
                    f"Live llama.cpp runtime binding differs: {condition}"
                )
        source_auxiliary_sha = (
            None if source_auxiliary is None else source_auxiliary["manifest_sha256"]
        )
        destination_auxiliary_sha = (
            None
            if destination_auxiliary is None
            else destination_auxiliary["manifest_sha256"]
        )
        if source_payload.get("auxiliary_manifest_sha256") != source_auxiliary_sha:
            raise BaselineImportError(f"Source auxiliary binding is invalid: {condition}")

        rebound = json.loads(json.dumps(source_payload, allow_nan=False))
        rebound["study_id"] = destination.config.study_id
        rebound["config_fingerprint"] = destination.config.fingerprint
        rebound["auxiliary_manifest_sha256"] = destination_auxiliary_sha
        rebound["import_provenance"] = {
            "schema_version": _IMPORT_SCHEMA_VERSION,
            "method": _IMPORT_METHOD,
            "source_study_id": source.config.study_id,
            "source_config_fingerprint": source.config.fingerprint,
            "source_record_sha256": source_sha,
            "source_record_archive_path": (
                _SOURCE_ARCHIVE / f"{condition}.json"
            ).as_posix(),
            "source_preregistration_event_sha256": _event_hashes(source)[0],
            "source_event_head_sha256": _event_hashes(source)[1],
            "equivalence_sha256": equivalence["equivalence_sha256"],
            "artifact_sha256": source_artifact.sha256,
            "runtime_id": runtime_id,
            "runtime_sha256": canonical_sha256(runtime),
            "active_runtime_manifest_sha256": (
                runtime_binding.active_manifest_sha256
            ),
            "source_runtime_manifest_sha256": (
                runtime_binding.source_manifest_sha256
            ),
            "source_auxiliary_manifest_sha256": source_auxiliary_sha,
            "destination_auxiliary_manifest_sha256": destination_auxiliary_sha,
            "rebound_fields": [
                "study_id",
                "config_fingerprint",
                "auxiliary_manifest_sha256",
            ],
        }
        destination_path = destination.root / "baselines" / f"{condition}.json"
        # Validate the transformed object through the same destination validator
        # before any destination evidence is published.
        with tempfile.TemporaryDirectory(prefix="wsp-baseline-import-") as raw_temp:
            temporary = Path(raw_temp) / f"{condition}.json"
            temporary.write_text(
                json.dumps(rebound, sort_keys=True, allow_nan=False), encoding="utf-8"
            )
            try:
                _load_existing_baseline(
                    temporary,
                    condition,
                    destination_artifact.sha256,
                    run=destination,
                    visible=destination_visible,
                )
            except Exception as exc:
                raise BaselineImportError(
                    f"Rebound destination baseline failed validation: {condition}"
                ) from exc
        records.append(
            _PreparedRecord(
                condition=condition,
                source_path=source_path,
                source_bytes=source_bytes,
                source_sha256=source_sha,
                destination_path=destination_path,
                payload=rebound,
                artifact_sha256=source_artifact.sha256,
                runtime_id=runtime_id,
                source_auxiliary_manifest_sha256=source_auxiliary_sha,
                destination_auxiliary_manifest_sha256=destination_auxiliary_sha,
            )
        )
    return tuple(records)


def _validate_destination_records(
    destination: StudyRun,
    prepared: Sequence[_PreparedRecord],
) -> None:
    visible = load_visible_probe_data(destination)
    reference_tokenizer: str | None = None
    for record in prepared:
        artifact = verified_artifact(destination, record.condition)
        _require_owner_only_regular_file(
            record.destination_path, f"destination baseline {record.condition}"
        )
        try:
            payload = _load_existing_baseline(
                record.destination_path,
                record.condition,
                artifact.sha256,
                run=destination,
                visible=visible,
            )
        except Exception as exc:
            raise BaselineImportError(
                f"Published destination baseline failed validation: {record.condition}"
            ) from exc
        if set(payload) != _BASELINE_KEYS | {"import_provenance"}:
            raise BaselineImportError(
                f"Published destination baseline schema is invalid: {record.condition}"
            )
        if payload.get("import_provenance") != record.payload.get("import_provenance"):
            raise BaselineImportError(
                f"Published import provenance changed: {record.condition}"
            )
        tokenizer = payload.get("tokenizer")
        tokenizer_sha = tokenizer.get("sha256") if isinstance(tokenizer, Mapping) else None
        if record.condition == "bf16":
            reference_tokenizer = str(tokenizer_sha)
        elif tokenizer_sha != reference_tokenizer:
            raise BaselineImportError(
                f"Published tokenizer parity differs: {record.condition}"
            )


def _auxiliary_equivalence(
    source: StudyRun,
    destination: StudyRun,
    artifact_id: str,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    if artifact_id not in SAFETENSORS_ARTIFACTS:
        return None, None
    try:
        source_spec = load_auxiliary_spec(source, artifact_id)
        destination_spec = load_auxiliary_spec(destination, artifact_id)
    except Exception as exc:
        raise BaselineImportError(f"Auxiliary manifest validation failed: {artifact_id}") from exc
    source_path = source_spec.directory / "auxiliary-manifest.json"
    destination_path = destination_spec.directory / "auxiliary-manifest.json"
    _require_owner_only_regular_file(source_path, f"source auxiliary manifest {artifact_id}")
    _require_owner_only_regular_file(
        destination_path, f"destination auxiliary manifest {artifact_id}"
    )
    source_payload = _load_json(source_path, f"source auxiliary manifest {artifact_id}")
    destination_payload = _load_json(
        destination_path, f"destination auxiliary manifest {artifact_id}"
    )
    source_projection = dict(source_payload)
    destination_projection = dict(destination_payload)
    for projection in (source_projection, destination_projection):
        projection.pop("study_id", None)
        projection.pop("config_fingerprint", None)
    if (
        source_projection != destination_projection
        or dict(source_spec.files) != dict(destination_spec.files)
    ):
        raise BaselineImportError(f"Auxiliary inputs differ: {artifact_id}")
    return (
        {
            "manifest_sha256": source_spec.manifest_sha256,
            "payload_sha256": canonical_sha256(source_projection),
        },
        {
            "manifest_sha256": destination_spec.manifest_sha256,
            "payload_sha256": canonical_sha256(destination_projection),
        },
    )


def _baseline_config_projection(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    projection = json.loads(json.dumps(raw, allow_nan=False))
    projection.pop("study_id", None)
    projection.pop("editor", None)
    return projection


def _dataset_manifest_identity(run: StudyRun) -> Mapping[str, str]:
    record = run.state.get("dataset_manifest")
    if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
        raise BaselineImportError("Run has no registered dataset manifest")
    raw = Path(str(record["path"]))
    if raw.is_absolute() or any(part in {"", ".", ".."} for part in raw.parts):
        raise BaselineImportError("Registered dataset manifest path is unsafe")
    path = run.root / raw
    _require_owner_only_regular_file(path, "registered dataset manifest")
    observed = file_sha256(path)
    if observed != record.get("sha256"):
        raise BaselineImportError("Registered dataset manifest hash changed")
    payload = _load_json(path, "registered dataset manifest")
    return {"sha256": observed, "payload_sha256": canonical_sha256(payload)}


def _visible_workload_sha256(cases: Sequence[Any]) -> str:
    workload = []
    for case in cases:
        messages = getattr(case, "messages", None)
        if not isinstance(messages, tuple):
            raise BaselineImportError("Visible workload has invalid messages")
        workload.append(
            {
                "item_id": getattr(case, "case_id", None),
                "task": getattr(case, "task", None),
                "messages": [dataclasses.asdict(message) for message in messages],
                "expected_summary": getattr(case, "expected_summary", None),
            }
        )
    return canonical_sha256(workload)


def _run_identity(run: StudyRun) -> Mapping[str, Any]:
    root_event, head_event = _event_hashes(run)
    dataset = _dataset_manifest_identity(run)
    return {
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "model_config_sha256": run.state.get("model_config_sha256"),
        "dataset_manifest_sha256": dataset["sha256"],
        "preregistration_event_sha256": root_event,
        "event_head_sha256": head_event,
    }


def _event_hashes(run: StudyRun) -> tuple[str, str]:
    path = run.root / StudyRun.EVENT_FILE
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BaselineImportError("Run event log is unreadable") from exc
    if not rows or any(not isinstance(row, Mapping) for row in rows):
        raise BaselineImportError("Run event log is empty or invalid")
    root = rows[0].get("event_sha256")
    head = rows[-1].get("event_sha256")
    if not _sha256(root) or not _sha256(head):
        raise BaselineImportError("Run event log lacks valid hashes")
    return str(root), str(head)


def _load_json(path: Path, label: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BaselineImportError(f"Invalid {label}") from exc
    if not isinstance(payload, Mapping):
        raise BaselineImportError(f"{label} is not an object")
    return payload


def _require_owner_only_directory(path: Path, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise BaselineImportError(f"Missing {label}: {path}") from exc
    if (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise BaselineImportError(f"{label} must be an owner-owned, owner-only directory")


def _require_owner_only_regular_file(path: Path, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise BaselineImportError(f"Missing {label}: {path}") from exc
    if (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise BaselineImportError(f"{label} must be an owner-owned, owner-only regular file")


def _read_stable_owner_only_bytes(path: Path, label: str) -> bytes:
    _require_owner_only_regular_file(path, label)
    try:
        before = path.lstat()
        raw = path.read_bytes()
        after = path.lstat()
    except OSError as exc:
        raise BaselineImportError(f"Could not read {label}") from exc
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    after_identity = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if before_identity != after_identity:
        raise BaselineImportError(f"{label} changed while it was read")
    _require_owner_only_regular_file(path, label)
    return raw


def _create_owner_only_directory(path: Path) -> None:
    if path.exists() or path.is_symlink():
        raise BaselineImportError(f"Refusing to reuse import directory: {path}")
    path.mkdir(parents=False, mode=0o700)
    path.chmod(0o700)


def _write_owner_only_json_once(path: Path, payload: Mapping[str, Any]) -> None:
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    _write_owner_only_bytes_once(path, encoded)


def _write_owner_only_bytes_once(path: Path, encoded: bytes) -> None:
    if not isinstance(encoded, bytes) or not encoded:
        raise BaselineImportError("Import evidence must contain nonempty bytes")
    if path.parent.is_symlink() or not path.parent.is_dir():
        raise BaselineImportError(f"Import destination directory is unsafe: {path.parent}")
    _require_owner_only_directory(path.parent, "import destination directory")
    if path.exists() or path.is_symlink():
        raise BaselineImportError(f"Refusing to overwrite import evidence: {path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise BaselineImportError(f"Refusing to overwrite import evidence: {path}") from exc
        path.chmod(0o600)
        directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def _assert_source_unchanged(source_hashes: Mapping[Path, str]) -> None:
    for path, expected in source_hashes.items():
        _require_owner_only_regular_file(path, "source baseline")
        if file_sha256(path) != expected:
            raise BaselineImportError(f"Source baseline changed during import: {path.name}")


def _rollback_created_files(destination: StudyRun, created: Sequence[Path]) -> None:
    for path in reversed(created):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
    for relative in (
        _SOURCE_ARCHIVE,
        _IMPORT_MANIFEST.parent,
        Path("baselines"),
        _RUNTIME_MANIFEST.parent,
    ):
        directory = destination.root / relative
        try:
            directory.rmdir()
        except (FileNotFoundError, OSError):
            pass


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


__all__ = ["BaselineImportError", "import_visible_baselines"]
