"""Version-aware inference binding for editor development probes.

Packed TensorStores publish immutable copy-on-write artifacts.  This module
binds a local inference backend to the store's *current* path and SHA-256
version token.  The backend is retained while that identity is unchanged and
is closed before a different version is loaded.

The wrapper deliberately requires binding evidence from the loader.  Merely
constructing a backend after a commit is insufficient: the artifact binding
must be derived by a loader and must match the store token.  Canonical loaders
below do not accept artifact-path claims from a constructed backend.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Protocol, TypeVar

from .inference import (
    ChatMessage,
    GenerationResult,
    GenerationSettings,
    LlamaCppBackend,
    LocalBackend,
    PreparedPrompt,
    TransformersBackend,
)
from .probes import BalancedProbeRunner, ProbeCase

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HASH_CHUNK_SIZE = 8 * 1024 * 1024
VERSIONED_BACKEND_PROTOCOL = "wsp.sha256-path-backend/v1"
TRUSTED_ARTIFACT_LOADER_PROTOCOL = "wsp.canonical-artifact-loader/v1"
BackendT = TypeVar("BackendT", bound=LocalBackend)


class VersionedProbeError(RuntimeError):
    """The store/backend binding could not be proven safe for a probe."""


class VersionedArtifactStore(Protocol):
    """Artifact identity required by :class:`VersionAwareLocalBackend`.

    ``current_version_token`` is the lowercase SHA-256 of ``current_path``.
    Stores must change the token whenever bytes change.  A path change is also
    a new load identity even when the bytes (and therefore token) are equal.
    """

    @property
    def current_path(self) -> Path: ...

    @property
    def current_version_token(self) -> str: ...


@dataclasses.dataclass(frozen=True, slots=True)
class ArtifactBinding:
    """Path/hash evidence reported by a newly loaded inference backend."""

    path: Path
    sha256: str

    def __post_init__(self) -> None:
        try:
            normalized_path = Path(self.path).expanduser().resolve()
        except (TypeError, ValueError, OSError) as exc:
            raise VersionedProbeError("backend binding path is invalid") from exc
        if not _SHA256_RE.fullmatch(self.sha256):
            raise VersionedProbeError(
                "backend binding SHA-256 must be 64 lowercase hexadecimal characters"
            )
        object.__setattr__(self, "path", normalized_path)


@dataclasses.dataclass(frozen=True, slots=True)
class _FileFingerprint:
    device: int
    inode: int
    size: int
    modified_ns: int
    changed_ns: int

    @classmethod
    def read(cls, path: Path) -> _FileFingerprint:
        try:
            value = path.stat()
        except OSError as exc:
            raise VersionedProbeError(f"versioned artifact is not stat-able: {path}") from exc
        if not path.is_file():
            raise VersionedProbeError(f"versioned artifact is not a regular file: {path}")
        return cls(
            device=int(value.st_dev),
            inode=int(value.st_ino),
            size=int(value.st_size),
            modified_ns=int(value.st_mtime_ns),
            changed_ns=int(value.st_ctime_ns),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class ArtifactSnapshot:
    """Stable content identity passed to an artifact-aware backend loader."""

    path: Path
    version_token: str
    sha256: str
    size: int
    _fingerprint: _FileFingerprint = dataclasses.field(repr=False)

    def __post_init__(self) -> None:
        if self.version_token != self.sha256 or not _SHA256_RE.fullmatch(self.sha256):
            raise VersionedProbeError("artifact version token must equal its lowercase SHA-256")
        if self.size < 0 or self.size != self._fingerprint.size:
            raise VersionedProbeError("artifact snapshot size is inconsistent")

    @property
    def binding(self) -> ArtifactBinding:
        return ArtifactBinding(self.path, self.sha256)


@dataclasses.dataclass(slots=True)
class LoadedArtifactBackend:
    """One loaded backend, its binding evidence, and an idempotent unloader."""

    backend: LocalBackend
    binding: ArtifactBinding
    unload: Callable[[], None]
    _closed: bool = dataclasses.field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.binding, ArtifactBinding):
            raise TypeError("binding must be an ArtifactBinding")
        if not callable(self.unload):
            raise TypeError("unload must be callable")
        if not isinstance(getattr(self.backend, "name", None), str):
            raise TypeError("loaded backend must expose a string name")
        if not callable(getattr(self.backend, "generate", None)) or not callable(
            getattr(self.backend, "tokenize_chat", None)
        ):
            raise TypeError("loaded backend does not implement LocalBackend")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.unload()


class ArtifactBackendLoader(Protocol):
    """Load a backend and report the exact artifact it bound."""

    name: str

    def load(self, snapshot: ArtifactSnapshot) -> LoadedArtifactBackend: ...


class CanonicalArtifactBackendLoader:
    """Marker base for loaders whose production path is internally derived.

    Passing an injectable backend constructor is useful for isolated tests but
    intentionally removes the paid-session trust marker.  Call
    :func:`is_trusted_canonical_loader` rather than relying only on this base
    class when admitting a paid session.
    """

    name: str

    def __init__(self, *, uses_production_backend: bool) -> None:
        self._uses_production_backend = uses_production_backend

    @property
    def trusted_for_paid_sessions(self) -> bool:
        return self._uses_production_backend

    @property
    def trusted_loader_protocol(self) -> str | None:
        if not self._uses_production_backend:
            return None
        return TRUSTED_ARTIFACT_LOADER_PROTOCOL


class CanonicalGGUFBackendLoader(CanonicalArtifactBackendLoader):
    """Load llama.cpp from the exact GGUF path in the verified snapshot."""

    name = "canonical-gguf"

    def __init__(
        self,
        *,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        n_threads: int = 16,
        n_threads_batch: int = 16,
        chat_format: str | None = None,
        backend_constructor: Callable[..., BackendT] | None = None,
    ) -> None:
        if isinstance(n_ctx, bool) or not isinstance(n_ctx, int) or n_ctx <= 0:
            raise ValueError("n_ctx must be a positive integer")
        if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int):
            raise ValueError("n_gpu_layers must be an integer")
        if isinstance(n_threads, bool) or not isinstance(n_threads, int) or n_threads <= 0:
            raise ValueError("n_threads must be a positive integer")
        if (
            isinstance(n_threads_batch, bool)
            or not isinstance(n_threads_batch, int)
            or n_threads_batch <= 0
        ):
            raise ValueError("n_threads_batch must be a positive integer")
        if chat_format is not None and not isinstance(chat_format, str):
            raise TypeError("chat_format must be a string or None")
        if backend_constructor is not None and not callable(backend_constructor):
            raise TypeError("backend_constructor must be callable")
        super().__init__(uses_production_backend=backend_constructor is None)
        self._backend_constructor = backend_constructor
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.n_threads = n_threads
        self.n_threads_batch = n_threads_batch
        self.chat_format = chat_format

    def load(self, snapshot: ArtifactSnapshot) -> LoadedArtifactBackend:
        if snapshot.path.suffix.lower() != ".gguf":
            raise VersionedProbeError("canonical GGUF loader requires a .gguf artifact")
        backend: LocalBackend | None = None
        try:
            constructor = self._backend_constructor or LlamaCppBackend
            backend = constructor(
                snapshot.path,
                n_ctx=self.n_ctx,
                n_gpu_layers=self.n_gpu_layers,
                n_threads=self.n_threads,
                n_threads_batch=self.n_threads_batch,
                chat_format=self.chat_format,
            )
            _require_closeable_backend(backend)
            # Binding evidence is derived from the requested snapshot path,
            # never from a backend- or caller-reported model path.
            digest, _ = _sha256_file_stable(snapshot.path)
            return LoadedArtifactBackend(
                backend=backend,
                binding=ArtifactBinding(snapshot.path, digest),
                unload=lambda: _close_backend(backend),
            )
        except Exception as exc:
            if backend is not None:
                try:
                    _close_backend(backend)
                except Exception as close_exc:  # pragma: no cover - rare double failure
                    exc.add_note(f"backend cleanup also failed: {close_exc}")
            raise


_REQUIRED_AUXILIARY_FILES = frozenset({"config.json", "tokenizer_config.json"})
_TOKENIZER_PAYLOAD_FILES = frozenset(
    {"tokenizer.json", "tokenizer.model", "spiece.model", "vocab.json", "vocab.txt"}
)
_FORBIDDEN_AUXILIARY_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".gguf",
    ".py",
    ".pyc",
    ".so",
    ".dll",
    ".dylib",
)


class CanonicalSafetensorsBackendLoader(CanonicalArtifactBackendLoader):
    """Load one exact AWQ/GPTQ safetensors artifact in an owned local view.

    The view contains one hard-linked ``model.safetensors`` and only manifest-
    pinned configuration/tokenizer files.  No model weight, index, or remote
    Python code is accepted as an auxiliary file.
    """

    name = "canonical-safetensors"

    def __init__(
        self,
        auxiliary_directory: str | os.PathLike[str],
        auxiliary_files: Mapping[str, str],
        *,
        view_parent: str | os.PathLike[str] | None = None,
        dtype: str = "auto",
        device_map: str = "auto",
        backend_constructor: Callable[..., BackendT] | None = None,
    ) -> None:
        if backend_constructor is not None and not callable(backend_constructor):
            raise TypeError("backend_constructor must be callable")
        super().__init__(uses_production_backend=backend_constructor is None)
        self._backend_constructor = backend_constructor
        self._auxiliary_directory = _resolve_directory(
            auxiliary_directory, label="auxiliary directory"
        )
        self._auxiliary_files = _normalize_auxiliary_manifest(auxiliary_files)
        self._view_parent = (
            None
            if view_parent is None
            else _resolve_directory(view_parent, label="model-view parent")
        )
        if not isinstance(dtype, str) or not dtype:
            raise ValueError("dtype must be a nonempty string")
        if not isinstance(device_map, str) or not device_map:
            raise ValueError("device_map must be a nonempty string")
        self.dtype = dtype
        self.device_map = device_map
        encoded_manifest = json.dumps(
            self._auxiliary_files,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        self.auxiliary_manifest_sha256 = hashlib.sha256(encoded_manifest).hexdigest()
        # Reject missing or already-tampered inputs before a costly model load;
        # every file is verified again while copying each model view.
        self._verify_auxiliary_sources()

    @property
    def auxiliary_directory(self) -> Path:
        return self._auxiliary_directory

    @property
    def auxiliary_files(self) -> Mapping[str, str]:
        return dict(self._auxiliary_files)

    def _source_path(self, relative_name: str) -> Path:
        relative = PurePosixPath(relative_name)
        source = self._auxiliary_directory.joinpath(*relative.parts)
        cursor = self._auxiliary_directory
        for part in relative.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise VersionedProbeError(
                    f"auxiliary manifest path may not traverse a symlink: {relative_name}"
                )
        try:
            resolved = source.resolve(strict=True)
            resolved.relative_to(self._auxiliary_directory)
        except (OSError, ValueError) as exc:
            raise VersionedProbeError(
                f"auxiliary manifest file is missing or escapes its root: {relative_name}"
            ) from exc
        if not resolved.is_file():
            raise VersionedProbeError(
                f"auxiliary manifest entry is not a regular file: {relative_name}"
            )
        return resolved

    def _verify_auxiliary_sources(self) -> None:
        for relative_name, expected_hash in self._auxiliary_files.items():
            actual_hash, _ = _sha256_file_stable(self._source_path(relative_name))
            if actual_hash != expected_hash:
                raise VersionedProbeError(f"auxiliary file SHA-256 mismatch: {relative_name}")

    def _create_view(self, snapshot: ArtifactSnapshot) -> tuple[Path, Path]:
        parent = self._view_parent or snapshot.path.parent
        try:
            raw_view = tempfile.mkdtemp(prefix=".wsp-model-view-", dir=str(parent))
            view = Path(raw_view).resolve(strict=True)
            view.chmod(0o700)
        except OSError as exc:
            raise VersionedProbeError("could not create a private local model view") from exc

        try:
            for relative_name, expected_hash in self._auxiliary_files.items():
                source = self._source_path(relative_name)
                destination = view.joinpath(*PurePosixPath(relative_name).parts)
                _copy_verified_file(source, destination, expected_hash)

            model_link = view / "model.safetensors"
            try:
                os.link(snapshot.path, model_link, follow_symlinks=False)
            except OSError as exc:
                raise VersionedProbeError(
                    "could not hard-link the exact safetensors snapshot into its local view; "
                    "choose a view_parent on the artifact filesystem"
                ) from exc
            source_stat = snapshot.path.stat()
            link_stat = model_link.stat()
            if not stat.S_ISREG(link_stat.st_mode) or (
                source_stat.st_dev,
                source_stat.st_ino,
            ) != (link_stat.st_dev, link_stat.st_ino):
                raise VersionedProbeError("safetensors model view is not the exact snapshot inode")
            digest, _ = _sha256_file_stable(model_link)
            if digest != snapshot.sha256:
                raise VersionedProbeError(
                    "safetensors model view does not match the snapshot SHA-256"
                )
            return view, model_link
        except Exception as exc:
            try:
                _remove_model_view(view)
            except Exception as cleanup_exc:  # pragma: no cover - rare double failure
                exc.add_note(f"model-view cleanup also failed: {cleanup_exc}")
            raise

    def load(self, snapshot: ArtifactSnapshot) -> LoadedArtifactBackend:
        if snapshot.path.suffix.lower() != ".safetensors":
            raise VersionedProbeError(
                "canonical safetensors loader requires a .safetensors artifact"
            )
        view: Path | None = None
        backend: LocalBackend | None = None
        try:
            self._verify_auxiliary_sources()
            view, model_link = self._create_view(snapshot)
            constructor = self._backend_constructor or TransformersBackend
            backend = constructor(
                str(view),
                dtype=self.dtype,
                device_map=self.device_map,
                trust_remote_code=False,
                local_files_only=True,
                use_safetensors=True,
            )
            _require_closeable_backend(backend)
            # Detect source-inode mutation during model construction.  The
            # outer version-aware wrapper separately rechecks current_path.
            digest, _ = _sha256_file_stable(model_link)
            if digest != snapshot.sha256:
                raise VersionedProbeError(
                    "safetensors snapshot changed while its backend was loaded"
                )
            return LoadedArtifactBackend(
                backend=backend,
                binding=ArtifactBinding(snapshot.path, digest),
                unload=lambda: _close_backend_and_remove_view(backend, view),
            )
        except Exception as exc:
            if backend is not None:
                try:
                    _close_backend(backend)
                except Exception as close_exc:  # pragma: no cover - rare double failure
                    exc.add_note(f"backend cleanup also failed: {close_exc}")
            if view is not None and view.exists():
                try:
                    _remove_model_view(view)
                except Exception as cleanup_exc:  # pragma: no cover - rare double failure
                    exc.add_note(f"model-view cleanup also failed: {cleanup_exc}")
            raise


def is_trusted_canonical_loader(loader: object) -> bool:
    """Return whether ``loader`` is an unmodified production loader instance."""

    return type(loader) in {
        CanonicalGGUFBackendLoader,
        CanonicalSafetensorsBackendLoader,
    } and (
        loader.trusted_for_paid_sessions is True  # type: ignore[union-attr]
        and loader.trusted_loader_protocol == TRUSTED_ARTIFACT_LOADER_PROTOCOL  # type: ignore[union-attr]
    )


class PathBoundBackendLoader:
    """Adapt a local backend factory to the verified loader protocol.

    The factory receives the complete expected snapshot.  ``bound_path`` must
    derive the artifact path from the constructed backend itself; the loader
    independently hashes that reported path.  This works for GGUF and
    safetensors backends without making format-specific assumptions.
    """

    def __init__(
        self,
        factory: Callable[[ArtifactSnapshot], BackendT],
        *,
        bound_path: Callable[[BackendT], str | os.PathLike[str]],
        unload: Callable[[BackendT], None],
        name: str = "path-bound",
    ) -> None:
        if not callable(factory) or not callable(bound_path) or not callable(unload):
            raise TypeError("factory, bound_path, and unload must be callable")
        if not isinstance(name, str) or not name:
            raise ValueError("loader name must be a nonempty string")
        self._factory = factory
        self._bound_path = bound_path
        self._unload = unload
        self.name = name

    def load(self, snapshot: ArtifactSnapshot) -> LoadedArtifactBackend:
        backend: BackendT | None = None
        try:
            backend = self._factory(snapshot)
            path = _resolve_artifact_path(self._bound_path(backend))
            binding = ArtifactBinding(path, _sha256_file_stable(path)[0])
            return LoadedArtifactBackend(
                backend=backend,
                binding=binding,
                unload=lambda: self._unload(backend),
            )
        except Exception as exc:
            if backend is not None:
                try:
                    self._unload(backend)
                except Exception as unload_exc:  # pragma: no cover - rare double failure
                    exc.add_note(f"backend cleanup also failed: {unload_exc}")
            raise


@dataclasses.dataclass(frozen=True, slots=True)
class _ArtifactIdentity:
    path: Path
    token: str


class VersionAwareLocalBackend:
    """A ``LocalBackend`` that tracks a copy-on-write TensorStore artifact."""

    def __init__(
        self,
        store: VersionedArtifactStore,
        loader: ArtifactBackendLoader,
    ) -> None:
        if not callable(getattr(loader, "load", None)):
            raise TypeError("loader must implement load(snapshot)")
        loader_name = getattr(loader, "name", None)
        if not isinstance(loader_name, str) or not loader_name:
            raise TypeError("loader must expose a nonempty string name")
        self._store = store
        self._loader = loader
        self._loaded: LoadedArtifactBackend | None = None
        self._snapshot: ArtifactSnapshot | None = None
        self._lock = threading.RLock()
        self._reload_count = 0
        self.name = f"version-aware:{loader_name}"
        self.versioned_artifact_protocol = VERSIONED_BACKEND_PROTOCOL

    @property
    def reload_count(self) -> int:
        return self._reload_count

    @property
    def artifact_store(self) -> VersionedArtifactStore:
        """The exact store whose current artifact this backend follows."""

        return self._store

    @property
    def artifact_loader(self) -> ArtifactBackendLoader:
        """The loader used to establish the current backend binding."""

        return self._loader

    @property
    def loaded_snapshot(self) -> ArtifactSnapshot | None:
        return self._snapshot

    @property
    def model(self) -> object:
        """Expose the exact live model for the BF16 sparse-store binding only.

        Packed stores never use this property.  Loading still passes through the
        canonical snapshot gate, and :meth:`close` retains ownership of the
        backend and its private model view.
        """

        with self._lock:
            backend, _snapshot = self._ensure_loaded()
            model = getattr(backend, "model", None)
            if model is None:
                raise VersionedProbeError("loaded backend does not expose a live model")
            return model

    def _read_identity(self) -> _ArtifactIdentity:
        try:
            first_path = _resolve_artifact_path(self._store.current_path)
            first_token = self._store.current_version_token
            second_path = _resolve_artifact_path(self._store.current_path)
            second_token = self._store.current_version_token
        except VersionedProbeError:
            raise
        except Exception as exc:
            raise VersionedProbeError("store did not expose a readable artifact identity") from exc
        if first_path != second_path or first_token != second_token:
            raise VersionedProbeError("store artifact identity changed while it was read")
        if not isinstance(first_token, str) or not _SHA256_RE.fullmatch(first_token):
            raise VersionedProbeError("store current_version_token must be a lowercase SHA-256")
        return _ArtifactIdentity(first_path, first_token)

    def _capture_snapshot(self, identity: _ArtifactIdentity) -> ArtifactSnapshot:
        digest, fingerprint = _sha256_file_stable(identity.path)
        if digest != identity.token:
            raise VersionedProbeError(
                "store version token does not match the current artifact SHA-256"
            )
        if self._read_identity() != identity:
            raise VersionedProbeError("store artifact changed while it was hashed")
        return ArtifactSnapshot(
            path=identity.path,
            version_token=identity.token,
            sha256=digest,
            size=fingerprint.size,
            _fingerprint=fingerprint,
        )

    def _close_loaded(self) -> None:
        loaded = self._loaded
        self._loaded = None
        self._snapshot = None
        if loaded is None:
            return
        try:
            loaded.close()
        except Exception as exc:
            raise VersionedProbeError("failed to unload the previous inference backend") from exc

    @staticmethod
    def _validate_binding(loaded: LoadedArtifactBackend, snapshot: ArtifactSnapshot) -> None:
        if not isinstance(loaded, LoadedArtifactBackend):
            raise VersionedProbeError("loader must return LoadedArtifactBackend")
        if loaded.binding.path != snapshot.path:
            raise VersionedProbeError(
                "reloaded backend bound a different artifact path: "
                f"expected {snapshot.path}, found {loaded.binding.path}"
            )
        if loaded.binding.sha256 != snapshot.sha256:
            raise VersionedProbeError(
                "reloaded backend bound artifact bytes with the wrong SHA-256"
            )

    def _assert_snapshot_current(self, snapshot: ArtifactSnapshot) -> ArtifactSnapshot:
        identity = self._read_identity()
        expected = _ArtifactIdentity(snapshot.path, snapshot.version_token)
        if identity != expected:
            raise VersionedProbeError("store artifact changed during backend use")
        fingerprint = _FileFingerprint.read(snapshot.path)
        if fingerprint == snapshot._fingerprint:
            return snapshot
        # Metadata or inode changed without a published version transition.
        # Hash once to distinguish harmless metadata churn from byte mutation.
        refreshed = self._capture_snapshot(identity)
        if refreshed.sha256 != snapshot.sha256:
            raise VersionedProbeError("artifact bytes changed without a new version token")
        return refreshed

    def _ensure_loaded(self) -> tuple[LocalBackend, ArtifactSnapshot]:
        identity = self._read_identity()
        if self._loaded is not None and self._snapshot is not None:
            current = _ArtifactIdentity(self._snapshot.path, self._snapshot.version_token)
            if current == identity:
                try:
                    self._snapshot = self._assert_snapshot_current(self._snapshot)
                except Exception:
                    self._close_loaded()
                    raise
                return self._loaded.backend, self._snapshot
            self._close_loaded()

        snapshot = self._capture_snapshot(identity)
        candidate: LoadedArtifactBackend | None = None
        try:
            candidate = self._loader.load(snapshot)
            self._validate_binding(candidate, snapshot)
            snapshot = self._assert_snapshot_current(snapshot)
        except Exception as exc:
            if candidate is not None:
                try:
                    candidate.close()
                except Exception as close_exc:  # pragma: no cover - rare double failure
                    exc.add_note(f"rejected backend cleanup also failed: {close_exc}")
            if isinstance(exc, VersionedProbeError):
                raise
            raise VersionedProbeError("artifact backend reload failed") from exc
        self._loaded = candidate
        self._snapshot = snapshot
        self._reload_count += 1
        return candidate.backend, snapshot

    def _post_call_gate(self, snapshot: ArtifactSnapshot) -> None:
        try:
            self._snapshot = self._assert_snapshot_current(snapshot)
        except Exception:
            self._close_loaded()
            raise

    def generate(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        with self._lock:
            backend, snapshot = self._ensure_loaded()
            results = backend.generate(conversations, settings)
            self._post_call_gate(snapshot)
            return results

    def generate_prepared(
        self,
        prompts: Sequence[PreparedPrompt],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        with self._lock:
            backend, snapshot = self._ensure_loaded()
            generate = getattr(backend, "generate_prepared", None)
            if not callable(generate):
                raise VersionedProbeError("loaded backend does not expose generate_prepared")
            results = generate(prompts, settings)
            self._post_call_gate(snapshot)
            return results

    def prepare_chat(self, conversation: Sequence[ChatMessage]) -> PreparedPrompt:
        with self._lock:
            backend, snapshot = self._ensure_loaded()
            prepare = getattr(backend, "prepare_chat", None)
            if not callable(prepare):
                raise VersionedProbeError("loaded backend does not expose prepare_chat")
            prepared = prepare(conversation)
            self._post_call_gate(snapshot)
            if not isinstance(prepared, PreparedPrompt):
                raise VersionedProbeError("loaded backend returned an invalid prepared prompt")
            return prepared

    def tokenize_chat(self, conversation: Sequence[ChatMessage]) -> list[int]:
        with self._lock:
            backend, snapshot = self._ensure_loaded()
            tokens = backend.tokenize_chat(conversation)
            self._post_call_gate(snapshot)
            return tokens

    def render_chat(self, conversation: Sequence[ChatMessage]) -> str:
        with self._lock:
            backend, snapshot = self._ensure_loaded()
            render = getattr(backend, "render_chat", None)
            if not callable(render):
                raise VersionedProbeError("loaded backend does not expose render_chat")
            rendered = render(conversation)
            self._post_call_gate(snapshot)
            if not isinstance(rendered, str):
                raise VersionedProbeError("loaded backend returned a non-text chat rendering")
            return rendered

    def runtime_execution_metadata(self) -> Mapping[str, object]:
        """Load and attest the effective backend/runtime before provenance sealing."""

        with self._lock:
            backend, snapshot = self._ensure_loaded()
            describe = getattr(backend, "runtime_execution_metadata", None)
            if not callable(describe):
                raise VersionedProbeError(
                    "loaded backend does not expose runtime execution metadata"
                )
            effective = describe()
            if not isinstance(effective, Mapping) or not effective:
                raise VersionedProbeError("loaded backend runtime metadata is invalid")
            loader_config = {
                field: getattr(self._loader, field)
                for field in (
                    "n_ctx",
                    "n_gpu_layers",
                    "n_threads",
                    "n_threads_batch",
                    "chat_format",
                    "dtype",
                    "device_map",
                    "auxiliary_manifest_sha256",
                )
                if hasattr(self._loader, field)
            }
            self._post_call_gate(snapshot)
            return {
                "versioned_backend_protocol": self.versioned_artifact_protocol,
                "canonical_loader_protocol": getattr(self._loader, "trusted_loader_protocol", None),
                "loader_name": getattr(self._loader, "name", None),
                "loader_config": loader_config,
                "loaded_snapshot_sha256": snapshot.sha256,
                "loaded_snapshot_size": snapshot.size,
                "effective_backend": dict(effective),
            }

    def close(self) -> None:
        with self._lock:
            self._close_loaded()

    def __enter__(self) -> VersionAwareLocalBackend:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def build_version_aware_probe_runner(
    store: VersionedArtifactStore,
    loader: ArtifactBackendLoader,
    gsm8k_cases: Sequence[ProbeCase],
    ifeval_cases: Sequence[ProbeCase],
    *,
    max_new_tokens: int = 768,
    task_max_new_tokens: Mapping[str, int] | None = None,
    failure_sample_cap: int = 8,
) -> BalancedProbeRunner:
    """Construct an unchanged ``BalancedProbeRunner`` over a versioned backend."""

    backend = VersionAwareLocalBackend(store, loader)
    return BalancedProbeRunner(
        backend,
        gsm8k_cases,
        ifeval_cases,
        max_new_tokens=max_new_tokens,
        task_max_new_tokens=task_max_new_tokens,
        failure_sample_cap=failure_sample_cap,
    )


def _resolve_artifact_path(value: str | os.PathLike[str]) -> Path:
    try:
        path = Path(value).expanduser().resolve(strict=True)
    except (TypeError, ValueError, OSError) as exc:
        raise VersionedProbeError("artifact path does not resolve to an existing file") from exc
    if not path.is_file():
        raise VersionedProbeError(f"artifact path is not a regular file: {path}")
    return path


def _resolve_directory(value: str | os.PathLike[str], *, label: str) -> Path:
    try:
        path = Path(value).expanduser().resolve(strict=True)
    except (TypeError, ValueError, OSError) as exc:
        raise VersionedProbeError(f"{label} does not resolve to an existing directory") from exc
    if not path.is_dir():
        raise VersionedProbeError(f"{label} is not a directory: {path}")
    return path


def _normalize_auxiliary_manifest(files: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(files, Mapping) or not files:
        raise ValueError("auxiliary_files must be a nonempty path-to-SHA-256 mapping")
    normalized: dict[str, str] = {}
    for raw_name, digest in files.items():
        if not isinstance(raw_name, str) or not raw_name:
            raise ValueError("auxiliary manifest paths must be nonempty strings")
        relative = PurePosixPath(raw_name)
        if (
            relative.is_absolute()
            or raw_name != relative.as_posix()
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise ValueError(f"auxiliary manifest path is not canonical: {raw_name!r}")
        lower_name = relative.as_posix().lower()
        if lower_name.endswith(_FORBIDDEN_AUXILIARY_SUFFIXES) or lower_name.endswith(".index.json"):
            raise ValueError(
                f"auxiliary manifest may not contain weights, indexes, or code: {raw_name}"
            )
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise ValueError(f"auxiliary SHA-256 must be lowercase hexadecimal: {raw_name}")
        normalized[relative.as_posix()] = digest

    missing = _REQUIRED_AUXILIARY_FILES.difference(normalized)
    if missing:
        raise ValueError(
            "auxiliary manifest is missing required files: " + ", ".join(sorted(missing))
        )
    if not _TOKENIZER_PAYLOAD_FILES.intersection(normalized):
        raise ValueError(
            "auxiliary manifest must pin a tokenizer payload "
            "(tokenizer.json, tokenizer.model, spiece.model, vocab.json, or vocab.txt)"
        )
    return dict(sorted(normalized.items()))


def _file_descriptor_fingerprint(descriptor: int) -> tuple[int, int, int, int, int]:
    value = os.fstat(descriptor)
    if not stat.S_ISREG(value.st_mode):
        raise VersionedProbeError("verified auxiliary source is not a regular file")
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _write_all(descriptor: int, data: bytes) -> None:
    offset = 0
    while offset < len(data):
        written = os.write(descriptor, data[offset:])
        if written <= 0:  # pragma: no cover - defensive OS contract check
            raise OSError("short write while constructing model view")
        offset += written


def _copy_verified_file(source: Path, destination: Path, expected_hash: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    source_flags = os.O_RDONLY
    if hasattr(os, "O_CLOEXEC"):
        source_flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        source_flags |= os.O_NOFOLLOW
    destination_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_CLOEXEC"):
        destination_flags |= os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        destination_flags |= os.O_NOFOLLOW

    source_fd: int | None = None
    destination_fd: int | None = None
    try:
        source_fd = os.open(source, source_flags)
        before = _file_descriptor_fingerprint(source_fd)
        destination_fd = os.open(destination, destination_flags, 0o400)
        digest = hashlib.sha256()
        while chunk := os.read(source_fd, _HASH_CHUNK_SIZE):
            digest.update(chunk)
            _write_all(destination_fd, chunk)
        os.fsync(destination_fd)
        after = _file_descriptor_fingerprint(source_fd)
        if before != after:
            raise VersionedProbeError("auxiliary file changed while it was copied")
        if digest.hexdigest() != expected_hash:
            raise VersionedProbeError(f"auxiliary file SHA-256 mismatch: {source.name}")
    except OSError as exc:
        raise VersionedProbeError(f"could not copy verified auxiliary file: {source}") from exc
    finally:
        if destination_fd is not None:
            os.close(destination_fd)
        if source_fd is not None:
            os.close(source_fd)

    copied_hash, _ = _sha256_file_stable(destination)
    if copied_hash != expected_hash:
        raise VersionedProbeError(f"copied auxiliary file failed its SHA-256 gate: {source.name}")


def _require_closeable_backend(backend: LocalBackend) -> None:
    if not callable(getattr(backend, "close", None)):
        raise VersionedProbeError("canonical backend must expose close()")


def _close_backend(backend: LocalBackend) -> None:
    close = getattr(backend, "close", None)
    if not callable(close):
        raise VersionedProbeError("canonical backend does not expose close()")
    close()


def _remove_model_view(view: Path) -> None:
    if not view.exists() and not view.is_symlink():
        return
    if not view.name.startswith(".wsp-model-view-") or view.is_symlink():
        raise VersionedProbeError("refusing to remove an unrecognized model-view path")
    shutil.rmtree(view)


def _close_backend_and_remove_view(backend: LocalBackend, view: Path) -> None:
    failure: Exception | None = None
    try:
        _close_backend(backend)
    except Exception as exc:  # pragma: no cover - backend-specific failure
        failure = exc
    try:
        _remove_model_view(view)
    except Exception as exc:
        if failure is None:
            failure = exc
        else:  # pragma: no cover - rare double failure
            failure.add_note(f"model-view cleanup also failed: {exc}")
    if failure is not None:
        raise failure


def _sha256_file_stable(path: Path) -> tuple[str, _FileFingerprint]:
    before = _FileFingerprint.read(path)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_HASH_CHUNK_SIZE):
                digest.update(chunk)
    except OSError as exc:
        raise VersionedProbeError(f"could not hash versioned artifact: {path}") from exc
    after = _FileFingerprint.read(path)
    if before != after:
        raise VersionedProbeError("artifact changed while its SHA-256 was computed")
    return digest.hexdigest(), after


__all__ = [
    "ArtifactBackendLoader",
    "ArtifactBinding",
    "ArtifactSnapshot",
    "CanonicalArtifactBackendLoader",
    "CanonicalGGUFBackendLoader",
    "CanonicalSafetensorsBackendLoader",
    "LoadedArtifactBackend",
    "PathBoundBackendLoader",
    "TRUSTED_ARTIFACT_LOADER_PROTOCOL",
    "VersionAwareLocalBackend",
    "VERSIONED_BACKEND_PROTOCOL",
    "VersionedArtifactStore",
    "VersionedProbeError",
    "build_version_aware_probe_runner",
    "is_trusted_canonical_loader",
]
