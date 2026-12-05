"""Pinned model artifacts and download-integrity records.

The experiment deliberately identifies every weight artifact by an immutable
Hugging Face revision and an expected byte size.  Downloads are performed by a
higher-level orchestration layer; this module only produces an auditable plan
and verifies materialized files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence
from urllib.parse import quote

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ARTIFACT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_CHECKSUM_CHUNK_SIZE = 8 * 1024 * 1024
_CHECKSUM_RECORD_KEYS = frozenset(
    {
        "artifact_id",
        "repo_id",
        "revision",
        "filename",
        "local_path",
        "size",
        "sha256",
        "expected_size",
        "expected_sha256",
        "recorded_at",
    }
)


class ManifestValidationError(ValueError):
    """Raised when an artifact manifest is not immutable or well formed."""


class ArtifactVerificationError(RuntimeError):
    """Raised when a downloaded artifact does not match its manifest."""


@dataclass(frozen=True, slots=True)
class ArtifactFile:
    """One repository file required by an artifact."""

    filename: str
    expected_size: int
    expected_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.filename, str):
            raise ManifestValidationError("artifact filename must be a string")
        path = PurePosixPath(self.filename)
        if (
            not self.filename
            or path.is_absolute()
            or ".." in path.parts
            or str(path) != self.filename
        ):
            raise ManifestValidationError(
                f"artifact filename must be a normalized relative POSIX path: {self.filename!r}"
            )
        if (
            isinstance(self.expected_size, bool)
            or not isinstance(self.expected_size, int)
            or self.expected_size <= 0
        ):
            raise ManifestValidationError("expected_size must be a positive integer")
        if self.expected_sha256 is not None and not _SHA256_RE.fullmatch(self.expected_sha256):
            raise ManifestValidationError(
                "expected_sha256 must be a lowercase 64-character hex digest"
            )


@dataclass(frozen=True, slots=True)
class ArtifactManifest:
    """Immutable identity and expected payload for a model artifact."""

    artifact_id: str
    repo_id: str
    revision: str
    storage_format: str
    quantization: str
    files: tuple[ArtifactFile, ...]
    optional: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.artifact_id, str) or not _ARTIFACT_ID_RE.fullmatch(self.artifact_id):
            raise ManifestValidationError(f"invalid artifact_id: {self.artifact_id!r}")
        if not isinstance(self.repo_id, str):
            raise ManifestValidationError("repo_id must be a string")
        repo_parts = self.repo_id.split("/")
        if (
            len(repo_parts) != 2
            or any(not part or part in {".", ".."} for part in repo_parts)
            or "://" in self.repo_id
        ):
            raise ManifestValidationError(
                f"repo_id must be a Hugging Face namespace/name pair: {self.repo_id!r}"
            )
        if not isinstance(self.revision, str) or not _REVISION_RE.fullmatch(self.revision):
            raise ManifestValidationError(
                "revision must be a pinned lowercase 40-character git commit"
            )
        if not isinstance(self.storage_format, str) or not self.storage_format:
            raise ManifestValidationError("storage_format must not be empty")
        if not isinstance(self.quantization, str) or not self.quantization:
            raise ManifestValidationError("quantization must not be empty")
        if not self.files:
            raise ManifestValidationError("an artifact must contain at least one file")
        if any(not isinstance(item, ArtifactFile) for item in self.files):
            raise ManifestValidationError("manifest files must be ArtifactFile values")
        if not isinstance(self.optional, bool):
            raise ManifestValidationError("optional must be a boolean")
        filenames = [item.filename for item in self.files]
        if len(filenames) != len(set(filenames)):
            raise ManifestValidationError(
                f"artifact {self.artifact_id!r} contains duplicate filenames"
            )


@dataclass(frozen=True, slots=True)
class DownloadPlanItem:
    """A single deterministic download operation."""

    artifact_id: str
    repo_id: str
    revision: str
    filename: str
    destination: Path
    expected_size: int
    expected_sha256: str | None

    @property
    def url(self) -> str:
        filename = quote(self.filename, safe="/")
        return f"https://huggingface.co/{self.repo_id}/resolve/{self.revision}/{filename}"


@dataclass(frozen=True, slots=True)
class ChecksumRecord:
    """Integrity evidence recorded after a planned download materializes."""

    artifact_id: str
    repo_id: str
    revision: str
    filename: str
    local_path: str
    size: int
    sha256: str
    expected_size: int
    expected_sha256: str | None
    recorded_at: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_checksum_record_identity(
    record: Mapping[str, object],
    manifest: ArtifactManifest,
    artifact_file: ArtifactFile,
) -> str:
    """Validate every sealed identity field and return its provenance path."""

    expected_sha256 = artifact_file.expected_sha256
    raw_path = record.get("local_path")
    if (
        set(record) != _CHECKSUM_RECORD_KEYS
        or not _ARTIFACT_ID_RE.fullmatch(manifest.artifact_id)
        or record.get("artifact_id") != manifest.artifact_id
        or record.get("repo_id") != manifest.repo_id
        or record.get("revision") != manifest.revision
        or record.get("filename") != artifact_file.filename
        or type(record.get("size")) is not int
        or record.get("size") != artifact_file.expected_size
        or record.get("sha256") != expected_sha256
        or type(record.get("expected_size")) is not int
        or record.get("expected_size") != artifact_file.expected_size
        or record.get("expected_sha256") != expected_sha256
        or not isinstance(record.get("recorded_at"), str)
        or not record["recorded_at"]
        or not isinstance(raw_path, str)
        or not raw_path
        or expected_sha256 is None
    ):
        raise ArtifactVerificationError(
            f"checksum identity mismatch for {manifest.artifact_id}/{artifact_file.filename}"
        )
    return raw_path


def _file(filename: str, expected_size: int, expected_sha256: str) -> tuple[ArtifactFile, ...]:
    return (ArtifactFile(filename, expected_size, expected_sha256),)


# LFS SHA-256 values are tied to the pinned repository commits below.  Keeping
# them here means a freshly downloaded file can be rejected before any parser or
# inference runtime opens it.
_MANIFESTS: tuple[ArtifactManifest, ...] = (
    ArtifactManifest(
        artifact_id="bf16",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        storage_format="safetensors",
        quantization="bf16",
        files=_file(
            "model.safetensors",
            988_097_824,
            "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
        ),
    ),
    ArtifactManifest(
        artifact_id="gguf_q2_k",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision="9217f5db79a29953eb74d5343926648285ec7e67",
        storage_format="gguf",
        quantization="q2_k",
        files=_file(
            "qwen2.5-0.5b-instruct-q2_k.gguf",
            415_182_688,
            "9ee36184e616dfc76df4f5dd66f908dbde6979524ae36e6cefb67f532f798cb8",
        ),
    ),
    ArtifactManifest(
        artifact_id="gguf_q3_k_m",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision="9217f5db79a29953eb74d5343926648285ec7e67",
        storage_format="gguf",
        quantization="q3_k_m",
        files=_file(
            "qwen2.5-0.5b-instruct-q3_k_m.gguf",
            432_041_824,
            "590d2479d401db206fe12a4562294d2de6211e06338a6e34fbad64b32f1469d0",
        ),
    ),
    ArtifactManifest(
        artifact_id="gguf_q4_k_m",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision="9217f5db79a29953eb74d5343926648285ec7e67",
        storage_format="gguf",
        quantization="q4_k_m",
        files=_file(
            "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            491_400_032,
            "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        ),
    ),
    ArtifactManifest(
        artifact_id="gguf_q5_k_m",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision="9217f5db79a29953eb74d5343926648285ec7e67",
        storage_format="gguf",
        quantization="q5_k_m",
        files=_file(
            "qwen2.5-0.5b-instruct-q5_k_m.gguf",
            522_186_592,
            "041474553fcabfc2a2d67903f9d2c2e50bd92528e670da4f33b5d0ce6e59fd55",
        ),
    ),
    ArtifactManifest(
        artifact_id="gguf_q6_k",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision="9217f5db79a29953eb74d5343926648285ec7e67",
        storage_format="gguf",
        quantization="q6_k",
        files=_file(
            "qwen2.5-0.5b-instruct-q6_k.gguf",
            650_379_104,
            "2f82233630c349ccf6b8daccf48f9a7865713d9f08a2eadfa456cebe9b97c7f5",
        ),
    ),
    ArtifactManifest(
        artifact_id="gguf_q8_0",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision="9217f5db79a29953eb74d5343926648285ec7e67",
        storage_format="gguf",
        quantization="q8_0",
        files=_file(
            "qwen2.5-0.5b-instruct-q8_0.gguf",
            675_710_816,
            "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
        ),
    ),
    ArtifactManifest(
        artifact_id="gguf_fp16",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        revision="9217f5db79a29953eb74d5343926648285ec7e67",
        storage_format="gguf",
        quantization="fp16-control",
        files=_file(
            "qwen2.5-0.5b-instruct-fp16.gguf",
            1_266_425_696,
            "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc",
        ),
        optional=False,
    ),
    ArtifactManifest(
        artifact_id="awq",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-AWQ",
        revision="db09cd27ead7fee40cdee309693cf83601b9c899",
        storage_format="safetensors",
        quantization="awq",
        files=_file(
            "model.safetensors",
            730_652_248,
            "c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b",
        ),
    ),
    ArtifactManifest(
        artifact_id="gptq_int4",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
        revision="c34a4a91629f09f73a285f32dbd26106b033c654",
        storage_format="safetensors",
        quantization="gptq-int4",
        files=_file(
            "model.safetensors",
            459_383_592,
            "44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a",
        ),
    ),
    ArtifactManifest(
        artifact_id="gptq_int8",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8",
        revision="c68601e5424e69cdaa6e073673e3c94db27b4397",
        storage_format="safetensors",
        quantization="gptq-int8",
        files=_file(
            "model.safetensors",
            639_695_016,
            "e9cf674aa18a44201141736ce00bb4617aa21b5a75bdd25f21cc9dc9c5768a61",
        ),
    ),
)


ARTIFACT_MANIFESTS: Mapping[str, ArtifactManifest] = MappingProxyType(
    {manifest.artifact_id: manifest for manifest in _MANIFESTS}
)
# A concise alias is useful in notebooks while keeping one canonical registry.
MANIFESTS = ARTIFACT_MANIFESTS


def validate_registry(
    manifests: Iterable[ArtifactManifest] = _MANIFESTS,
) -> tuple[ArtifactManifest, ...]:
    """Validate registry-level uniqueness and return a stable tuple."""

    materialized = tuple(manifests)
    identifiers = [manifest.artifact_id for manifest in materialized]
    if len(identifiers) != len(set(identifiers)):
        raise ManifestValidationError("artifact_id values must be unique")
    repository_payloads: set[tuple[str, str, str]] = set()
    for manifest in materialized:
        for artifact_file in manifest.files:
            identity = (manifest.repo_id, manifest.revision, artifact_file.filename)
            if identity in repository_payloads:
                raise ManifestValidationError(
                    f"duplicate repository payload in manifests: {identity!r}"
                )
            repository_payloads.add(identity)
    return materialized


validate_registry()


def get_manifest(artifact_id: str) -> ArtifactManifest:
    """Return a manifest by canonical identifier."""

    try:
        return ARTIFACT_MANIFESTS[artifact_id]
    except KeyError as exc:
        choices = ", ".join(ARTIFACT_MANIFESTS)
        raise KeyError(f"unknown artifact {artifact_id!r}; expected one of: {choices}") from exc


def build_download_plan(
    destination_root: str | os.PathLike[str],
    artifact_ids: Sequence[str] | None = None,
    *,
    include_optional: bool = False,
) -> tuple[DownloadPlanItem, ...]:
    """Build a deterministic plan without performing network or file writes.

    Each artifact receives its own directory so repositories that all contain
    ``model.safetensors`` cannot overwrite one another.
    """

    root = Path(destination_root)
    explicitly_selected = artifact_ids is not None
    selected = (
        tuple(get_manifest(artifact_id) for artifact_id in artifact_ids)
        if explicitly_selected
        else _MANIFESTS
    )
    plan: list[DownloadPlanItem] = []
    for manifest in selected:
        if manifest.optional and not include_optional and not explicitly_selected:
            continue
        for artifact_file in manifest.files:
            plan.append(
                DownloadPlanItem(
                    artifact_id=manifest.artifact_id,
                    repo_id=manifest.repo_id,
                    revision=manifest.revision,
                    filename=artifact_file.filename,
                    destination=root / manifest.artifact_id / artifact_file.filename,
                    expected_size=artifact_file.expected_size,
                    expected_sha256=artifact_file.expected_sha256,
                )
            )
    return tuple(plan)


def sha256_file(path: str | os.PathLike[str], *, chunk_size: int = _CHECKSUM_CHUNK_SIZE) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""

    if isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_artifact_relative_path(artifact_id: str, filename: str) -> PurePosixPath:
    """Return the trusted in-run path implied by immutable artifact identity."""

    relative_file = PurePosixPath(filename)
    if (
        not _ARTIFACT_ID_RE.fullmatch(artifact_id)
        or not filename
        or relative_file.is_absolute()
        or ".." in relative_file.parts
        or str(relative_file) != filename
    ):
        raise ArtifactVerificationError(f"invalid artifact path identity: {artifact_id}")
    return PurePosixPath("artifacts") / artifact_id / relative_file


def resolve_checksum_artifact_path(
    run_root: str | os.PathLike[str],
    raw_path: str,
    *,
    artifact_id: str,
    filename: str,
) -> Path:
    """Resolve schema-v1 checksum provenance inside the active run root.

    Legacy checksum records contain the original run's absolute path. That
    value is accepted only as normalized sealed provenance with the exact
    canonical artifact suffix. Both an unchanged run and a relocated clone
    open only the path derived from ``artifact_id`` and ``filename`` beneath
    ``run_root``; the recorded provenance path is never used as an alternate
    target.
    """

    expected_relative = canonical_artifact_relative_path(artifact_id, filename)
    try:
        resolved_root = Path(run_root).expanduser().resolve(strict=True)
    except (OSError, ValueError) as exc:
        raise ArtifactVerificationError("study run root is unavailable") from exc
    if not resolved_root.is_dir():
        raise ArtifactVerificationError("study run root is not a directory")

    provenance = PurePosixPath(raw_path)
    expected_parts = expected_relative.parts
    prefix_parts = provenance.parts[: -len(expected_parts)]
    if (
        not provenance.is_absolute()
        or provenance.anchor != "/"
        or "\x00" in raw_path
        or str(provenance) != raw_path
        or ".." in provenance.parts
        or provenance.parts[-len(expected_parts) :] != expected_parts
        or prefix_parts == ("/",)
    ):
        raise ArtifactVerificationError("checksum path has no valid canonical relocation binding")

    canonical = resolved_root.joinpath(*expected_relative.parts)
    recorded = Path(raw_path)
    try:
        recorded.relative_to(resolved_root)
    except ValueError:
        relocated = True
    else:
        relocated = False
        if recorded != canonical:
            raise ArtifactVerificationError(
                "in-run checksum path is not the canonical artifact target"
            )
    try:
        return _resolve_regular_in_root(resolved_root, canonical)
    except ArtifactVerificationError as exc:
        label = "relocated" if relocated else "canonical"
        raise ArtifactVerificationError(
            f"{label} artifact target is unavailable or unsafe"
        ) from exc


def _resolve_regular_in_root(root: Path, candidate: Path) -> Path:
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise ArtifactVerificationError("artifact target is outside the run") from exc
    if not relative.parts or ".." in relative.parts:
        raise ArtifactVerificationError("artifact target contains an invalid traversal")

    cursor = root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ArtifactVerificationError("artifact target may not traverse a symlink")
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
        metadata = candidate.lstat()
    except (OSError, ValueError) as exc:
        raise ArtifactVerificationError(
            "artifact target is unavailable or outside the run"
        ) from exc
    if resolved != candidate or not stat.S_ISREG(metadata.st_mode):
        raise ArtifactVerificationError("artifact target is not a regular run-owned file")
    return resolved


def record_checksum(
    item: DownloadPlanItem,
    path: str | os.PathLike[str] | None = None,
) -> ChecksumRecord:
    """Verify a materialized plan item and return its checksum audit record."""

    local_path = Path(path) if path is not None else item.destination
    if not local_path.is_file():
        raise ArtifactVerificationError(f"artifact file does not exist: {local_path}")
    actual_size = local_path.stat().st_size
    if actual_size != item.expected_size:
        raise ArtifactVerificationError(
            f"size mismatch for {local_path}: expected {item.expected_size}, found {actual_size}"
        )
    actual_sha256 = sha256_file(local_path)
    if item.expected_sha256 is not None and actual_sha256 != item.expected_sha256:
        raise ArtifactVerificationError(
            f"SHA-256 mismatch for {local_path}: expected {item.expected_sha256}, "
            f"found {actual_sha256}"
        )
    return ChecksumRecord(
        artifact_id=item.artifact_id,
        repo_id=item.repo_id,
        revision=item.revision,
        filename=item.filename,
        local_path=str(local_path.resolve()),
        size=actual_size,
        sha256=actual_sha256,
        expected_size=item.expected_size,
        expected_sha256=item.expected_sha256,
        recorded_at=datetime.now(timezone.utc).isoformat(),
    )


def write_checksum_records(
    records: Iterable[ChecksumRecord],
    destination: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically persist checksum evidence as canonical JSON."""

    output = Path(destination)
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite checksum record: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        records,
        key=lambda record: (record.artifact_id, record.filename, record.local_path),
    )
    payload = {
        "schema_version": 1,
        "records": [record.to_dict() for record in ordered],
    }
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, output)
        else:
            # Linking is an atomic no-clobber publish on the same filesystem.
            os.link(temporary, output)
            temporary.unlink()
    finally:
        temporary.unlink(missing_ok=True)
    return output
