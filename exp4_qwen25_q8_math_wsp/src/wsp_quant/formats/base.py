"""Fail-closed primitives for editing packed model artifacts.

An adapter can inspect a format without a codec.  It cannot edit that format
until an explicitly injected native codec passes a bit-identical no-op
roundtrip for the exact source artifact.  The final write is additionally
constrained to declared, non-overlapping, same-length byte patches.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_IO_CHUNK_SIZE = 8 * 1024 * 1024


class PackedFormatError(RuntimeError):
    """Base error for packed-format inspection or mutation."""


class UnsupportedEditError(PackedFormatError):
    """Raised when no verified format-native codec can perform an edit."""


class PatchValidationError(PackedFormatError, ValueError):
    """Raised when a byte patch is malformed, overlapping, or out of bounds."""


class SafetyGateError(PackedFormatError):
    """Raised when a codec or patch fails a mandatory safety assertion."""


class OptionalDependencyError(PackedFormatError, ImportError):
    """Raised when inspection requires an optional parser package."""


@dataclass(frozen=True, order=True, slots=True)
class ByteRange:
    """A half-open byte interval ``[start, end)``."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.start, bool)
            or isinstance(self.end, bool)
            or not isinstance(self.start, int)
            or not isinstance(self.end, int)
        ):
            raise PatchValidationError("byte offsets must be integers")
        if self.start < 0:
            raise PatchValidationError("byte range start must be non-negative")
        if self.end <= self.start:
            raise PatchValidationError("byte range must be non-empty")

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class BytePatch:
    """A same-length replacement guarded by its expected original bytes."""

    offset: int
    before: bytes
    after: bytes
    label: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.offset, bool) or not isinstance(self.offset, int) or self.offset < 0:
            raise PatchValidationError("patch offset must be a non-negative integer")
        if not isinstance(self.before, bytes) or not isinstance(self.after, bytes):
            raise PatchValidationError("patch before/after values must be bytes")
        if not self.before:
            raise PatchValidationError("zero-length patches are not allowed")
        if len(self.before) != len(self.after):
            raise PatchValidationError(
                "packed patches must preserve length; generic repacking is forbidden"
            )

    @property
    def byte_range(self) -> ByteRange:
        return ByteRange(self.offset, self.offset + len(self.before))


@dataclass(frozen=True, slots=True)
class PatchPlan:
    """Patches produced by a format-native codec plus codec-specific evidence."""

    patches: tuple[BytePatch, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "patches", tuple(self.patches))
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class NoopVerification:
    """Evidence that a native codec preserved one exact source artifact."""

    format_id: str
    codec_id: str
    source_path: str
    source_size: int
    source_sha256: str
    roundtrip_sha256: str
    bit_identical: bool
    verified_at: str
    codec_metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["codec_metadata"] = dict(self.codec_metadata)
        return value


@dataclass(frozen=True, slots=True)
class PatchAuditEntry:
    """Hash-only audit metadata for a committed byte range."""

    offset: int
    end: int
    length: int
    label: str
    before_sha256: str
    after_sha256: str
    changed_bytes: int


@dataclass(frozen=True, slots=True)
class PatchAudit:
    """Complete safety evidence for one packed-artifact transaction."""

    source_path: str
    destination_path: str
    source_size: int
    destination_size: int
    source_sha256: str
    destination_sha256: str
    patches: tuple[PatchAuditEntry, ...]
    same_size: bool
    unchanged_outside_ranges: bool
    committed_at: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def changed_bytes(self) -> int:
        return sum(patch.changed_bytes for patch in self.patches)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["metadata"] = dict(self.metadata)
        value["changed_bytes"] = self.changed_bytes
        return value


class NativePackedCodec(ABC):
    """Trusted interface a real format codec must implement.

    Implementations must decode/re-encode native quantization blocks.  Merely
    dequantizing a whole model and writing it back through a generic exporter is
    not a valid implementation of this interface.
    """

    @property
    @abstractmethod
    def format_id(self) -> str:
        """Packed format accepted by this codec."""

    @property
    @abstractmethod
    def codec_id(self) -> str:
        """Stable codec implementation/version identifier."""

    @abstractmethod
    def noop_roundtrip(self, source: Path, destination: Path) -> None:
        """Decode/re-encode without edits into ``destination``."""

    @abstractmethod
    def plan_patches(self, source: Path, edits: Sequence[Any]) -> PatchPlan:
        """Translate logical edits into guarded native byte-range patches."""

    def audit_metadata(self) -> Mapping[str, Any]:
        """Return JSON-compatible implementation metadata."""

        return {}


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_IO_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def validate_byte_ranges(ranges: Iterable[ByteRange], file_size: int) -> tuple[ByteRange, ...]:
    """Sort ranges and reject overlaps or out-of-bounds intervals."""

    if isinstance(file_size, bool) or not isinstance(file_size, int) or file_size < 0:
        raise PatchValidationError("file_size must be a non-negative integer")
    ordered = tuple(sorted(ranges))
    previous_end = 0
    for index, byte_range in enumerate(ordered):
        if byte_range.end > file_size:
            raise PatchValidationError(f"byte range {byte_range} exceeds file size {file_size}")
        if index and byte_range.start < previous_end:
            raise PatchValidationError(
                f"overlapping byte ranges are forbidden: "
                f"previous end {previous_end}, next {byte_range}"
            )
        previous_end = byte_range.end
    return ordered


def validate_patches(patches: Iterable[BytePatch], file_size: int) -> tuple[BytePatch, ...]:
    """Return patches in offset order after complete structural validation."""

    ordered = tuple(sorted(patches, key=lambda patch: patch.offset))
    ranges = validate_byte_ranges((patch.byte_range for patch in ordered), file_size)
    # Keep this assertion explicit: a later BytePatch implementation must not be
    # able to silently change transaction ordering semantics.
    if tuple(patch.byte_range for patch in ordered) != ranges:
        raise PatchValidationError("patch ordering does not match validated ranges")
    return ordered


def _assert_equal_segment(
    source_handle: Any,
    target_handle: Any,
    start: int,
    end: int,
) -> None:
    source_handle.seek(start)
    target_handle.seek(start)
    remaining = end - start
    while remaining:
        amount = min(remaining, _IO_CHUNK_SIZE)
        source_chunk = source_handle.read(amount)
        target_chunk = target_handle.read(amount)
        if source_chunk != target_chunk:
            raise SafetyGateError(f"bytes outside declared patches changed in [{start}, {end})")
        if len(source_chunk) != amount or len(target_chunk) != amount:
            raise SafetyGateError("unexpected end of file during safety comparison")
        remaining -= amount


def assert_unchanged_outside_ranges(
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    ranges: Iterable[ByteRange],
) -> None:
    """Assert same-size files are identical outside the allowed ranges."""

    source_path = Path(source)
    target_path = Path(target)
    source_size = source_path.stat().st_size
    target_size = target_path.stat().st_size
    if source_size != target_size:
        raise SafetyGateError(f"packed artifact size changed: {source_size} -> {target_size}")
    ordered = validate_byte_ranges(ranges, source_size)
    cursor = 0
    with source_path.open("rb") as source_handle, target_path.open("rb") as target_handle:
        for byte_range in ordered:
            _assert_equal_segment(source_handle, target_handle, cursor, byte_range.start)
            cursor = byte_range.end
        _assert_equal_segment(source_handle, target_handle, cursor, source_size)


def _files_bit_identical(left: str | os.PathLike[str], right: str | os.PathLike[str]) -> bool:
    left_path = Path(left)
    right_path = Path(right)
    if left_path.stat().st_size != right_path.stat().st_size:
        return False
    with left_path.open("rb") as left_handle, right_path.open("rb") as right_handle:
        while True:
            left_chunk = left_handle.read(_IO_CHUNK_SIZE)
            right_chunk = right_handle.read(_IO_CHUNK_SIZE)
            if left_chunk != right_chunk:
                return False
            if not left_chunk:
                return True


class BytePatchTransaction:
    """Copy-on-write, auditable transaction for declared byte patches."""

    def __init__(
        self,
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        patches: Iterable[BytePatch],
        *,
        metadata: Mapping[str, Any] | None = None,
        overwrite: bool = False,
    ) -> None:
        self.source = Path(source)
        self.destination = Path(destination)
        self.patches = tuple(patches)
        self.metadata = dict(metadata or {})
        self.overwrite = overwrite

    def commit(self) -> PatchAudit:
        """Apply patches to a new file and verify every safety invariant."""

        if not self.source.is_file():
            raise FileNotFoundError(f"packed source does not exist: {self.source}")
        if self.source.resolve() == self.destination.resolve():
            raise PatchValidationError("in-place packed mutation is forbidden")
        if self.destination.exists() and not self.overwrite:
            raise FileExistsError(f"refusing to overwrite packed destination: {self.destination}")
        source_size = self.source.stat().st_size
        patches = validate_patches(self.patches, source_size)
        if not patches:
            raise PatchValidationError("an edit transaction requires at least one patch")
        source_sha256 = sha256_file(self.source)

        self.destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{self.destination.name}.",
            suffix=".patching",
            dir=self.destination.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            shutil.copyfile(self.source, temporary)
            with temporary.open("r+b") as output_handle:
                for patch in patches:
                    output_handle.seek(patch.offset)
                    actual = output_handle.read(len(patch.before))
                    if actual != patch.before:
                        raise SafetyGateError(
                            f"source bytes no longer match patch guard at "
                            f"offset {patch.offset} ({patch.label or 'unlabelled'})"
                        )
                    output_handle.seek(patch.offset)
                    output_handle.write(patch.after)
                output_handle.flush()
                os.fsync(output_handle.fileno())

            destination_size = temporary.stat().st_size
            if destination_size != source_size:
                raise SafetyGateError(
                    f"packed transaction changed file size: {source_size} -> {destination_size}"
                )
            ranges = tuple(patch.byte_range for patch in patches)
            assert_unchanged_outside_ranges(self.source, temporary, ranges)
            if (
                self.source.stat().st_size != source_size
                or sha256_file(self.source) != source_sha256
            ):
                raise SafetyGateError("packed source changed during the transaction")
            with temporary.open("rb") as output_handle:
                for patch in patches:
                    output_handle.seek(patch.offset)
                    if output_handle.read(len(patch.after)) != patch.after:
                        raise SafetyGateError(
                            f"committed bytes differ from patch at {patch.offset}"
                        )

            destination_sha256 = sha256_file(temporary)
            audit_entries = tuple(
                PatchAuditEntry(
                    offset=patch.offset,
                    end=patch.byte_range.end,
                    length=len(patch.before),
                    label=patch.label,
                    before_sha256=hashlib.sha256(patch.before).hexdigest(),
                    after_sha256=hashlib.sha256(patch.after).hexdigest(),
                    changed_bytes=sum(
                        before != after
                        for before, after in zip(patch.before, patch.after, strict=True)
                    ),
                )
                for patch in patches
            )
            audit = PatchAudit(
                source_path=str(self.source.resolve()),
                destination_path=str(self.destination.resolve()),
                source_size=source_size,
                destination_size=destination_size,
                source_sha256=source_sha256,
                destination_sha256=destination_sha256,
                patches=audit_entries,
                same_size=True,
                unchanged_outside_ranges=True,
                committed_at=datetime.now(timezone.utc).isoformat(),
                metadata=self.metadata,
            )

            if self.overwrite:
                os.replace(temporary, self.destination)
            else:
                # Same-directory hard-link publication is atomic and refuses an
                # output that appeared after our initial existence check.
                os.link(temporary, self.destination)
                temporary.unlink()
            return audit
        finally:
            temporary.unlink(missing_ok=True)


class PackedFormatAdapter:
    """Base adapter that makes inspection independent from mutation support."""

    def __init__(
        self,
        format_id: str,
        native_codec: NativePackedCodec | None = None,
    ) -> None:
        if not format_id:
            raise ValueError("format_id must not be empty")
        if native_codec is not None and native_codec.format_id != format_id:
            raise ValueError(
                f"codec format {native_codec.format_id!r} does not match "
                f"adapter format {format_id!r}"
            )
        self.format_id = format_id
        self.native_codec = native_codec
        self._verifications: dict[str, NoopVerification] = {}

    @property
    def native_codec_available(self) -> bool:
        return self.native_codec is not None

    def verify_noop_roundtrip(self, source: str | os.PathLike[str]) -> NoopVerification:
        """Run the mandatory bit-identical codec gate for one source file."""

        if self.native_codec is None:
            raise UnsupportedEditError(f"{self.format_id} edits require an injected native codec")
        source_path = Path(source)
        if not source_path.is_file():
            raise FileNotFoundError(f"packed source does not exist: {source_path}")
        source_size = source_path.stat().st_size
        source_sha256 = sha256_file(source_path)
        with tempfile.TemporaryDirectory(prefix="wsp-noop-") as directory:
            roundtrip = Path(directory) / source_path.name
            self.native_codec.noop_roundtrip(source_path, roundtrip)
            if not roundtrip.is_file():
                raise SafetyGateError("native codec did not produce a no-op artifact")
            roundtrip_size = roundtrip.stat().st_size
            if roundtrip_size != source_size:
                raise SafetyGateError(
                    f"native codec changed size during no-op: {source_size} -> {roundtrip_size}"
                )
            roundtrip_sha256 = sha256_file(roundtrip)
            if roundtrip_sha256 != source_sha256 or not _files_bit_identical(
                source_path, roundtrip
            ):
                raise SafetyGateError("native codec failed the bit-identical no-op roundtrip gate")

        # A codec is not allowed to mutate the input while producing its output.
        if source_path.stat().st_size != source_size or sha256_file(source_path) != source_sha256:
            raise SafetyGateError("native codec mutated its no-op source artifact")
        verification = NoopVerification(
            format_id=self.format_id,
            codec_id=self.native_codec.codec_id,
            source_path=str(source_path.resolve()),
            source_size=source_size,
            source_sha256=source_sha256,
            roundtrip_sha256=roundtrip_sha256,
            bit_identical=True,
            verified_at=datetime.now(timezone.utc).isoformat(),
            codec_metadata=dict(self.native_codec.audit_metadata()),
        )
        self._verifications[str(source_path.resolve())] = verification
        return verification

    def verification_for(self, source: str | os.PathLike[str]) -> NoopVerification | None:
        return self._verifications.get(str(Path(source).resolve()))

    def apply_edits(
        self,
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        edits: Sequence[Any],
        *,
        overwrite: bool = False,
        audit_metadata: Mapping[str, Any] | None = None,
    ) -> PatchAudit:
        """Apply edits only after a source-specific no-op verification."""

        if self.native_codec is None:
            raise UnsupportedEditError(
                f"{self.format_id} exact repacking is unavailable; "
                "inject a verified format-native codec"
            )
        source_path = Path(source)
        verification = self.verification_for(source_path)
        if verification is None:
            raise SafetyGateError("no-op bit-identical roundtrip must pass before applying edits")
        if not source_path.is_file():
            raise FileNotFoundError(f"packed source does not exist: {source_path}")
        if (
            source_path.stat().st_size != verification.source_size
            or sha256_file(source_path) != verification.source_sha256
        ):
            raise SafetyGateError("source changed after its no-op verification; verify it again")
        plan = self.native_codec.plan_patches(source_path, edits)
        if not isinstance(plan, PatchPlan):
            raise SafetyGateError("native codec must return a PatchPlan")
        metadata = {
            "adapter": type(self).__name__,
            "format_id": self.format_id,
            "codec_id": self.native_codec.codec_id,
            "codec_plan": dict(plan.metadata),
            "noop_verification": verification.to_dict(),
        }
        if audit_metadata:
            # Keep caller annotations namespaced so they cannot overwrite gate
            # evidence or codec identity in the audit trail.
            metadata["user"] = dict(audit_metadata)
        return BytePatchTransaction(
            source_path,
            destination,
            plan.patches,
            metadata=metadata,
            overwrite=overwrite,
        ).commit()
