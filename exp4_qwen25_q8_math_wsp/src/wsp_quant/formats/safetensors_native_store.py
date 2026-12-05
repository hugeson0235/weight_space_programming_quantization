"""Editor-facing copy-on-write store for verified AWQ and GPTQ artifacts.

The store never relaxes the codecs' official-artifact pins.  Instead, each
committed file is admitted by a content-addressed lineage gate: its parent must
already be trusted, the transaction audit must identify the exact codec and
parent no-op verification, and every changed byte must be an aligned native
``qweight`` word.  Derived hashes are local to one codec instance.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from wsp_quant.harness import (
    EffectiveEdit,
    HarnessError,
    NoCommitToRestore,
    TensorDescriptor,
    compact_index_ranges,
    delta_alignment_metrics,
)
from wsp_quant.replay import NativeReplayJournal

from .base import (
    ByteRange,
    PackedFormatError,
    PatchAudit,
    PatchPlan,
    SafetyGateError,
    assert_unchanged_outside_ranges,
    sha256_file,
    validate_byte_ranges,
)
from .safetensors_quant import AWQAdapter, GPTQAdapter, SafetensorsQuantAdapter


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _native_region_delta_counts(
    root: Path,
    active: Path,
    *,
    start: int,
    end: int,
    element_bytes: int,
    chunk_bytes: int = 8 * 1024**2,
) -> tuple[int, int]:
    """Count changed bytes and fixed-width elements in one native payload region."""

    if start < 0 or end < start or element_bytes <= 0:
        raise SafetyGateError("invalid native audit byte region")
    chunk_bytes -= chunk_bytes % element_bytes
    if chunk_bytes <= 0:
        raise SafetyGateError("native audit chunk is smaller than one element")
    changed_bytes = 0
    changed_elements = 0
    with root.open("rb") as root_handle, active.open("rb") as active_handle:
        root_handle.seek(start)
        active_handle.seek(start)
        remaining = end - start
        while remaining:
            amount = min(remaining, chunk_bytes)
            left = root_handle.read(amount)
            right = active_handle.read(amount)
            if len(left) != amount or len(right) != amount:
                raise SafetyGateError("short read during exact native retained-delta audit")
            unequal = np.frombuffer(left, dtype=np.uint8) != np.frombuffer(
                right, dtype=np.uint8
            )
            changed_bytes += int(np.count_nonzero(unequal))
            changed_elements += int(
                np.count_nonzero(unequal.reshape(-1, element_bytes).any(axis=1))
            )
            remaining -= amount
    return changed_bytes, changed_elements


@dataclass(frozen=True, slots=True)
class LogicalSafetensorsTensor:
    """One dequantized row-major linear weight exposed to the editor."""

    name: str
    family_name: str
    shape: tuple[int, int]
    storage_dtype: str
    quantization: Mapping[str, Any]
    groups: int

    @property
    def size(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True, slots=True)
class SparseSafetensorsEdit:
    """Logical delta in PyTorch linear-weight order ``[out, in]``."""

    tensor: str
    flat_index: int
    delta: float
    block_index: int


@dataclass(frozen=True, slots=True)
class DerivedArtifactRecord:
    """Content-addressed provenance for one admitted derived artifact."""

    source_sha256: str
    destination_sha256: str
    source_size: int
    destination_size: int
    patch_audit_sha256: str


@dataclass(frozen=True, slots=True)
class DerivedArtifactAdmission:
    """Revocable result of one lineage authorization attempt."""

    record: DerivedArtifactRecord
    newly_added: bool


class SafetensorsArtifactLineage:
    """Validate and remember descendants of an already trusted source hash.

    This object does not decide whether a root is official.  The owning codec
    must validate the parent before calling :meth:`authorize`.  Consequently,
    a derived hash can only enter the set through an audited edge from an
    official root or a previously admitted descendant.
    """

    def __init__(self) -> None:
        self._records: dict[str, DerivedArtifactRecord] = {}

    def record_for(self, source: str | os.PathLike[str]) -> DerivedArtifactRecord | None:
        path = Path(source)
        if not path.is_file():
            return None
        return self._records.get(sha256_file(path))

    def contains(self, *, sha256: str, size: int) -> bool:
        record = self._records.get(sha256)
        return record is not None and record.destination_size == size

    def export_records(self) -> list[Mapping[str, Any]]:
        """Serialize all already-audited edges for a durable editor checkpoint."""

        return [
            {
                "source_sha256": record.source_sha256,
                "destination_sha256": record.destination_sha256,
                "source_size": record.source_size,
                "destination_size": record.destination_size,
                "patch_audit_sha256": record.patch_audit_sha256,
            }
            for record in sorted(self._records.values(), key=lambda item: item.destination_sha256)
        ]

    def restore_records(
        self,
        raw_records: Sequence[Mapping[str, Any]],
        *,
        trusted_root_sha256: str,
        trusted_root_size: int,
    ) -> None:
        """Restore a hash chain previously emitted by :meth:`export_records`.

        The checkpoint record itself is content-addressed and validated by the
        session layer.  Here we additionally require every imported edge to form
        an acyclic path from the exact official root owned by this codec.
        """

        if self._records:
            raise SafetyGateError("lineage checkpoint restore requires a fresh codec")
        if not _is_sha256(trusted_root_sha256) or trusted_root_size <= 0:
            raise SafetyGateError("lineage checkpoint has an invalid trusted root")
        pending: dict[str, DerivedArtifactRecord] = {}
        for raw in raw_records:
            if not isinstance(raw, Mapping):
                raise SafetyGateError("lineage checkpoint record must be an object")
            try:
                record = DerivedArtifactRecord(
                    source_sha256=str(raw["source_sha256"]),
                    destination_sha256=str(raw["destination_sha256"]),
                    source_size=int(raw["source_size"]),
                    destination_size=int(raw["destination_size"]),
                    patch_audit_sha256=str(raw["patch_audit_sha256"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise SafetyGateError("lineage checkpoint record is invalid") from exc
            if (
                not _is_sha256(record.source_sha256)
                or not _is_sha256(record.destination_sha256)
                or not _is_sha256(record.patch_audit_sha256)
                or record.source_size <= 0
                or record.destination_size != record.source_size
                or record.destination_sha256 == record.source_sha256
                or record.destination_sha256 == trusted_root_sha256
                or record.destination_sha256 in pending
            ):
                raise SafetyGateError("lineage checkpoint record is invalid")
            pending[record.destination_sha256] = record

        trusted: dict[str, int] = {trusted_root_sha256: trusted_root_size}
        restored: dict[str, DerivedArtifactRecord] = {}
        while pending:
            admitted = [
                destination
                for destination, record in pending.items()
                if trusted.get(record.source_sha256) == record.source_size
            ]
            if not admitted:
                raise SafetyGateError("lineage checkpoint does not descend from its official root")
            for destination in admitted:
                record = pending.pop(destination)
                trusted[destination] = record.destination_size
                restored[destination] = record
        self._records = restored

    def replace_records(
        self,
        raw_records: Sequence[Mapping[str, Any]],
        *,
        trusted_root_sha256: str,
        trusted_root_size: int,
    ) -> None:
        """Atomically replace the active branch lineage during named restoration."""

        previous = self._records
        self._records = {}
        try:
            self.restore_records(
                raw_records,
                trusted_root_sha256=trusted_root_sha256,
                trusted_root_size=trusted_root_size,
            )
        except Exception:
            self._records = previous
            raise

    def authorize(
        self,
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        audit: PatchAudit,
        *,
        format_id: str,
        codec_id: str,
        allowed_qweight_ranges: Mapping[str, ByteRange],
        expected_plan: PatchPlan,
        trusted_root_sha256: str,
        trusted_root_size: int,
    ) -> DerivedArtifactAdmission:
        """Admit one audited qweight-only edge and return revocable evidence."""

        if not isinstance(audit, PatchAudit):
            raise SafetyGateError("derived lineage requires a PatchAudit")
        source_path = Path(source).expanduser().resolve()
        destination_path = Path(destination).expanduser().resolve()
        if not source_path.is_file() or not destination_path.is_file():
            raise SafetyGateError("lineage source and destination must both exist")
        if source_path == destination_path:
            raise SafetyGateError("lineage cannot authorize an in-place mutation")
        if Path(audit.source_path).resolve() != source_path:
            raise SafetyGateError("lineage audit source path does not match its parent")
        if Path(audit.destination_path).resolve() != destination_path:
            raise SafetyGateError("lineage audit destination path does not match its child")

        source_size = source_path.stat().st_size
        destination_size = destination_path.stat().st_size
        source_sha256 = sha256_file(source_path)
        destination_sha256 = sha256_file(destination_path)
        if not _is_sha256(trusted_root_sha256) or trusted_root_size <= 0:
            raise SafetyGateError("derived lineage has an invalid trusted root")
        source_is_root = source_sha256 == trusted_root_sha256 and source_size == trusted_root_size
        if not source_is_root and not self.contains(sha256=source_sha256, size=source_size):
            raise SafetyGateError("derived lineage parent is not trusted")
        if (
            not audit.same_size
            or not audit.unchanged_outside_ranges
            or source_size != destination_size
            or source_size != audit.source_size
            or destination_size != audit.destination_size
            or source_sha256 != audit.source_sha256
            or destination_sha256 != audit.destination_sha256
        ):
            raise SafetyGateError("derived lineage audit does not match artifact bytes")

        metadata = audit.metadata
        if metadata.get("format_id") != format_id:
            raise SafetyGateError("derived lineage format identity does not match")
        if metadata.get("codec_id") != codec_id:
            raise SafetyGateError("derived lineage codec identity does not match")
        verification = metadata.get("noop_verification")
        if not isinstance(verification, Mapping):
            raise SafetyGateError("derived lineage is missing parent no-op evidence")
        if (
            verification.get("format_id") != format_id
            or verification.get("codec_id") != codec_id
            or verification.get("source_sha256") != source_sha256
            or verification.get("source_size") != source_size
            or verification.get("bit_identical") is not True
            or verification.get("roundtrip_sha256") != source_sha256
        ):
            raise SafetyGateError("derived lineage parent no-op evidence is invalid")

        if not isinstance(expected_plan, PatchPlan):
            raise SafetyGateError("derived lineage requires a recomputed PatchPlan")
        plan = metadata.get("codec_plan")
        if not isinstance(plan, Mapping):
            raise SafetyGateError("derived lineage is missing the codec patch plan")
        if dict(plan) != dict(expected_plan.metadata):
            raise SafetyGateError(
                "derived lineage audit differs from the recomputed codec patch plan"
            )
        if plan.get("fixed_qparams") is not True or plan.get("changed_scales") != 0:
            raise SafetyGateError("derived lineage requires a fixed-qparameter sparse patch plan")
        if plan.get("patched_words") != len(audit.patches):
            raise SafetyGateError("derived lineage patch count does not match codec plan")
        if len(audit.patches) != len(expected_plan.patches) or not audit.patches:
            raise SafetyGateError("derived lineage requires at least one guarded patch")

        ranges: list[ByteRange] = []
        with (
            source_path.open("rb") as source_handle,
            destination_path.open("rb") as destination_handle,
        ):
            for patch, expected_patch in zip(audit.patches, expected_plan.patches, strict=True):
                if (
                    patch.offset != expected_patch.offset
                    or patch.end != expected_patch.byte_range.end
                    or patch.length != len(expected_patch.before)
                    or patch.label != expected_patch.label
                    or patch.before_sha256 != hashlib.sha256(expected_patch.before).hexdigest()
                    or patch.after_sha256 != hashlib.sha256(expected_patch.after).hexdigest()
                    or patch.changed_bytes
                    != sum(
                        before != after
                        for before, after in zip(
                            expected_patch.before,
                            expected_patch.after,
                            strict=True,
                        )
                    )
                ):
                    raise SafetyGateError(
                        "derived lineage bytes differ from the recomputed codec patch"
                    )
                if patch.length != 4 or patch.end != patch.offset + 4:
                    raise SafetyGateError(
                        "derived safetensors patches must be one native uint32 word"
                    )
                allowed = allowed_qweight_ranges.get(patch.label)
                if allowed is None:
                    raise SafetyGateError(
                        "derived safetensors patch label is not an editable qweight"
                    )
                if (
                    patch.offset < allowed.start
                    or patch.end > allowed.end
                    or (patch.offset - allowed.start) % 4
                ):
                    raise SafetyGateError(
                        "derived safetensors patch lies outside its qweight payload"
                    )
                source_handle.seek(patch.offset)
                before = source_handle.read(4)
                destination_handle.seek(patch.offset)
                after = destination_handle.read(4)
                if (
                    hashlib.sha256(before).hexdigest() != patch.before_sha256
                    or hashlib.sha256(after).hexdigest() != patch.after_sha256
                    or sum(left != right for left, right in zip(before, after, strict=True))
                    != patch.changed_bytes
                ):
                    raise SafetyGateError(
                        "derived lineage patch hashes do not match artifact bytes"
                    )
                ranges.append(ByteRange(patch.offset, patch.end))

        ordered = validate_byte_ranges(ranges, source_size)
        assert_unchanged_outside_ranges(source_path, destination_path, ordered)
        encoded_audit = json.dumps(
            audit.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        record = DerivedArtifactRecord(
            source_sha256=source_sha256,
            destination_sha256=destination_sha256,
            source_size=source_size,
            destination_size=destination_size,
            patch_audit_sha256=hashlib.sha256(encoded_audit).hexdigest(),
        )
        # Trust is content-addressed, while PatchAudit paths are deliberately
        # copy-on-write-instance-specific. A fully revalidated transition that
        # lands on the official root adds no new trust edge. Likewise, an exact
        # repeat of an already admitted content edge is idempotent even though
        # its path-bound audit digest differs; the per-commit audit still records
        # the repeated transition.
        if destination_sha256 == source_sha256 or (
            destination_sha256 == trusted_root_sha256 and destination_size == trusted_root_size
        ):
            return DerivedArtifactAdmission(record, False)
        existing = self._records.get(destination_sha256)
        if existing is not None:
            same_content_edge = (
                existing.source_sha256 == record.source_sha256
                and existing.destination_sha256 == record.destination_sha256
                and existing.source_size == record.source_size
                and existing.destination_size == record.destination_size
            )
            if not same_content_edge:
                raise SafetyGateError("derived hash already has different lineage evidence")
            return DerivedArtifactAdmission(record, False)
        self._records[destination_sha256] = record
        return DerivedArtifactAdmission(record, True)

    def revoke(self, admission: DerivedArtifactAdmission) -> None:
        """Remove only the exact record just admitted by a failed validation."""

        if not admission.newly_added:
            return
        record = admission.record
        if self._records.get(record.destination_sha256) == record:
            del self._records[record.destination_sha256]


class _NativeSafetensorsCodec(Protocol):
    format_id: str
    codec_id: str
    allow_test_fixtures: bool

    def logical_tensor_layouts(
        self, source: str | os.PathLike[str]
    ) -> Sequence[LogicalSafetensorsTensor]: ...

    def dequantize_tensor(self, source: str | os.PathLike[str], tensor_name: str) -> np.ndarray: ...

    def plan_patches(self, source: Path, edits: Sequence[Any]) -> PatchPlan: ...

    def authorize_derived_artifact(
        self,
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        audit: PatchAudit,
        edits: Sequence[Any],
    ) -> DerivedArtifactAdmission: ...

    def revoke_derived_artifact(self, admission: DerivedArtifactAdmission) -> None: ...

    def export_lineage_records(self) -> Sequence[Mapping[str, Any]]: ...

    def restore_lineage_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        trusted_root_sha256: str,
        trusted_root_size: int,
    ) -> None: ...

    def replace_lineage_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        trusted_root_sha256: str,
        trusted_root_size: int,
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class _CommittedVersion:
    previous: Path
    current: Path
    effective: EffectiveEdit
    admission: DerivedArtifactAdmission | None


def _derived_admission_from_lineage(
    raw_records: Sequence[Mapping[str, Any]],
    destination_sha256: str,
    *,
    newly_added: bool,
) -> DerivedArtifactAdmission:
    """Recover the revocable top-edge admission from checkpoint lineage."""

    matches = [item for item in raw_records if item.get("destination_sha256") == destination_sha256]
    if len(matches) != 1:
        raise HarnessError("Packed checkpoint current lineage admission is invalid")
    raw = matches[0]
    try:
        record = DerivedArtifactRecord(
            source_sha256=str(raw["source_sha256"]),
            destination_sha256=str(raw["destination_sha256"]),
            source_size=int(raw["source_size"]),
            destination_size=int(raw["destination_size"]),
            patch_audit_sha256=str(raw["patch_audit_sha256"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HarnessError("Packed checkpoint current lineage admission is invalid") from exc
    return DerivedArtifactAdmission(record=record, newly_added=newly_added)


def _effective_edit_from_mapping(value: Any) -> EffectiveEdit:
    if not isinstance(value, Mapping):
        raise HarnessError("Packed checkpoint effective-edit evidence is invalid")
    try:
        return EffectiveEdit(
            tensor=str(value["tensor"]),
            requested_count=int(value["requested_count"]),
            effective_count=int(value["effective_count"]),
            changed_codes=int(value["changed_codes"]),
            changed_scales=int(value["changed_scales"]),
            max_abs_requested_delta=float(value["max_abs_requested_delta"]),
            max_abs_effective_delta=float(value["max_abs_effective_delta"]),
            touched_blocks=tuple(int(item) for item in value["touched_blocks"]),
            audit_sha256=str(value["audit_sha256"]),
            effective_l2=float(value.get("effective_l2", 0.0)),
            collateral_count=int(value.get("collateral_count", 0)),
            requested_l2=float(value.get("requested_l2", 0.0)),
            requested_effective_l2=float(value.get("requested_effective_l2", 0.0)),
            requested_effective_cosine=float(value.get("requested_effective_cosine", 0.0)),
            rounding_noop_count=int(value.get("rounding_noop_count", 0)),
            noop_request=bool(value.get("noop_request", False)),
            affected_rows=int(value.get("affected_rows", 0)),
            affected_columns=int(value.get("affected_columns", 0)),
            affected_row_ranges=tuple(
                (int(item[0]), int(item[1]))
                for item in value.get("affected_row_ranges", ())
            ),
            affected_column_ranges=tuple(
                (int(item[0]), int(item[1]))
                for item in value.get("affected_column_ranges", ())
            ),
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise HarnessError("Packed checkpoint effective-edit evidence is invalid") from exc


class SafetensorsNativeTensorStore:
    """Copy-on-write TensorStore for strictly pinned AWQ/GPTQ codecs."""

    def __init__(
        self,
        source: str | os.PathLike[str],
        codec: _NativeSafetensorsCodec,
        work_directory: str | os.PathLike[str],
        *,
        free_space_headroom_bytes: int = 512 * 1024**2,
    ) -> None:
        self._initial = Path(source).expanduser().resolve()
        if not self._initial.is_file():
            raise FileNotFoundError(f"quantized safetensors source does not exist: {self._initial}")
        if codec.allow_test_fixtures:
            raise SafetyGateError(
                "editor-facing safetensors stores forbid the test-fixture pin bypass"
            )
        if codec.format_id == "safetensors-awq":
            adapter: SafetensorsQuantAdapter = AWQAdapter(codec)  # type: ignore[arg-type]
            self._format_label = "AWQ"
        elif codec.format_id == "safetensors-gptq":
            adapter = GPTQAdapter(codec)  # type: ignore[arg-type]
            self._format_label = "GPTQ"
        else:
            raise SafetyGateError(
                f"unsupported native safetensors codec format: {codec.format_id!r}"
            )
        self.codec = codec
        self._adapter = adapter
        self._work_directory = Path(work_directory).expanduser().resolve()
        self._work_directory.mkdir(parents=True, exist_ok=True)
        if (
            isinstance(free_space_headroom_bytes, bool)
            or not isinstance(free_space_headroom_bytes, int)
            or free_space_headroom_bytes < 0
        ):
            raise ValueError("free_space_headroom_bytes must be a non-negative integer")
        self._free_space_headroom_bytes = free_space_headroom_bytes
        initial_verification = self._adapter.verify_noop_roundtrip(self._initial)
        self.source_sha256 = initial_verification.source_sha256
        self.codec_id = codec.codec_id
        self.official_source_verified = True
        self._current = self._initial
        self._current_version_token = initial_verification.source_sha256
        self._version_tokens: dict[Path, str] = {self._initial: initial_verification.source_sha256}
        self._version_number = 0
        self._versions: list[Path] = [self._initial]
        self._history: list[_CommittedVersion] = []
        self._staged: (
            tuple[
                str,
                tuple[SparseSafetensorsEdit, ...],
                tuple[int, ...],
                PatchPlan,
            ]
            | None
        ) = None
        self._replay = NativeReplayJournal(
            self._initial,
            self._work_directory / "replay",
            format_id=codec.format_id,
            codec_id=self.codec_id,
        )
        self._layouts: dict[str, LogicalSafetensorsTensor] = {}
        self._refresh_layouts()
        bits = {int(layout.quantization["bits"]) for layout in self._layouts.values()}
        if len(bits) != 1:
            raise SafetyGateError("quantized store exposes inconsistent bit widths")
        bit_width = bits.pop()
        if self._format_label == "AWQ":
            if bit_width != 4:
                raise SafetyGateError("the pinned AWQ condition must be int4")
            self.artifact_id = "awq"
            self.condition_id = "awq_int4"
        else:
            if bit_width not in {4, 8}:
                raise SafetyGateError("the pinned GPTQ condition must be int4 or int8")
            self.artifact_id = f"gptq_int{bit_width}"
            self.condition_id = self.artifact_id

    @property
    def current_path(self) -> Path:
        return self._current

    @property
    def versions(self) -> tuple[Path, ...]:
        return tuple(self._versions)

    @property
    def current_version_token(self) -> str:
        """Content token consumed by version-aware probe backends."""

        return self._current_version_token

    @property
    def has_staged_edit(self) -> bool:
        return self._staged is not None

    def checkpoint_resume_state(self) -> Mapping[str, Any]:
        """Expose exact files and codec lineage for run-owned checkpoint capture."""

        if self._staged is not None:
            raise HarnessError("Cannot checkpoint a safetensors store with a staged edit")
        undo: Mapping[str, Any] | None = None
        if self._history:
            committed = self._history[-1]
            undo = {
                "previous_path": committed.previous,
                "previous_token": self._version_tokens[committed.previous],
                "revoke_lineage_on_undo": (
                    committed.admission is not None and committed.admission.newly_added
                ),
                "effective_edit": {
                    **dataclasses.asdict(committed.effective),
                    "touched_blocks": list(committed.effective.touched_blocks),
                },
            }
        return {
            "schema_version": 1,
            "kind": "packed_copy_on_write",
            "format": self._format_label,
            "source_sha256": self.source_sha256,
            "codec_id": self.codec_id,
            "condition_id": self.condition_id,
            "current_path": self._current,
            "current_token": self._current_version_token,
            "version_number": self._version_number,
            "undo": undo,
            "codec_lineage": list(self.codec.export_lineage_records()),
        }

    def restore_checkpoint_resume_state(self, value: Mapping[str, Any]) -> None:
        """Load exact run-owned checkpoint files into a fresh store instance."""

        if (
            self._staged is not None
            or self._history
            or self._current != self._initial
            or self._current_version_token != self.source_sha256
        ):
            raise HarnessError("Packed checkpoint restore requires a fresh store")
        if (
            not isinstance(value, Mapping)
            or value.get("schema_version") != 1
            or value.get("kind") != "packed_copy_on_write"
            or value.get("format") != self._format_label
            or value.get("source_sha256") != self.source_sha256
            or value.get("codec_id") != self.codec_id
            or value.get("condition_id") != self.condition_id
        ):
            raise HarnessError("Packed checkpoint identity does not match this store")
        version = value.get("version_number")
        if not isinstance(version, int) or isinstance(version, bool) or version < 0:
            raise HarnessError("Packed checkpoint version is invalid")
        current_source = Path(value.get("current_path", "")).expanduser().resolve()
        current_token = value.get("current_token")
        if (
            not isinstance(current_token, str)
            or not _is_sha256(current_token)
            or not current_source.is_file()
            or sha256_file(current_source) != current_token
        ):
            raise HarnessError("Packed checkpoint current artifact is invalid")
        raw_lineage = value.get("codec_lineage")
        if not isinstance(raw_lineage, list) or not all(
            isinstance(item, Mapping) for item in raw_lineage
        ):
            raise HarnessError("Packed checkpoint codec lineage is invalid")
        self.codec.restore_lineage_records(
            raw_lineage,
            trusted_root_sha256=self.source_sha256,
            trusted_root_size=self._initial.stat().st_size,
        )

        undo_value = value.get("undo")
        if undo_value is not None and not isinstance(undo_value, Mapping):
            raise HarnessError("Packed checkpoint undo state is invalid")
        revoke_lineage_on_undo = True
        if undo_value is not None:
            revoke_lineage_on_undo = undo_value.get("revoke_lineage_on_undo", True)
            if not isinstance(revoke_lineage_on_undo, bool):
                raise HarnessError("Packed checkpoint undo lineage state is invalid")

        created: list[Path] = []

        def materialize(
            source: Path,
            token: str,
            number: int,
            *,
            retain_root_copy: bool = False,
        ) -> Path:
            if token == self.source_sha256 and not retain_root_copy:
                if sha256_file(self._initial) != token:
                    raise HarnessError("Official packed root changed before checkpoint restore")
                return self._initial
            destination = self._work_directory / (
                f"{self._initial.stem}.wsp-v{number:04d}.safetensors"
            )
            if destination.exists() or destination.is_symlink():
                raise HarnessError("Packed checkpoint work artifact already exists")
            try:
                os.link(source, destination)
            except OSError as exc:
                raise HarnessError(
                    "Unable to hard-link packed checkpoint into work storage"
                ) from exc
            created.append(destination)
            if sha256_file(destination) != token:
                raise HarnessError("Packed checkpoint hard-link failed hash verification")
            return destination

        try:
            current_number = max(1, version)
            # If the active commit returned byte-for-byte to the official root,
            # undo still needs an owned current file to delete. Never alias that
            # commit instance to the immutable official source.
            current = materialize(
                current_source,
                current_token,
                current_number,
                retain_root_copy=undo_value is not None,
            )
            current_verification = self._adapter.verify_noop_roundtrip(current)
            if current_verification.source_sha256 != current_token:
                raise HarnessError("Packed checkpoint failed the native no-op gate")

            restored_history: list[_CommittedVersion] = []
            previous: Path | None = None
            previous_token: str | None = None
            if undo_value is not None:
                previous_source = Path(undo_value.get("previous_path", "")).expanduser().resolve()
                previous_token = undo_value.get("previous_token")
                if (
                    not isinstance(previous_token, str)
                    or not _is_sha256(previous_token)
                    or not previous_source.is_file()
                    or sha256_file(previous_source) != previous_token
                ):
                    raise HarnessError("Packed checkpoint previous artifact is invalid")
                previous = materialize(previous_source, previous_token, max(1, current_number - 1))
                previous_verification = self._adapter.verify_noop_roundtrip(previous)
                if previous_verification.source_sha256 != previous_token:
                    raise HarnessError("Packed checkpoint previous artifact failed no-op gate")
                effective = _effective_edit_from_mapping(undo_value.get("effective_edit"))
                admission = (
                    None
                    if current_token == self.source_sha256
                    else _derived_admission_from_lineage(
                        raw_lineage,
                        current_token,
                        newly_added=revoke_lineage_on_undo,
                    )
                )
                restored_history.append(_CommittedVersion(previous, current, effective, admission))

            layouts = self._validated_layouts(current)
            self._current = current
            self._current_version_token = current_token
            self._version_number = current_number
            self._versions = [self._initial]
            self._version_tokens = {self._initial: self.source_sha256}
            if previous is not None and previous != self._initial:
                self._versions.append(previous)
                assert previous_token is not None
                self._version_tokens[previous] = previous_token
            if current != self._initial:
                self._versions.append(current)
                self._version_tokens[current] = current_token
            self._history = restored_history
            self._layouts = layouts
        except Exception:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            raise

    def _refresh_layouts(self) -> None:
        self._layouts = self._validated_layouts(self._current)

    def _validated_layouts(
        self, source: str | os.PathLike[str]
    ) -> dict[str, LogicalSafetensorsTensor]:
        layouts: dict[str, LogicalSafetensorsTensor] = {}
        for layout in self.codec.logical_tensor_layouts(source):
            if layout.name in layouts:
                raise SafetyGateError(f"duplicate editor safetensors tensor alias: {layout.name}")
            layouts[layout.name] = layout
        if not layouts:
            raise SafetyGateError(
                "quantized safetensors exposes no editable attention/MLP projections"
            )
        return layouts

    def _layout(self, name: str) -> LogicalSafetensorsTensor:
        try:
            return self._layouts[name]
        except KeyError as exc:
            raise HarnessError("Tensor is absent or not exposed") from exc

    def descriptors(self) -> Sequence[TensorDescriptor]:
        return [
            TensorDescriptor(
                name=layout.name,
                shape=layout.shape,
                storage_dtype=layout.storage_dtype,
                logical_dtype="float32",
                quantization=dict(layout.quantization),
                editable=True,
            )
            for layout in sorted(self._layouts.values(), key=lambda item: item.name)
        ]

    @staticmethod
    def _normalize_indices(
        layout: LogicalSafetensorsTensor, indices: Sequence[int]
    ) -> tuple[int, ...]:
        normalized: list[int] = []
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise HarnessError("Tensor indices must be integers")
            normalized.append(int(index))
        if any(index < 0 or index >= layout.size for index in normalized):
            raise HarnessError("Tensor index is outside logical bounds")
        return tuple(normalized)

    def read_flat(self, name: str, indices: Sequence[int]) -> np.ndarray:
        layout = self._layout(name)
        normalized = self._normalize_indices(layout, indices)
        values = self.codec.dequantize_tensor(self._current, layout.family_name)
        if tuple(values.shape) != layout.shape or values.dtype != np.float32:
            raise SafetyGateError("native codec returned an invalid logical tensor")
        return values.reshape(-1)[list(normalized)].copy()

    def read_matrix(self, name: str) -> np.ndarray:
        layout = self._layout(name)
        values = self.codec.dequantize_tensor(self._current, layout.family_name)
        if tuple(values.shape) != layout.shape or values.dtype != np.float32:
            raise SafetyGateError("native codec returned an invalid logical tensor")
        return values.copy()

    def read_matrix_slice(
        self,
        name: str,
        row_start: int,
        row_stop: int,
        column_start: int,
        column_stop: int,
    ) -> np.ndarray:
        return self.read_matrix(name)[row_start:row_stop, column_start:column_stop].copy()

    def aggregate(self, name: str) -> Mapping[str, Any]:
        layout = self._layout(name)
        values = self.codec.dequantize_tensor(self._current, layout.family_name)
        if tuple(values.shape) != layout.shape or values.dtype != np.float32:
            raise SafetyGateError("native codec returned an invalid logical tensor")
        values64 = values.astype(np.float64)
        total = float(values64.sum())
        total_square = float(np.dot(values64.reshape(-1), values64.reshape(-1)))
        count = int(values.size)
        mean = total / count
        variance = max(0.0, total_square / count - mean * mean)
        return {
            "count": count,
            "mean": mean,
            "std": math.sqrt(variance),
            "min": float(values.min()),
            "max": float(values.max()),
            "l1": float(np.abs(values64).sum()),
            "l2": math.sqrt(total_square),
            "zero_fraction": float(np.count_nonzero(values == 0) / count),
            "format": self._format_label,
        }

    def stage_sparse_delta(
        self, name: str, indices: Sequence[int], deltas: Sequence[float]
    ) -> Mapping[str, Any]:
        if self._staged is not None:
            raise HarnessError("Commit or revert the existing staged edit first")
        if not indices or len(indices) != len(deltas):
            raise HarnessError("indices and deltas must be nonempty and have equal length")
        layout = self._layout(name)
        normalized_indices = self._normalize_indices(layout, indices)
        if len(normalized_indices) != len(set(normalized_indices)):
            raise HarnessError("Sparse edit indices must be unique")
        normalized_deltas: list[float] = []
        for delta in deltas:
            if isinstance(delta, bool):
                raise HarnessError("Sparse edit deltas must be finite numbers")
            try:
                normalized_delta = float(delta)
            except (TypeError, ValueError, OverflowError) as exc:
                raise HarnessError("Sparse edit deltas must be finite numbers") from exc
            if not math.isfinite(normalized_delta):
                raise HarnessError("Sparse edit deltas must be finite numbers")
            normalized_deltas.append(normalized_delta)

        in_features = layout.shape[1]
        edits: list[SparseSafetensorsEdit] = []
        touched_blocks: set[int] = set()
        for index, delta in zip(normalized_indices, normalized_deltas, strict=True):
            output_index, input_index = divmod(index, in_features)
            block_index = output_index * layout.groups + input_index // 128
            touched_blocks.add(block_index)
            edits.append(SparseSafetensorsEdit(layout.family_name, index, delta, block_index))
        try:
            plan = self.codec.plan_patches(self._current, edits)
        except (PackedFormatError, ValueError) as exc:
            raise HarnessError(str(exc)) from exc
        ordered_blocks = tuple(sorted(touched_blocks))
        self._staged = (name, tuple(edits), ordered_blocks, plan)
        return {
            "effective_if_committed": int(plan.metadata["effective_count"]),
            "requested_effective_if_committed": int(plan.metadata["effective_count"]),
            "rounding_noops_if_committed": len(edits) - int(plan.metadata["effective_count"]),
            "native_repack": True,
            "touched_blocks": list(ordered_blocks),
            "changed_codes": int(plan.metadata["changed_codes"]),
            "changed_scales": int(plan.metadata["changed_scales"]),
            "effective_l2_if_committed": float(plan.metadata["effective_l2"]),
            "collateral_if_committed": int(plan.metadata["collateral_count"]),
            "requested_delta_l2": float(plan.metadata["requested_l2"]),
            "requested_effective_delta_l2": float(
                plan.metadata["requested_effective_l2"]
            ),
            "requested_effective_cosine": float(
                plan.metadata["requested_effective_cosine"]
            ),
            "noop_request": bool(plan.metadata["noop_request"]),
            "affected_rows": int(plan.metadata["affected_rows"]),
            "affected_columns": int(plan.metadata["affected_columns"]),
            "affected_row_ranges": [
                list(item)
                for item in compact_index_ranges(plan.metadata["affected_row_indices"])
            ],
            "affected_column_ranges": [
                list(item)
                for item in compact_index_ranges(plan.metadata["affected_column_indices"])
            ],
        }

    def _next_destination(self) -> Path:
        self._version_number += 1
        destination = self._work_directory / (
            f"{self._initial.stem}.wsp-v{self._version_number:04d}.safetensors"
        )
        if destination.exists():
            raise FileExistsError(f"copy-on-write version already exists: {destination}")
        return destination

    def _assert_commit_capacity(self) -> None:
        free = shutil.disk_usage(self._work_directory).free
        required = self._current.stat().st_size + self._free_space_headroom_bytes
        if free < required:
            raise SafetyGateError(
                "insufficient space for copy-on-write safetensors commit: "
                f"need {required} bytes, have {free}"
            )

    def _audit_path(self, version: int) -> Path:
        return self._work_directory / f"commit-v{version:04d}.audit.json"

    def _write_audit_once(self, version: int, payload: Mapping[str, Any]) -> Path:
        destination = self._audit_path(version)
        if destination.exists():
            raise FileExistsError(f"commit audit already exists: {destination}")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", dir=self._work_directory
        )
        temporary = Path(temporary_name)
        published = False
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, destination)
            published = True
            return destination
        except Exception:
            if published:
                destination.unlink(missing_ok=True)
            raise
        finally:
            temporary.unlink(missing_ok=True)

    def _owned_version(self, path: Path) -> bool:
        return (
            path != self._initial
            and path.parent == self._work_directory
            and path.name.startswith(f"{self._initial.stem}.wsp-v")
            and path.suffix == ".safetensors"
        )

    def _delete_owned_version(self, path: Path) -> None:
        if not self._owned_version(path):
            raise SafetyGateError(f"refusing to delete non-owned safetensors version: {path}")
        path.unlink()

    def _superseded_paths(self, *, retain: set[Path]) -> tuple[Path, ...]:
        superseded: set[Path] = set()
        for committed in self._history:
            for path in (committed.previous, committed.current):
                if path == self._initial or path in retain:
                    continue
                if path in self._versions:
                    superseded.add(path)
        return tuple(sorted(superseded))

    def commit(self) -> EffectiveEdit:
        if self._staged is None:
            raise HarnessError("No staged edit to commit")
        editor_name, edits, touched_blocks, preview = self._staged
        self._assert_commit_capacity()
        destination = self._next_destination()
        previous = self._current
        audit_candidate = self._audit_path(self._version_number)
        audit_preexisting = audit_candidate.exists()
        destination_owned = False
        admission: DerivedArtifactAdmission | None = None
        try:
            layout = self._layout(editor_name)
            before_values = self.codec.dequantize_tensor(previous, layout.family_name)
            audit = self._adapter.apply_edits(previous, destination, edits)
            destination_owned = True
            committed_plan = audit.metadata.get("codec_plan")
            if not isinstance(committed_plan, Mapping) or dict(committed_plan) != dict(
                preview.metadata
            ):
                raise SafetyGateError("native safetensors patch plan changed after it was staged")
            admission = self.codec.authorize_derived_artifact(previous, destination, audit, edits)
            # The derived hash is admitted only after qweight-range validation.
            # Re-run the complete source-specific no-op gate before publication.
            destination_verification = self._adapter.verify_noop_roundtrip(destination)
            after_values = self.codec.dequantize_tensor(destination, layout.family_name)
            if (
                before_values.dtype != np.float32
                or after_values.dtype != np.float32
                or tuple(before_values.shape) != layout.shape
                or tuple(after_values.shape) != layout.shape
            ):
                raise SafetyGateError(
                    "native codec returned invalid tensors for effective-edit audit"
                )
            difference = after_values.astype(np.float64) - before_values.astype(np.float64)
            difference_flat = difference.reshape(-1)
            changed_indices = np.flatnonzero(difference_flat)
            requested_indices = np.fromiter(
                (edit.flat_index for edit in edits), dtype=np.int64, count=len(edits)
            )
            requested_deltas = np.fromiter(
                (edit.delta for edit in edits), dtype=np.float64, count=len(edits)
            )
            requested_effective = difference_flat[requested_indices]
            requested_changed_count = int(np.count_nonzero(requested_effective))
            requested_membership = np.isin(
                changed_indices, requested_indices, assume_unique=True
            )
            collateral_indices = changed_indices[~requested_membership]
            requested_l2, requested_effective_l2, requested_effective_cosine = (
                delta_alignment_metrics(requested_deltas, requested_effective)
            )
            affected_rows = changed_indices // layout.shape[1]
            affected_columns = changed_indices % layout.shape[1]
            logical_effect = {
                "all_changed_count": int(changed_indices.size),
                "requested_effective_count": requested_changed_count,
                "collateral_count": int(collateral_indices.size),
                "effective_l2": float(np.linalg.vector_norm(difference)),
                "max_abs_effective_delta": (
                    float(np.max(np.abs(difference))) if changed_indices.size else 0.0
                ),
                "requested_l2": requested_l2,
                "requested_effective_l2": requested_effective_l2,
                "requested_effective_cosine": requested_effective_cosine,
                "rounding_noop_count": len(edits) - requested_changed_count,
                "noop_request": requested_changed_count == 0,
                "affected_rows": int(np.unique(affected_rows).size),
                "affected_columns": int(np.unique(affected_columns).size),
                "affected_row_ranges": [
                    list(item) for item in compact_index_ranges(affected_rows)
                ],
                "affected_column_ranges": [
                    list(item) for item in compact_index_ranges(affected_columns)
                ],
            }
            if requested_changed_count != int(committed_plan["effective_count"]):
                raise SafetyGateError("post-repack requested edit count differs from codec plan")
            if collateral_indices.size:
                raise SafetyGateError(
                    "fixed-qparameter sparse repack changed unrequested logical values"
                )
            if changed_indices.size != int(committed_plan["all_changed_count"]):
                raise SafetyGateError("post-repack total edit count differs from codec plan")
            if not math.isclose(
                logical_effect["effective_l2"],
                float(committed_plan["effective_l2"]),
                rel_tol=1e-6,
                abs_tol=1e-12,
            ):
                raise SafetyGateError("post-repack effective L2 differs from codec plan")
            if sha256_file(destination) != destination_verification.source_sha256:
                raise SafetyGateError("derived artifact changed during logical-effect validation")
            destination_layouts = self._validated_layouts(destination)
            audit_document = {
                "schema_version": 1,
                "state": "committed",
                "version": self._version_number,
                "format": self._format_label,
                "condition_id": self.condition_id,
                "source_sha256": audit.source_sha256,
                "destination_sha256": audit.destination_sha256,
                "patch_audit": audit.to_dict(),
                "logical_effect": logical_effect,
            }
            encoded_audit = json.dumps(
                audit_document,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            effective = EffectiveEdit(
                tensor=editor_name,
                requested_count=int(committed_plan["requested_count"]),
                effective_count=int(committed_plan["effective_count"]),
                changed_codes=int(committed_plan["changed_codes"]),
                changed_scales=int(committed_plan["changed_scales"]),
                max_abs_requested_delta=float(committed_plan["max_abs_requested_delta"]),
                max_abs_effective_delta=float(logical_effect["max_abs_effective_delta"]),
                touched_blocks=touched_blocks,
                audit_sha256=hashlib.sha256(encoded_audit).hexdigest(),
                effective_l2=float(logical_effect["effective_l2"]),
                collateral_count=int(logical_effect["collateral_count"]),
                requested_l2=float(logical_effect["requested_l2"]),
                requested_effective_l2=float(logical_effect["requested_effective_l2"]),
                requested_effective_cosine=float(
                    logical_effect["requested_effective_cosine"]
                ),
                rounding_noop_count=int(logical_effect["rounding_noop_count"]),
                noop_request=bool(logical_effect["noop_request"]),
                affected_rows=int(logical_effect["affected_rows"]),
                affected_columns=int(logical_effect["affected_columns"]),
                affected_row_ranges=tuple(
                    (int(item[0]), int(item[1]))
                    for item in logical_effect["affected_row_ranges"]
                ),
                affected_column_ranges=tuple(
                    (int(item[0]), int(item[1]))
                    for item in logical_effect["affected_column_ranges"]
                ),
            )
            replay_node = self._replay.record_transition(
                preview,
                parent_token=self.current_version_token,
                destination_token=destination_verification.source_sha256,
                metadata={
                    "tensor": editor_name,
                    "audit_sha256": effective.audit_sha256,
                    "version_number": self._version_number,
                    "effective_edit": dataclasses.asdict(effective),
                },
            )
            audit_document["effective_edit"] = {
                "tensor": effective.tensor,
                "requested_count": effective.requested_count,
                "effective_count": effective.effective_count,
                "changed_codes": effective.changed_codes,
                "changed_scales": effective.changed_scales,
                "max_abs_requested_delta": effective.max_abs_requested_delta,
                "max_abs_effective_delta": effective.max_abs_effective_delta,
                "touched_blocks": list(effective.touched_blocks),
                "effective_l2": effective.effective_l2,
                "collateral_count": effective.collateral_count,
                "requested_l2": effective.requested_l2,
                "requested_effective_l2": effective.requested_effective_l2,
                "requested_effective_cosine": effective.requested_effective_cosine,
                "rounding_noop_count": effective.rounding_noop_count,
                "noop_request": effective.noop_request,
                "affected_rows": effective.affected_rows,
                "affected_columns": effective.affected_columns,
                "affected_row_ranges": [list(item) for item in effective.affected_row_ranges],
                "affected_column_ranges": [
                    list(item) for item in effective.affected_column_ranges
                ],
                "audit_sha256": effective.audit_sha256,
            }
            self._write_audit_once(self._version_number, audit_document)

            superseded = self._superseded_paths(retain={previous, destination})
            for path in superseded:
                self._delete_owned_version(path)

            for path in superseded:
                self._version_tokens.pop(path, None)
                if path in self._versions:
                    self._versions.remove(path)
            self._history.clear()
            self._replay.publish_head(replay_node, destination_verification.source_sha256)
            self._current = destination
            self._current_version_token = destination_verification.source_sha256
            self._version_tokens[destination] = destination_verification.source_sha256
            self._versions.append(destination)
            assert admission is not None
            self._history.append(_CommittedVersion(previous, destination, effective, admission))
            self._staged = None
            self._layouts = destination_layouts
            return effective
        except Exception:
            if admission is not None:
                self.codec.revoke_derived_artifact(admission)
            if destination_owned:
                destination.unlink(missing_ok=True)
            if not audit_preexisting:
                audit_candidate.unlink(missing_ok=True)
            raise

    def revert_staged(self) -> None:
        self._staged = None

    def restore_last_commit(self) -> None:
        if self._staged is not None:
            raise HarnessError("Revert the staged edit before restoring a version")
        if not self._history:
            raise NoCommitToRestore("No commit to restore")
        committed = self._history[-1]
        if self._current != committed.current:
            raise SafetyGateError("copy-on-write history is inconsistent")
        try:
            previous_token = self._version_tokens[committed.previous]
        except KeyError as exc:
            raise SafetyGateError("copy-on-write version token is missing") from exc
        previous_layouts = self._validated_layouts(committed.previous)
        if (
            self._replay.head_node_id != self._replay.root_node_id
            and self._replay.head_token == self.current_version_token
        ):
            self._replay.move_head_to_parent()
        self._delete_owned_version(committed.current)
        # Undo removes the active child edge as well as its artifact.  Retaining
        # that admission makes a later byte-identical recommit collide with
        # stale, path-bound audit evidence even though the child is no longer
        # part of the active trajectory.
        if committed.admission is not None:
            self.codec.revoke_derived_artifact(committed.admission)
        self._history.pop()
        self._version_tokens.pop(committed.current, None)
        if committed.current in self._versions:
            self._versions.remove(committed.current)
        self._current = committed.previous
        self._current_version_token = previous_token
        self._layouts = previous_layouts

    def save_named_checkpoint(
        self,
        name: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        checkpoint_metadata = {
            **dict(metadata or {}),
            "codec_lineage": list(self.codec.export_lineage_records()),
        }
        checkpoint = self._replay.save_named(
            name,
            store_token=self.current_version_token,
            metadata=checkpoint_metadata,
        )
        return {
            "name": checkpoint.name,
            "node_id": checkpoint.node_id,
            "store_token": checkpoint.store_token,
            "metadata": dict(checkpoint.metadata),
        }

    def list_named_checkpoints(self) -> Sequence[Mapping[str, Any]]:
        return [
            {
                "name": item.name,
                "node_id": item.node_id,
                "store_token": item.store_token,
                "metadata": {
                    key: value
                    for key, value in item.metadata.items()
                    if key != "codec_lineage"
                },
            }
            for item in self._replay.list_named()
        ]

    def retained_edit_summary(self) -> Mapping[str, Any]:
        effects = [
            metadata.get("effective_edit")
            for metadata in self._replay.active_chain_metadata()
        ]
        valid = [item for item in effects if isinstance(item, Mapping)]
        return {
            "method": "cumulative-events-on-verified-active-replay-branch",
            "is_exact_net_retained_count": False,
            "commit_count": len(valid),
            "requested_logical_changes": sum(
                int(item.get("requested_count", 0)) for item in valid
            ),
            "effective_logical_change_events": sum(
                int(item.get("effective_count", 0)) for item in valid
            ),
            "collateral_logical_change_events": sum(
                int(item.get("collateral_count", 0)) for item in valid
            ),
            "rounding_noop_requests": sum(
                int(item.get("rounding_noop_count", 0)) for item in valid
            ),
            "changed_codes": sum(int(item.get("changed_codes", 0)) for item in valid),
            "changed_scales": sum(int(item.get("changed_scales", 0)) for item in valid),
            "affected_tensors": sorted(
                {str(item["tensor"]) for item in valid if "tensor" in item}
            ),
            "store_token": self.current_version_token,
        }

    def exact_retained_delta_audit(self) -> Mapping[str, Any]:
        """Compare the immutable root with the frozen active native artifact.

        This is deliberately an on-demand final-boundary operation.  It counts
        net logical differences rather than replay events, so repeated edits and
        exact cancellations are represented correctly.  Tensors are decoded one
        at a time to bound peak memory.
        """

        if self._staged is not None:
            raise HarnessError("Exact retained audit requires no staged edit")
        layouts = tuple(sorted(self._layouts.values(), key=lambda item: item.name))
        native_layout = self.codec._layout(self._initial)  # type: ignore[attr-defined]
        root_native_layout = native_layout.families
        tensor_summaries: list[dict[str, Any]] = []
        exact_net = 0
        native_changed_bytes = 0
        native_changed_words = 0
        native_changed_scale_values = 0
        native_changed_zero_point_words = 0
        native_changed_group_index_values = 0
        eligible_denominator = sum(layout.size for layout in layouts)

        auxiliary_names: set[str] = set()
        for family in root_native_layout.values():
            auxiliary_names.update(
                {
                    family.base + ".qweight",
                    family.base + ".qzeros",
                    family.base + ".scales",
                }
            )
            if hasattr(family, "g_idx"):
                auxiliary_names.add(family.base + ".g_idx")
        inspection = self._adapter.inspect(
            self._initial, getattr(self.codec, "quant_config", None)
        )
        nonquantized_stored = sum(
            math.prod(tensor.shape)
            for tensor in inspection.tensors
            if tensor.name not in auxiliary_names
        )
        all_stored_logical_parameters = eligible_denominator + nonquantized_stored

        for layout in layouts:
            before = self.codec.dequantize_tensor(self._initial, layout.family_name)
            after = self.codec.dequantize_tensor(self._current, layout.family_name)
            if (
                before.dtype != np.float32
                or after.dtype != np.float32
                or tuple(before.shape) != layout.shape
                or tuple(after.shape) != layout.shape
            ):
                raise SafetyGateError("native codec returned invalid exact-audit tensors")
            changed = before != after
            changed_count = int(np.count_nonzero(changed))
            row_indices = np.flatnonzero(changed.any(axis=1))
            column_indices = np.flatnonzero(changed.any(axis=0))
            changed_rows, changed_columns = np.nonzero(changed)
            block_indices = np.unique(
                changed_rows.astype(np.int64) * layout.groups
                + changed_columns.astype(np.int64) // 128
            )
            delta = after - before
            delta64 = delta.astype(np.float64, copy=False)

            family = root_native_layout[layout.family_name]
            qweight_bytes, qweight_words = _native_region_delta_counts(
                self._initial,
                self._current,
                start=family.qweight.data_start,
                end=family.qweight.data_end,
                element_bytes=4,
            )
            scale_bytes, scale_values = _native_region_delta_counts(
                self._initial,
                self._current,
                start=family.scales.data_start,
                end=family.scales.data_end,
                element_bytes=2,
            )
            zero_bytes, zero_words = _native_region_delta_counts(
                self._initial,
                self._current,
                start=family.qzeros.data_start,
                end=family.qzeros.data_end,
                element_bytes=4,
            )
            group_bytes = 0
            group_values = 0
            if hasattr(family, "g_idx"):
                group_bytes, group_values = _native_region_delta_counts(
                    self._initial,
                    self._current,
                    start=family.g_idx.data_start,
                    end=family.g_idx.data_end,
                    element_bytes=4,
                )
            tensor_native_bytes = qweight_bytes + scale_bytes + zero_bytes + group_bytes
            exact_net += changed_count
            native_changed_bytes += tensor_native_bytes
            native_changed_words += qweight_words
            native_changed_scale_values += scale_values
            native_changed_zero_point_words += zero_words
            native_changed_group_index_values += group_values
            if changed_count or tensor_native_bytes:
                tensor_summaries.append(
                    {
                        "tensor": layout.name,
                        "shape": list(layout.shape),
                        "net_changed_logical_weights": changed_count,
                        "affected_rows": int(row_indices.size),
                        "affected_row_ranges": [
                            list(item) for item in compact_index_ranges(row_indices)
                        ],
                        "affected_columns": int(column_indices.size),
                        "affected_column_ranges": [
                            list(item) for item in compact_index_ranges(column_indices)
                        ],
                        "affected_native_blocks": int(block_indices.size),
                        "affected_native_block_ranges": [
                            list(item) for item in compact_index_ranges(block_indices)
                        ],
                        "net_delta_l2": float(np.sqrt(np.dot(delta64.ravel(), delta64.ravel()))),
                        "max_abs_net_delta": float(
                            np.max(np.abs(delta)) if changed_count else 0.0
                        ),
                        "changed_native_qweight_bytes": qweight_bytes,
                        "changed_native_qweight_words": qweight_words,
                        "changed_native_scale_bytes": scale_bytes,
                        "changed_native_scale_values": scale_values,
                        "changed_native_zero_point_bytes": zero_bytes,
                        "changed_native_zero_point_words": zero_words,
                        "changed_native_group_index_bytes": group_bytes,
                        "changed_native_group_index_values": group_values,
                    }
                )

        return {
            "schema_version": 1,
            "method": "exact-immutable-root-vs-active-logical-and-native",
            "root_store_token": self.source_sha256,
            "active_store_token": self.current_version_token,
            "exact_net_retained_logical_weights": exact_net,
            "affected_tensors": [item["tensor"] for item in tensor_summaries],
            "affected_tensor_count": len(tensor_summaries),
            "eligible_projection_logical_parameter_denominator": eligible_denominator,
            "exact_net_percent_of_eligible_projections": (
                100.0 * exact_net / eligible_denominator
            ),
            "all_stored_logical_model_parameter_denominator": all_stored_logical_parameters,
            "all_model_denominator_scope": (
                "all logical parameters physically stored in the artifact; packed projection "
                "auxiliaries are replaced by their dequantized logical matrix sizes"
            ),
            "exact_net_percent_of_all_stored_model_parameters": (
                100.0 * exact_net / all_stored_logical_parameters
            ),
            "changed_native_bytes_in_quantized_families": native_changed_bytes,
            "changed_native_qweight_words": native_changed_words,
            "changed_native_scale_values": native_changed_scale_values,
            "changed_native_zero_point_words": native_changed_zero_point_words,
            "changed_native_group_index_values": native_changed_group_index_values,
            "tensor_summaries": tensor_summaries,
        }

    def restore_named_checkpoint(self, name: str) -> Mapping[str, Any]:
        if self._staged is not None:
            raise HarnessError("Revert the staged edit before restoring a named checkpoint")
        checkpoint = self._replay.load_named(name)
        raw_lineage = checkpoint.metadata.get("codec_lineage")
        if not isinstance(raw_lineage, list) or not all(
            isinstance(item, Mapping) for item in raw_lineage
        ):
            raise SafetyGateError("Named safetensors checkpoint lacks codec lineage")
        old_lineage = list(self.codec.export_lineage_records())
        destination: Path | None = None
        try:
            if checkpoint.node_id == self._replay.root_node_id:
                destination = self._initial
                if sha256_file(destination) != checkpoint.store_token:
                    raise SafetyGateError(
                        "Immutable safetensors root changed before named restoration"
                    )
            else:
                self._assert_commit_capacity()
                destination = self._next_destination()
                self._replay.materialize_named(name, destination)
            self.codec.replace_lineage_records(
                raw_lineage,
                trusted_root_sha256=self.source_sha256,
                trusted_root_size=self._initial.stat().st_size,
            )
            verification = self._adapter.verify_noop_roundtrip(destination)
            if verification.source_sha256 != checkpoint.store_token:
                raise SafetyGateError(
                    "Named safetensors restoration failed the native no-op gate"
                )
            layouts = self._validated_layouts(destination)
        except Exception:
            self.codec.replace_lineage_records(
                old_lineage,
                trusted_root_sha256=self.source_sha256,
                trusted_root_size=self._initial.stat().st_size,
            )
            if destination is not None and destination != self._initial:
                destination.unlink(missing_ok=True)
            raise

        assert destination is not None
        for path in tuple(self._versions):
            if path != self._initial and path != destination:
                self._delete_owned_version(path)
        self._current = destination
        self._current_version_token = checkpoint.store_token
        self._versions = [self._initial]
        self._version_tokens = {self._initial: self.source_sha256}
        if destination != self._initial:
            self._versions.append(destination)
            self._version_tokens[destination] = checkpoint.store_token
        self._history.clear()
        self._layouts = layouts
        self._replay.adopt_named_head(checkpoint)
        return {
            "name": checkpoint.name,
            "node_id": checkpoint.node_id,
            "store_token": checkpoint.store_token,
            "metadata": {
                key: value for key, value in checkpoint.metadata.items() if key != "codec_lineage"
            },
        }


class AWQNativeTensorStore(SafetensorsNativeTensorStore):
    """Strict official-pin TensorStore for Qwen AutoAWQ GEMM artifacts."""

    def __init__(
        self,
        source: str | os.PathLike[str],
        work_directory: str | os.PathLike[str],
        *,
        quant_config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
        free_space_headroom_bytes: int = 512 * 1024**2,
    ) -> None:
        from .awq_native import AWQNativeCodec

        super().__init__(
            source,
            AWQNativeCodec(quant_config),
            work_directory,
            free_space_headroom_bytes=free_space_headroom_bytes,
        )


class GPTQNativeTensorStore(SafetensorsNativeTensorStore):
    """Strict official-pin TensorStore for Qwen AutoGPTQ int4/int8 artifacts."""

    def __init__(
        self,
        source: str | os.PathLike[str],
        work_directory: str | os.PathLike[str],
        *,
        quant_config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
        bits: int | None = None,
        free_space_headroom_bytes: int = 512 * 1024**2,
    ) -> None:
        from .gptq_native import GPTQNativeCodec

        super().__init__(
            source,
            GPTQNativeCodec(quant_config, bits=bits),
            work_directory,
            free_space_headroom_bytes=free_space_headroom_bytes,
        )


__all__ = [
    "AWQNativeTensorStore",
    "DerivedArtifactAdmission",
    "DerivedArtifactRecord",
    "GPTQNativeTensorStore",
    "LogicalSafetensorsTensor",
    "SafetensorsArtifactLineage",
    "SafetensorsNativeTensorStore",
    "SparseSafetensorsEdit",
]
