"""Verified sparse writer for the official Qwen2.5 AWQ checkpoint.

The supported format is deliberately narrow: 4-bit asymmetric AutoAWQ GEMM,
group size 128, and the output-channel packing permutation
``[0, 2, 4, 6, 1, 3, 5, 7]``.  Sparse indices use row-major PyTorch linear
weight order ``[out, in]``.  Only affected 32-bit ``qweight`` words are patched;
scales and direct (not GPTQ-minus-one) zero points remain fixed.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from .base import (
    BytePatch,
    ByteRange,
    NativePackedCodec,
    PatchAudit,
    PatchPlan,
    SafetyGateError,
    UnsupportedEditError,
    sha256_file,
)
from .safetensors_native_store import (
    DerivedArtifactAdmission,
    LogicalSafetensorsTensor,
    SafetensorsArtifactLineage,
)
from .safetensors_quant import (
    AWQAdapter,
    SafetensorsInspectionError,
    SafetensorsTensorMetadata,
)

GROUP_SIZE = 128
BITS = 4
PACK = 8
AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)
AWQ_INVERSE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
_LAYOUT_SOURCE = "https://github.com/casper-hansen/AutoAWQ/blob/v0.2.6/awq/modules/linear/gemm.py"
_EDITABLE_PROJECTION = re.compile(
    r"^model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))$"
)
OFFICIAL_AWQ_ARTIFACT = MappingProxyType(
    {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-AWQ",
        "revision": "db09cd27ead7fee40cdee309693cf83601b9c899",
        "filename": "model.safetensors",
        "size": 730_652_248,
        "sha256": "c50d807b7bed7ff314308972e0f4bcf4e5a70bc60ad88fc7df53940831ed0c1b",
    }
)


class AWQNativeError(UnsupportedEditError, ValueError):
    """The source or edit is outside the verified AWQ GEMM layout."""


@dataclass(frozen=True, slots=True)
class SparseWeightEdit:
    """One delta in row-major PyTorch linear-weight order ``[out, in]``."""

    tensor: str
    flat_index: int
    delta: float
    block_index: int | None = None


AWQSparseEdit = SparseWeightEdit


@dataclass(frozen=True, slots=True)
class _Family:
    base: str
    qweight: SafetensorsTensorMetadata
    qzeros: SafetensorsTensorMetadata
    scales: SafetensorsTensorMetadata
    in_features: int
    out_features: int
    groups: int


@dataclass(frozen=True, slots=True)
class _Layout:
    families: Mapping[str, _Family]


@dataclass(frozen=True, slots=True)
class _Payload:
    scales: np.ndarray
    zeros: np.ndarray


@dataclass(frozen=True, slots=True)
class _NormalizedEdit:
    family: _Family
    flat_index: int
    output_index: int
    input_index: int
    group_index: int
    delta: float


def unpack_awq_words(words: Any) -> np.ndarray:
    """Unpack GEMM words into ordinary consecutive output-channel order."""

    packed = np.asarray(words, dtype=np.uint32)
    shifts = np.arange(PACK, dtype=np.uint32) * BITS
    storage_order = ((packed[..., None] >> shifts) & np.uint32(15)).astype(np.uint8, copy=False)
    logical = np.empty_like(storage_order)
    logical[..., np.asarray(AWQ_ORDER)] = storage_order
    return logical


def pack_awq_codes(codes: Any) -> np.ndarray:
    """Pack consecutive output-channel codes using AutoAWQ GEMM order."""

    values = np.asarray(codes)
    if values.ndim == 0 or values.shape[-1] != PACK:
        raise AWQNativeError(f"AWQ codes must have a final dimension of {PACK}")
    if values.dtype.kind not in "iu":
        raise AWQNativeError("AWQ codes must be integers")
    if np.any(values < 0) or np.any(values > 15):
        raise AWQNativeError("AWQ codes must lie in [0, 15]")
    storage_order = values[..., np.asarray(AWQ_ORDER)].astype(np.uint32, copy=False)
    shifts = np.arange(PACK, dtype=np.uint32) * BITS
    return np.bitwise_or.reduce(storage_order << shifts, axis=-1).astype(np.uint32, copy=False)


def _expected_nbytes(shape: tuple[int, ...], itemsize: int) -> int:
    return math.prod(shape) * itemsize


def _require_tensor(
    tensors: Mapping[str, SafetensorsTensorMetadata],
    name: str,
    *,
    dtype: str,
) -> SafetensorsTensorMetadata:
    try:
        tensor = tensors[name]
    except KeyError as exc:
        raise AWQNativeError(f"missing required AWQ tensor {name!r}") from exc
    if (
        tensor.dtype != dtype
        or len(tensor.shape) != 2
        or any(dimension <= 0 for dimension in tensor.shape)
    ):
        raise AWQNativeError(
            f"unsupported {name!r}: expected positive rank-2 {dtype}, "
            f"found {tensor.dtype} {tensor.shape}"
        )
    itemsize = 4 if dtype == "I32" else 2
    if tensor.nbytes != _expected_nbytes(tensor.shape, itemsize):
        raise AWQNativeError(f"tensor {name!r} byte length does not match its shape")
    return tensor


def _read_array(handle: Any, tensor: SafetensorsTensorMetadata, dtype: str) -> np.ndarray:
    handle.seek(tensor.data_start)
    payload = handle.read(tensor.nbytes)
    if len(payload) != tensor.nbytes:
        raise AWQNativeError(f"short read for tensor {tensor.name!r}")
    return np.frombuffer(payload, dtype=dtype).reshape(tensor.shape)


def _read_word(handle: Any, offset: int) -> tuple[bytes, int]:
    handle.seek(offset)
    before = handle.read(4)
    if len(before) != 4:
        raise AWQNativeError(f"short packed-word read at byte offset {offset}")
    return before, int.from_bytes(before, "little", signed=False)


def _word_bytes(value: int) -> bytes:
    return int(value).to_bytes(4, "little", signed=False)


def _edit_field(edit: Any, name: str, *, optional: bool = False) -> Any:
    if isinstance(edit, Mapping):
        if name in edit:
            return edit[name]
    elif hasattr(edit, name):
        return getattr(edit, name)
    if optional:
        return None
    raise AWQNativeError(f"sparse edit is missing {name!r}")


class AWQNativeCodec(NativePackedCodec):
    """Exact sparse codec for Qwen2.5 AutoAWQ int4 GEMM safetensors."""

    def __init__(
        self,
        quant_config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
        *,
        allow_test_fixtures: bool = False,
    ) -> None:
        if not isinstance(allow_test_fixtures, bool):
            raise TypeError("allow_test_fixtures must be boolean")
        self.quant_config = (
            dict(quant_config) if isinstance(quant_config, Mapping) else quant_config
        )
        self.allow_test_fixtures = allow_test_fixtures
        self._lineage = SafetensorsArtifactLineage()
        self._last_noop_evidence: Mapping[str, Any] | None = None

    @property
    def format_id(self) -> str:
        return "safetensors-awq"

    @property
    def codec_id(self) -> str:
        return "qwen2.5-autoawq-gemm-fixed-qparams/1"

    def audit_metadata(self) -> Mapping[str, Any]:
        metadata: dict[str, Any] = {
            "layout": "autoawq-gemm",
            "bits": BITS,
            "group_size": GROUP_SIZE,
            "zero_point": True,
            "packing_order": list(AWQ_ORDER),
            "logical_order": "torch-linear-weight[out,in]-row-major",
            "layout_source": _LAYOUT_SOURCE,
            "writer_version_provenance": "not-recorded-in-checkpoint",
            "official_artifact": dict(OFFICIAL_AWQ_ARTIFACT),
            "test_fixture_bypass": self.allow_test_fixtures,
        }
        if self._last_noop_evidence is not None:
            metadata["last_noop_qweight_validation"] = dict(self._last_noop_evidence)
        return metadata

    def _assert_official_artifact(self, source: Path) -> None:
        if self.allow_test_fixtures:
            return
        actual_size = source.stat().st_size
        if actual_size != OFFICIAL_AWQ_ARTIFACT["size"]:
            raise AWQNativeError(
                f"AWQ source size {actual_size} is not the pinned official artifact "
                f"size {OFFICIAL_AWQ_ARTIFACT['size']}"
            )
        actual_sha256 = sha256_file(source)
        if actual_sha256 == OFFICIAL_AWQ_ARTIFACT["sha256"]:
            return
        if self._lineage.contains(sha256=actual_sha256, size=actual_size):
            return
        raise AWQNativeError(
            "AWQ source SHA-256 is neither the pinned official artifact nor an audited descendant"
        )

    def _layout(self, source: Path) -> _Layout:
        try:
            inspection = AWQAdapter().inspect(source, self.quant_config)
        except SafetensorsInspectionError as exc:
            raise AWQNativeError(f"unsupported AWQ safetensors source: {exc}") from exc
        quantization = inspection.quantization
        if quantization.bits != BITS:
            raise AWQNativeError("AWQ bits must be exactly 4")
        if quantization.group_size != GROUP_SIZE:
            raise AWQNativeError("AWQ group_size must be exactly 128")
        if quantization.zero_point is not True:
            raise AWQNativeError("AWQ config must declare zero_point=true")
        if quantization.version is None or quantization.version.lower() != "gemm":
            raise AWQNativeError("AWQ version must be exactly GEMM")
        self._assert_official_artifact(source)

        tensors = {tensor.name: tensor for tensor in inspection.tensors}
        bases = sorted(name[: -len(".qweight")] for name in tensors if name.endswith(".qweight"))
        if not bases:
            raise AWQNativeError("source contains no AWQ qweight tensors")
        for suffix in (".qzeros", ".scales", ".g_idx"):
            for name in tensors:
                if name.endswith(suffix) and name[: -len(suffix)] not in bases:
                    raise AWQNativeError(f"orphan AWQ tensor {name!r}")
        if any(name.endswith(".g_idx") for name in tensors):
            raise AWQNativeError("AWQ GEMM source must not contain GPTQ-style g_idx")

        families: dict[str, _Family] = {}
        for base in bases:
            if not _EDITABLE_PROJECTION.fullmatch(base):
                raise AWQNativeError(
                    f"AWQ qweight family {base!r} is outside the Qwen projection allowlist"
                )
            qweight = _require_tensor(tensors, base + ".qweight", dtype="I32")
            qzeros = _require_tensor(tensors, base + ".qzeros", dtype="I32")
            scales = _require_tensor(tensors, base + ".scales", dtype="F16")
            in_features = qweight.shape[0]
            out_features = qweight.shape[1] * PACK
            if in_features % GROUP_SIZE:
                raise AWQNativeError(f"{base!r} input width is not group-128 aligned")
            groups = in_features // GROUP_SIZE
            if scales.shape != (groups, out_features):
                raise AWQNativeError(f"{base!r} scales shape is inconsistent")
            if qzeros.shape != (groups, out_features // PACK):
                raise AWQNativeError(f"{base!r} qzeros shape is inconsistent")
            families[base] = _Family(
                base=base,
                qweight=qweight,
                qzeros=qzeros,
                scales=scales,
                in_features=in_features,
                out_features=out_features,
                groups=groups,
            )
        return _Layout(families=families)

    def _validate_payload(self, source: Path, layout: _Layout) -> Mapping[str, _Payload]:
        payloads: dict[str, _Payload] = {}
        with source.open("rb") as handle:
            for base, family in layout.families.items():
                scales = _read_array(handle, family.scales, "<f2")
                if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
                    raise AWQNativeError(f"{base!r} contains invalid scales")
                packed_zeros = _read_array(handle, family.qzeros, "<u4")
                zeros = unpack_awq_words(packed_zeros).reshape(family.groups, family.out_features)
                if not np.array_equal(
                    pack_awq_codes(zeros.reshape(*packed_zeros.shape, PACK)),
                    packed_zeros,
                ):
                    raise AWQNativeError(f"{base!r} qzeros failed native repack")
                payloads[base] = _Payload(
                    scales=scales.astype(np.float32),
                    zeros=zeros,
                )
        return payloads

    def _validate_qweight_roundtrip(
        self, source: Path, layout: _Layout, *, words_per_chunk: int = 1 << 20
    ) -> Mapping[str, Any]:
        """Read and bit-identically unpack/repack every native qweight word."""

        if words_per_chunk <= 0:
            raise ValueError("words_per_chunk must be positive")
        source_digest = hashlib.sha256()
        roundtrip_digest = hashlib.sha256()
        total_words = 0
        total_bytes = 0
        with source.open("rb") as handle:
            for base, family in sorted(layout.families.items()):
                handle.seek(family.qweight.data_start)
                remaining = family.qweight.nbytes
                while remaining:
                    amount = min(remaining, words_per_chunk * 4)
                    encoded = handle.read(amount)
                    if len(encoded) != amount or amount % 4:
                        raise AWQNativeError(f"short or unaligned qweight read for {base!r}")
                    words = np.frombuffer(encoded, dtype="<u4")
                    logical = unpack_awq_words(words)
                    repacked = pack_awq_codes(logical).astype("<u4", copy=False)
                    roundtrip = repacked.tobytes()
                    source_digest.update(encoded)
                    roundtrip_digest.update(roundtrip)
                    if roundtrip != encoded:
                        raise SafetyGateError(
                            f"{base!r} qweight failed exhaustive native word roundtrip"
                        )
                    total_words += int(words.size)
                    total_bytes += amount
                    remaining -= amount
        if total_words <= 0:
            raise SafetyGateError("AWQ qweight roundtrip examined no native words")
        evidence = {
            "families": len(layout.families),
            "qweight_words": total_words,
            "qweight_bytes": total_bytes,
            "source_qweight_sha256": source_digest.hexdigest(),
            "roundtrip_qweight_sha256": roundtrip_digest.hexdigest(),
            "bit_identical": source_digest.digest() == roundtrip_digest.digest(),
        }
        if not evidence["bit_identical"]:
            raise SafetyGateError("AWQ aggregate qweight roundtrip digest differs")
        return evidence

    def logical_tensor_layouts(
        self, source: str | os.PathLike[str]
    ) -> tuple[LogicalSafetensorsTensor, ...]:
        source_path = Path(source)
        layout = self._layout(source_path)
        self._validate_payload(source_path, layout)
        return tuple(
            LogicalSafetensorsTensor(
                name=base + ".weight",
                family_name=base,
                shape=(family.out_features, family.in_features),
                storage_dtype="AWQ/I4-GEMM",
                quantization={
                    "kind": "awq-gemm",
                    "bits": BITS,
                    "group_size": GROUP_SIZE,
                    "zero_point": True,
                    "packing_order": list(AWQ_ORDER),
                },
                groups=family.groups,
            )
            for base, family in sorted(layout.families.items())
        )

    def dequantize_tensor(self, source: str | os.PathLike[str], tensor_name: str) -> np.ndarray:
        source_path = Path(source)
        layout = self._layout(source_path)
        payloads = self._validate_payload(source_path, layout)
        family = self._family_for_name(layout, tensor_name)
        with source_path.open("rb") as handle:
            packed = _read_array(handle, family.qweight, "<u4")
        codes = unpack_awq_words(packed).reshape(family.in_features, family.out_features)
        group_indices = np.arange(family.in_features, dtype=np.int64) // GROUP_SIZE
        payload = payloads[family.base]
        logical = (
            codes.astype(np.float32) - payload.zeros[group_indices, :].astype(np.float32)
        ) * payload.scales[group_indices, :]
        return np.ascontiguousarray(logical.T, dtype=np.float32)

    def authorize_derived_artifact(
        self,
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        audit: PatchAudit,
        edits: Sequence[Any],
    ) -> DerivedArtifactAdmission:
        """Admit one qweight-only child of an already trusted AWQ artifact."""

        source_path = Path(source)
        destination_path = Path(destination)
        layout = self._layout(source_path)
        self._validate_payload(source_path, layout)
        expected_plan = self.plan_patches(source_path, edits)
        allowed = {
            base + ".qweight": ByteRange(family.qweight.data_start, family.qweight.data_end)
            for base, family in layout.families.items()
        }
        admission = self._lineage.authorize(
            source_path,
            destination_path,
            audit,
            format_id=self.format_id,
            codec_id=self.codec_id,
            allowed_qweight_ranges=allowed,
            expected_plan=expected_plan,
            trusted_root_sha256=str(OFFICIAL_AWQ_ARTIFACT["sha256"]),
            trusted_root_size=int(OFFICIAL_AWQ_ARTIFACT["size"]),
        )
        try:
            child_layout = self._layout(destination_path)
            self._validate_payload(destination_path, child_layout)
            self._validate_qweight_roundtrip(destination_path, child_layout)
        except Exception:
            self._lineage.revoke(admission)
            raise
        return admission

    def revoke_derived_artifact(self, admission: DerivedArtifactAdmission) -> None:
        """Revoke a newly added lineage edge after a failed store-level gate."""

        self._lineage.revoke(admission)

    def export_lineage_records(self) -> Sequence[Mapping[str, Any]]:
        return self._lineage.export_records()

    def restore_lineage_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        trusted_root_sha256: str,
        trusted_root_size: int,
    ) -> None:
        self._lineage.restore_records(
            records,
            trusted_root_sha256=trusted_root_sha256,
            trusted_root_size=trusted_root_size,
        )

    def replace_lineage_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        trusted_root_sha256: str,
        trusted_root_size: int,
    ) -> None:
        self._lineage.replace_records(
            records,
            trusted_root_sha256=trusted_root_sha256,
            trusted_root_size=trusted_root_size,
        )

    @staticmethod
    def _family_for_name(layout: _Layout, name: Any) -> _Family:
        if not isinstance(name, str) or not name:
            raise AWQNativeError("edit tensor must be a nonempty string")
        base = name
        for suffix in (".qweight", ".weight"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        try:
            return layout.families[base]
        except KeyError as exc:
            raise AWQNativeError(f"tensor {name!r} is not a supported AWQ weight") from exc

    def _normalize_edit(self, layout: _Layout, edit: Any) -> _NormalizedEdit:
        family = self._family_for_name(layout, _edit_field(edit, "tensor"))
        flat_index = _edit_field(edit, "flat_index")
        if isinstance(flat_index, bool) or not isinstance(flat_index, Integral):
            raise AWQNativeError("flat_index must be an integer")
        flat_index = int(flat_index)
        logical_size = family.out_features * family.in_features
        if flat_index < 0 or flat_index >= logical_size:
            raise AWQNativeError(
                f"flat_index {flat_index} lies outside {family.base!r} ({logical_size})"
            )
        delta = _edit_field(edit, "delta")
        if isinstance(delta, bool) or not isinstance(delta, Real):
            raise AWQNativeError("delta must be a finite real number")
        delta = float(delta)
        if not math.isfinite(delta):
            raise AWQNativeError("delta must be a finite real number")
        output_index, input_index = divmod(flat_index, family.in_features)
        group_index = input_index // GROUP_SIZE
        block_index = _edit_field(edit, "block_index", optional=True)
        expected_block = output_index * family.groups + group_index
        if block_index is not None:
            if isinstance(block_index, bool) or not isinstance(block_index, Integral):
                raise AWQNativeError("block_index must be an integer when supplied")
            if int(block_index) != expected_block:
                raise AWQNativeError(
                    f"block_index {block_index} does not match logical group {expected_block}"
                )
        return _NormalizedEdit(
            family=family,
            flat_index=flat_index,
            output_index=output_index,
            input_index=input_index,
            group_index=group_index,
            delta=delta,
        )

    @staticmethod
    def _qweight_word_offset(family: _Family, input_index: int, packed_output: int) -> int:
        return (
            family.qweight.data_start
            + (input_index * (family.out_features // PACK) + packed_output) * 4
        )

    def noop_roundtrip(self, source: Path, destination: Path) -> None:
        layout = self._layout(source)
        self._validate_payload(source, layout)
        self._last_noop_evidence = self._validate_qweight_roundtrip(source, layout)
        if source.resolve() == destination.resolve():
            raise AWQNativeError("in-place no-op output is forbidden")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    def plan_patches(self, source: Path, edits: Sequence[Any]) -> PatchPlan:
        if not edits:
            raise AWQNativeError("at least one AWQ sparse edit is required")
        layout = self._layout(source)
        payloads = self._validate_payload(source, layout)
        normalized = [self._normalize_edit(layout, edit) for edit in edits]
        identities = [(item.family.base, item.flat_index) for item in normalized]
        if len(identities) != len(set(identities)):
            raise AWQNativeError("duplicate AWQ sparse indices are forbidden")

        # Edits are grouped by their native 128-value quantization group.  Word
        # updates are then merged because one AWQ word holds eight output
        # channels, which may be edited by separate logical groups.
        grouped: dict[tuple[str, int, int], list[_NormalizedEdit]] = {}
        for item in normalized:
            key = (item.family.base, item.output_index, item.group_index)
            grouped.setdefault(key, []).append(item)

        word_updates: dict[int, tuple[bytes, int, str]] = {}
        effective_count = 0
        requested_max = 0.0
        effective_max = 0.0
        effective_l2_squared = 0.0
        requested_l2_squared = 0.0
        requested_effective_dot = 0.0
        affected_rows: set[int] = set()
        affected_columns: set[int] = set()
        guard: tuple[int, bytes, int, str] | None = None
        touched_groups: list[str] = []

        with source.open("rb") as handle:
            for (base, output_index, group_index), group_edits in sorted(grouped.items()):
                family = layout.families[base]
                packed_output, output_within_pack = divmod(output_index, PACK)
                slot = AWQ_INVERSE_ORDER[output_within_pack]
                shift = BITS * slot
                mask = 15 << shift
                group_start = group_index * GROUP_SIZE
                records: list[tuple[int, bytes, int]] = []
                codes = np.empty(GROUP_SIZE, dtype=np.uint8)
                for local_index in range(GROUP_SIZE):
                    offset = self._qweight_word_offset(
                        family, group_start + local_index, packed_output
                    )
                    before, source_word = _read_word(handle, offset)
                    records.append((offset, before, source_word))
                    codes[local_index] = (source_word >> shift) & 15

                original_codes = codes.copy()
                scale = float(payloads[base].scales[group_index, output_index])
                zero = int(payloads[base].zeros[group_index, output_index])
                for edit in group_edits:
                    local_index = edit.input_index % GROUP_SIZE
                    old_value = (int(codes[local_index]) - zero) * scale
                    target = old_value + edit.delta
                    quantized = target / scale + zero
                    if not math.isfinite(target) or not math.isfinite(quantized):
                        raise AWQNativeError("delta produced a non-finite quantization target")
                    new_code = int(np.clip(np.rint(quantized), 0, 15))
                    codes[local_index] = new_code
                    effective = (new_code - int(original_codes[local_index])) * scale
                    requested_max = max(requested_max, abs(edit.delta))
                    effective_max = max(effective_max, abs(effective))
                    effective_l2_squared += effective * effective
                    changed = new_code != int(original_codes[local_index])
                    effective_count += int(changed)
                    requested_l2_squared += edit.delta * edit.delta
                    requested_effective_dot += edit.delta * effective
                    if changed:
                        affected_rows.add(edit.output_index)
                        affected_columns.add(edit.input_index)

                for local_index, (offset, before, source_word) in enumerate(records):
                    if guard is None:
                        guard = (offset, before, source_word, base)
                    desired_code = int(codes[local_index])
                    if offset in word_updates:
                        previous_before, current_word, previous_base = word_updates[offset]
                        if previous_before != before or previous_base != base:
                            raise AWQNativeError("conflicting AWQ word guards")
                    else:
                        current_word = source_word
                    after_word = (current_word & ~mask) | (desired_code << shift)
                    if after_word != source_word:
                        word_updates[offset] = (before, after_word, base)
                touched_groups.append(f"{base}:out={output_index}:group={group_index}")

        if not word_updates:
            assert guard is not None
            offset, before, source_word, base = guard
            word_updates[offset] = (before, source_word, base)
        patches = tuple(
            BytePatch(
                offset=offset,
                before=before,
                after=_word_bytes(after_word),
                label=f"{base}.qweight",
            )
            for offset, (before, after_word, base) in sorted(word_updates.items())
        )
        requested_l2 = math.sqrt(requested_l2_squared)
        effective_l2 = math.sqrt(effective_l2_squared)
        denominator = requested_l2 * effective_l2
        return PatchPlan(
            patches,
            {
                "layout": "autoawq-gemm",
                "bits": BITS,
                "group_size": GROUP_SIZE,
                "zero_point": True,
                "packing_order": list(AWQ_ORDER),
                "fixed_qparams": True,
                "logical_order": "torch-linear-weight[out,in]-row-major",
                "requested_count": len(normalized),
                "effective_count": effective_count,
                "all_changed_count": effective_count,
                "collateral_count": 0,
                "changed_codes": effective_count,
                "changed_scales": 0,
                "max_abs_requested_delta": requested_max,
                "max_abs_effective_delta": effective_max,
                "effective_l2": math.sqrt(effective_l2_squared),
                "requested_l2": requested_l2,
                "requested_effective_l2": effective_l2,
                "requested_effective_cosine": (
                    0.0 if denominator == 0.0 else requested_effective_dot / denominator
                ),
                "rounding_noop_count": len(normalized) - effective_count,
                "noop_request": effective_count == 0,
                "affected_rows": len(affected_rows),
                "affected_columns": len(affected_columns),
                "affected_row_indices": sorted(affected_rows),
                "affected_column_indices": sorted(affected_columns),
                "touched_groups": touched_groups,
                "patched_words": len(patches),
            },
        )


QwenAWQNativeCodec = AWQNativeCodec


__all__ = [
    "AWQNativeCodec",
    "AWQNativeError",
    "AWQ_INVERSE_ORDER",
    "AWQ_ORDER",
    "AWQSparseEdit",
    "BITS",
    "GROUP_SIZE",
    "OFFICIAL_AWQ_ARTIFACT",
    "QwenAWQNativeCodec",
    "SparseWeightEdit",
    "pack_awq_codes",
    "unpack_awq_words",
]
