"""Verified sparse writer for the official Qwen2.5 GPTQ checkpoints.

This module deliberately supports one narrow layout: AutoGPTQ safetensors
with 4- or 8-bit weights, group size 128, symmetric zero points, and
``desc_act=false``.  The packed layout is the one implemented by AutoGPTQ's
``qlinear_cuda.QuantLinear.pack``: input features are packed into little-endian
32-bit words and ``qzeros`` stores ``zero_point - 1``.

Sparse edits use the ordinary PyTorch linear-weight order ``[out, in]``.
Only the affected native ``qweight`` words are replaced; the safetensors
header, scales, zero points, group index, and every unrelated byte stay
unchanged.  Unsupported metadata or tensor layouts fail closed.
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
    GPTQAdapter,
    SafetensorsInspectionError,
    SafetensorsTensorMetadata,
)

GROUP_SIZE = 128
SUPPORTED_BITS = (4, 8)
_LAYOUT_SOURCE = (
    "https://github.com/AutoGPTQ/AutoGPTQ/blob/v0.6.0/"
    "auto_gptq/nn_modules/qlinear/qlinear_cuda_old.py"
)
_EDITABLE_PROJECTION = re.compile(
    r"^model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(?:gate_proj|up_proj|down_proj))$"
)
OFFICIAL_GPTQ_ARTIFACTS = MappingProxyType(
    {
        4: MappingProxyType(
            {
                "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4",
                "revision": "c34a4a91629f09f73a285f32dbd26106b033c654",
                "filename": "model.safetensors",
                "size": 459_383_592,
                "sha256": "44a35e86a46fe9735e3d8bc85a3c015a6d5d51dbf9917f907b18593dbe8bac3a",
            }
        ),
        8: MappingProxyType(
            {
                "repo_id": "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8",
                "revision": "c68601e5424e69cdaa6e073673e3c94db27b4397",
                "filename": "model.safetensors",
                "size": 639_695_016,
                "sha256": "e9cf674aa18a44201141736ce00bb4617aa21b5a75bdd25f21cc9dc9c5768a61",
            }
        ),
    }
)


class GPTQNativeError(UnsupportedEditError, ValueError):
    """The source or edit is outside the verified GPTQ layout."""


@dataclass(frozen=True, slots=True)
class SparseWeightEdit:
    """One delta in row-major PyTorch linear-weight order ``[out, in]``."""

    tensor: str
    flat_index: int
    delta: float
    block_index: int | None = None


# Format-specific spelling is convenient without inventing another schema.
GPTQSparseEdit = SparseWeightEdit


@dataclass(frozen=True, slots=True)
class _Family:
    base: str
    qweight: SafetensorsTensorMetadata
    qzeros: SafetensorsTensorMetadata
    scales: SafetensorsTensorMetadata
    g_idx: SafetensorsTensorMetadata
    in_features: int
    out_features: int
    groups: int


@dataclass(frozen=True, slots=True)
class _Layout:
    bits: int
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


def _require_bits(bits: int) -> int:
    if isinstance(bits, bool) or not isinstance(bits, Integral):
        raise GPTQNativeError("GPTQ bits must be an integer")
    normalized = int(bits)
    if normalized not in SUPPORTED_BITS:
        raise GPTQNativeError("only the official GPTQ int4/int8 layouts are supported")
    return normalized


def unpack_gptq_words(words: Any, bits: int) -> np.ndarray:
    """Unpack uint32 words into low-to-high input-feature codes.

    The returned array appends a final dimension of length ``32 // bits``.
    """

    normalized_bits = _require_bits(bits)
    packed = np.asarray(words, dtype=np.uint32)
    slots = 32 // normalized_bits
    shifts = np.arange(slots, dtype=np.uint32) * normalized_bits
    mask = np.uint32((1 << normalized_bits) - 1)
    return ((packed[..., None] >> shifts) & mask).astype(np.uint16, copy=False)


def pack_gptq_codes(codes: Any, bits: int) -> np.ndarray:
    """Pack low-to-high input-feature codes into native uint32 words."""

    normalized_bits = _require_bits(bits)
    slots = 32 // normalized_bits
    values = np.asarray(codes)
    if values.ndim == 0 or values.shape[-1] != slots:
        raise GPTQNativeError(f"GPTQ codes must have a final dimension of {slots}")
    if values.dtype.kind not in "iu":
        raise GPTQNativeError("GPTQ codes must be integers")
    maximum = (1 << normalized_bits) - 1
    if np.any(values < 0) or np.any(values > maximum):
        raise GPTQNativeError(f"GPTQ codes must lie in [0, {maximum}]")
    unsigned = values.astype(np.uint32, copy=False)
    shifts = np.arange(slots, dtype=np.uint32) * normalized_bits
    return np.bitwise_or.reduce(unsigned << shifts, axis=-1).astype(np.uint32, copy=False)


def _tensor_map(
    tensors: Sequence[SafetensorsTensorMetadata],
) -> dict[str, SafetensorsTensorMetadata]:
    return {tensor.name: tensor for tensor in tensors}


def _expected_nbytes(shape: tuple[int, ...], itemsize: int) -> int:
    return math.prod(shape) * itemsize


def _require_tensor(
    tensors: Mapping[str, SafetensorsTensorMetadata],
    name: str,
    *,
    dtype: str,
    rank: int,
) -> SafetensorsTensorMetadata:
    try:
        tensor = tensors[name]
    except KeyError as exc:
        raise GPTQNativeError(f"missing required GPTQ tensor {name!r}") from exc
    if (
        tensor.dtype != dtype
        or len(tensor.shape) != rank
        or any(dimension <= 0 for dimension in tensor.shape)
    ):
        raise GPTQNativeError(
            f"unsupported {name!r}: expected positive rank-{rank} {dtype}, "
            f"found {tensor.dtype} {tensor.shape}"
        )
    itemsize = 4 if dtype == "I32" else 2
    if tensor.nbytes != _expected_nbytes(tensor.shape, itemsize):
        raise GPTQNativeError(f"tensor {name!r} byte length does not match its shape")
    return tensor


def _read_array(handle: Any, tensor: SafetensorsTensorMetadata, dtype: str) -> np.ndarray:
    handle.seek(tensor.data_start)
    payload = handle.read(tensor.nbytes)
    if len(payload) != tensor.nbytes:
        raise GPTQNativeError(f"short read for tensor {tensor.name!r}")
    return np.frombuffer(payload, dtype=dtype).reshape(tensor.shape)


def _read_word(handle: Any, offset: int) -> tuple[bytes, int]:
    handle.seek(offset)
    before = handle.read(4)
    if len(before) != 4:
        raise GPTQNativeError(f"short packed-word read at byte offset {offset}")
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
    raise GPTQNativeError(f"sparse edit is missing {name!r}")


class GPTQNativeCodec(NativePackedCodec):
    """Exact sparse codec for Qwen2.5 AutoGPTQ int4/int8 safetensors.

    Quantization parameters stay fixed.  A requested logical delta is rounded
    to the nearest representable code (ties-to-even, matching ``torch.round``)
    and saturated to the native code range.  Repacking is restricted to each
    touched 128-value ``(output channel, input group)``.
    """

    def __init__(
        self,
        quant_config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
        *,
        bits: int | None = None,
        allow_test_fixtures: bool = False,
    ) -> None:
        if not isinstance(allow_test_fixtures, bool):
            raise TypeError("allow_test_fixtures must be boolean")
        self.quant_config = (
            dict(quant_config) if isinstance(quant_config, Mapping) else quant_config
        )
        self.expected_bits = None if bits is None else _require_bits(bits)
        self.allow_test_fixtures = allow_test_fixtures
        self._lineage = SafetensorsArtifactLineage()
        self._last_noop_evidence: Mapping[str, Any] | None = None

    @property
    def format_id(self) -> str:
        return "safetensors-gptq"

    @property
    def codec_id(self) -> str:
        return "qwen2.5-autogptq-fixed-qparams/1"

    def audit_metadata(self) -> Mapping[str, Any]:
        metadata: dict[str, Any] = {
            "layout": "autogptq-cuda-pack",
            "supported_bits": list(SUPPORTED_BITS),
            "group_size": GROUP_SIZE,
            "symmetric": True,
            "desc_act": False,
            "logical_order": "torch-linear-weight[out,in]-row-major",
            "layout_source": _LAYOUT_SOURCE,
            "writer_version_provenance": "not-recorded-in-checkpoint",
            "official_artifacts": {
                str(bits): dict(metadata) for bits, metadata in OFFICIAL_GPTQ_ARTIFACTS.items()
            },
            "test_fixture_bypass": self.allow_test_fixtures,
        }
        if self._last_noop_evidence is not None:
            metadata["last_noop_qweight_validation"] = dict(self._last_noop_evidence)
        return metadata

    def _assert_official_artifact(self, source: Path, bits: int) -> None:
        if self.allow_test_fixtures:
            return
        expected = OFFICIAL_GPTQ_ARTIFACTS[bits]
        actual_size = source.stat().st_size
        if actual_size != expected["size"]:
            raise GPTQNativeError(
                f"GPTQ int{bits} source size {actual_size} is not the pinned official "
                f"artifact size {expected['size']}"
            )
        actual_sha256 = sha256_file(source)
        if actual_sha256 == expected["sha256"]:
            return
        if self._lineage.contains(sha256=actual_sha256, size=actual_size):
            return
        raise GPTQNativeError(
            f"GPTQ int{bits} source SHA-256 is neither the pinned official "
            "artifact nor an audited descendant"
        )

    def _layout(self, source: Path) -> _Layout:
        try:
            inspection = GPTQAdapter().inspect(source, self.quant_config)
        except SafetensorsInspectionError as exc:
            raise GPTQNativeError(f"unsupported GPTQ safetensors source: {exc}") from exc
        quantization = inspection.quantization
        bits = _require_bits(quantization.bits)  # type: ignore[arg-type]
        if self.expected_bits is not None and bits != self.expected_bits:
            raise GPTQNativeError(f"expected GPTQ int{self.expected_bits}, found int{bits}")
        if quantization.group_size != GROUP_SIZE:
            raise GPTQNativeError("GPTQ group_size must be exactly 128")
        if quantization.symmetric is not True:
            raise GPTQNativeError("GPTQ config must declare sym=true")
        if quantization.desc_act is not False:
            raise GPTQNativeError("GPTQ config must declare desc_act=false")
        self._assert_official_artifact(source, bits)

        tensors = _tensor_map(inspection.tensors)
        bases = sorted(name[: -len(".qweight")] for name in tensors if name.endswith(".qweight"))
        if not bases:
            raise GPTQNativeError("source contains no GPTQ qweight tensors")
        for suffix in (".qzeros", ".scales", ".g_idx"):
            for name in tensors:
                if name.endswith(suffix) and name[: -len(suffix)] not in bases:
                    raise GPTQNativeError(f"orphan GPTQ tensor {name!r}")

        pack = 32 // bits
        families: dict[str, _Family] = {}
        for base in bases:
            if not _EDITABLE_PROJECTION.fullmatch(base):
                raise GPTQNativeError(
                    f"GPTQ qweight family {base!r} is outside the Qwen projection allowlist"
                )
            qweight = _require_tensor(tensors, base + ".qweight", dtype="I32", rank=2)
            qzeros = _require_tensor(tensors, base + ".qzeros", dtype="I32", rank=2)
            scales = _require_tensor(tensors, base + ".scales", dtype="F16", rank=2)
            g_idx = _require_tensor(tensors, base + ".g_idx", dtype="I32", rank=1)
            in_features = qweight.shape[0] * pack
            out_features = qweight.shape[1]
            if in_features % GROUP_SIZE:
                raise GPTQNativeError(f"{base!r} input width is not group-128 aligned")
            if out_features % pack:
                raise GPTQNativeError(f"{base!r} output width is not pack aligned")
            groups = in_features // GROUP_SIZE
            if scales.shape != (groups, out_features):
                raise GPTQNativeError(f"{base!r} scales shape is inconsistent")
            if qzeros.shape != (groups, out_features // pack):
                raise GPTQNativeError(f"{base!r} qzeros shape is inconsistent")
            if g_idx.shape != (in_features,):
                raise GPTQNativeError(f"{base!r} g_idx shape is inconsistent")
            families[base] = _Family(
                base=base,
                qweight=qweight,
                qzeros=qzeros,
                scales=scales,
                g_idx=g_idx,
                in_features=in_features,
                out_features=out_features,
                groups=groups,
            )
        return _Layout(bits=bits, families=families)

    def _validate_payload(self, source: Path, layout: _Layout) -> Mapping[str, _Payload]:
        payloads: dict[str, _Payload] = {}
        expected_zero = 1 << (layout.bits - 1)
        with source.open("rb") as handle:
            for base, family in layout.families.items():
                scales = _read_array(handle, family.scales, "<f2")
                if not np.all(np.isfinite(scales)) or np.any(scales <= 0):
                    raise GPTQNativeError(f"{base!r} contains invalid scales")
                g_idx = _read_array(handle, family.g_idx, "<i4")
                expected_g_idx = np.arange(family.in_features, dtype=np.int32) // GROUP_SIZE
                if not np.array_equal(g_idx, expected_g_idx):
                    raise GPTQNativeError(
                        f"{base!r} g_idx is not the desc_act=false group-128 sequence"
                    )
                packed_zeros = _read_array(handle, family.qzeros, "<u4")
                encoded = unpack_gptq_words(packed_zeros, layout.bits).reshape(
                    family.groups, family.out_features
                )
                zeros = encoded.astype(np.uint16, copy=False) + 1
                if np.any(zeros != expected_zero):
                    raise GPTQNativeError(
                        f"{base!r} qzeros are not symmetric int{layout.bits} zero points"
                    )
                if not np.array_equal(
                    pack_gptq_codes(encoded.reshape(*packed_zeros.shape, -1), layout.bits),
                    packed_zeros,
                ):
                    raise GPTQNativeError(f"{base!r} qzeros failed native repack")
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
                        raise GPTQNativeError(f"short or unaligned qweight read for {base!r}")
                    words = np.frombuffer(encoded, dtype="<u4")
                    logical = unpack_gptq_words(words, layout.bits)
                    repacked = pack_gptq_codes(logical, layout.bits).astype("<u4", copy=False)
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
            raise SafetyGateError("GPTQ qweight roundtrip examined no native words")
        evidence = {
            "families": len(layout.families),
            "qweight_words": total_words,
            "qweight_bytes": total_bytes,
            "source_qweight_sha256": source_digest.hexdigest(),
            "roundtrip_qweight_sha256": roundtrip_digest.hexdigest(),
            "bit_identical": source_digest.digest() == roundtrip_digest.digest(),
        }
        if not evidence["bit_identical"]:
            raise SafetyGateError("GPTQ aggregate qweight roundtrip digest differs")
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
                storage_dtype=f"GPTQ/I{layout.bits}",
                quantization={
                    "kind": "gptq",
                    "bits": layout.bits,
                    "group_size": GROUP_SIZE,
                    "symmetric": True,
                    "desc_act": False,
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
        unpacked = unpack_gptq_words(packed, layout.bits)
        codes = unpacked.transpose(0, 2, 1).reshape(family.in_features, family.out_features)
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
        """Admit one qweight-only child of an already trusted GPTQ artifact."""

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
            trusted_root_sha256=str(OFFICIAL_GPTQ_ARTIFACTS[layout.bits]["sha256"]),
            trusted_root_size=int(OFFICIAL_GPTQ_ARTIFACTS[layout.bits]["size"]),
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
            raise GPTQNativeError("edit tensor must be a nonempty string")
        base = name
        for suffix in (".qweight", ".weight"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        try:
            return layout.families[base]
        except KeyError as exc:
            raise GPTQNativeError(f"tensor {name!r} is not a supported GPTQ weight") from exc

    def _normalize_edit(self, layout: _Layout, edit: Any) -> _NormalizedEdit:
        family = self._family_for_name(layout, _edit_field(edit, "tensor"))
        flat_index = _edit_field(edit, "flat_index")
        if isinstance(flat_index, bool) or not isinstance(flat_index, Integral):
            raise GPTQNativeError("flat_index must be an integer")
        flat_index = int(flat_index)
        logical_size = family.out_features * family.in_features
        if flat_index < 0 or flat_index >= logical_size:
            raise GPTQNativeError(
                f"flat_index {flat_index} lies outside {family.base!r} ({logical_size})"
            )
        delta = _edit_field(edit, "delta")
        if isinstance(delta, bool) or not isinstance(delta, Real):
            raise GPTQNativeError("delta must be a finite real number")
        delta = float(delta)
        if not math.isfinite(delta):
            raise GPTQNativeError("delta must be a finite real number")
        output_index, input_index = divmod(flat_index, family.in_features)
        group_index = input_index // GROUP_SIZE
        block_index = _edit_field(edit, "block_index", optional=True)
        expected_block = output_index * family.groups + group_index
        if block_index is not None:
            if isinstance(block_index, bool) or not isinstance(block_index, Integral):
                raise GPTQNativeError("block_index must be an integer when supplied")
            if int(block_index) != expected_block:
                raise GPTQNativeError(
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
    def _qweight_word_offset(family: _Family, qrow: int, output_index: int) -> int:
        return family.qweight.data_start + (qrow * family.out_features + output_index) * 4

    def _decode_codes(
        self,
        handle: Any,
        family: _Family,
        *,
        bits: int,
        output_index: int,
        group_index: int,
    ) -> tuple[np.ndarray, list[tuple[int, bytes, int]]]:
        pack = 32 // bits
        words_per_group = GROUP_SIZE // pack
        first_qrow = group_index * words_per_group
        records: list[tuple[int, bytes, int]] = []
        words: list[int] = []
        for relative in range(words_per_group):
            offset = self._qweight_word_offset(family, first_qrow + relative, output_index)
            before, word = _read_word(handle, offset)
            records.append((offset, before, word))
            words.append(word)
        codes = unpack_gptq_words(np.asarray(words, dtype=np.uint32), bits).reshape(-1)
        return codes.copy(), records

    def noop_roundtrip(self, source: Path, destination: Path) -> None:
        layout = self._layout(source)
        self._validate_payload(source, layout)
        self._last_noop_evidence = self._validate_qweight_roundtrip(source, layout)
        if source.resolve() == destination.resolve():
            raise GPTQNativeError("in-place no-op output is forbidden")
        destination.parent.mkdir(parents=True, exist_ok=True)
        # This sparse codec never serializes the container.  A validated byte
        # copy is the only valid no-op and preserves header padding verbatim.
        shutil.copyfile(source, destination)

    def plan_patches(self, source: Path, edits: Sequence[Any]) -> PatchPlan:
        if not edits:
            raise GPTQNativeError("at least one GPTQ sparse edit is required")
        layout = self._layout(source)
        payloads = self._validate_payload(source, layout)
        normalized = [self._normalize_edit(layout, edit) for edit in edits]
        identities = [(item.family.base, item.flat_index) for item in normalized]
        if len(identities) != len(set(identities)):
            raise GPTQNativeError("duplicate GPTQ sparse indices are forbidden")

        grouped: dict[tuple[str, int, int], list[_NormalizedEdit]] = {}
        for item in normalized:
            key = (item.family.base, item.output_index, item.group_index)
            grouped.setdefault(key, []).append(item)

        maximum = (1 << layout.bits) - 1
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
                codes, records = self._decode_codes(
                    handle,
                    family,
                    bits=layout.bits,
                    output_index=output_index,
                    group_index=group_index,
                )
                original_codes = codes.copy()
                scale = float(payloads[base].scales[group_index, output_index])
                zero = int(payloads[base].zeros[group_index, output_index])
                for edit in group_edits:
                    local_index = edit.input_index % GROUP_SIZE
                    old_value = (int(codes[local_index]) - zero) * scale
                    target = old_value + edit.delta
                    quantized = target / scale + zero
                    if not math.isfinite(target) or not math.isfinite(quantized):
                        raise GPTQNativeError("delta produced a non-finite quantization target")
                    new_code = int(np.clip(np.rint(quantized), 0, maximum))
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

                pack = 32 // layout.bits
                repacked = pack_gptq_codes(codes.reshape(-1, pack), layout.bits)
                for (offset, before, original_word), after_word in zip(
                    records, repacked.tolist(), strict=True
                ):
                    if guard is None:
                        guard = (offset, before, original_word, base)
                    if int(after_word) != original_word:
                        word_updates[offset] = (before, int(after_word), base)
                touched_groups.append(f"{base}:out={output_index}:group={group_index}")

        if not word_updates:
            assert guard is not None
            offset, before, original_word, base = guard
            word_updates[offset] = (before, original_word, base)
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
                "layout": "autogptq-cuda-pack",
                "bits": layout.bits,
                "group_size": GROUP_SIZE,
                "symmetric": True,
                "desc_act": False,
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


# Explicit alias for call sites that pin the supported model family.
QwenGPTQNativeCodec = GPTQNativeCodec


__all__ = [
    "GPTQNativeCodec",
    "GPTQNativeError",
    "GPTQSparseEdit",
    "GROUP_SIZE",
    "OFFICIAL_GPTQ_ARTIFACTS",
    "QwenGPTQNativeCodec",
    "SparseWeightEdit",
    "pack_gptq_codes",
    "unpack_gptq_words",
]
