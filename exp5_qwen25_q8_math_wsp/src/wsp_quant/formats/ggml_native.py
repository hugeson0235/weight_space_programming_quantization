"""Native GGML block codec and copy-on-write GGUF tensor store.

The shared library is deliberately tiny: it binds to one recorded llama.cpp
commit and exposes only deterministic reference quantization primitives.  This
module uses absolute tensor offsets reported by ``gguf.GGUFReader`` and never
rewrites GGUF metadata or an untargeted quant block.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import math
import mmap
import os
import re
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from wsp_quant.artifacts import get_manifest
from wsp_quant.harness import (
    EffectiveEdit,
    HarnessError,
    NoCommitToRestore,
    TensorDescriptor,
    compact_index_ranges,
)
from wsp_quant.replay import NativeReplayJournal

from .base import (
    BytePatch,
    NativePackedCodec,
    OptionalDependencyError,
    PackedFormatError,
    PatchPlan,
    SafetyGateError,
    UnsupportedEditError,
    sha256_file,
)
from .gguf import GGUFAdapter

BRIDGE_ABI_VERSION = 1
EXPECTED_LLAMA_CPP_COMMIT = "f5e6915c28f10330885fcb9243a93ae98d3115ab"
SUPPORTED_GGML_TYPES = frozenset({"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"})
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_EDITABLE_GGUF_TENSOR = re.compile(
    r"^blk\.(?P<layer>\d+)\."
    r"(?P<component>attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)"
    r"\.weight$"
)
_DENIED_TENSOR = re.compile(
    r"(?:^|\.)(?:token_embd|embed(?:ding)?|output(?:_norm)?|lm_head|"
    r"[^.]*norm[^.]*|[^.]*bias[^.]*)(?:\.|$)",
    re.IGNORECASE,
)
_COMPONENT_ALIAS = {
    "attn_q": ("self_attn", "q_proj"),
    "attn_k": ("self_attn", "k_proj"),
    "attn_v": ("self_attn", "v_proj"),
    "attn_output": ("self_attn", "o_proj"),
    "ffn_gate": ("mlp", "gate_proj"),
    "ffn_up": ("mlp", "up_proj"),
    "ffn_down": ("mlp", "down_proj"),
}
_HASH_CHUNK_SIZE = 8 * 1024 * 1024
_BYTE_ROLE_CODE = 1
_BYTE_ROLE_SCALE = 2


class GGMLBridgeError(PackedFormatError):
    """Raised when the native bridge is absent, incompatible, or rejects data."""


@dataclass(frozen=True, slots=True)
class GGMLTypeInfo:
    type_id: int
    name: str
    block_size: int
    type_size: int


@dataclass(frozen=True, slots=True)
class GGUFTensorLayout:
    name: str
    shape: tuple[int, ...]
    n_elements: int
    n_bytes: int
    data_offset: int
    quant_type: GGMLTypeInfo

    @property
    def block_count(self) -> int:
        return self.n_elements // self.quant_type.block_size


@dataclass(frozen=True, slots=True)
class SparseGGUFEdit:
    tensor_name: str
    flat_index: int
    delta: float

    def __post_init__(self) -> None:
        if not isinstance(self.tensor_name, str) or not self.tensor_name:
            raise ValueError("tensor_name must be a nonempty string")
        if (
            isinstance(self.flat_index, bool)
            or not isinstance(self.flat_index, int)
            or self.flat_index < 0
        ):
            raise ValueError("flat_index must be a non-negative integer")
        if isinstance(self.delta, bool) or not math.isfinite(float(self.delta)):
            raise ValueError("delta must be finite")


def _canonical_type_name(value: Any) -> str:
    name = getattr(value, "name", value)
    if isinstance(name, bytes):
        name = name.decode("ascii", errors="strict")
    normalized = str(name).strip().upper()
    if normalized.startswith("GGML_TYPE_"):
        normalized = normalized.removeprefix("GGML_TYPE_")
    return normalized


def gguf_name_to_editor_name(name: str) -> str:
    """Translate standardized GGUF projection names to harness-safe aliases."""

    match = _EDITABLE_GGUF_TENSOR.fullmatch(name)
    if match is None or _DENIED_TENSOR.search(name):
        raise UnsupportedEditError(f"tensor is not an editable projection: {name}")
    group, projection = _COMPONENT_ALIAS[match.group("component")]
    return f"model.layers.{match.group('layer')}.{group}.{projection}.weight"


class GGMLBridge:
    """Validated ``ctypes`` binding to ``ggml_wsp_bridge`` ABI version 1."""

    def __init__(self, library_path: str | os.PathLike[str] | None = None) -> None:
        configured = library_path or os.environ.get("GGML_WSP_BRIDGE")
        if not configured:
            raise GGMLBridgeError(
                "native GGML bridge is not configured; set GGML_WSP_BRIDGE or pass a path"
            )
        self.library_path = Path(configured).expanduser().resolve()
        if not self.library_path.is_file():
            raise GGMLBridgeError(f"native GGML bridge does not exist: {self.library_path}")
        try:
            self._library = ctypes.CDLL(str(self.library_path))
        except OSError as exc:
            raise GGMLBridgeError(f"could not load native GGML bridge: {exc}") from exc
        self._bind_functions()
        abi = int(self._library.ggml_wsp_bridge_abi_version())
        if abi != BRIDGE_ABI_VERSION:
            raise GGMLBridgeError(
                f"native bridge ABI mismatch: expected {BRIDGE_ABI_VERSION}, found {abi}"
            )
        encoded_commit = self._library.ggml_wsp_llama_commit()
        if not encoded_commit:
            raise GGMLBridgeError("native bridge did not report its llama.cpp commit")
        try:
            commit = encoded_commit.decode("ascii")
        except UnicodeDecodeError as exc:
            raise GGMLBridgeError("native bridge commit is not ASCII") from exc
        if not _COMMIT_RE.fullmatch(commit):
            raise GGMLBridgeError("native bridge commit must be a lowercase 40-character git hash")
        if commit != EXPECTED_LLAMA_CPP_COMMIT:
            raise GGMLBridgeError(
                "native bridge llama.cpp commit mismatch: "
                f"expected {EXPECTED_LLAMA_CPP_COMMIT}, found {commit}"
            )
        self.llama_cpp_commit = commit
        self.library_sha256 = sha256_file(self.library_path)
        self._type_cache: dict[str, GGMLTypeInfo] = {}

    def _symbol(self, name: str) -> Any:
        try:
            return getattr(self._library, name)
        except AttributeError as exc:
            raise GGMLBridgeError(f"native bridge is missing required symbol {name}") from exc

    def _bind_functions(self) -> None:
        self._symbol("ggml_wsp_bridge_abi_version").argtypes = []
        self._library.ggml_wsp_bridge_abi_version.restype = ctypes.c_uint32
        self._symbol("ggml_wsp_llama_commit").argtypes = []
        self._library.ggml_wsp_llama_commit.restype = ctypes.c_char_p
        self._symbol("ggml_wsp_last_error").argtypes = []
        self._library.ggml_wsp_last_error.restype = ctypes.c_char_p
        self._symbol("ggml_wsp_type_from_name").argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
        ]
        self._library.ggml_wsp_type_from_name.restype = ctypes.c_int
        self._symbol("ggml_wsp_type_name").argtypes = [ctypes.c_int32]
        self._library.ggml_wsp_type_name.restype = ctypes.c_char_p
        self._symbol("ggml_wsp_block_size").argtypes = [ctypes.c_int32]
        self._library.ggml_wsp_block_size.restype = ctypes.c_int64
        self._symbol("ggml_wsp_type_size").argtypes = [ctypes.c_int32]
        self._library.ggml_wsp_type_size.restype = ctypes.c_size_t
        self._symbol("ggml_wsp_block_byte_role").argtypes = [
            ctypes.c_int32,
            ctypes.c_size_t,
        ]
        self._library.ggml_wsp_block_byte_role.restype = ctypes.c_int
        self._symbol("ggml_wsp_dequantize_block").argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self._library.ggml_wsp_dequantize_block.restype = ctypes.c_int
        self._symbol("ggml_wsp_dequantize_blocks").argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self._library.ggml_wsp_dequantize_blocks.restype = ctypes.c_int
        self._symbol("ggml_wsp_quantize_block_ref").argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self._library.ggml_wsp_quantize_block_ref.restype = ctypes.c_int
        self._symbol("ggml_wsp_validate_blocks").argtypes = [
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._library.ggml_wsp_validate_blocks.restype = ctypes.c_int

    def _last_error(self) -> str:
        encoded = self._library.ggml_wsp_last_error()
        if not encoded:
            return "native bridge returned no error detail"
        return encoded.decode("utf-8", errors="replace")

    def _check(self, status: int, operation: str) -> None:
        if status != 0:
            raise GGMLBridgeError(
                f"native bridge {operation} failed ({status}): {self._last_error()}"
            )

    def type_info(self, type_name: str) -> GGMLTypeInfo:
        canonical = _canonical_type_name(type_name)
        if canonical not in SUPPORTED_GGML_TYPES:
            raise GGMLBridgeError(f"unsupported GGML tensor type: {canonical}")
        cached = self._type_cache.get(canonical)
        if cached is not None:
            return cached
        raw_type = ctypes.c_int32()
        status = self._library.ggml_wsp_type_from_name(
            canonical.encode("ascii"), ctypes.byref(raw_type)
        )
        self._check(status, f"resolve type {canonical}")
        encoded_name = self._library.ggml_wsp_type_name(raw_type.value)
        if not encoded_name:
            raise GGMLBridgeError(
                f"native bridge returned no name for type id {raw_type.value}: {self._last_error()}"
            )
        resolved_name = _canonical_type_name(encoded_name)
        if resolved_name != canonical:
            raise GGMLBridgeError(
                f"native type-name mismatch: requested {canonical}, found {resolved_name}"
            )
        block_size = int(self._library.ggml_wsp_block_size(raw_type.value))
        type_size = int(self._library.ggml_wsp_type_size(raw_type.value))
        if block_size <= 0 or type_size <= 0:
            raise GGMLBridgeError(
                f"native bridge returned invalid dimensions for {canonical}: "
                f"block={block_size}, bytes={type_size}"
            )
        info = GGMLTypeInfo(raw_type.value, canonical, block_size, type_size)
        roles = self.byte_roles(info, _skip_cache=True)
        if any(role not in {_BYTE_ROLE_CODE, _BYTE_ROLE_SCALE} for role in roles):
            raise GGMLBridgeError(f"native bridge returned an unknown byte role for {canonical}")
        self._type_cache[canonical] = info
        return info

    def byte_roles(self, type_info: GGMLTypeInfo, *, _skip_cache: bool = False) -> tuple[int, ...]:
        if not _skip_cache:
            known = self._type_cache.get(type_info.name)
            if known is not None and known != type_info:
                raise GGMLBridgeError("GGML type metadata changed during the process")
        roles = tuple(
            int(self._library.ggml_wsp_block_byte_role(type_info.type_id, index))
            for index in range(type_info.type_size)
        )
        if any(role == 0 for role in roles):
            raise GGMLBridgeError(
                f"native bridge could not classify every packed byte for {type_info.name}: "
                f"{self._last_error()}"
            )
        return roles

    def dequantize_block(self, type_info: GGMLTypeInfo, packed: bytes) -> np.ndarray:
        if len(packed) != type_info.type_size:
            raise GGMLBridgeError(
                f"{type_info.name} block needs {type_info.type_size} bytes, got {len(packed)}"
            )
        source = (ctypes.c_ubyte * len(packed)).from_buffer_copy(packed)
        output = np.empty(type_info.block_size, dtype=np.float32)
        status = self._library.ggml_wsp_dequantize_block(
            type_info.type_id,
            ctypes.cast(source, ctypes.c_void_p),
            len(packed),
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            output.size,
        )
        self._check(status, f"dequantize {type_info.name} block")
        if not np.all(np.isfinite(output)):
            raise GGMLBridgeError("native dequantization produced a non-finite value")
        return output

    def dequantize_blocks(self, type_info: GGMLTypeInfo, packed: bytes) -> np.ndarray:
        if not packed or len(packed) % type_info.type_size:
            raise GGMLBridgeError("packed region must contain whole nonempty quant blocks")
        block_count = len(packed) // type_info.type_size
        source = (ctypes.c_ubyte * len(packed)).from_buffer_copy(packed)
        output = np.empty(block_count * type_info.block_size, dtype=np.float32)
        status = self._library.ggml_wsp_dequantize_blocks(
            type_info.type_id,
            ctypes.cast(source, ctypes.c_void_p),
            len(packed),
            block_count,
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            output.size,
        )
        self._check(status, f"dequantize {type_info.name} blocks")
        if not np.all(np.isfinite(output)):
            raise GGMLBridgeError("native dequantization produced a non-finite value")
        return output

    def quantize_block_ref(
        self, type_info: GGMLTypeInfo, logical_values: Sequence[float] | np.ndarray
    ) -> bytes:
        values = np.asarray(logical_values, dtype=np.float32)
        if values.ndim != 1 or values.size != type_info.block_size:
            raise GGMLBridgeError(
                f"reference quantization requires {type_info.block_size} logical values"
            )
        if not np.all(np.isfinite(values)):
            raise GGMLBridgeError("reference quantization input must be finite")
        values = np.ascontiguousarray(values)
        output = (ctypes.c_ubyte * type_info.type_size)()
        status = self._library.ggml_wsp_quantize_block_ref(
            type_info.type_id,
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            values.size,
            ctypes.cast(output, ctypes.c_void_p),
            type_info.type_size,
        )
        self._check(status, f"reference-quantize {type_info.name} block")
        return bytes(output)

    def validate_mmap_region(
        self,
        mapping: mmap.mmap,
        offset: int,
        n_bytes: int,
        type_info: GGMLTypeInfo,
        block_count: int,
    ) -> None:
        if n_bytes != block_count * type_info.type_size or block_count <= 0:
            raise GGMLBridgeError("validation region does not contain whole quant blocks")
        if offset < 0 or offset + n_bytes > len(mapping):
            raise GGMLBridgeError("validation region is outside the mapped GGUF")
        native_buffer = (ctypes.c_ubyte * n_bytes).from_buffer(mapping, offset)
        # Construct the pointer from the integer address. ``ctypes.cast`` keeps
        # an exported-buffer reference alive in Python 3.13, which prevents the
        # enclosing mmap from closing even after the C call has returned.
        native_pointer = ctypes.c_void_p(ctypes.addressof(native_buffer))
        bad_block = ctypes.c_size_t()
        try:
            status = self._library.ggml_wsp_validate_blocks(
                type_info.type_id,
                native_pointer,
                n_bytes,
                block_count,
                ctypes.byref(bad_block),
            )
        finally:
            del native_buffer
        if status != 0:
            raise GGMLBridgeError(
                f"{type_info.name} block identity validation failed at block "
                f"{bad_block.value} ({status}): {self._last_error()}"
            )

    def metadata(self) -> dict[str, Any]:
        return {
            "bridge_abi": BRIDGE_ABI_VERSION,
            "library_path": str(self.library_path),
            "library_sha256": self.library_sha256,
            "llama_cpp_commit": self.llama_cpp_commit,
            "supported_types": sorted(SUPPORTED_GGML_TYPES),
        }


ReaderFactory = Callable[[str, str], Any]


def _default_reader_factory(path: str, mode: str) -> Any:
    try:
        from gguf import GGUFReader
    except ImportError as exc:
        raise OptionalDependencyError(
            "native GGUF editing requires the gguf package from the pinned llama.cpp checkout"
        ) from exc
    return GGUFReader(path, mode)


class GGUFNativeCodec(NativePackedCodec):
    """Reference-requantizing codec for sparse edits to native GGUF blocks.

    The mandatory source gate decodes and reference-re-encodes every supported
    packed block.  Reference quantization is not guaranteed to reproduce a
    block produced by an optimized encoder, so a structurally valid GGUF may be
    rejected.  That conservative rejection is intentional: the codec never
    weakens the byte-identical source-roundtrip requirement.
    """

    def __init__(
        self,
        bridge: GGMLBridge,
        *,
        reader_factory: ReaderFactory | None = None,
    ) -> None:
        self.bridge = bridge
        self._reader_factory = reader_factory or _default_reader_factory
        self._last_noop_audit: dict[str, Any] | None = None

    @property
    def format_id(self) -> str:
        return "gguf"

    @property
    def codec_id(self) -> str:
        return f"ggml-wsp/abi{BRIDGE_ABI_VERSION}/{self.bridge.llama_cpp_commit}"

    def audit_metadata(self) -> Mapping[str, Any]:
        return {
            "bridge": self.bridge.metadata(),
            "last_noop": dict(self._last_noop_audit or {}),
        }

    def _layouts(self, source: Path) -> tuple[GGUFTensorLayout, ...]:
        if not source.is_file():
            raise FileNotFoundError(f"GGUF source does not exist: {source}")
        try:
            reader = self._reader_factory(str(source), "r")
        except (OptionalDependencyError, FileNotFoundError):
            raise
        except Exception as exc:
            raise GGMLBridgeError(f"GGUFReader rejected {source}: {exc}") from exc
        try:
            byte_order = str(getattr(reader, "byte_order", "I"))
            if byte_order.upper() in {"S", ">", "BIG"}:
                raise GGMLBridgeError("byte-swapped GGUF files are not editable")
            data_segment_offset = int(getattr(reader, "data_offset", 0))
            file_size = source.stat().st_size
            layouts: list[GGUFTensorLayout] = []
            seen: set[str] = set()
            for tensor in getattr(reader, "tensors", ()):
                raw_name = getattr(tensor, "name", "")
                if isinstance(raw_name, bytes):
                    raw_name = raw_name.decode("utf-8", errors="strict")
                name = str(raw_name)
                if not name or name in seen:
                    raise GGMLBridgeError(f"missing or duplicate GGUF tensor name: {name!r}")
                seen.add(name)
                type_name = _canonical_type_name(getattr(tensor, "tensor_type", ""))
                if type_name not in SUPPORTED_GGML_TYPES:
                    continue
                type_info = self.bridge.type_info(type_name)
                n_elements = int(getattr(tensor, "n_elements"))
                n_bytes = int(getattr(tensor, "n_bytes"))
                data_offset = int(getattr(tensor, "data_offset"))
                raw_shape = getattr(tensor, "shape", ())
                if hasattr(raw_shape, "tolist"):
                    raw_shape = raw_shape.tolist()
                shape = tuple(int(dimension) for dimension in raw_shape)
                if (
                    n_elements <= 0
                    or any(dimension <= 0 for dimension in shape)
                    or math.prod(shape) != n_elements
                ):
                    raise GGMLBridgeError(f"invalid logical shape for tensor {name}")
                if n_elements % type_info.block_size:
                    raise GGMLBridgeError(
                        f"tensor {name} does not contain whole {type_name} blocks"
                    )
                expected_n_bytes = n_elements // type_info.block_size * type_info.type_size
                if n_bytes != expected_n_bytes:
                    raise GGMLBridgeError(
                        f"GGUF/ggml byte-size disagreement for {name}: "
                        f"reader={n_bytes}, native={expected_n_bytes}"
                    )
                if (
                    data_offset < data_segment_offset
                    or data_offset < 0
                    or data_offset + n_bytes > file_size
                ):
                    raise GGMLBridgeError(
                        f"absolute tensor data range is outside the GGUF file: {name}"
                    )
                layouts.append(
                    GGUFTensorLayout(
                        name=name,
                        shape=shape,
                        n_elements=n_elements,
                        n_bytes=n_bytes,
                        data_offset=data_offset,
                        quant_type=type_info,
                    )
                )
            ordered = tuple(sorted(layouts, key=lambda item: item.data_offset))
            previous_end = 0
            for layout in ordered:
                if layout.data_offset < previous_end:
                    raise GGMLBridgeError(f"overlapping GGUF tensor data ranges at {layout.name}")
                previous_end = layout.data_offset + layout.n_bytes
            return ordered
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()

    def tensor_layouts(
        self, source: str | os.PathLike[str], *, editable_only: bool = False
    ) -> tuple[GGUFTensorLayout, ...]:
        layouts = self._layouts(Path(source))
        if not editable_only:
            return layouts
        return tuple(layout for layout in layouts if self._is_editable_name(layout.name))

    @staticmethod
    def _is_editable_name(name: str) -> bool:
        return _EDITABLE_GGUF_TENSOR.fullmatch(name) is not None and not _DENIED_TENSOR.search(name)

    @staticmethod
    def _layout_by_name(layouts: Sequence[GGUFTensorLayout], name: str) -> GGUFTensorLayout:
        for layout in layouts:
            if layout.name == name:
                return layout
        raise UnsupportedEditError(f"tensor is absent or uses an unsupported quant type: {name}")

    def noop_roundtrip(self, source: Path, destination: Path) -> None:
        """Validate every supported block, then copy the already-identical bytes."""

        layouts = self._layouts(source)
        if not layouts:
            raise SafetyGateError("GGUF contains no supported quantized tensor blocks")
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite no-op destination: {destination}")
        region_digest = hashlib.sha256()
        validated_blocks = 0
        validated_bytes = 0
        validated_tensors: list[dict[str, Any]] = []
        with source.open("rb") as handle:
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
                for layout in layouts:
                    self.bridge.validate_mmap_region(
                        mapping,
                        layout.data_offset,
                        layout.n_bytes,
                        layout.quant_type,
                        layout.block_count,
                    )
                    region_digest.update(layout.name.encode("utf-8"))
                    region_digest.update(layout.data_offset.to_bytes(8, "little"))
                    region_digest.update(layout.n_bytes.to_bytes(8, "little"))
                    start = layout.data_offset
                    end = start + layout.n_bytes
                    for offset in range(start, end, _HASH_CHUNK_SIZE):
                        region_digest.update(mapping[offset : min(end, offset + _HASH_CHUNK_SIZE)])
                    validated_blocks += layout.block_count
                    validated_bytes += layout.n_bytes
                    validated_tensors.append(
                        {
                            "name": layout.name,
                            "type": layout.quant_type.name,
                            "blocks": layout.block_count,
                            "bytes": layout.n_bytes,
                        }
                    )
        self._last_noop_audit = {
            "source_path": str(source.resolve()),
            "source_sha256": sha256_file(source),
            "validated_region_sha256": region_digest.hexdigest(),
            "validated_tensor_count": len(validated_tensors),
            "validated_block_count": validated_blocks,
            "validated_bytes": validated_bytes,
            "tensors": validated_tensors,
            "method": "decode + from_float_ref + byte-compare for every block",
        }
        shutil.copyfile(source, destination)

    def _validate_edits(
        self,
        layouts: Sequence[GGUFTensorLayout],
        edits: Sequence[Any],
    ) -> tuple[SparseGGUFEdit, ...]:
        if not edits:
            raise UnsupportedEditError("at least one sparse GGUF edit is required")
        normalized: list[SparseGGUFEdit] = []
        seen: set[tuple[str, int]] = set()
        for edit in edits:
            if not isinstance(edit, SparseGGUFEdit):
                raise UnsupportedEditError("GGUF edits must be SparseGGUFEdit values")
            if not self._is_editable_name(edit.tensor_name):
                raise UnsupportedEditError(
                    f"editing is restricted to attention/MLP projections: {edit.tensor_name}"
                )
            layout = self._layout_by_name(layouts, edit.tensor_name)
            if edit.flat_index >= layout.n_elements:
                raise UnsupportedEditError(
                    f"flat index {edit.flat_index} is outside {edit.tensor_name}"
                )
            identity = (edit.tensor_name, edit.flat_index)
            if identity in seen:
                raise UnsupportedEditError(f"duplicate logical edit: {identity}")
            seen.add(identity)
            normalized.append(edit)
        return tuple(normalized)

    def plan_patches(self, source: Path, edits: Sequence[Any]) -> PatchPlan:
        layouts = self._layouts(source)
        normalized = self._validate_edits(layouts, edits)
        layout_map = {layout.name: layout for layout in layouts}
        grouped: dict[tuple[str, int], list[SparseGGUFEdit]] = defaultdict(list)
        for edit in normalized:
            layout = layout_map[edit.tensor_name]
            block_index = edit.flat_index // layout.quant_type.block_size
            grouped[(edit.tensor_name, block_index)].append(edit)

        patches: list[BytePatch] = []
        block_audits: list[dict[str, Any]] = []
        effective_count = 0
        collateral_effective_count = 0
        requested_effective_count = 0
        requested_l2_squared = 0.0
        requested_effective_l2_squared = 0.0
        requested_effective_dot = 0.0
        affected_rows: set[int] = set()
        affected_columns: set[int] = set()
        detailed_block_audit = len(normalized) <= 4096
        block_audit_digest = hashlib.sha256()
        effective_l2_squared = 0.0
        changed_code_bytes = 0
        changed_scale_bytes = 0
        max_abs_effective_delta = 0.0
        touched: dict[str, list[int]] = defaultdict(list)
        with source.open("rb") as handle:
            for (tensor_name, block_index), block_edits in sorted(grouped.items()):
                layout = layout_map[tensor_name]
                type_info = layout.quant_type
                byte_offset = layout.data_offset + block_index * type_info.type_size
                handle.seek(byte_offset)
                before_packed = handle.read(type_info.type_size)
                if len(before_packed) != type_info.type_size:
                    raise SafetyGateError("unexpected end of GGUF tensor block")
                before_values = self.bridge.dequantize_block(type_info, before_packed)
                requested_values = before_values.copy()
                requested_changes: list[dict[str, Any]] = []
                for edit in sorted(block_edits, key=lambda item: item.flat_index):
                    local_index = edit.flat_index % type_info.block_size
                    before_value = float(before_values[local_index])
                    requested_value = float(np.float32(before_value + float(edit.delta)))
                    if not math.isfinite(requested_value):
                        raise SafetyGateError("sparse delta overflowed float32")
                    requested_values[local_index] = requested_value
                    requested_changes.append(
                        {
                            "flat_index": edit.flat_index,
                            "block_local_index": local_index,
                            "requested_delta": float(edit.delta),
                            "before_value": before_value,
                            "requested_value_float32": requested_value,
                        }
                    )
                after_packed = self.bridge.quantize_block_ref(type_info, requested_values)
                after_values = self.bridge.dequantize_block(type_info, after_packed)
                roles = self.bridge.byte_roles(type_info)
                code_before = bytes(
                    value
                    for value, role in zip(before_packed, roles, strict=True)
                    if role == _BYTE_ROLE_CODE
                )
                code_after = bytes(
                    value
                    for value, role in zip(after_packed, roles, strict=True)
                    if role == _BYTE_ROLE_CODE
                )
                scale_before = bytes(
                    value
                    for value, role in zip(before_packed, roles, strict=True)
                    if role == _BYTE_ROLE_SCALE
                )
                scale_after = bytes(
                    value
                    for value, role in zip(after_packed, roles, strict=True)
                    if role == _BYTE_ROLE_SCALE
                )
                code_changes = sum(
                    left != right for left, right in zip(code_before, code_after, strict=True)
                )
                scale_changes = sum(
                    left != right for left, right in zip(scale_before, scale_after, strict=True)
                )
                all_effective_deltas = after_values.astype(np.float64) - before_values.astype(
                    np.float64
                )
                changed_local = np.flatnonzero(all_effective_deltas != 0.0)
                requested_local = {int(change["block_local_index"]) for change in requested_changes}
                collateral_local = [
                    int(index) for index in changed_local if int(index) not in requested_local
                ]
                matrix_width = layout.shape[0]
                global_changed = block_index * type_info.block_size + changed_local
                affected_rows.update(int(item) for item in global_changed // matrix_width)
                affected_columns.update(int(item) for item in global_changed % matrix_width)
                effective_count += int(changed_local.size)
                collateral_effective_count += len(collateral_local)
                effective_l2_squared += float(np.dot(all_effective_deltas, all_effective_deltas))
                if changed_local.size:
                    max_abs_effective_delta = max(
                        max_abs_effective_delta,
                        float(np.max(np.abs(all_effective_deltas[changed_local]))),
                    )
                for change in requested_changes:
                    local_index = int(change["block_local_index"])
                    effective_value = float(after_values[local_index])
                    effective_delta = effective_value - float(change["before_value"])
                    change["effective_value"] = effective_value
                    change["effective_delta"] = effective_delta
                    if effective_delta != 0.0:
                        requested_effective_count += 1
                    requested_delta = float(change["requested_delta"])
                    requested_l2_squared += requested_delta * requested_delta
                    requested_effective_l2_squared += effective_delta * effective_delta
                    requested_effective_dot += requested_delta * effective_delta
                changed_code_bytes += code_changes
                changed_scale_bytes += scale_changes
                touched[tensor_name].append(block_index)
                block_evidence = {
                        "tensor_name": tensor_name,
                        "quant_type": type_info.name,
                        "block_index": block_index,
                        "logical_start": block_index * type_info.block_size,
                        "absolute_byte_offset": byte_offset,
                        "packed_before_sha256": hashlib.sha256(before_packed).hexdigest(),
                        "packed_after_sha256": hashlib.sha256(after_packed).hexdigest(),
                        "codes_before_hex": code_before.hex(),
                        "codes_after_hex": code_after.hex(),
                        "scales_before_hex": scale_before.hex(),
                        "scales_after_hex": scale_after.hex(),
                        "changed_code_bytes": code_changes,
                        "changed_scale_bytes": scale_changes,
                        "effective_logical_count": int(changed_local.size),
                        "collateral_logical_count": len(collateral_local),
                        "effective_delta_l2": float(np.linalg.vector_norm(all_effective_deltas)),
                        "changed_logical_indices_sha256": hashlib.sha256(
                            np.asarray(changed_local, dtype="<u8").tobytes()
                        ).hexdigest(),
                        "requested_changes": requested_changes,
                    }
                block_audit_digest.update(
                    json.dumps(
                        block_evidence,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ).encode()
                )
                if detailed_block_audit:
                    block_audits.append(block_evidence)
                patches.append(
                    BytePatch(
                        byte_offset,
                        before_packed,
                        after_packed,
                        f"{tensor_name}:block:{block_index}",
                    )
                )
        requested_l2 = math.sqrt(requested_l2_squared)
        requested_effective_l2 = math.sqrt(requested_effective_l2_squared)
        denominator = requested_l2 * requested_effective_l2
        metadata = {
            "requested_edit_count": len(normalized),
            "requested_effective_count": requested_effective_count,
            "rounding_noop_count": len(normalized) - requested_effective_count,
            "noop_request": requested_effective_count == 0,
            "requested_delta_l2": requested_l2,
            "requested_effective_delta_l2": requested_effective_l2,
            "requested_effective_cosine": (
                0.0 if denominator == 0.0 else requested_effective_dot / denominator
            ),
            "effective_edit_count": effective_count,
            "collateral_effective_count": collateral_effective_count,
            "effective_delta_l2": math.sqrt(effective_l2_squared),
            "changed_code_bytes": changed_code_bytes,
            "changed_scale_bytes": changed_scale_bytes,
            "max_abs_requested_delta": max(abs(float(edit.delta)) for edit in normalized),
            "max_abs_effective_delta": max_abs_effective_delta,
            "touched_blocks": {name: indices for name, indices in sorted(touched.items())},
            "blocks": block_audits,
            "block_audit_mode": "full" if detailed_block_audit else "sha256_compact",
            "block_audit_sha256": block_audit_digest.hexdigest(),
            "affected_rows": len(affected_rows),
            "affected_columns": len(affected_columns),
            "affected_row_ranges": [list(item) for item in compact_index_ranges(affected_rows)],
            "affected_column_ranges": [
                list(item) for item in compact_index_ranges(affected_columns)
            ],
            "repack_method": "ggml from_float_ref, one full native block per patch",
        }
        return PatchPlan(tuple(patches), metadata)

    def dequantize_tensor(
        self,
        source: str | os.PathLike[str],
        tensor_name: str,
        *,
        blocks_per_chunk: int = 4096,
    ) -> np.ndarray:
        """Stream one complete logical matrix without materializing packed intermediates."""

        if blocks_per_chunk <= 0:
            raise ValueError("blocks_per_chunk must be positive")
        source_path = Path(source)
        layout = self._layout_by_name(self._layouts(source_path), tensor_name)
        output = np.empty(layout.n_elements, dtype=np.float32)
        cursor = 0
        with source_path.open("rb") as handle:
            handle.seek(layout.data_offset)
            remaining = layout.block_count
            while remaining:
                chunk_blocks = min(remaining, blocks_per_chunk)
                packed = handle.read(chunk_blocks * layout.quant_type.type_size)
                if len(packed) != chunk_blocks * layout.quant_type.type_size:
                    raise SafetyGateError("unexpected end of GGUF tensor block stream")
                values = self.bridge.dequantize_blocks(layout.quant_type, packed)
                output[cursor : cursor + values.size] = values
                cursor += values.size
                remaining -= chunk_blocks
        if cursor != layout.n_elements:
            raise SafetyGateError("GGUF logical tensor stream length mismatch")
        return output

    def exact_tensor_delta_stream(
        self,
        root_handle: BinaryIO,
        active_handle: BinaryIO,
        layout: GGUFTensorLayout,
        matrix_shape: tuple[int, int],
        *,
        blocks_per_chunk: int = 4096,
    ) -> Mapping[str, Any]:
        """Compare one tensor exactly without materializing either full matrix.

        ``layout`` is deliberately supplied by the caller. A whole-artifact
        audit can therefore parse GGUF metadata once and reuse the validated
        absolute offsets for every tensor instead of making ``GGUFReader``
        reparse the artifact for each dequantization. Packed-identical chunks
        need no dequantization; for a differing chunk, only its differing
        native blocks are decoded.
        """

        if blocks_per_chunk <= 0:
            raise ValueError("blocks_per_chunk must be positive")
        if (
            len(matrix_shape) != 2
            or any(dimension <= 0 for dimension in matrix_shape)
            or math.prod(matrix_shape) != layout.n_elements
        ):
            raise ValueError("matrix_shape must be a positive 2-D view of the tensor")

        type_info = layout.quant_type
        roles = np.asarray(self.bridge.byte_roles(type_info), dtype=np.uint8)
        code_mask = roles == _BYTE_ROLE_CODE
        scale_mask = roles == _BYTE_ROLE_SCALE
        if not np.all(code_mask | scale_mask):  # pragma: no cover - bridge gate is stricter
            raise SafetyGateError("GGML byte roles changed during exact audit")

        row_mask = np.zeros(matrix_shape[0], dtype=np.bool_)
        column_mask = np.zeros(matrix_shape[1], dtype=np.bool_)
        native_block_ranges: list[list[int]] = []
        changed_logical = 0
        changed_code_bytes = 0
        changed_scale_bytes = 0
        changed_native_blocks = 0
        delta_l2_squared = 0.0
        max_abs_delta = 0.0
        block_cursor = 0

        root_handle.seek(layout.data_offset)
        active_handle.seek(layout.data_offset)
        while block_cursor < layout.block_count:
            chunk_blocks = min(blocks_per_chunk, layout.block_count - block_cursor)
            chunk_bytes = chunk_blocks * type_info.type_size
            root_packed = root_handle.read(chunk_bytes)
            active_packed = active_handle.read(chunk_bytes)
            if len(root_packed) != chunk_bytes or len(active_packed) != chunk_bytes:
                raise SafetyGateError("short GGUF read during exact retained-delta audit")
            if root_packed == active_packed:
                block_cursor += chunk_blocks
                continue

            root_u8 = np.frombuffer(root_packed, dtype=np.uint8).reshape(
                chunk_blocks, type_info.type_size
            )
            active_u8 = np.frombuffer(active_packed, dtype=np.uint8).reshape(
                chunk_blocks, type_info.type_size
            )
            unequal = root_u8 != active_u8
            changed_code_bytes += int(np.count_nonzero(unequal[:, code_mask]))
            changed_scale_bytes += int(np.count_nonzero(unequal[:, scale_mask]))
            local_native_blocks = np.flatnonzero(unequal.any(axis=1))
            global_native_blocks = local_native_blocks + block_cursor
            changed_native_blocks += int(global_native_blocks.size)
            for raw_index in global_native_blocks:
                index = int(raw_index)
                if native_block_ranges and index == native_block_ranges[-1][1]:
                    native_block_ranges[-1][1] = index + 1
                else:
                    native_block_ranges.append([index, index + 1])

            # Advanced indexing copies just the differing packed blocks into a
            # contiguous bridge input. This keeps peak memory proportional to
            # the fixed chunk size and makes sparse WSP audits especially cheap.
            root_changed = np.ascontiguousarray(root_u8[local_native_blocks]).tobytes()
            active_changed = np.ascontiguousarray(active_u8[local_native_blocks]).tobytes()
            before = self.bridge.dequantize_blocks(type_info, root_changed).reshape(
                -1, type_info.block_size
            )
            after = self.bridge.dequantize_blocks(type_info, active_changed).reshape(
                -1, type_info.block_size
            )
            logical_mask = before != after
            chunk_changed_logical = int(np.count_nonzero(logical_mask))
            changed_logical += chunk_changed_logical

            # Match the prior evidence semantics: subtract in float32, then
            # accumulate squared deltas in float64.
            delta = after - before
            delta64 = delta.astype(np.float64, copy=False)
            delta_l2_squared += float(np.dot(delta64.ravel(), delta64.ravel()))
            if chunk_changed_logical:
                changed_block_rows, changed_block_columns = np.nonzero(logical_mask)
                logical_indices = (
                    global_native_blocks[changed_block_rows] * type_info.block_size
                    + changed_block_columns
                )
                width = matrix_shape[1]
                row_mask[logical_indices // width] = True
                column_mask[logical_indices % width] = True
                max_abs_delta = max(
                    max_abs_delta,
                    float(np.max(np.abs(delta[logical_mask]))),
                )
            block_cursor += chunk_blocks

        row_indices = np.flatnonzero(row_mask)
        column_indices = np.flatnonzero(column_mask)
        return {
            "net_changed_logical_weights": changed_logical,
            "affected_rows": int(row_indices.size),
            "affected_row_ranges": [
                list(item) for item in compact_index_ranges(row_indices)
            ],
            "affected_columns": int(column_indices.size),
            "affected_column_ranges": [
                list(item) for item in compact_index_ranges(column_indices)
            ],
            "affected_native_blocks": changed_native_blocks,
            "affected_native_block_ranges": native_block_ranges,
            "net_delta_l2": math.sqrt(delta_l2_squared),
            "max_abs_net_delta": max_abs_delta,
            "changed_native_code_bytes": changed_code_bytes,
            "changed_native_scale_bytes": changed_scale_bytes,
        }

    def read_values(
        self,
        source: str | os.PathLike[str],
        tensor_name: str,
        indices: Sequence[int],
    ) -> np.ndarray:
        source_path = Path(source)
        layout = self._layout_by_name(self._layouts(source_path), tensor_name)
        normalized: list[int] = []
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
                raise IndexError("logical tensor indices must be integers")
            normalized.append(int(index))
        if any(index < 0 or index >= layout.n_elements for index in normalized):
            raise IndexError("logical tensor index is outside bounds")
        output = np.empty(len(normalized), dtype=np.float32)
        by_block: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for output_index, flat_index in enumerate(normalized):
            by_block[flat_index // layout.quant_type.block_size].append(
                (output_index, flat_index % layout.quant_type.block_size)
            )
        with source_path.open("rb") as handle:
            for block_index, requested in by_block.items():
                handle.seek(layout.data_offset + block_index * layout.quant_type.type_size)
                packed = handle.read(layout.quant_type.type_size)
                values = self.bridge.dequantize_block(layout.quant_type, packed)
                for output_index, local_index in requested:
                    output[output_index] = values[local_index]
        return output

    def aggregate_tensor(
        self,
        source: str | os.PathLike[str],
        tensor_name: str,
        *,
        blocks_per_chunk: int = 4096,
    ) -> Mapping[str, Any]:
        if blocks_per_chunk <= 0:
            raise ValueError("blocks_per_chunk must be positive")
        source_path = Path(source)
        layout = self._layout_by_name(self._layouts(source_path), tensor_name)
        count = 0
        total = 0.0
        total_square = 0.0
        total_abs = 0.0
        zeros = 0
        minimum = math.inf
        maximum = -math.inf
        with source_path.open("rb") as handle:
            handle.seek(layout.data_offset)
            remaining = layout.block_count
            while remaining:
                chunk_blocks = min(remaining, blocks_per_chunk)
                packed = handle.read(chunk_blocks * layout.quant_type.type_size)
                values = self.bridge.dequantize_blocks(layout.quant_type, packed)
                values64 = values.astype(np.float64)
                count += int(values.size)
                total += float(values64.sum())
                total_square += float(np.dot(values64, values64))
                total_abs += float(np.abs(values64).sum())
                zeros += int(np.count_nonzero(values == 0))
                minimum = min(minimum, float(values.min()))
                maximum = max(maximum, float(values.max()))
                remaining -= chunk_blocks
        mean = total / count
        variance = max(0.0, total_square / count - mean * mean)
        return {
            "count": count,
            "mean": mean,
            "std": math.sqrt(variance),
            "min": minimum,
            "max": maximum,
            "l1": total_abs,
            "l2": math.sqrt(total_square),
            "zero_fraction": zeros / count,
            "quant_type": layout.quant_type.name,
            "block_count": layout.block_count,
        }


@dataclass(frozen=True, slots=True)
class _CommittedVersion:
    previous: Path
    current: Path
    effective: EffectiveEdit


def _effective_edit_from_mapping(value: Any) -> EffectiveEdit:
    if not isinstance(value, Mapping):
        raise HarnessError("GGUF checkpoint effective-edit evidence is invalid")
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
        raise HarnessError("GGUF checkpoint effective-edit evidence is invalid") from exc


class GGUFNativeTensorStore:
    """TensorStore implementation backed by verified copy-on-write GGUF versions."""

    def __init__(
        self,
        source: str | os.PathLike[str],
        bridge: GGMLBridge,
        work_directory: str | os.PathLike[str],
        *,
        artifact_id: str | None = None,
        reader_factory: ReaderFactory | None = None,
        free_space_headroom_bytes: int = 512 * 1024**2,
        allow_test_fixtures: bool = False,
    ) -> None:
        self._initial = Path(source).expanduser().resolve()
        if not self._initial.is_file():
            raise FileNotFoundError(f"GGUF source does not exist: {self._initial}")
        self.official_source_verified = False
        self.artifact_id = artifact_id
        if allow_test_fixtures:
            if artifact_id is not None:
                raise SafetyGateError("Test fixtures cannot claim an official artifact ID")
        else:
            if artifact_id is None:
                raise SafetyGateError("Production GGUF stores require a pinned artifact_id")
            try:
                manifest = get_manifest(artifact_id)
            except KeyError as exc:
                raise SafetyGateError(f"Unknown pinned GGUF artifact: {artifact_id}") from exc
            if manifest.storage_format != "gguf" or manifest.quantization == "fp16-control":
                raise SafetyGateError(f"Artifact is not an editable quantized GGUF: {artifact_id}")
            if len(manifest.files) != 1:
                raise SafetyGateError("Editable GGUF artifacts must have exactly one payload")
            expected = manifest.files[0]
            observed_size = self._initial.stat().st_size
            if observed_size != expected.expected_size:
                raise SafetyGateError(
                    f"Pinned GGUF size mismatch for {artifact_id}: "
                    f"expected={expected.expected_size}, observed={observed_size}"
                )
            observed_sha256 = sha256_file(self._initial)
            if observed_sha256 != expected.expected_sha256:
                raise SafetyGateError(f"Pinned GGUF SHA-256 mismatch for {artifact_id}")
            self.official_source_verified = True
        self._work_directory = Path(work_directory).expanduser().resolve()
        self._work_directory.mkdir(parents=True, exist_ok=True)
        if (
            isinstance(free_space_headroom_bytes, bool)
            or not isinstance(free_space_headroom_bytes, int)
            or free_space_headroom_bytes < 0
        ):
            raise ValueError("free_space_headroom_bytes must be a non-negative integer")
        self._free_space_headroom_bytes = free_space_headroom_bytes
        self.codec = GGUFNativeCodec(bridge, reader_factory=reader_factory)
        self._adapter = GGUFAdapter(self.codec)
        initial_verification = self._adapter.verify_noop_roundtrip(self._initial)
        self.source_sha256 = initial_verification.source_sha256
        self.codec_id = self.codec.codec_id
        self.condition_id = artifact_id
        self._current = self._initial
        self._version_tokens: dict[Path, str] = {self._initial: initial_verification.source_sha256}
        self._version_number = 0
        self._versions: list[Path] = [self._initial]
        self._history: list[_CommittedVersion] = []
        self._staged: tuple[str, tuple[SparseGGUFEdit, ...], PatchPlan] | None = None
        self._replay = NativeReplayJournal(
            self._initial,
            self._work_directory / "replay",
            format_id="gguf",
            codec_id=self.codec_id,
        )
        self._aliases: dict[str, str] = {}
        self._refresh_aliases()

    @property
    def current_path(self) -> Path:
        return self._current

    @property
    def current_version_token(self) -> str:
        """SHA-256 token for the immutable artifact at :attr:`current_path`."""

        try:
            return self._version_tokens[self._current]
        except KeyError as exc:  # pragma: no cover - defensive invariant
            raise SafetyGateError("copy-on-write version token is missing") from exc

    @property
    def versions(self) -> tuple[Path, ...]:
        return tuple(self._versions)

    @property
    def has_staged_edit(self) -> bool:
        return self._staged is not None

    def checkpoint_resume_state(self) -> Mapping[str, Any]:
        """Expose exact files needed to resume this copy-on-write trajectory."""

        if self._staged is not None:
            raise HarnessError("Cannot checkpoint a GGUF store with a staged edit")
        undo: Mapping[str, Any] | None = None
        if self._history:
            committed = self._history[-1]
            undo = {
                "previous_path": committed.previous,
                "previous_token": self._version_tokens[committed.previous],
                "effective_edit": {
                    **dataclasses.asdict(committed.effective),
                    "touched_blocks": list(committed.effective.touched_blocks),
                },
            }
        return {
            "schema_version": 1,
            "kind": "packed_copy_on_write",
            "format": "gguf",
            "source_sha256": self.source_sha256,
            "codec_id": self.codec_id,
            "condition_id": self.condition_id,
            "current_path": self._current,
            "current_token": self.current_version_token,
            "version_number": self._version_number,
            "undo": undo,
            "codec_lineage": [],
        }

    def restore_checkpoint_resume_state(self, value: Mapping[str, Any]) -> None:
        """Load exact run-owned checkpoint files into a fresh GGUF store."""

        if self._staged is not None or self._history or self._current != self._initial:
            raise HarnessError("GGUF checkpoint restore requires a fresh store")
        if (
            not isinstance(value, Mapping)
            or value.get("schema_version") != 1
            or value.get("kind") != "packed_copy_on_write"
            or value.get("format") != "gguf"
            or value.get("source_sha256") != self.source_sha256
            or value.get("codec_id") != self.codec_id
            or value.get("condition_id") != self.condition_id
            or value.get("codec_lineage") != []
        ):
            raise HarnessError("GGUF checkpoint identity does not match this store")
        version = value.get("version_number")
        if not isinstance(version, int) or isinstance(version, bool) or version < 0:
            raise HarnessError("GGUF checkpoint version is invalid")
        current_source = Path(value.get("current_path", "")).expanduser().resolve()
        current_token = value.get("current_token")
        if (
            not isinstance(current_token, str)
            or re.fullmatch(r"[0-9a-f]{64}", current_token) is None
            or not current_source.is_file()
            or sha256_file(current_source) != current_token
        ):
            raise HarnessError("GGUF checkpoint current artifact is invalid")

        created: list[Path] = []

        def materialize(source: Path, token: str, number: int) -> Path:
            if token == self.source_sha256:
                if sha256_file(self._initial) != token:
                    raise HarnessError("Official GGUF root changed before checkpoint restore")
                return self._initial
            destination = self._work_directory / (f"{self._initial.stem}.wsp-v{number:04d}.gguf")
            if destination.exists() or destination.is_symlink():
                raise HarnessError("GGUF checkpoint work artifact already exists")
            try:
                os.link(source, destination)
            except OSError as exc:
                raise HarnessError("Unable to hard-link GGUF checkpoint into work storage") from exc
            created.append(destination)
            if sha256_file(destination) != token:
                raise HarnessError("GGUF checkpoint hard-link failed hash verification")
            return destination

        try:
            current_number = max(1, version)
            current = materialize(current_source, current_token, current_number)
            current_verification = self._adapter.verify_noop_roundtrip(current)
            if current_verification.source_sha256 != current_token:
                raise HarnessError("GGUF checkpoint failed the native no-op gate")

            undo_value = value.get("undo")
            restored_history: list[_CommittedVersion] = []
            previous: Path | None = None
            previous_token: str | None = None
            if undo_value is not None:
                if not isinstance(undo_value, Mapping):
                    raise HarnessError("GGUF checkpoint undo state is invalid")
                previous_source = Path(undo_value.get("previous_path", "")).expanduser().resolve()
                previous_token = undo_value.get("previous_token")
                if (
                    not isinstance(previous_token, str)
                    or re.fullmatch(r"[0-9a-f]{64}", previous_token) is None
                    or not previous_source.is_file()
                    or sha256_file(previous_source) != previous_token
                ):
                    raise HarnessError("GGUF checkpoint previous artifact is invalid")
                previous = materialize(previous_source, previous_token, max(1, current_number - 1))
                previous_verification = self._adapter.verify_noop_roundtrip(previous)
                if previous_verification.source_sha256 != previous_token:
                    raise HarnessError("GGUF checkpoint previous artifact failed no-op gate")
                effective = _effective_edit_from_mapping(undo_value.get("effective_edit"))
                restored_history.append(_CommittedVersion(previous, current, effective))

            self._current = current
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
            self._refresh_aliases()
        except Exception:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            raise

    def _refresh_aliases(self) -> None:
        aliases: dict[str, str] = {}
        for layout in self.codec.tensor_layouts(self._current, editable_only=True):
            alias = gguf_name_to_editor_name(layout.name)
            if alias in aliases:
                raise SafetyGateError(f"duplicate editor tensor alias: {alias}")
            aliases[alias] = layout.name
        if not aliases:
            raise SafetyGateError("GGUF exposes no editable attention/MLP projections")
        self._aliases = aliases

    def _actual_name(self, editor_name: str) -> str:
        try:
            return self._aliases[editor_name]
        except KeyError as exc:
            raise HarnessError("Tensor is absent or not exposed") from exc

    def descriptors(self) -> Sequence[TensorDescriptor]:
        layouts = {
            layout.name: layout
            for layout in self.codec.tensor_layouts(self._current, editable_only=True)
        }
        return [
            TensorDescriptor(
                name=alias,
                # GGUF records GGML dimensions with the input/fastest axis
                # first. Expose the equivalent PyTorch Linear weight shape
                # [out_features, in_features] while preserving flat byte order.
                shape=tuple(reversed(layouts[actual].shape)),
                storage_dtype=f"GGUF/{layouts[actual].quant_type.name}",
                logical_dtype="float32",
                quantization={
                    "kind": "ggml-block",
                    "gguf_tensor_name": actual,
                    "type": layouts[actual].quant_type.name,
                    "block_size": layouts[actual].quant_type.block_size,
                    "type_size": layouts[actual].quant_type.type_size,
                    "llama_cpp_commit": self.codec.bridge.llama_cpp_commit,
                    "artifact_id": self.artifact_id,
                    "official_source_verified": self.official_source_verified,
                },
                editable=True,
            )
            for alias, actual in sorted(self._aliases.items())
        ]

    def read_flat(self, name: str, indices: Sequence[int]) -> np.ndarray:
        return self.codec.read_values(self._current, self._actual_name(name), indices)

    def read_matrix(self, name: str) -> np.ndarray:
        descriptor = next(item for item in self.descriptors() if item.name == name)
        values = self.codec.dequantize_tensor(self._current, self._actual_name(name))
        return values.reshape(descriptor.shape)

    def read_matrix_slice(
        self,
        name: str,
        row_start: int,
        row_stop: int,
        column_start: int,
        column_stop: int,
    ) -> np.ndarray:
        descriptor = next(item for item in self.descriptors() if item.name == name)
        width = descriptor.shape[1]
        indices = [
            row * width + column
            for row in range(row_start, row_stop)
            for column in range(column_start, column_stop)
        ]
        return self.read_flat(name, indices).reshape(
            row_stop - row_start, column_stop - column_start
        )

    def aggregate(self, name: str) -> Mapping[str, Any]:
        return self.codec.aggregate_tensor(self._current, self._actual_name(name))

    def stage_sparse_delta(
        self, name: str, indices: Sequence[int], deltas: Sequence[float]
    ) -> Mapping[str, Any]:
        if self._staged is not None:
            raise HarnessError("Commit or revert the existing staged edit first")
        if len(indices) == 0 or len(indices) != len(deltas):
            raise HarnessError("indices and deltas must be nonempty and have equal length")
        if any(
            isinstance(index, bool) or not isinstance(index, (int, np.integer)) for index in indices
        ):
            raise HarnessError("Sparse edit indices must be integers")
        normalized_indices = tuple(int(index) for index in indices)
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
        actual_name = self._actual_name(name)
        edits = tuple(
            SparseGGUFEdit(actual_name, index, delta)
            for index, delta in zip(normalized_indices, normalized_deltas, strict=True)
        )
        try:
            plan = self.codec.plan_patches(self._current, edits)
        except (PackedFormatError, ValueError) as exc:
            raise HarnessError(str(exc)) from exc
        self._staged = (name, edits, plan)
        return {
            "effective_if_committed": plan.metadata["effective_edit_count"],
            "requested_effective_if_committed": plan.metadata["requested_effective_count"],
            "rounding_noops_if_committed": plan.metadata["rounding_noop_count"],
            "collateral_if_committed": plan.metadata["collateral_effective_count"],
            "effective_delta_l2": plan.metadata["effective_delta_l2"],
            "requested_delta_l2": plan.metadata["requested_delta_l2"],
            "requested_effective_delta_l2": plan.metadata[
                "requested_effective_delta_l2"
            ],
            "requested_effective_cosine": plan.metadata["requested_effective_cosine"],
            "noop_request": plan.metadata["noop_request"],
            "native_repack": True,
            "touched_blocks": plan.metadata["touched_blocks"][actual_name],
            "changed_code_bytes": plan.metadata["changed_code_bytes"],
            "changed_scale_bytes": plan.metadata["changed_scale_bytes"],
            "affected_rows": plan.metadata["affected_rows"],
            "affected_columns": plan.metadata["affected_columns"],
            "affected_row_ranges": plan.metadata["affected_row_ranges"],
            "affected_column_ranges": plan.metadata["affected_column_ranges"],
        }

    def _existing_version_high_watermark(self) -> int:
        """Return the largest recognized durable version in this work directory."""

        artifact_pattern = re.compile(
            rf"{re.escape(self._initial.stem)}\.wsp-v(?P<version>[0-9]{{4,}})\.gguf"
        )
        audit_pattern = re.compile(r"commit-v(?P<version>[0-9]{4,})\.audit\.json")
        highest = self._version_number
        for entry in self._work_directory.iterdir():
            match = artifact_pattern.fullmatch(entry.name) or audit_pattern.fullmatch(entry.name)
            if match is None:
                continue
            try:
                version = int(match.group("version"))
            except ValueError:  # pragma: no cover - Python's integer digit safety limit
                continue
            highest = max(highest, version)
        return highest

    def _next_destination(self) -> Path:
        # A new store may intentionally reuse a trajectory work directory so it
        # can materialize a named replay checkpoint for formal evaluation. Scan
        # durable artifacts left by prior stores or interrupted operations and
        # allocate monotonically above their high-water mark. Audit records are
        # included because commit artifacts may have been pruned while their
        # immutable evidence remains.
        version = self._existing_version_high_watermark() + 1
        while True:
            destination = self._work_directory / (
                f"{self._initial.stem}.wsp-v{version:04d}.gguf"
            )
            audit = self._work_directory / f"commit-v{version:04d}.audit.json"
            if not (
                destination.exists()
                or destination.is_symlink()
                or audit.exists()
                or audit.is_symlink()
            ):
                self._version_number = version
                return destination
            version += 1

    def _assert_commit_capacity(self) -> None:
        free = shutil.disk_usage(self._work_directory).free
        required = self._current.stat().st_size + self._free_space_headroom_bytes
        if free < required:
            raise SafetyGateError(
                f"insufficient space for copy-on-write GGUF commit: "
                f"need {required} bytes, have {free}"
            )

    def _write_audit_once(self, version: int, payload: Mapping[str, Any]) -> Path:
        destination = self._work_directory / f"commit-v{version:04d}.audit.json"
        if destination.exists():
            raise FileExistsError(f"commit audit already exists: {destination}")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", dir=self._work_directory
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, destination)
            return destination
        finally:
            temporary.unlink(missing_ok=True)

    def _prune_superseded_history(self, *, retain: set[Path]) -> None:
        for committed in self._history:
            for path in (committed.previous, committed.current):
                if path == self._initial or path in retain:
                    continue
                path.unlink(missing_ok=True)
                self._version_tokens.pop(path, None)
                if path in self._versions:
                    self._versions.remove(path)
        self._history.clear()

    def commit(self) -> EffectiveEdit:
        if self._staged is None:
            raise HarnessError("No staged edit to commit")
        editor_name, edits, preview = self._staged
        self._assert_commit_capacity()
        destination = self._next_destination()
        previous = self._current
        audit = self._adapter.apply_edits(previous, destination, edits)
        # A committed version is not made current until the exhaustive identity
        # gate also passes on the newly encoded blocks and all untouched tensors.
        verification = self._adapter.verify_noop_roundtrip(destination)
        plan = dict(audit.metadata["codec_plan"])
        actual_name = edits[0].tensor_name
        touched_blocks = tuple(int(value) for value in plan["touched_blocks"][actual_name])
        audit_payload = json.dumps(
            audit.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        effective = EffectiveEdit(
            tensor=editor_name,
            requested_count=int(plan["requested_edit_count"]),
            effective_count=int(plan["effective_edit_count"]),
            changed_codes=int(plan["changed_code_bytes"]),
            changed_scales=int(plan["changed_scale_bytes"]),
            max_abs_requested_delta=float(plan["max_abs_requested_delta"]),
            max_abs_effective_delta=float(plan["max_abs_effective_delta"]),
            touched_blocks=touched_blocks,
            audit_sha256=hashlib.sha256(audit_payload).hexdigest(),
            effective_l2=float(plan["effective_delta_l2"]),
            collateral_count=int(plan["collateral_effective_count"]),
            requested_l2=float(plan["requested_delta_l2"]),
            requested_effective_l2=float(plan["requested_effective_delta_l2"]),
            requested_effective_cosine=float(plan["requested_effective_cosine"]),
            rounding_noop_count=int(plan["rounding_noop_count"]),
            noop_request=bool(plan["noop_request"]),
            affected_rows=int(plan["affected_rows"]),
            affected_columns=int(plan["affected_columns"]),
            affected_row_ranges=tuple(
                (int(item[0]), int(item[1])) for item in plan["affected_row_ranges"]
            ),
            affected_column_ranges=tuple(
                (int(item[0]), int(item[1]))
                for item in plan["affected_column_ranges"]
            ),
        )
        replay_node = self._replay.record_transition(
            preview,
            parent_token=self.current_version_token,
            destination_token=verification.source_sha256,
            metadata={
                "tensor": editor_name,
                "audit_sha256": effective.audit_sha256,
                "version_number": self._version_number,
                "effective_edit": dataclasses.asdict(effective),
            },
        )
        self._write_audit_once(self._version_number, audit.to_dict())
        # The tool contract promises restoration of the last commit, not an
        # unbounded undo stack. Retain only the immediately previous artifact;
        # immutable JSON audits preserve older commit evidence without keeping
        # tens of gigabytes of full GGUF copies.
        self._prune_superseded_history(retain={previous, destination})
        self._replay.publish_head(replay_node, verification.source_sha256)
        self._current = destination
        self._version_tokens[destination] = verification.source_sha256
        self._versions.append(destination)
        self._history.append(_CommittedVersion(previous, destination, effective))
        self._staged = None
        self._refresh_aliases()
        return effective

    def revert_staged(self) -> None:
        self._staged = None

    def restore_last_commit(self) -> None:
        if self._staged is not None:
            raise HarnessError("Revert the staged edit before restoring a version")
        if not self._history:
            raise NoCommitToRestore("No commit to restore")
        committed = self._history.pop()
        if self._current != committed.current:
            raise SafetyGateError("copy-on-write history is inconsistent")
        if (
            self._replay.head_node_id != self._replay.root_node_id
            and self._replay.head_token == self.current_version_token
        ):
            self._replay.move_head_to_parent()
        self._current = committed.previous
        if self._current not in self._version_tokens:
            raise SafetyGateError("restored copy-on-write version token is missing")
        committed.current.unlink(missing_ok=True)
        self._version_tokens.pop(committed.current, None)
        if committed.current in self._versions:
            self._versions.remove(committed.current)
        self._refresh_aliases()

    def save_named_checkpoint(
        self,
        name: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        checkpoint = self._replay.save_named(
            name,
            store_token=self.current_version_token,
            metadata=metadata,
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
                "metadata": dict(item.metadata),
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
        """Exactly compare immutable-root and active GGUF logical/native state."""

        if self._staged is not None:
            raise HarnessError("Exact retained audit requires no staged edit")
        root_layouts = {
            layout.name: layout for layout in self.codec.tensor_layouts(self._initial)
        }
        # Copy-on-write commits and replay restorations both pass the native
        # whole-artifact identity gate before becoming active. Their tensor
        # layouts therefore equal the immutable root layout, whose absolute
        # offsets can be parsed once and safely reused for both streams.
        eligible_denominator = sum(
            root_layouts[actual_name].n_elements for actual_name in self._aliases.values()
        )
        all_stored_logical_parameters = sum(
            layout.n_elements for layout in root_layouts.values()
        )
        exact_net = 0
        changed_code_bytes = 0
        changed_scale_bytes = 0
        changed_native_blocks = 0
        tensor_summaries: list[dict[str, Any]] = []

        with self._initial.open("rb") as root_handle, self._current.open("rb") as active_handle:
            for editor_name, actual_name in sorted(self._aliases.items()):
                layout = root_layouts[actual_name]
                descriptor_shape = tuple(reversed(layout.shape))
                matrix_shape = (
                    descriptor_shape
                    if len(descriptor_shape) == 2
                    else (1, layout.n_elements)
                )
                tensor_delta = self.codec.exact_tensor_delta_stream(
                    root_handle,
                    active_handle,
                    layout,
                    matrix_shape,
                )
                changed_count = int(tensor_delta["net_changed_logical_weights"])
                tensor_code_bytes = int(tensor_delta["changed_native_code_bytes"])
                tensor_scale_bytes = int(tensor_delta["changed_native_scale_bytes"])
                tensor_native_blocks = int(tensor_delta["affected_native_blocks"])
                exact_net += changed_count
                changed_code_bytes += tensor_code_bytes
                changed_scale_bytes += tensor_scale_bytes
                changed_native_blocks += tensor_native_blocks
                if changed_count or tensor_native_blocks:
                    tensor_summaries.append(
                        {
                            "tensor": editor_name,
                            "gguf_tensor_name": actual_name,
                            "shape": list(descriptor_shape),
                            "quantization_type": layout.quant_type.name,
                            **tensor_delta,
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
                "all logical tensor elements physically stored in the GGUF artifact; tied "
                "parameters are counted once when stored once"
            ),
            "exact_net_percent_of_all_stored_model_parameters": (
                100.0 * exact_net / all_stored_logical_parameters
            ),
            "changed_native_code_bytes": changed_code_bytes,
            "changed_native_scale_bytes": changed_scale_bytes,
            "affected_native_blocks": changed_native_blocks,
            "tensor_summaries": tensor_summaries,
        }

    def restore_named_checkpoint(self, name: str) -> Mapping[str, Any]:
        if self._staged is not None:
            raise HarnessError("Revert the staged edit before restoring a named checkpoint")
        checkpoint = self._replay.load_named(name)
        if checkpoint.node_id == self._replay.root_node_id:
            destination = self._initial
            if sha256_file(destination) != checkpoint.store_token:
                raise SafetyGateError("Immutable GGUF root changed before named restoration")
        else:
            self._assert_commit_capacity()
            destination = self._next_destination()
            self._replay.materialize_named(name, destination)
        verification = self._adapter.verify_noop_roundtrip(destination)
        if verification.source_sha256 != checkpoint.store_token:
            if destination != self._initial:
                destination.unlink(missing_ok=True)
            raise SafetyGateError("Named GGUF restoration failed the native no-op gate")
        for path in tuple(self._versions):
            if path != self._initial and path != destination:
                path.unlink(missing_ok=True)
        self._current = destination
        self._versions = [self._initial]
        self._version_tokens = {self._initial: self.source_sha256}
        if destination != self._initial:
            self._versions.append(destination)
            self._version_tokens[destination] = checkpoint.store_token
        self._history.clear()
        self._replay.adopt_named_head(checkpoint)
        self._refresh_aliases()
        return {
            "name": checkpoint.name,
            "node_id": checkpoint.node_id,
            "store_token": checkpoint.store_token,
            "metadata": dict(checkpoint.metadata),
        }
