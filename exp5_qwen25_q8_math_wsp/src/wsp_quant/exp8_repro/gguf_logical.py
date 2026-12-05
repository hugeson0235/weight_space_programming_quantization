"""Logical Qwen2.5 tensor interface over a native GGUF Q8_0 artifact.

This module is deliberately separate from the older sparse-edit store.  The
Experiment 8 editor is allowed to replace a complete logical tensor, including
the F32 layer-normalization and attention-bias tensors that the older store
intentionally hid.  Every Q8_0 replacement is reference-quantized through the
pinned native GGML bridge and written back into the existing tensor byte range;
GGUF metadata, tensor order, shapes, types, offsets, and tokenizer metadata are
never regenerated.

``save_edit`` and ``drop_edit`` synchronously materialize ``current_path``.
There is no pending editor-visible commit and both methods return ``None``, as
in the reference sandbox.  Requested/effective quantization telemetry and
named checkpoints are operator-only methods; the sandbox must bind only
``NAMES``, ``load``, ``load_original``, ``save_edit``, ``drop_edit`` and
``edited``.

The whole-tensor scalar-rescale policy is fixed before a run.  A candidate is
classified as a pure rescale when a least-squares scalar ``a`` makes
``candidate`` elementwise-close to ``a * original`` with ``rtol=1e-6`` and
``atol=1e-8``.  These constants are intentionally module-level preregistration
facts rather than adaptive thresholds.
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import re
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Mapping, Sequence

import numpy as np

from wsp_quant.formats.base import SafetyGateError, sha256_file
from wsp_quant.formats.ggml_native import GGMLBridge, GGMLTypeInfo

QWEN25_LAYER_COUNT: Final[int] = 24
QWEN25_HIDDEN_SIZE: Final[int] = 896
QWEN25_INTERMEDIATE_SIZE: Final[int] = 4864
QWEN25_KV_SIZE: Final[int] = 128
QWEN25_VOCAB_SIZE: Final[int] = 151936
QWEN25_TENSOR_COUNT: Final[int] = 291

SCALAR_RESCALE_RTOL: Final[float] = 1.0e-6
SCALAR_RESCALE_ATOL: Final[float] = 1.0e-8

FROZEN_LOGICAL_TENSORS: Final[frozenset[str]] = frozenset(
    {
        "model.embed_tokens.weight",
        "model.norm.weight",
        "lm_head.weight",
    }
)

_CHECKPOINT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_LAYER_GGUF_RE = re.compile(r"^blk\.(?P<layer>[0-9]+)\.(?P<suffix>.+)$")
_LAYER_NAME_MAP: Final[dict[str, str]] = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_q.bias": "self_attn.q_proj.bias",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_k.bias": "self_attn.k_proj.bias",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_v.bias": "self_attn.v_proj.bias",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}
_DIRECT_NAME_MAP: Final[dict[str, str]] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}


class GGUFLogicalError(RuntimeError):
    """The artifact cannot safely provide the Experiment 8 logical interface."""


class FrozenTensorError(GGUFLogicalError):
    """An editor attempted to change one of the three preregistered frozen tensors."""


class ScalarRescaleRejected(GGUFLogicalError):
    """A proposed edit only rescales an entire tensor by one scalar."""


@dataclass(frozen=True, slots=True)
class ScalarRescalePolicy:
    """Preregisterable numerical definition of a forbidden pure rescale."""

    rtol: float = SCALAR_RESCALE_RTOL
    atol: float = SCALAR_RESCALE_ATOL

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.rtol)
            or not math.isfinite(self.atol)
            or self.rtol < 0
            or self.atol < 0
        ):
            raise ValueError("scalar-rescale tolerances must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ExpectedLogicalTensor:
    """Architecture-level mapping independent of one GGUF file's offsets."""

    gguf_name: str
    logical_name: str
    gguf_shape: tuple[int, ...]
    logical_shape: tuple[int, ...]
    storage_type: str
    frozen: bool


@dataclass(frozen=True, slots=True)
class LogicalTensorLayout:
    """One validated physical tensor and its canonical Qwen2.5 logical view."""

    gguf_name: str
    logical_name: str
    gguf_shape: tuple[int, ...]
    logical_shape: tuple[int, ...]
    storage_type: str
    n_elements: int
    n_bytes: int
    data_offset: int
    frozen: bool
    quant_type: GGMLTypeInfo | None = None

    @property
    def editable(self) -> bool:
        return not self.frozen


@dataclass(frozen=True, slots=True)
class RequestedEffectiveAudit:
    """Private integrity evidence for one complete-tensor save request."""

    sequence: int
    event: str
    logical_name: str
    gguf_name: str
    storage_type: str
    logical_shape: tuple[int, ...]
    requested_changed_values: int
    effective_changed_values: int
    requested_effective_values: int
    rounding_noop_values: int
    collateral_changed_values: int
    affected_rows: int
    affected_columns: int
    affected_native_blocks: int
    changed_native_code_bytes: int
    changed_native_scale_bytes: int
    changed_native_value_bytes: int
    requested_delta_l2: float
    effective_delta_l2: float
    requested_effective_delta_l2: float
    requested_effective_cosine: float
    requested_vs_effective_error_l2: float
    max_abs_requested_delta: float
    max_abs_effective_delta: float
    before_region_sha256: str
    after_region_sha256: str
    requested_tensor_sha256: str
    artifact_sha256: str
    native_noop: bool


def gguf_to_qwen25_logical_name(name: str) -> str:
    """Return the canonical Hugging Face Qwen2.5 name for one GGUF tensor."""

    direct = _DIRECT_NAME_MAP.get(name)
    if direct is not None:
        return direct
    match = _LAYER_GGUF_RE.fullmatch(name)
    if match is None:
        raise GGUFLogicalError(f"unrecognized Qwen2.5 GGUF tensor name: {name}")
    layer = int(match.group("layer"))
    suffix = _LAYER_NAME_MAP.get(match.group("suffix"))
    if suffix is None:
        raise GGUFLogicalError(f"unrecognized Qwen2.5 layer tensor name: {name}")
    return f"model.layers.{layer}.{suffix}"


def _expected(
    gguf_name: str,
    logical_shape: tuple[int, ...],
    storage_type: str,
) -> ExpectedLogicalTensor:
    logical_name = gguf_to_qwen25_logical_name(gguf_name)
    gguf_shape = tuple(reversed(logical_shape)) if len(logical_shape) == 2 else logical_shape
    return ExpectedLogicalTensor(
        gguf_name=gguf_name,
        logical_name=logical_name,
        gguf_shape=gguf_shape,
        logical_shape=logical_shape,
        storage_type=storage_type,
        frozen=logical_name in FROZEN_LOGICAL_TENSORS,
    )


def expected_qwen25_tensor_manifest() -> tuple[ExpectedLogicalTensor, ...]:
    """Return the complete, canonical 291-tensor Qwen2.5-0.5B manifest."""

    values: list[ExpectedLogicalTensor] = [
        _expected("output.weight", (QWEN25_VOCAB_SIZE, QWEN25_HIDDEN_SIZE), "Q8_0"),
        _expected("token_embd.weight", (QWEN25_VOCAB_SIZE, QWEN25_HIDDEN_SIZE), "Q8_0"),
        _expected("output_norm.weight", (QWEN25_HIDDEN_SIZE,), "F32"),
    ]
    for layer in range(QWEN25_LAYER_COUNT):
        prefix = f"blk.{layer}."
        values.extend(
            (
                _expected(prefix + "attn_norm.weight", (QWEN25_HIDDEN_SIZE,), "F32"),
                _expected(prefix + "ffn_norm.weight", (QWEN25_HIDDEN_SIZE,), "F32"),
                _expected(
                    prefix + "attn_q.weight",
                    (QWEN25_HIDDEN_SIZE, QWEN25_HIDDEN_SIZE),
                    "Q8_0",
                ),
                _expected(prefix + "attn_q.bias", (QWEN25_HIDDEN_SIZE,), "F32"),
                _expected(
                    prefix + "attn_k.weight",
                    (QWEN25_KV_SIZE, QWEN25_HIDDEN_SIZE),
                    "Q8_0",
                ),
                _expected(prefix + "attn_k.bias", (QWEN25_KV_SIZE,), "F32"),
                _expected(
                    prefix + "attn_v.weight",
                    (QWEN25_KV_SIZE, QWEN25_HIDDEN_SIZE),
                    "Q8_0",
                ),
                _expected(prefix + "attn_v.bias", (QWEN25_KV_SIZE,), "F32"),
                _expected(
                    prefix + "attn_output.weight",
                    (QWEN25_HIDDEN_SIZE, QWEN25_HIDDEN_SIZE),
                    "Q8_0",
                ),
                _expected(
                    prefix + "ffn_gate.weight",
                    (QWEN25_INTERMEDIATE_SIZE, QWEN25_HIDDEN_SIZE),
                    "Q8_0",
                ),
                _expected(
                    prefix + "ffn_up.weight",
                    (QWEN25_INTERMEDIATE_SIZE, QWEN25_HIDDEN_SIZE),
                    "Q8_0",
                ),
                _expected(
                    prefix + "ffn_down.weight",
                    (QWEN25_HIDDEN_SIZE, QWEN25_INTERMEDIATE_SIZE),
                    "Q8_0",
                ),
            )
        )
    if len(values) != QWEN25_TENSOR_COUNT:  # pragma: no cover - module invariant
        raise AssertionError("Qwen2.5 expected tensor manifest is incomplete")
    return tuple(values)


_EXPECTED_BY_GGUF: Final[dict[str, ExpectedLogicalTensor]] = {
    item.gguf_name: item for item in expected_qwen25_tensor_manifest()
}
_EXPECTED_BY_LOGICAL: Final[dict[str, ExpectedLogicalTensor]] = {
    item.logical_name: item for item in expected_qwen25_tensor_manifest()
}


def qwen25_logical_to_gguf_name(name: str) -> str:
    """Return the unique canonical GGUF name for a Qwen2.5 logical tensor."""

    try:
        return _EXPECTED_BY_LOGICAL[name].gguf_name
    except KeyError as exc:
        raise GGUFLogicalError(f"unrecognized Qwen2.5 logical tensor name: {name}") from exc


def _canonical_type_name(value: Any) -> str:
    raw = getattr(value, "name", value)
    if isinstance(raw, bytes):
        raw = raw.decode("ascii", errors="strict")
    name = str(raw).strip().upper()
    return name.removeprefix("GGML_TYPE_")


def _reader_factory(path: str, mode: str) -> Any:
    try:
        from gguf import GGUFReader
    except ImportError as exc:  # pragma: no cover - optional production dependency
        raise GGUFLogicalError("the pinned gguf reader package is unavailable") from exc
    return GGUFReader(path, mode)


class Qwen25GGUFLogicalMapping:
    """Validated bidirectional mapping for a concrete native Q8_0 artifact."""

    def __init__(self, layouts: Sequence[LogicalTensorLayout]) -> None:
        by_logical: dict[str, LogicalTensorLayout] = {}
        by_gguf: dict[str, LogicalTensorLayout] = {}
        for layout in layouts:
            if layout.logical_name in by_logical or layout.gguf_name in by_gguf:
                raise GGUFLogicalError("duplicate GGUF or logical tensor name")
            by_logical[layout.logical_name] = layout
            by_gguf[layout.gguf_name] = layout
        if not by_logical:
            raise GGUFLogicalError("GGUF contains no recognized Qwen2.5 tensors")
        self._by_logical = by_logical
        self._by_gguf = by_gguf
        self.NAMES = tuple(sorted(by_logical))

    @classmethod
    def from_source(
        cls,
        source: str | os.PathLike[str],
        bridge: GGMLBridge,
        *,
        reader_factory: Any | None = None,
        strict_architecture: bool = True,
    ) -> "Qwen25GGUFLogicalMapping":
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        factory = reader_factory or _reader_factory
        try:
            reader = factory(str(path), "r")
        except Exception as exc:
            raise GGUFLogicalError(f"GGUF reader rejected source: {exc}") from exc
        try:
            byte_order = str(getattr(reader, "byte_order", "I")).upper()
            if byte_order in {"S", ">", "BIG"}:
                raise GGUFLogicalError("byte-swapped GGUF artifacts are unsupported")
            data_segment_offset = int(getattr(reader, "data_offset", 0))
            file_size = path.stat().st_size
            layouts: list[LogicalTensorLayout] = []
            observed_names: set[str] = set()
            for tensor in getattr(reader, "tensors", ()):
                raw_name = getattr(tensor, "name", "")
                if isinstance(raw_name, bytes):
                    raw_name = raw_name.decode("utf-8", errors="strict")
                gguf_name = str(raw_name)
                if not gguf_name or gguf_name in observed_names:
                    raise GGUFLogicalError(f"missing or duplicate GGUF tensor: {gguf_name!r}")
                observed_names.add(gguf_name)
                try:
                    logical_name = gguf_to_qwen25_logical_name(gguf_name)
                except GGUFLogicalError:
                    if strict_architecture:
                        raise
                    continue
                raw_shape = getattr(tensor, "shape", ())
                if hasattr(raw_shape, "tolist"):
                    raw_shape = raw_shape.tolist()
                gguf_shape = tuple(int(value) for value in raw_shape)
                n_elements = int(getattr(tensor, "n_elements"))
                n_bytes = int(getattr(tensor, "n_bytes"))
                data_offset = int(getattr(tensor, "data_offset"))
                storage_type = _canonical_type_name(getattr(tensor, "tensor_type", ""))
                if storage_type not in {"Q8_0", "F32"}:
                    raise GGUFLogicalError(
                        f"{gguf_name} has unsupported storage type {storage_type}; "
                        "this reproduction requires native Q8_0/F32"
                    )
                if (
                    not gguf_shape
                    or any(value <= 0 for value in gguf_shape)
                    or math.prod(gguf_shape) != n_elements
                ):
                    raise GGUFLogicalError(f"invalid GGUF tensor shape for {gguf_name}")
                logical_shape = tuple(reversed(gguf_shape)) if len(gguf_shape) == 2 else gguf_shape
                quant_type: GGMLTypeInfo | None = None
                if storage_type == "Q8_0":
                    quant_type = bridge.type_info("Q8_0")
                    if strict_architecture and (
                        quant_type.block_size != 32 or quant_type.type_size != 34
                    ):
                        raise GGUFLogicalError("native bridge reported a noncanonical Q8_0 layout")
                    if n_elements % quant_type.block_size:
                        raise GGUFLogicalError(f"{gguf_name} does not contain whole Q8_0 blocks")
                    expected_bytes = n_elements // quant_type.block_size * quant_type.type_size
                else:
                    expected_bytes = n_elements * np.dtype("<f4").itemsize
                if n_bytes != expected_bytes:
                    raise GGUFLogicalError(
                        f"native byte-size mismatch for {gguf_name}: "
                        f"reader={n_bytes}, expected={expected_bytes}"
                    )
                if (
                    data_offset < data_segment_offset
                    or data_offset < 0
                    or data_offset + n_bytes > file_size
                ):
                    raise GGUFLogicalError(f"tensor byte range is outside GGUF: {gguf_name}")
                layouts.append(
                    LogicalTensorLayout(
                        gguf_name=gguf_name,
                        logical_name=logical_name,
                        gguf_shape=gguf_shape,
                        logical_shape=logical_shape,
                        storage_type=storage_type,
                        n_elements=n_elements,
                        n_bytes=n_bytes,
                        data_offset=data_offset,
                        frozen=logical_name in FROZEN_LOGICAL_TENSORS,
                        quant_type=quant_type,
                    )
                )
            ordered = sorted(layouts, key=lambda item: item.data_offset)
            previous_end = 0
            for item in ordered:
                if item.data_offset < previous_end:
                    raise GGUFLogicalError(f"overlapping GGUF tensor ranges at {item.gguf_name}")
                previous_end = item.data_offset + item.n_bytes
            mapping = cls(ordered)
            if strict_architecture:
                mapping._assert_exact_architecture()
            return mapping
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()

    def _assert_exact_architecture(self) -> None:
        observed = set(self._by_gguf)
        expected = set(_EXPECTED_BY_GGUF)
        if observed != expected:
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            raise GGUFLogicalError(
                f"Qwen2.5 tensor set mismatch: missing={missing[:8]}, extra={extra[:8]}"
            )
        if len(self._by_logical) != QWEN25_TENSOR_COUNT:
            raise GGUFLogicalError("Qwen2.5 GGUF must expose exactly 291 logical tensors")
        for gguf_name, expected_item in _EXPECTED_BY_GGUF.items():
            observed_item = self._by_gguf[gguf_name]
            if (
                observed_item.logical_name != expected_item.logical_name
                or observed_item.gguf_shape != expected_item.gguf_shape
                or observed_item.logical_shape != expected_item.logical_shape
                or observed_item.storage_type != expected_item.storage_type
                or observed_item.frozen != expected_item.frozen
            ):
                raise GGUFLogicalError(f"Qwen2.5 tensor metadata mismatch: {gguf_name}")
        frozen = {item.logical_name for item in self._by_logical.values() if item.frozen}
        if frozen != FROZEN_LOGICAL_TENSORS:
            raise GGUFLogicalError("the logical mapping must freeze exactly three tensors")

    def by_logical(self, name: str) -> LogicalTensorLayout:
        try:
            return self._by_logical[name]
        except KeyError as exc:
            raise GGUFLogicalError(f"tensor is absent from the logical mapping: {name}") from exc

    def by_gguf(self, name: str) -> LogicalTensorLayout:
        try:
            return self._by_gguf[name]
        except KeyError as exc:
            raise GGUFLogicalError(f"tensor is absent from the GGUF mapping: {name}") from exc

    def layouts(self) -> tuple[LogicalTensorLayout, ...]:
        return tuple(self._by_logical[name] for name in self.NAMES)


def _as_float32_array(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        value = value.numpy()
    result = np.asarray(value, dtype=np.float32)
    if result.shape != shape:
        raise GGUFLogicalError(f"edit shape {result.shape} does not match {shape}")
    if not np.all(np.isfinite(result)):
        raise GGUFLogicalError("edit tensor contains NaN or infinity")
    return np.ascontiguousarray(result).copy()


def _array_sha256(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value, dtype=np.float32)
    return hashlib.sha256(memoryview(contiguous).cast("B")).hexdigest()


def _l2(value: np.ndarray) -> float:
    flat = np.ravel(value)
    total = 0.0
    for start in range(0, flat.size, 1_048_576):
        chunk = flat[start : start + 1_048_576].astype(np.float64, copy=False)
        total += float(np.dot(chunk, chunk))
    return math.sqrt(total)


def _dot(left: np.ndarray, right: np.ndarray) -> float:
    left_flat = np.ravel(left)
    right_flat = np.ravel(right)
    total = 0.0
    for start in range(0, left_flat.size, 1_048_576):
        left_chunk = left_flat[start : start + 1_048_576].astype(np.float64, copy=False)
        right_chunk = right_flat[start : start + 1_048_576].astype(np.float64, copy=False)
        total += float(np.dot(left_chunk, right_chunk))
    return total


class Qwen25GGUFLogicalStore:
    """Synchronous complete-tensor editor for one fresh native Q8_0 trajectory."""

    def __init__(
        self,
        source: str | os.PathLike[str],
        bridge: GGMLBridge,
        work_directory: str | os.PathLike[str],
        *,
        expected_source_sha256: str | None = None,
        reader_factory: Any | None = None,
        scalar_rescale_policy: ScalarRescalePolicy = ScalarRescalePolicy(),
        allow_test_layouts: bool = False,
        validate_native_noop: bool = True,
        resume_existing: bool = False,
    ) -> None:
        self.source_path = Path(source).expanduser().resolve()
        if not self.source_path.is_file() or self.source_path.is_symlink():
            raise GGUFLogicalError("source must be a regular, non-symlink GGUF file")
        self.work_directory = Path(work_directory).expanduser().resolve()
        self.work_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.current_path = self.work_directory / "current.gguf"
        current_exists = self.current_path.exists() or self.current_path.is_symlink()
        if current_exists and not resume_existing:
            raise GGUFLogicalError("fresh logical store refuses an existing current.gguf")
        if resume_existing and (
            not self.current_path.is_file() or self.current_path.is_symlink()
        ):
            raise GGUFLogicalError("resume requires an existing regular current.gguf")
        if not validate_native_noop and not allow_test_layouts:
            raise GGUFLogicalError("production stores may not skip the native no-op gate")
        self.bridge = bridge
        self.scalar_rescale_policy = scalar_rescale_policy
        self.mapping = Qwen25GGUFLogicalMapping.from_source(
            self.source_path,
            bridge,
            reader_factory=reader_factory,
            strict_architecture=not allow_test_layouts,
        )
        self.NAMES = self.mapping.NAMES
        self.names = self.NAMES
        self._source_stat = self.source_path.stat()
        self.source_sha256 = sha256_file(self.source_path)
        if expected_source_sha256 is not None and self.source_sha256 != expected_source_sha256:
            raise SafetyGateError("source GGUF SHA-256 does not match the pinned artifact")
        if not allow_test_layouts:
            self._assert_tied_embedding_bytes()
        if validate_native_noop:
            self._validate_native_q8_noop(self.source_path)
        if not resume_existing:
            shutil.copyfile(self.source_path, self.current_path)
        copied_sha256 = sha256_file(self.current_path)
        if not resume_existing and copied_sha256 != self.source_sha256:
            self.current_path.unlink(missing_ok=True)
            raise SafetyGateError("initial GGUF no-op copy is not bit-identical")
        self._state_token = copied_sha256
        self._edited_names: set[str] = set()
        self._edit_directory = self.work_directory / "private_logical_edits"
        self._audit_directory = self.work_directory / "private_audit"
        self._checkpoint_directory = self.work_directory / "private_checkpoints"
        self._state_path = self.work_directory / "private_state.json"
        for directory in (
            self._edit_directory,
            self._audit_directory,
            self._checkpoint_directory,
        ):
            directory.mkdir(mode=0o700, exist_ok=resume_existing)
        self._audit_events: list[dict[str, Any]] = []
        self._audit_sequence = 0
        self.noop_evidence = {
            "source_sha256": self.source_sha256,
            "copy_sha256": copied_sha256,
            "bit_identical": True,
            "validated_q8_tensors": sum(
                item.storage_type == "Q8_0" for item in self.mapping.layouts()
            ),
            "validated_f32_tensors": sum(
                item.storage_type == "F32" for item in self.mapping.layouts()
            ),
            "method": "native decode/reference-requantize gate plus exact whole-file copy",
        }
        if resume_existing:
            self._resume_state()
        else:
            self._persist_state()

    @property
    def state_token(self) -> str:
        """Operator token for the exact native artifact used by the next forward pass."""

        return self._state_token

    def commit_pending(self) -> str:
        """Return the current token; saves are already synchronous and nothing is pending."""

        if sha256_file(self.current_path) != self._state_token:
            raise SafetyGateError("current GGUF changed outside the logical store")
        return self._state_token

    def _assert_source_unchanged(self, *, hash_file: bool = False) -> None:
        current = self.source_path.stat()
        recorded = self._source_stat
        if (
            current.st_dev != recorded.st_dev
            or current.st_ino != recorded.st_ino
            or current.st_size != recorded.st_size
            or current.st_mtime_ns != recorded.st_mtime_ns
        ):
            raise SafetyGateError("immutable source GGUF metadata changed")
        if hash_file and sha256_file(self.source_path) != self.source_sha256:
            raise SafetyGateError("immutable source GGUF bytes changed")

    def _assert_tied_embedding_bytes(self) -> None:
        embedding = self.mapping.by_logical("model.embed_tokens.weight")
        output = self.mapping.by_logical("lm_head.weight")
        if embedding.n_bytes != output.n_bytes:
            raise GGUFLogicalError("tied embedding/output tensors differ in byte length")
        with self.source_path.open("rb") as handle:
            for start in range(0, embedding.n_bytes, 8 * 1024 * 1024):
                length = min(8 * 1024 * 1024, embedding.n_bytes - start)
                handle.seek(embedding.data_offset + start)
                left = handle.read(length)
                handle.seek(output.data_offset + start)
                right = handle.read(length)
                if left != right:
                    raise GGUFLogicalError(
                        "source metadata declares tied embeddings but native tensors differ"
                    )

    def _validate_native_q8_noop(self, path: Path) -> None:
        q8_layouts = [item for item in self.mapping.layouts() if item.storage_type == "Q8_0"]
        if not q8_layouts:
            raise SafetyGateError("GGUF exposes no Q8_0 tensors")
        with path.open("rb") as handle:
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
                for layout in q8_layouts:
                    assert layout.quant_type is not None
                    self.bridge.validate_mmap_region(
                        mapping,
                        layout.data_offset,
                        layout.n_bytes,
                        layout.quant_type,
                        layout.n_elements // layout.quant_type.block_size,
                    )

    @staticmethod
    def _read_region(path: Path, layout: LogicalTensorLayout) -> bytes:
        with path.open("rb") as handle:
            handle.seek(layout.data_offset)
            value = handle.read(layout.n_bytes)
        if len(value) != layout.n_bytes:
            raise SafetyGateError(f"short native tensor read: {layout.gguf_name}")
        return value

    def _decode_region(self, raw: bytes, layout: LogicalTensorLayout) -> np.ndarray:
        if layout.storage_type == "F32":
            values = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        else:
            assert layout.quant_type is not None
            values = self.bridge.dequantize_blocks(layout.quant_type, raw)
        if values.size != layout.n_elements or not np.all(np.isfinite(values)):
            raise SafetyGateError(f"native decode failed for {layout.gguf_name}")
        return values.reshape(layout.logical_shape)

    def _decode(self, path: Path, layout: LogicalTensorLayout) -> np.ndarray:
        return self._decode_region(self._read_region(path, layout), layout)

    def _request_path(self, logical_name: str) -> Path:
        digest = hashlib.sha256(logical_name.encode("utf-8")).hexdigest()
        return self._edit_directory / f"{digest}.npy"

    def load_original(self, name: str) -> np.ndarray:
        """Return a private float32 copy of the immutable source's logical tensor."""

        layout = self.mapping.by_logical(name)
        self._assert_source_unchanged()
        return self._decode(self.source_path, layout)

    def load(self, name: str) -> np.ndarray:
        """Return the saved request when edited, otherwise the original logical tensor.

        Returning the requested float32 value matches the reference p10c notebook and
        deliberately does not reveal the private requested/effective quantization audit.
        The forward service always consumes :attr:`current_path`, whose bytes are the
        synchronously materialized native Q8_0/F32 state.
        """

        layout = self.mapping.by_logical(name)
        if name not in self._edited_names:
            return self.load_original(name)
        path = self._request_path(name)
        try:
            value = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise SafetyGateError(f"saved logical request is unreadable: {name}") from exc
        return _as_float32_array(value, layout.logical_shape)

    def edited(self) -> list[str]:
        """Return logical names with a saved request, matching the reference helper."""

        return sorted(self._edited_names)

    def _pack_q8(self, target: np.ndarray, layout: LogicalTensorLayout) -> bytes:
        assert layout.quant_type is not None
        flat = np.ravel(target)
        block_size = layout.quant_type.block_size
        type_size = layout.quant_type.type_size
        output = bytearray(layout.n_bytes)
        for block_index, start in enumerate(range(0, flat.size, block_size)):
            packed = self.bridge.quantize_block_ref(
                layout.quant_type,
                flat[start : start + block_size],
            )
            byte_start = block_index * type_size
            output[byte_start : byte_start + type_size] = packed
        return bytes(output)

    def _pack(self, target: np.ndarray, layout: LogicalTensorLayout) -> bytes:
        if layout.storage_type == "F32":
            packed = np.asarray(target, dtype="<f4", order="C").tobytes(order="C")
        else:
            packed = self._pack_q8(target, layout)
        if len(packed) != layout.n_bytes:
            raise SafetyGateError(f"native encoder returned wrong size for {layout.gguf_name}")
        return packed

    def _is_pure_scalar_rescale(
        self,
        original: np.ndarray,
        candidate: np.ndarray,
    ) -> tuple[bool, float]:
        denominator = _dot(original, original)
        if denominator == 0.0:
            return bool(
                np.allclose(
                    candidate,
                    0.0,
                    rtol=self.scalar_rescale_policy.rtol,
                    atol=self.scalar_rescale_policy.atol,
                )
            ), 0.0
        scalar = _dot(original, candidate) / denominator
        predicted = np.asarray(original * np.float32(scalar), dtype=np.float32)
        return bool(
            np.allclose(
                candidate,
                predicted,
                rtol=self.scalar_rescale_policy.rtol,
                atol=self.scalar_rescale_policy.atol,
            )
        ), scalar

    def _write_requested_temporary(self, target: np.ndarray) -> Path:
        descriptor, raw_path = tempfile.mkstemp(
            prefix=".logical-request-", suffix=".npy", dir=self._edit_directory
        )
        path = Path(raw_path)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                np.save(handle, target, allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(path, 0o600)
            return path
        except Exception:
            path.unlink(missing_ok=True)
            raise

    def _atomic_replace_region(
        self,
        layout: LogicalTensorLayout,
        replacement: bytes,
    ) -> None:
        if len(replacement) != layout.n_bytes:
            raise SafetyGateError("replacement would change the GGUF tensor byte length")
        descriptor, raw_path = tempfile.mkstemp(
            prefix=".current-", suffix=".gguf", dir=self.work_directory
        )
        os.close(descriptor)
        temporary = Path(raw_path)
        try:
            shutil.copyfile(self.current_path, temporary)
            with temporary.open("r+b") as handle:
                handle.seek(layout.data_offset)
                handle.write(replacement)
                handle.flush()
                os.fsync(handle.fileno())
            if temporary.stat().st_size != self.current_path.stat().st_size:
                raise SafetyGateError("native tensor write changed GGUF size")
            os.replace(temporary, self.current_path)
            directory_fd = os.open(self.work_directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)

    def _audit_for_save(
        self,
        *,
        layout: LogicalTensorLayout,
        target: np.ndarray,
        before_raw: bytes,
        after_raw: bytes,
        before: np.ndarray,
        effective: np.ndarray,
        event: str = "save_edit",
    ) -> RequestedEffectiveAudit:
        requested_delta = target - before
        effective_delta = effective - before
        requested_mask = target != before
        effective_mask = effective != before
        requested_effective_mask = requested_mask & effective_mask
        rounding_mask = requested_mask & ~effective_mask
        collateral_mask = ~requested_mask & effective_mask
        requested_l2 = _l2(requested_delta)
        effective_l2 = _l2(effective_delta)
        requested_effective_l2 = _l2(np.where(requested_mask, effective_delta, np.float32(0.0)))
        denominator = requested_l2 * effective_l2
        cosine = _dot(requested_delta, effective_delta) / denominator if denominator > 0.0 else 0.0
        unequal_bytes = np.frombuffer(before_raw, dtype=np.uint8) != np.frombuffer(
            after_raw, dtype=np.uint8
        )
        changed_codes = 0
        changed_scales = 0
        changed_values = 0
        affected_blocks = 0
        if layout.storage_type == "Q8_0":
            assert layout.quant_type is not None
            byte_matrix = unequal_bytes.reshape(-1, layout.quant_type.type_size)
            roles = np.asarray(self.bridge.byte_roles(layout.quant_type), dtype=np.uint8)
            changed_codes = int(np.count_nonzero(byte_matrix[:, roles == 1]))
            changed_scales = int(np.count_nonzero(byte_matrix[:, roles == 2]))
            affected_blocks = int(np.count_nonzero(byte_matrix.any(axis=1)))
        else:
            changed_values = int(np.count_nonzero(unequal_bytes))
            affected_blocks = int(np.count_nonzero(effective_mask))
        if len(layout.logical_shape) == 2:
            affected_rows = int(np.count_nonzero(effective_mask.any(axis=1)))
            affected_columns = int(np.count_nonzero(effective_mask.any(axis=0)))
        else:
            affected_rows = int(bool(np.any(effective_mask)))
            affected_columns = int(np.count_nonzero(effective_mask))
        self._audit_sequence += 1
        return RequestedEffectiveAudit(
            sequence=self._audit_sequence,
            event=event,
            logical_name=layout.logical_name,
            gguf_name=layout.gguf_name,
            storage_type=layout.storage_type,
            logical_shape=layout.logical_shape,
            requested_changed_values=int(np.count_nonzero(requested_mask)),
            effective_changed_values=int(np.count_nonzero(effective_mask)),
            requested_effective_values=int(np.count_nonzero(requested_effective_mask)),
            rounding_noop_values=int(np.count_nonzero(rounding_mask)),
            collateral_changed_values=int(np.count_nonzero(collateral_mask)),
            affected_rows=affected_rows,
            affected_columns=affected_columns,
            affected_native_blocks=affected_blocks,
            changed_native_code_bytes=changed_codes,
            changed_native_scale_bytes=changed_scales,
            changed_native_value_bytes=changed_values,
            requested_delta_l2=requested_l2,
            effective_delta_l2=effective_l2,
            requested_effective_delta_l2=requested_effective_l2,
            requested_effective_cosine=float(max(-1.0, min(1.0, cosine))),
            requested_vs_effective_error_l2=_l2(target - effective),
            max_abs_requested_delta=float(
                np.max(np.abs(requested_delta)) if requested_delta.size else 0.0
            ),
            max_abs_effective_delta=float(
                np.max(np.abs(effective_delta)) if effective_delta.size else 0.0
            ),
            before_region_sha256=hashlib.sha256(before_raw).hexdigest(),
            after_region_sha256=hashlib.sha256(after_raw).hexdigest(),
            requested_tensor_sha256=_array_sha256(target),
            artifact_sha256=self._state_token,
            native_noop=before_raw == after_raw,
        )

    def _record_audit(self, audit: RequestedEffectiveAudit | Mapping[str, Any]) -> None:
        payload = asdict(audit) if isinstance(audit, RequestedEffectiveAudit) else dict(audit)
        sequence = int(payload.get("sequence", self._audit_sequence))
        destination = self._audit_directory / f"event-{sequence:04d}.json"
        if destination.exists():
            raise SafetyGateError("private audit sequence collision")
        descriptor, raw_path = tempfile.mkstemp(prefix=".audit-", dir=self._audit_directory)
        temporary = Path(raw_path)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        self._audit_events.append(payload)

    def _persist_state(self) -> None:
        body = {
            "schema_version": 1,
            "source_sha256": self.source_sha256,
            "artifact_sha256": self._state_token,
            "edited": sorted(self._edited_names),
            "audit_sequence": self._audit_sequence,
        }
        descriptor, raw_path = tempfile.mkstemp(prefix=".state-", dir=self.work_directory)
        temporary = Path(raw_path)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(body, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self._state_path)
        finally:
            temporary.unlink(missing_ok=True)

    def _resume_state(self) -> None:
        """Recover a consistent synchronous store after a harness restart."""

        if self._state_path.is_symlink() or not self._state_path.is_file():
            raise SafetyGateError("resumable logical-store state is absent")
        try:
            recorded = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SafetyGateError("resumable logical-store state is invalid") from exc
        if recorded.get("schema_version") != 1 or recorded.get("source_sha256") != self.source_sha256:
            raise SafetyGateError("resumable logical-store source identity changed")

        audit_paths = sorted(self._audit_directory.glob("event-*.json"))
        for expected, path in enumerate(audit_paths, 1):
            if path.is_symlink() or path.name != f"event-{expected:04d}.json":
                raise SafetyGateError("private audit history is not contiguous")
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise SafetyGateError("private audit history is invalid") from exc
            if not isinstance(payload, dict) or payload.get("sequence") != expected:
                raise SafetyGateError("private audit sequence is invalid")
            self._audit_events.append(payload)
        self._audit_sequence = len(self._audit_events)

        discovered: set[str] = set()
        for name in self.NAMES:
            path = self._request_path(name)
            if not path.exists():
                continue
            layout = self.mapping.by_logical(name)
            if path.is_symlink() or layout.frozen or not path.is_file():
                raise SafetyGateError("resumed logical edit overlay is unsafe")
            try:
                target = _as_float32_array(np.load(path, allow_pickle=False), layout.logical_shape)
            except Exception as exc:
                raise SafetyGateError("resumed logical edit overlay is invalid") from exc
            if self._pack(target, layout) != self._read_region(self.current_path, layout):
                raise SafetyGateError("resumed logical and native tensor states disagree")
            discovered.add(name)
        expected_filenames = {self._request_path(name).name for name in discovered}
        if {path.name for path in self._edit_directory.glob("*.npy")} != expected_filenames:
            raise SafetyGateError("resumed logical edit directory contains unknown overlays")

        # A crash after publishing native bytes but before publishing the
        # corresponding logical overlay must not be mistaken for a valid
        # transaction.  Proving each discovered overlay agrees with its native
        # region is necessary but insufficient: an orphan modification could
        # otherwise hide in any undiscovered tensor (or in GGUF metadata).  The
        # current artifact must be byte-identical to the immutable source over
        # the complete complement of the discovered edit regions.
        if self.current_path.stat().st_size != self.source_path.stat().st_size:
            raise SafetyGateError("resumed native artifact size changed")
        excluded = sorted(
            (
                self.mapping.by_logical(name).data_offset,
                self.mapping.by_logical(name).data_offset
                + self.mapping.by_logical(name).n_bytes,
            )
            for name in discovered
        )
        previous_end = 0
        with self.source_path.open("rb") as source_handle, self.current_path.open(
            "rb"
        ) as current_handle:
            for start, end in (*excluded, (self.source_path.stat().st_size, self.source_path.stat().st_size)):
                if start < previous_end or end < start:
                    raise SafetyGateError("resumed edit regions overlap or are invalid")
                remaining = start - previous_end
                source_handle.seek(previous_end)
                current_handle.seek(previous_end)
                while remaining:
                    size = min(8 * 1024 * 1024, remaining)
                    if source_handle.read(size) != current_handle.read(size):
                        raise SafetyGateError(
                            "resumed native artifact has an orphan modification"
                        )
                    remaining -= size
                previous_end = end
        self._edited_names = discovered
        observed_token = sha256_file(self.current_path)
        recorded_names = recorded.get("edited")
        clean = (
            recorded.get("artifact_sha256") == observed_token
            and recorded_names == sorted(discovered)
            and recorded.get("audit_sequence") == self._audit_sequence
        )
        self._state_token = observed_token
        if not clean:
            # A process can die after the native/overlay transaction but just
            # before its small state receipt.  Accept only the fully consistent
            # physical state above and make the recovery itself auditable.
            self._audit_sequence += 1
            self._record_audit(
                {
                    "sequence": self._audit_sequence,
                    "event": "crash_resume_recovery",
                    "artifact_sha256": observed_token,
                    "edited": sorted(discovered),
                    "previous_state_artifact_sha256": recorded.get("artifact_sha256"),
                }
            )
        self._persist_state()

    def save_edit(self, name: str, tensor: Any) -> None:
        """Synchronously reference-requantize and materialize one complete tensor.

        The method intentionally returns no quantization telemetry.  Operator code
        can inspect :meth:`private_audits`; that method must not be placed in the
        editor's Python globals.
        """

        layout = self.mapping.by_logical(name)
        if layout.frozen:
            raise FrozenTensorError(f"save_edit refuses frozen tensor: {name}")
        target = _as_float32_array(tensor, layout.logical_shape)
        original = self.load_original(name)
        if np.array_equal(target, original):
            if name in self._edited_names:
                self.drop_edit(name)
            return None
        is_rescale, scalar = self._is_pure_scalar_rescale(original, target)
        if is_rescale:
            raise ScalarRescaleRejected(
                f"save_edit refuses a pure whole-tensor scalar rescale for {name} "
                f"(least-squares scalar={scalar:.9g}, rtol={self.scalar_rescale_policy.rtol:g}, "
                f"atol={self.scalar_rescale_policy.atol:g})"
            )
        self._assert_source_unchanged()
        before_raw = self._read_region(self.current_path, layout)
        before = self._decode_region(before_raw, layout)
        after_raw = self._pack(target, layout)
        effective = self._decode_region(after_raw, layout)
        request_temporary = self._write_requested_temporary(target)
        request_path = self._request_path(name)
        try:
            if after_raw != before_raw:
                self._atomic_replace_region(layout, after_raw)
            os.replace(request_temporary, request_path)
            self._edited_names.add(name)
            self._state_token = sha256_file(self.current_path)
        except Exception:
            request_temporary.unlink(missing_ok=True)
            # If the native replacement completed but the logical overlay did not,
            # restore the exact previous bytes before surfacing the failure.
            if self._read_region(self.current_path, layout) != before_raw:
                self._atomic_replace_region(layout, before_raw)
                self._state_token = sha256_file(self.current_path)
            raise
        audit = self._audit_for_save(
            layout=layout,
            target=target,
            before_raw=before_raw,
            after_raw=after_raw,
            before=before,
            effective=effective,
        )
        self._record_audit(audit)
        self._persist_state()
        return None

    def drop_edit(self, name: str) -> None:
        """Synchronously restore this tensor's exact immutable native bytes."""

        layout = self.mapping.by_logical(name)
        if name not in self._edited_names:
            return None
        self._assert_source_unchanged(hash_file=True)
        before_raw = self._read_region(self.current_path, layout)
        after_raw = self._read_region(self.source_path, layout)
        before = self._decode_region(before_raw, layout)
        target = self._decode_region(after_raw, layout)
        if before_raw != after_raw:
            self._atomic_replace_region(layout, after_raw)
        self._request_path(name).unlink(missing_ok=True)
        self._edited_names.remove(name)
        self._state_token = sha256_file(self.current_path)
        audit = self._audit_for_save(
            layout=layout,
            target=target,
            before_raw=before_raw,
            after_raw=after_raw,
            before=before,
            effective=target,
            event="drop_edit",
        )
        self._record_audit(audit)
        self._persist_state()
        return None

    def private_audits(self) -> tuple[Mapping[str, Any], ...]:
        """Return operator-only copies of requested/effective integrity evidence."""

        return tuple(dict(item) for item in self._audit_events)

    def save_named_checkpoint(self, name: str) -> Mapping[str, Any]:
        """Save an operator-only, byte-recoverable checkpoint without editor feedback.

        Storing one full 676 MB GGUF per edit would make the required checkpoint
        cadence infeasible.  Checkpoints therefore bind the immutable source plus
        content-addressed exact native tensor regions and logical request overlays.
        Restoration reconstructs a full GGUF and verifies its whole-file SHA-256
        before publishing it.
        """

        if _CHECKPOINT_NAME_RE.fullmatch(name) is None:
            raise GGUFLogicalError("invalid checkpoint name")
        self.commit_pending()
        destination = self._checkpoint_directory / name
        objects = self._checkpoint_directory / "objects"
        objects.mkdir(mode=0o700, exist_ok=True)
        edit_entries: dict[str, dict[str, Any]] = {}
        for logical_name in sorted(self._edited_names):
            layout = self.mapping.by_logical(logical_name)
            logical_bytes = self._request_path(logical_name).read_bytes()
            native_bytes = self._read_region(self.current_path, layout)
            logical_sha256 = hashlib.sha256(logical_bytes).hexdigest()
            native_sha256 = hashlib.sha256(native_bytes).hexdigest()
            logical_object = objects / f"logical-{logical_sha256}.npy"
            native_object = objects / f"native-{native_sha256}.bin"
            for object_path, payload in (
                (logical_object, logical_bytes),
                (native_object, native_bytes),
            ):
                if object_path.exists():
                    if object_path.is_symlink() or object_path.read_bytes() != payload:
                        raise SafetyGateError("checkpoint object-store collision")
                else:
                    descriptor = os.open(
                        object_path,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                        0o600,
                    )
                    with os.fdopen(descriptor, "wb") as handle:
                        handle.write(payload)
                        handle.flush()
                        os.fsync(handle.fileno())
            edit_entries[logical_name] = {
                "logical_sha256": logical_sha256,
                "native_sha256": native_sha256,
                "native_bytes": len(native_bytes),
            }
        manifest = {
            "schema_version": 1,
            "name": name,
            "source_sha256": self.source_sha256,
            "artifact_sha256": self._state_token,
            "storage": "immutable_source_plus_content_addressed_native_regions_v1",
            "edited": edit_entries,
        }
        serialized = json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() or not destination.is_dir():
                raise GGUFLogicalError(f"checkpoint path is unsafe: {name}")
            manifest_path = destination / "manifest.json"
            try:
                existing = manifest_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise GGUFLogicalError(f"checkpoint is incomplete: {name}") from exc
            if existing != serialized:
                raise GGUFLogicalError(f"checkpoint already exists with different state: {name}")
            return {
                "name": name,
                "artifact_sha256": self._state_token,
                "edited": sorted(edit_entries),
            }

        # Publish a complete checkpoint directory in one rename.  A crash can
        # leave only an ignorable dot-prefixed staging directory and/or orphaned
        # content-addressed objects; it can never leave the public checkpoint
        # name referring to a partial manifest.
        staging = Path(
            tempfile.mkdtemp(prefix=f".checkpoint-{name}-", dir=self._checkpoint_directory)
        )
        try:
            manifest_path = staging / "manifest.json"
            descriptor = os.open(
                manifest_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            staging_fd = os.open(staging, os.O_RDONLY)
            try:
                os.fsync(staging_fd)
            finally:
                os.close(staging_fd)
            os.replace(staging, destination)
            checkpoint_fd = os.open(self._checkpoint_directory, os.O_RDONLY)
            try:
                os.fsync(checkpoint_fd)
            finally:
                os.close(checkpoint_fd)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return {
            "name": name,
            "artifact_sha256": self._state_token,
            "edited": sorted(edit_entries),
        }

    def restore_named_checkpoint(self, name: str) -> Mapping[str, Any]:
        """Atomically restore a previously saved operator-only named checkpoint."""

        if _CHECKPOINT_NAME_RE.fullmatch(name) is None:
            raise GGUFLogicalError("invalid checkpoint name")
        directory = self._checkpoint_directory / name
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GGUFLogicalError(f"checkpoint is unreadable: {name}") from exc
        if (
            manifest.get("schema_version") != 1
            or manifest.get("name") != name
            or manifest.get("source_sha256") != self.source_sha256
            or manifest.get("storage")
            != "immutable_source_plus_content_addressed_native_regions_v1"
            or not isinstance(manifest.get("edited"), dict)
        ):
            raise GGUFLogicalError("checkpoint identity is invalid")
        token = manifest.get("artifact_sha256")
        if not isinstance(token, str) or re.fullmatch(r"[0-9a-f]{64}", token) is None:
            raise SafetyGateError("checkpoint artifact hash is invalid")
        edited_mapping: dict[str, dict[str, Any]] = manifest["edited"]
        objects = self._checkpoint_directory / "objects"
        restored_names: set[str] = set()
        logical_sources: dict[str, Path] = {}
        native_sources: dict[str, tuple[Path, LogicalTensorLayout]] = {}
        for logical_name, entry in edited_mapping.items():
            layout = self.mapping.by_logical(logical_name)
            if layout.frozen or not isinstance(entry, dict):
                raise SafetyGateError("checkpoint logical edit manifest is invalid")
            logical_sha256 = entry.get("logical_sha256")
            native_sha256 = entry.get("native_sha256")
            if (
                not isinstance(logical_sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", logical_sha256) is None
                or not isinstance(native_sha256, str)
                or re.fullmatch(r"[0-9a-f]{64}", native_sha256) is None
                or entry.get("native_bytes") != layout.n_bytes
            ):
                raise SafetyGateError("checkpoint object identity is invalid")
            logical_source = objects / f"logical-{logical_sha256}.npy"
            native_source = objects / f"native-{native_sha256}.bin"
            if (
                logical_source.is_symlink()
                or native_source.is_symlink()
                or not logical_source.is_file()
                or not native_source.is_file()
                or hashlib.sha256(logical_source.read_bytes()).hexdigest() != logical_sha256
                or hashlib.sha256(native_source.read_bytes()).hexdigest() != native_sha256
                or native_source.stat().st_size != layout.n_bytes
            ):
                raise SafetyGateError("checkpoint object hash mismatch")
            value = np.load(logical_source, allow_pickle=False)
            _as_float32_array(value, layout.logical_shape)
            logical_sources[logical_name] = logical_source
            native_sources[logical_name] = (native_source, layout)
            restored_names.add(logical_name)
        descriptor, raw_path = tempfile.mkstemp(prefix=".restore-", dir=self.work_directory)
        os.close(descriptor)
        temporary = Path(raw_path)
        try:
            shutil.copyfile(self.source_path, temporary)
            with temporary.open("r+b") as handle:
                for logical_name in sorted(native_sources):
                    native_source, layout = native_sources[logical_name]
                    handle.seek(layout.data_offset)
                    handle.write(native_source.read_bytes())
                handle.flush()
                os.fsync(handle.fileno())
            if sha256_file(temporary) != token:
                raise SafetyGateError("reconstructed checkpoint artifact hash mismatch")
            os.replace(temporary, self.current_path)
        finally:
            temporary.unlink(missing_ok=True)
        for path in self._edit_directory.glob("*.npy"):
            path.unlink()
        for logical_name, source in logical_sources.items():
            target = self._request_path(logical_name)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        self._edited_names = restored_names
        self._state_token = token
        self._audit_sequence += 1
        self._record_audit(
            {
                "sequence": self._audit_sequence,
                "event": "restore_named_checkpoint",
                "checkpoint": name,
                "artifact_sha256": token,
                "edited": sorted(restored_names),
            }
        )
        self._persist_state()
        return {
            "name": name,
            "artifact_sha256": token,
            "edited": sorted(restored_names),
        }


__all__ = [
    "FROZEN_LOGICAL_TENSORS",
    "GGUFLogicalError",
    "FrozenTensorError",
    "LogicalTensorLayout",
    "QWEN25_TENSOR_COUNT",
    "Qwen25GGUFLogicalMapping",
    "Qwen25GGUFLogicalStore",
    "RequestedEffectiveAudit",
    "SCALAR_RESCALE_ATOL",
    "SCALAR_RESCALE_RTOL",
    "ScalarRescalePolicy",
    "ScalarRescaleRejected",
    "expected_qwen25_tensor_manifest",
    "gguf_to_qwen25_logical_name",
    "qwen25_logical_to_gguf_name",
]
