"""GGUF metadata inspection with fail-closed mutation semantics."""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import (
    NativePackedCodec,
    OptionalDependencyError,
    PackedFormatAdapter,
    PackedFormatError,
)


class GGUFInspectionError(PackedFormatError, ValueError):
    """Raised when a file is not a readable GGUF artifact."""


@dataclass(frozen=True, slots=True)
class GGUFFieldMetadata:
    name: str
    types: tuple[str, ...]
    data_items: int
    value_preview: Any | None


@dataclass(frozen=True, slots=True)
class GGUFTensorMetadata:
    name: str
    shape: tuple[int, ...]
    tensor_type: str
    data_offset: int | None
    n_bytes: int | None
    n_elements: int | None


@dataclass(frozen=True, slots=True)
class GGUFInspection:
    path: str
    file_size: int
    version: int
    byte_order: str | None
    alignment: int | None
    data_offset: int | None
    fields: tuple[GGUFFieldMetadata, ...]
    tensors: tuple[GGUFTensorMetadata, ...]

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)

    @property
    def metadata_count(self) -> int:
        return len(self.fields)


def _enum_name(value: Any) -> str:
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return str(value)


def _integer_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _shape_tuple(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if hasattr(value, "tolist"):
        value = value.tolist()
    try:
        return tuple(int(dimension) for dimension in value)
    except (TypeError, ValueError):
        return ()


def _safe_preview(value: Any) -> Any | None:
    """Return a bounded, JSON-friendly scalar/short-list preview."""

    if hasattr(value, "size"):
        try:
            if int(value.size) > 16:
                return f"<{int(value.size)} values>"
        except (TypeError, ValueError):
            return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, bytes):
        if len(value) > 256:
            return f"<{len(value)} bytes>"
        return value.decode("utf-8", errors="replace")
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str) and len(value) > 256:
            return value[:253] + "..."
        return value
    if isinstance(value, (list, tuple)):
        if len(value) > 16:
            return f"<{len(value)} values>"
        return [_safe_preview(item) for item in value]
    return str(value)[:256]


def _field_preview(field: Any) -> Any | None:
    parts = getattr(field, "parts", None)
    data_indices = getattr(field, "data", None)
    if parts is None or data_indices is None:
        contents = getattr(field, "contents", None)
        if callable(contents):
            try:
                return _safe_preview(contents())
            except Exception:  # pragma: no cover - third-party parser variants
                return None
        return None
    try:
        data_count = len(data_indices)
    except TypeError:
        return None
    if data_count > 16:
        return f"<{data_count} data items>"
    try:
        indices = [data_indices[index] for index in range(data_count)]
    except (IndexError, KeyError, TypeError):
        return None
    values: list[Any] = []
    for index in indices:
        try:
            values.append(_safe_preview(parts[int(index)]))
        except (IndexError, TypeError, ValueError):
            return None
    if len(values) == 1:
        return values[0]
    return values


class GGUFAdapter(PackedFormatAdapter):
    """Inspect GGUF with ``gguf-py``; edit only through an injected codec.

    In particular, K-quant blocks are not treated as ordinary byte arrays.
    Actual Q2_K/Q3_K/Q4_K/Q5_K/Q6_K edits remain unsupported until a native
    codec is injected and its no-op roundtrip is bit-identical.
    """

    def __init__(self, native_codec: NativePackedCodec | None = None) -> None:
        super().__init__("gguf", native_codec)

    @staticmethod
    def probe(source: str | os.PathLike[str]) -> int:
        """Validate the fixed GGUF prefix and return its on-disk version."""

        source_path = Path(source)
        if not source_path.is_file():
            raise FileNotFoundError(f"GGUF source does not exist: {source_path}")
        with source_path.open("rb") as handle:
            prefix = handle.read(8)
        if len(prefix) != 8:
            raise GGUFInspectionError("file is too small for a GGUF header")
        if prefix[:4] != b"GGUF":
            raise GGUFInspectionError("invalid GGUF magic")
        version = struct.unpack("<I", prefix[4:])[0]
        if version <= 0:
            raise GGUFInspectionError(f"invalid GGUF version: {version}")
        return version

    @staticmethod
    def _load_reader_class() -> type[Any]:
        try:
            from gguf import GGUFReader
        except ImportError as exc:
            raise OptionalDependencyError(
                "GGUF metadata inspection requires the optional 'gguf' package"
            ) from exc
        return GGUFReader

    def inspect(self, source: str | os.PathLike[str]) -> GGUFInspection:
        source_path = Path(source)
        version = self.probe(source_path)
        reader_class = self._load_reader_class()
        try:
            reader = reader_class(str(source_path), "r")
        except Exception as exc:
            raise GGUFInspectionError(f"gguf parser rejected {source_path}: {exc}") from exc
        try:
            fields: list[GGUFFieldMetadata] = []
            raw_fields = getattr(reader, "fields", {})
            for name, field_value in raw_fields.items():
                raw_types = getattr(field_value, "types", ())
                try:
                    types = tuple(_enum_name(item) for item in raw_types)
                except TypeError:
                    types = (_enum_name(raw_types),) if raw_types else ()
                raw_data = getattr(field_value, "data", ())
                try:
                    data_items = len(raw_data)
                except TypeError:
                    data_items = 0
                fields.append(
                    GGUFFieldMetadata(
                        name=str(name),
                        types=types,
                        data_items=data_items,
                        value_preview=_field_preview(field_value),
                    )
                )

            tensors: list[GGUFTensorMetadata] = []
            for tensor in getattr(reader, "tensors", ()):
                name = getattr(tensor, "name", "")
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                tensors.append(
                    GGUFTensorMetadata(
                        name=str(name),
                        shape=_shape_tuple(getattr(tensor, "shape", ())),
                        tensor_type=_enum_name(getattr(tensor, "tensor_type", "unknown")),
                        data_offset=_integer_or_none(getattr(tensor, "data_offset", None)),
                        n_bytes=_integer_or_none(getattr(tensor, "n_bytes", None)),
                        n_elements=_integer_or_none(getattr(tensor, "n_elements", None)),
                    )
                )

            byte_order_value = getattr(reader, "byte_order", None)
            byte_order = _enum_name(byte_order_value) if byte_order_value is not None else None
            return GGUFInspection(
                path=str(source_path.resolve()),
                file_size=source_path.stat().st_size,
                version=version,
                byte_order=byte_order,
                alignment=_integer_or_none(getattr(reader, "alignment", None)),
                data_offset=_integer_or_none(getattr(reader, "data_offset", None)),
                fields=tuple(sorted(fields, key=lambda field: field.name)),
                tensors=tuple(sorted(tensors, key=lambda tensor: tensor.name)),
            )
        finally:
            close = getattr(reader, "close", None)
            if callable(close):
                close()
