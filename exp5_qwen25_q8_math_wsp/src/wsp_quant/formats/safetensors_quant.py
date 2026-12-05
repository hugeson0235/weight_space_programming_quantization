"""Read-only inspection for packed AWQ/GPTQ safetensors artifacts.

Safetensors supplies a tensor container, not a universal quantization codec.
AWQ and GPTQ layouts depend on backend/version details, so these adapters do
not claim generic exact repacking support.  Mutation remains disabled unless a
matching :class:`~wsp_quant.formats.base.NativePackedCodec` is injected and
passes the source-specific no-op gate.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .base import NativePackedCodec, PackedFormatAdapter, PackedFormatError

_DEFAULT_MAX_HEADER_BYTES = 64 * 1024 * 1024
_CONFIG_CANDIDATES = (
    "quantize_config.json",
    "quant_config.json",
    "config.json",
)


class SafetensorsInspectionError(PackedFormatError, ValueError):
    """Raised when a safetensors header or quantization config is invalid."""


@dataclass(frozen=True, slots=True)
class SafetensorsTensorMetadata:
    name: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start


@dataclass(frozen=True, slots=True)
class QuantizationMetadata:
    method: str
    bits: int | None
    group_size: int | None
    zero_point: bool | None
    symmetric: bool | None
    desc_act: bool | None
    version: str | None
    config_source: str | None
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SafetensorsInspection:
    path: str
    file_size: int
    header_size: int
    data_start: int
    tensors: tuple[SafetensorsTensorMetadata, ...]
    container_metadata: Mapping[str, str]
    quantization: QuantizationMetadata

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)


def _as_optional_int(value: Any, key: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise SafetensorsInspectionError(f"{key} must be an integer, not bool")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.strip()
        if normalized.lstrip("-").isdigit():
            return int(normalized)
    raise SafetensorsInspectionError(f"{key} must be an integer")


def _as_optional_bool(value: Any, key: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise SafetensorsInspectionError(f"{key} must be a boolean")
    return value


def _first(config: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in config:
            return config[key]
    return None


def _quantization_section(config: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("quantization_config", "quant_config"):
        section = config.get(key)
        if section is not None:
            if not isinstance(section, Mapping):
                raise SafetensorsInspectionError(f"{key} must be a JSON object")
            return section
    return config


def _read_json_mapping(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SafetensorsInspectionError(
            f"could not read quantization config {path}: {exc}"
        ) from exc
    if not isinstance(value, Mapping):
        raise SafetensorsInspectionError(f"quantization config must be a JSON object: {path}")
    return value


def load_quantization_metadata(
    model_file: str | os.PathLike[str],
    config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    *,
    expected_method: str | None = None,
) -> QuantizationMetadata:
    """Load normalized AWQ/GPTQ grouping metadata without loading tensors."""

    config_source: str | None = None
    if isinstance(config, Mapping):
        root = config
    elif config is not None:
        config_path = Path(config)
        root = _read_json_mapping(config_path)
        config_source = str(config_path.resolve())
    else:
        root = {}
        model_directory = Path(model_file).parent
        for filename in _CONFIG_CANDIDATES:
            candidate = model_directory / filename
            if not candidate.is_file():
                continue
            possible_root = _read_json_mapping(candidate)
            possible_section = _quantization_section(possible_root)
            if (
                _first(
                    possible_section,
                    "quant_method",
                    "quantization_method",
                    "method",
                )
                is not None
            ):
                root = possible_root
                config_source = str(candidate.resolve())
                break
        if not root:
            expected = f" for {expected_method}" if expected_method else ""
            raise SafetensorsInspectionError(
                f"no quantization config{expected} found beside {model_file}"
            )

    section = _quantization_section(root)
    raw_method = _first(
        section,
        "quant_method",
        "quantization_method",
        "method",
    )
    if not isinstance(raw_method, str) or not raw_method.strip():
        raise SafetensorsInspectionError("quantization method is missing")
    method = raw_method.strip().lower()
    if expected_method is not None and method != expected_method.lower():
        raise SafetensorsInspectionError(
            f"expected {expected_method!r} quantization config, found {method!r}"
        )

    raw_version = _first(section, "version", "backend", "checkpoint_format")
    version = str(raw_version) if raw_version is not None else None
    return QuantizationMetadata(
        method=method,
        bits=_as_optional_int(_first(section, "bits", "w_bit", "bit"), "bits"),
        group_size=_as_optional_int(
            _first(section, "group_size", "q_group_size", "groupsize"),
            "group_size",
        ),
        zero_point=_as_optional_bool(
            _first(section, "zero_point", "zero_point_enabled"), "zero_point"
        ),
        symmetric=_as_optional_bool(_first(section, "sym", "symmetric"), "sym"),
        desc_act=_as_optional_bool(_first(section, "desc_act"), "desc_act"),
        version=version,
        config_source=config_source,
        raw=dict(section),
    )


def _read_safetensors_header(path: Path, max_header_bytes: int) -> tuple[int, Mapping[str, Any]]:
    file_size = path.stat().st_size
    if file_size < 8:
        raise SafetensorsInspectionError("file is too small for a safetensors header")
    with path.open("rb") as handle:
        encoded_length = handle.read(8)
        header_size = struct.unpack("<Q", encoded_length)[0]
        if header_size <= 0:
            raise SafetensorsInspectionError("safetensors header must not be empty")
        if header_size > max_header_bytes:
            raise SafetensorsInspectionError(
                f"safetensors header exceeds safety limit: {header_size} bytes"
            )
        if 8 + header_size > file_size:
            raise SafetensorsInspectionError(
                "safetensors header extends beyond the end of the file"
            )
        encoded_header = handle.read(header_size)
    try:
        header = json.loads(encoded_header.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SafetensorsInspectionError("invalid safetensors JSON header") from exc
    if not isinstance(header, Mapping):
        raise SafetensorsInspectionError("safetensors header must be a JSON object")
    return header_size, header


class SafetensorsQuantAdapter(PackedFormatAdapter):
    """Read-only container inspector with opt-in native mutation support."""

    expected_method: str | None = None

    def __init__(
        self,
        format_id: str = "safetensors-quantized",
        native_codec: NativePackedCodec | None = None,
    ) -> None:
        super().__init__(format_id, native_codec)

    def inspect(
        self,
        source: str | os.PathLike[str],
        quant_config: str | os.PathLike[str] | Mapping[str, Any] | None = None,
        *,
        max_header_bytes: int = _DEFAULT_MAX_HEADER_BYTES,
    ) -> SafetensorsInspection:
        source_path = Path(source)
        if not source_path.is_file():
            raise FileNotFoundError(f"safetensors source does not exist: {source_path}")
        if (
            isinstance(max_header_bytes, bool)
            or not isinstance(max_header_bytes, int)
            or max_header_bytes <= 0
        ):
            raise ValueError("max_header_bytes must be a positive integer")
        header_size, header = _read_safetensors_header(source_path, max_header_bytes)
        data_start = 8 + header_size
        file_size = source_path.stat().st_size
        tensor_metadata: list[SafetensorsTensorMetadata] = []
        container_metadata = header.get("__metadata__", {})
        if not isinstance(container_metadata, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in container_metadata.items()
        ):
            raise SafetensorsInspectionError("safetensors __metadata__ must map strings to strings")

        relative_ranges: list[tuple[int, int, str]] = []
        for name, value in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(name, str) or not isinstance(value, Mapping):
                raise SafetensorsInspectionError("invalid tensor header entry")
            dtype = value.get("dtype")
            shape = value.get("shape")
            offsets = value.get("data_offsets")
            if not isinstance(dtype, str):
                raise SafetensorsInspectionError(f"tensor {name!r} has invalid dtype")
            if not isinstance(shape, list) or any(
                isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0
                for dimension in shape
            ):
                raise SafetensorsInspectionError(f"tensor {name!r} has invalid shape")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(
                    isinstance(offset, bool) or not isinstance(offset, int) or offset < 0
                    for offset in offsets
                )
            ):
                raise SafetensorsInspectionError(f"tensor {name!r} has invalid data_offsets")
            relative_start, relative_end = offsets
            if relative_end < relative_start:
                raise SafetensorsInspectionError(f"tensor {name!r} has reversed data_offsets")
            absolute_start = data_start + relative_start
            absolute_end = data_start + relative_end
            if absolute_end > file_size:
                raise SafetensorsInspectionError(f"tensor {name!r} data extends beyond the file")
            relative_ranges.append((relative_start, relative_end, name))
            tensor_metadata.append(
                SafetensorsTensorMetadata(
                    name=name,
                    dtype=dtype,
                    shape=tuple(shape),
                    data_start=absolute_start,
                    data_end=absolute_end,
                )
            )

        previous_end = 0
        for start, end, name in sorted(relative_ranges):
            if start < previous_end and end > start:
                raise SafetensorsInspectionError(f"tensor {name!r} overlaps another tensor payload")
            previous_end = max(previous_end, end)
        quantization = load_quantization_metadata(
            source_path,
            quant_config,
            expected_method=self.expected_method,
        )
        return SafetensorsInspection(
            path=str(source_path.resolve()),
            file_size=file_size,
            header_size=header_size,
            data_start=data_start,
            tensors=tuple(sorted(tensor_metadata, key=lambda tensor: tensor.name)),
            container_metadata=dict(container_metadata),
            quantization=quantization,
        )


class AWQAdapter(SafetensorsQuantAdapter):
    expected_method = "awq"

    def __init__(self, native_codec: NativePackedCodec | None = None) -> None:
        super().__init__("safetensors-awq", native_codec)


class GPTQAdapter(SafetensorsQuantAdapter):
    expected_method = "gptq"

    def __init__(self, native_codec: NativePackedCodec | None = None) -> None:
        super().__init__("safetensors-gptq", native_codec)


# Explicit aliases make the container type clear at call sites.
AWQSafetensorsAdapter = AWQAdapter
GPTQSafetensorsAdapter = GPTQAdapter
