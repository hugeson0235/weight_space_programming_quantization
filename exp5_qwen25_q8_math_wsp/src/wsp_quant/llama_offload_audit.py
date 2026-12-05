"""Fail-closed CUDA offload evidence for the pinned llama.cpp runtime.

``llama_supports_gpu_offload`` proves only that an accelerator backend is
available.  This module captures llama.cpp's native loader diagnostics around
one model construction and reduces them to structured evidence.  Raw native
logs remain in memory only for the duration of parsing and are never returned.
"""

from __future__ import annotations

import ctypes
import math
import re
from collections.abc import Callable, Mapping
from typing import TypeVar


class LlamaOffloadAuditError(RuntimeError):
    """The requested CUDA placement could not be proven from native evidence."""


_ResultT = TypeVar("_ResultT")
_OFFLOADED_RE = re.compile(r"\boffloaded\s+(\d+)/(\d+)\s+layers to GPU\b")
_LAYER_ASSIGNMENT_RE = re.compile(
    r"\bload_tensors:\s+layer\s+(\d+)\s+assigned to device\s+(\S+),"
)
_MODEL_BUFFER_RE = re.compile(
    r"\bload_tensors:\s+(\S+)\s+model buffer size\s*=\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s+MiB\b"
)
_COMPUTE_BUFFER_RE = re.compile(
    r"^[^\n:]+:\s+(\S+)\s+compute buffer size\s*=\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s+MiB\b",
    re.MULTILINE,
)
_PREFERRED_BUFFER_FALLBACK_RE = re.compile(
    r"tensor\s+'([^']+)'\s+\(([^)]+)\)\s+\(and\s+(\d+)\s+others\)\s+"
    r"cannot be used with preferred buffer type\s+(CUDA\S*)\s*,\s*"
    r"using\s+(\S+)\s+instead"
)


def _positive_buffer_total(
    matches: list[tuple[str, str]],
    *,
    expected_device: str,
    label: str,
) -> tuple[int, float]:
    values = [float(size) for device, size in matches if device == expected_device]
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise LlamaOffloadAuditError(
            f"native log did not report a positive {expected_device} {label} buffer"
        )
    return len(values), sum(values)


def parse_llama_cpp_cuda_offload_log(
    native_log: str,
    *,
    expected_model_layers: int = 24,
    expected_device: str = "CUDA0",
) -> Mapping[str, object]:
    """Reduce one pinned llama.cpp initialization log to CUDA-placement evidence.

    llama.cpp counts the output layer in its offload budget, so a conventional
    model with ``N`` repeating layers must report ``N + 1`` fully offloaded
    layers.  The input embedding is intentionally not part of that count.
    """

    if not isinstance(native_log, str):
        raise TypeError("native_log must be text")
    if (
        isinstance(expected_model_layers, bool)
        or not isinstance(expected_model_layers, int)
        or expected_model_layers <= 0
    ):
        raise ValueError("expected_model_layers must be a positive integer")
    if not isinstance(expected_device, str) or not re.fullmatch(r"CUDA\d+", expected_device):
        raise ValueError("expected_device must be a concrete CUDA device such as CUDA0")

    expected_offloaded = expected_model_layers + 1
    offload_matches = [
        (int(offloaded), int(available))
        for offloaded, available in _OFFLOADED_RE.findall(native_log)
    ]
    if offload_matches != [(expected_offloaded, expected_offloaded)]:
        raise LlamaOffloadAuditError(
            "native log did not contain exactly one full "
            f"{expected_offloaded}/{expected_offloaded} GPU-offload record"
        )

    assignments = [
        (int(layer), device)
        for layer, device in _LAYER_ASSIGNMENT_RE.findall(native_log)
    ]
    expected_ids = list(range(expected_offloaded))
    assigned_ids = [layer for layer, _device in assignments]
    if assigned_ids != expected_ids:
        raise LlamaOffloadAuditError(
            "native log did not assign each repeating/output layer exactly once"
        )
    assigned_devices = [device for _layer, device in assignments]
    if any(device != expected_device for device in assigned_devices):
        raise LlamaOffloadAuditError(
            f"native log assigned at least one requested layer outside {expected_device}"
        )

    fallbacks = [
        {
            "representative_tensor": tensor,
            "tensor_type": tensor_type,
            "additional_tensors": int(additional),
            "preferred_buffer": preferred,
            "used_buffer": used,
        }
        for tensor, tensor_type, additional, preferred, used in (
            _PREFERRED_BUFFER_FALLBACK_RE.findall(native_log)
        )
    ]
    device_fallbacks = [
        fallback
        for fallback in fallbacks
        if fallback["preferred_buffer"] == expected_device
    ]
    if device_fallbacks:
        raise LlamaOffloadAuditError(
            "native loader moved at least one tensor away from its preferred CUDA buffer "
            "on the requested device"
        )
    non_device_fallbacks = [
        fallback
        for fallback in fallbacks
        if fallback["preferred_buffer"] != expected_device
    ]

    model_buffer_count, model_buffer_mib = _positive_buffer_total(
        _MODEL_BUFFER_RE.findall(native_log),
        expected_device=expected_device,
        label="model",
    )
    compute_buffer_count, compute_buffer_mib = _positive_buffer_total(
        _COMPUTE_BUFFER_RE.findall(native_log),
        expected_device=expected_device,
        label="compute",
    )

    return {
        "schema_version": 1,
        "evidence_source": "llama_cpp_native_initialization_log",
        "expected_device": expected_device,
        "expected_model_layers": expected_model_layers,
        "expected_offloadable_layers": expected_offloaded,
        "reported_offloaded_layers": offload_matches[0][0],
        "reported_offloadable_layers": offload_matches[0][1],
        "assigned_layer_count": len(assignments),
        "assigned_layer_ids": assigned_ids,
        "assigned_devices": sorted(set(assigned_devices)),
        "preferred_cuda_buffer_fallbacks": 0,
        "non_device_buffer_fallback_count": len(non_device_fallbacks),
        "non_device_buffer_fallbacks": non_device_fallbacks,
        "cuda_model_buffer_count": model_buffer_count,
        "cuda_model_buffer_mib": model_buffer_mib,
        "cuda_compute_buffer_count": compute_buffer_count,
        "cuda_compute_buffer_mib": compute_buffer_mib,
        "raw_native_log_retained": False,
    }


def audit_llama_cpp_cuda_initialization(
    operation: Callable[[], _ResultT],
    *,
    expected_model_layers: int = 24,
    expected_device: str = "CUDA0",
) -> tuple[_ResultT, Mapping[str, object]]:
    """Run one construction operation under a temporary native log callback.

    The previous global callback is restored even when model construction or
    parsing fails.  This function must be used only in an isolated process:
    llama.cpp documents its logger callback as global and not thread-safe.
    """

    if not callable(operation):
        raise TypeError("operation must be callable")
    try:
        from llama_cpp import llama_cpp as native
    except (ImportError, OSError, RuntimeError) as exc:
        raise LlamaOffloadAuditError("llama.cpp native bindings are unavailable") from exc

    required = ("llama_log_callback", "llama_log_get", "llama_log_set")
    if any(not hasattr(native, name) for name in required):
        raise LlamaOffloadAuditError("llama.cpp native log callback API is unavailable")

    chunks: list[str] = []
    callback_failed = False
    previous_callback = native.llama_log_callback()
    previous_user_data = ctypes.c_void_p()
    try:
        native.llama_log_get(
            ctypes.byref(previous_callback),
            ctypes.byref(previous_user_data),
        )
    except Exception as exc:
        raise LlamaOffloadAuditError("could not read the current llama.cpp log callback") from exc

    @native.llama_log_callback
    def capture_callback(
        _level: int,
        text: bytes | None,
        _user_data: ctypes.c_void_p,
    ) -> None:
        nonlocal callback_failed
        try:
            if text:
                chunks.append(text.decode("utf-8", errors="replace"))
        except Exception:
            # Exceptions must never escape a ctypes callback into native code.
            callback_failed = True

    try:
        native.llama_log_set(capture_callback, ctypes.c_void_p())
    except Exception as exc:
        raise LlamaOffloadAuditError("could not install the llama.cpp audit callback") from exc

    operation_error: BaseException | None = None
    try:
        result = operation()
    except BaseException as exc:
        operation_error = exc
        raise
    finally:
        try:
            native.llama_log_set(previous_callback, previous_user_data)
        except Exception as restore_exc:
            if operation_error is not None:
                operation_error.add_note(
                    f"llama.cpp log callback restoration also failed: {restore_exc}"
                )
            else:
                chunks.clear()
                raise LlamaOffloadAuditError(
                    "could not restore the previous llama.cpp log callback"
                ) from restore_exc

    if callback_failed:
        chunks.clear()
        raise LlamaOffloadAuditError("llama.cpp native log capture failed")
    native_log = "".join(chunks)
    chunks.clear()
    try:
        evidence = parse_llama_cpp_cuda_offload_log(
            native_log,
            expected_model_layers=expected_model_layers,
            expected_device=expected_device,
        )
    finally:
        # Python strings cannot be securely wiped, but no raw line is returned,
        # logged, or written to durable storage by this helper.
        native_log = ""
    return result, evidence


__all__ = [
    "LlamaOffloadAuditError",
    "audit_llama_cpp_cuda_initialization",
    "parse_llama_cpp_cuda_offload_log",
]
