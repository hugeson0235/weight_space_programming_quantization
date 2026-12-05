"""Persistent, OS-confined Python analysis worker for the Experiment 8 reproduction.

The reference repository describes a persistent CPU-only notebook, but does not
publish its implementation.  This module reconstructs that behavioral surface
without trusting Python-level path filtering as the security boundary:

* a fresh ``spawn`` process avoids inheriting parent Python objects and open data;
* Landlock applies a deny-by-default filesystem policy and denies TCP bind/connect;
* libseccomp denies socket creation, process execution, namespace changes, and
  other escape-oriented syscalls;
* a small path mapper provides fail-closed ``/model``, ``/practice``, and ``/work``
  aliases because mount namespaces are unavailable in the execution container.

The trusted adapter is constructed before confinement and injects the exact
experiment globals (for example ``NAMES``, ``load``, and ``save_edit``).  Those
globals are re-injected before every cell so notebook code cannot permanently
replace a harness hook.  Adapter code runs under the same OS restrictions as the
cell after startup.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import ctypes
import errno
import importlib
import io
import json
import math
import multiprocessing as mp
import os
import posixpath
import shutil as _stdlib_shutil
import signal
import site
import sys
import traceback
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType, ModuleType
from typing import Any, Callable, Mapping

MAX_MEMORY_BYTES = 96 * 1024**3
MAX_TIMEOUT_SECONDS = 900.0
MAX_OUTPUT_CHARS = 10_000
MAX_CODE_CHARS = 2_000_000
_SANDBOX_IPC_SCHEMA_VERSION = 1
_SANDBOX_IPC_MAX_DEPTH = 8
_SANDBOX_IPC_MAX_DICT_ITEMS = 64
_SANDBOX_IPC_MAX_LIST_ITEMS = 10_000
_SANDBOX_IPC_MAX_KEY_CHARS = 128
_SANDBOX_IPC_MAX_STRING_CHARS = MAX_CODE_CHARS
_SANDBOX_IPC_MAX_NAME_CHARS = 1_024
_SANDBOX_IPC_MAX_NAMES = 10_000
_SANDBOX_IPC_MAX_ERROR_KIND_CHARS = 256
_SANDBOX_IPC_MAX_ERROR_CHARS = MAX_OUTPUT_CHARS
# ensure_ascii JSON can require twelve bytes for one non-BMP code point.
_SANDBOX_REQUEST_MAX_BYTES = MAX_CODE_CHARS * 12 + 4_096
_SANDBOX_RESPONSE_MAX_BYTES = 2 * 1024 * 1024


class SandboxError(RuntimeError):
    """Base class for sandbox infrastructure failures."""


class SandboxUnavailable(SandboxError):
    """Raised when mandatory OS isolation cannot be installed."""


class SandboxBroken(SandboxError):
    """Raised when the persistent worker has exited or was hard-killed."""


class SandboxPolicyError(ValueError):
    """Raised inside the worker when a cell violates the analysis policy."""


class SandboxCellTimeout(TimeoutError):
    """Raised inside the worker when a cell reaches its wall-clock limit."""


def _bounded_json_int(raw: str) -> int:
    digits = raw[1:] if raw.startswith("-") else raw
    if not digits or len(digits) > 19:
        raise ValueError("sandbox IPC integer is out of bounds")
    value = int(raw)
    if not -(2**63) <= value <= 2**63 - 1:
        raise ValueError("sandbox IPC integer is out of bounds")
    return value


def _bounded_json_float(raw: str) -> float:
    if len(raw) > 64:
        raise ValueError("sandbox IPC float is out of bounds")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("sandbox IPC float must be finite")
    return value


def _reject_json_constant(raw: str) -> None:
    raise ValueError(f"sandbox IPC constant is invalid: {raw}")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("sandbox IPC object contains a duplicate key")
        value[key] = item
    return value


def _validate_json_tree(value: Any, *, depth: int = 0) -> None:
    if depth > _SANDBOX_IPC_MAX_DEPTH:
        raise ValueError("sandbox IPC JSON exceeds its depth bound")
    if value is None or type(value) is bool:
        return
    if type(value) is int:
        if not -(2**63) <= value <= 2**63 - 1:
            raise ValueError("sandbox IPC integer is out of bounds")
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("sandbox IPC float must be finite")
        return
    if type(value) is str:
        if len(value) > _SANDBOX_IPC_MAX_STRING_CHARS:
            raise ValueError("sandbox IPC string exceeds its character bound")
        return
    if type(value) is list:
        if len(value) > _SANDBOX_IPC_MAX_LIST_ITEMS:
            raise ValueError("sandbox IPC list exceeds its item bound")
        for item in value:
            _validate_json_tree(item, depth=depth + 1)
        return
    if type(value) is dict:
        if len(value) > _SANDBOX_IPC_MAX_DICT_ITEMS:
            raise ValueError("sandbox IPC object exceeds its item bound")
        for key, item in value.items():
            if type(key) is not str or len(key) > _SANDBOX_IPC_MAX_KEY_CHARS:
                raise ValueError("sandbox IPC object key is invalid")
            _validate_json_tree(item, depth=depth + 1)
        return
    raise ValueError("sandbox IPC JSON contains a non-JSON value")


def _validate_sandbox_request(message: Any) -> None:
    if type(message) is not dict or type(message.get("op")) is not str:
        raise ValueError("sandbox IPC request is invalid")
    operation = message["op"]
    if operation == "execute":
        if set(message) != {"op", "code"}:
            raise ValueError("sandbox execute request fields are invalid")
        code = message.get("code")
        if type(code) is not str or len(code) > MAX_CODE_CHARS:
            raise ValueError("sandbox execute code exceeds its bound")
    elif operation in {"variable_names", "close"}:
        if set(message) != {"op"}:
            raise ValueError("sandbox control request fields are invalid")
    else:
        raise ValueError("sandbox IPC request operation is invalid")


def _valid_bounded_string(value: Any, limit: int) -> bool:
    return type(value) is str and len(value) <= limit


def _validate_sandbox_attestation(value: Any) -> None:
    expected = {
        "schema_version",
        "process_start_method",
        "isolation",
        "landlock_abi",
        "landlock_tcp_restriction",
        "seccomp_denied_syscalls",
        "filesystem_aliases",
        "literal_mount_namespace",
        "private_writable_roots",
        "rlimit_as",
        "timeout_seconds",
        "output_limit_chars",
        "cuda_visible_devices",
        "nvidia_visible_devices",
        "torch_grad_enabled",
    }
    if type(value) is not dict or set(value) != expected:
        raise ValueError("sandbox ready attestation fields are invalid")
    if (
        value["schema_version"] != 1
        or value["process_start_method"] != "spawn"
        or not _valid_bounded_string(value["isolation"], 256)
        or type(value["landlock_abi"]) is not int
        or value["landlock_abi"] < 0
        or type(value["landlock_tcp_restriction"]) is not bool
        or type(value["seccomp_denied_syscalls"]) is not int
        or value["seccomp_denied_syscalls"] <= 0
        or value["filesystem_aliases"]
        != {"/model": "read-only", "/practice": "read-only", "/work": "read-write"}
        or type(value["literal_mount_namespace"]) is not bool
        or type(value["private_writable_roots"]) is not int
        or value["private_writable_roots"] < 0
        or type(value["rlimit_as"]) is not list
        or len(value["rlimit_as"]) != 2
        or any(type(item) is not int or item <= 0 for item in value["rlimit_as"])
        or type(value["timeout_seconds"]) not in {int, float}
        or type(value["timeout_seconds"]) is bool
        or not math.isfinite(float(value["timeout_seconds"]))
        or not 0 < float(value["timeout_seconds"]) <= MAX_TIMEOUT_SECONDS
        or type(value["output_limit_chars"]) is not int
        or not 0 < value["output_limit_chars"] <= MAX_OUTPUT_CHARS
        or type(value["torch_grad_enabled"]) is not bool
    ):
        raise ValueError("sandbox ready attestation values are invalid")
    for key in ("cuda_visible_devices", "nvidia_visible_devices"):
        item = value[key]
        if item is not None and not _valid_bounded_string(item, 1_024):
            raise ValueError("sandbox ready environment value is invalid")


def _validate_sandbox_response(message: Any) -> None:
    if type(message) is not dict or type(message.get("kind")) is not str:
        raise ValueError("sandbox IPC response is invalid")
    kind = message["kind"]
    if kind == "ready":
        if set(message) != {"kind", "attestation"}:
            raise ValueError("sandbox ready response fields are invalid")
        _validate_sandbox_attestation(message.get("attestation"))
        return
    if kind == "startup_error":
        if (
            set(message) != {"kind", "error_kind", "error_message"}
            or not _valid_bounded_string(
                message.get("error_kind"), _SANDBOX_IPC_MAX_ERROR_KIND_CHARS
            )
            or not _valid_bounded_string(
                message.get("error_message"), _SANDBOX_IPC_MAX_ERROR_CHARS
            )
        ):
            raise ValueError("sandbox startup-error response is invalid")
        return
    if kind == "variable_names":
        names = message.get("names")
        if (
            set(message) != {"kind", "names"}
            or type(names) is not list
            or len(names) > _SANDBOX_IPC_MAX_NAMES
            or any(
                not _valid_bounded_string(name, _SANDBOX_IPC_MAX_NAME_CHARS)
                or not name.isidentifier()
                for name in names
            )
            or names != sorted(set(names))
        ):
            raise ValueError("sandbox variable-name response is invalid")
        return
    if kind != "execution":
        raise ValueError("sandbox IPC response kind is invalid")
    expected = {
        "kind",
        "ok",
        "output",
        "truncated",
        "execution_count",
        "error_kind",
        "error_message",
        "timed_out",
    }
    if (
        set(message) != expected
        or type(message.get("ok")) is not bool
        or not _valid_bounded_string(message.get("output"), MAX_OUTPUT_CHARS)
        or type(message.get("truncated")) is not bool
        or type(message.get("execution_count")) is not int
        or not 1 <= message["execution_count"] <= 1_000_000
        or (
            message.get("error_kind") is not None
            and not _valid_bounded_string(
                message["error_kind"], _SANDBOX_IPC_MAX_ERROR_KIND_CHARS
            )
        )
        or (
            message.get("error_message") is not None
            and not _valid_bounded_string(
                message["error_message"], _SANDBOX_IPC_MAX_ERROR_CHARS
            )
        )
        or type(message.get("timed_out")) is not bool
        or (
            message["ok"]
            and (
                message["error_kind"] is not None
                or message["error_message"] is not None
                or message["timed_out"]
            )
        )
        or (
            not message["ok"]
            and (
                type(message["error_kind"]) is not str
                or type(message["error_message"]) is not str
            )
        )
    ):
        raise ValueError("sandbox execution response is invalid")


def _canonical_sandbox_message(message: dict[str, Any]) -> bytes:
    return json.dumps(
        message,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _pack_sandbox_message(
    message: Any,
    *,
    maximum_bytes: int,
    validator: Callable[[Any], None],
) -> bytes:
    try:
        validator(message)
        envelope = {
            "payload": message,
            "schema_version": _SANDBOX_IPC_SCHEMA_VERSION,
        }
        _validate_json_tree(envelope)
        frame = _canonical_sandbox_message(envelope)
        if len(frame) > maximum_bytes:
            raise ValueError("sandbox IPC frame exceeds its byte bound")
        return frame
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise SandboxBroken("sandbox IPC message is invalid") from exc


def _unpack_sandbox_message(
    frame: bytes,
    *,
    maximum_bytes: int,
    validator: Callable[[Any], None],
) -> dict[str, Any]:
    try:
        if type(frame) is not bytes or not frame or len(frame) > maximum_bytes:
            raise ValueError("sandbox IPC frame is empty or oversized")
        value = json.loads(
            frame.decode("ascii"),
            object_pairs_hook=_unique_json_object,
            parse_int=_bounded_json_int,
            parse_float=_bounded_json_float,
            parse_constant=_reject_json_constant,
        )
        _validate_json_tree(value)
        if (
            type(value) is not dict
            or set(value) != {"payload", "schema_version"}
            or value.get("schema_version") != _SANDBOX_IPC_SCHEMA_VERSION
            or _canonical_sandbox_message(value) != frame
        ):
            raise ValueError("sandbox IPC envelope is invalid or noncanonical")
        message = value["payload"]
        validator(message)
        assert type(message) is dict
        return message
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        RecursionError,
        OverflowError,
    ) as exc:
        raise SandboxBroken("sandbox IPC frame is malformed") from exc


def _encode_sandbox_request(message: Mapping[str, Any]) -> bytes:
    return _pack_sandbox_message(
        dict(message),
        maximum_bytes=_SANDBOX_REQUEST_MAX_BYTES,
        validator=_validate_sandbox_request,
    )


def _decode_sandbox_request(frame: bytes) -> dict[str, Any]:
    return _unpack_sandbox_message(
        frame,
        maximum_bytes=_SANDBOX_REQUEST_MAX_BYTES,
        validator=_validate_sandbox_request,
    )


def _encode_sandbox_response(message: Mapping[str, Any]) -> bytes:
    return _pack_sandbox_message(
        dict(message),
        maximum_bytes=_SANDBOX_RESPONSE_MAX_BYTES,
        validator=_validate_sandbox_response,
    )


def _decode_sandbox_response(frame: bytes) -> dict[str, Any]:
    return _unpack_sandbox_message(
        frame,
        maximum_bytes=_SANDBOX_RESPONSE_MAX_BYTES,
        validator=_validate_sandbox_response,
    )


def _send_sandbox_request(connection: Any, message: Mapping[str, Any]) -> None:
    connection.send_bytes(_encode_sandbox_request(message))


def _receive_sandbox_request(connection: Any) -> dict[str, Any]:
    try:
        frame = connection.recv_bytes(_SANDBOX_REQUEST_MAX_BYTES)
    except (EOFError, OSError) as exc:
        raise SandboxBroken("sandbox IPC request is truncated or oversized") from exc
    return _decode_sandbox_request(frame)


def _send_sandbox_response(connection: Any, message: Mapping[str, Any]) -> None:
    connection.send_bytes(_encode_sandbox_response(message))


def _receive_sandbox_response(connection: Any) -> dict[str, Any]:
    try:
        frame = connection.recv_bytes(_SANDBOX_RESPONSE_MAX_BYTES)
    except (EOFError, OSError) as exc:
        raise SandboxBroken("sandbox IPC response is truncated or oversized") from exc
    return _decode_sandbox_response(frame)


_CAPABILITY_DENIED_NAMES = frozenset(
    {
        "autograd",
        "backward",
        "builtins",
        "classes",
        "cloudpickle",
        "compile",
        "compiler",
        "ctypes",
        "ctypeslib",
        "cuda",
        "dill",
        "distributed",
        "enable_grad",
        "eval",
        "export",
        "grad",
        "hub",
        "importlib",
        "inspect",
        "jit",
        "joblib",
        "lambdify",
        "library",
        "mps",
        "multiprocessing",
        "onnx",
        "ops",
        "optim",
        "optimizer",
        "os",
        "package",
        "parse_expr",
        "pickle",
        "pythonapi",
        "read_pickle",
        "serialization",
        "set_default_device",
        "set_grad_enabled",
        "socket",
        "subprocess",
        "sympify",
        "sys",
        "to_pickle",
        "xpu",
    }
)


class _GuardedTorchFactory:
    """Call a tensor factory while enforcing CPU-only, no-gradient creation.

    This is an object rather than a closure so an editor cannot inspect a
    Python function's globals to recover the backing ``torch`` module.
    """

    __slots__ = ("_name", "_target")

    def __init__(self, name: str, target: Callable[..., Any]) -> None:
        self._name = name
        self._target = target

    @property
    def __name__(self) -> str:
        return self._name

    def __call__(self, *arguments: Any, **keywords: Any) -> Any:
        if bool(keywords.get("requires_grad", False)):
            raise SandboxPolicyError("requires_grad must remain false")
        device = keywords.get("device")
        if device is not None and any(
            accelerator in str(device).lower() for accelerator in ("cuda", "mps", "xpu")
        ):
            raise SandboxPolicyError("accelerator devices are forbidden")
        return self._target(*arguments, **keywords)


class _SafeNumpyLoad:
    """Disable NumPy's pickle loader while preserving ordinary array loading."""

    __slots__ = ("_target",)

    def __init__(self, target: Callable[..., Any]) -> None:
        self._target = target

    @property
    def __name__(self) -> str:
        return "load"

    def __call__(self, *arguments: Any, **keywords: Any) -> Any:
        if bool(keywords.get("allow_pickle", False)):
            raise SandboxPolicyError("NumPy pickle loading is forbidden")
        keywords["allow_pickle"] = False
        return self._target(*arguments, **keywords)


class _CapabilityModule(ModuleType):
    """A module-shaped, recursively filtered scientific capability.

    Scientific Python packages commonly retain convenience references to
    ``os``, ``inspect`` or ``ctypes`` in public namespaces.  A top-level proxy
    alone is therefore insufficient: every module-valued attribute must map to
    another explicitly registered facade.  All other modules fail closed.
    """

    def __init__(
        self,
        public_name: str,
        backing: ModuleType,
        registry: dict[int, _CapabilityModule],
        *,
        allowed_names: frozenset[str] | None = None,
    ) -> None:
        super().__init__(public_name, getattr(backing, "__doc__", None))
        self._backing = backing
        self._registry = registry
        self._allowed_names = allowed_names
        self._cache: dict[str, Any] = {}

    def __dir__(self) -> list[str]:
        names = (
            self._allowed_names
            if self._allowed_names is not None
            else frozenset(name for name in dir(self._backing) if not name.startswith("_"))
        )
        return sorted(name for name in names if name not in _CAPABILITY_DENIED_NAMES)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise SandboxPolicyError("private module introspection is forbidden")
        if name in _CAPABILITY_DENIED_NAMES or "pickle" in name.lower():
            raise SandboxPolicyError(f"unsafe module capability is forbidden: {name}")
        if self.__name__ == "torch" and name == "load":
            raise SandboxPolicyError("unsafe module capability is forbidden: load")
        if self._allowed_names is not None and name not in self._allowed_names:
            raise SandboxPolicyError(f"module capability is unavailable: {self.__name__}.{name}")
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        value = getattr(self._backing, name)
        if isinstance(value, ModuleType):
            facade = self._registry.get(id(value))
            if facade is None:
                raise SandboxPolicyError(
                    f"unregistered nested module is forbidden: {self.__name__}.{name}"
                )
            value = facade
        elif self.__name__ == "numpy" and name == "load":
            value = _SafeNumpyLoad(value)
        elif self.__name__ == "torch" and name in _TORCH_FACTORY_NAMES:
            value = _GuardedTorchFactory(name, value)
        self._cache[name] = value
        return value


_TORCH_FACTORY_NAMES = frozenset(
    {
        "arange",
        "as_tensor",
        "empty",
        "empty_like",
        "eye",
        "frombuffer",
        "full",
        "full_like",
        "linspace",
        "logspace",
        "ones",
        "ones_like",
        "rand",
        "rand_like",
        "randint",
        "randn",
        "randn_like",
        "sparse_coo_tensor",
        "tensor",
        "zeros",
        "zeros_like",
    }
)


@dataclass(frozen=True)
class SandboxConfig:
    """Static limits and the three experiment-visible filesystem roots."""

    model_root: Path
    practice_root: Path
    work_root: Path
    timeout_seconds: float = MAX_TIMEOUT_SECONDS
    memory_limit_bytes: int = MAX_MEMORY_BYTES
    output_limit_chars: int = MAX_OUTPUT_CHARS
    startup_timeout_seconds: float = 90.0
    runtime_read_roots: tuple[Path, ...] = field(default_factory=tuple)
    # Harness-only state needed by trusted hooks.  These roots are writable in
    # Landlock but are deliberately absent from the editor's path mapper.
    private_write_roots: tuple[Path, ...] = field(default_factory=tuple)

    def normalized(self) -> SandboxConfig:
        model = _existing_directory(self.model_root, "model_root")
        practice = _existing_directory(self.practice_root, "practice_root")
        work = _existing_directory(self.work_root, "work_root")
        roots = (model, practice, work)
        if len(set(roots)) != len(roots):
            raise ValueError("model_root, practice_root, and work_root must be distinct")
        for index, left in enumerate(roots):
            for right in roots[index + 1 :]:
                if _is_within(left, right) or _is_within(right, left):
                    raise ValueError("sandbox data roots may not contain one another")
        timeout = float(self.timeout_seconds)
        if not 0 < timeout <= MAX_TIMEOUT_SECONDS:
            raise ValueError(f"timeout_seconds must be in (0, {MAX_TIMEOUT_SECONDS}]")
        memory = int(self.memory_limit_bytes)
        if not 0 < memory <= MAX_MEMORY_BYTES:
            raise ValueError(f"memory_limit_bytes must be in (0, {MAX_MEMORY_BYTES}]")
        output = int(self.output_limit_chars)
        if not 0 < output <= MAX_OUTPUT_CHARS:
            raise ValueError(f"output_limit_chars must be in (0, {MAX_OUTPUT_CHARS}]")
        startup = float(self.startup_timeout_seconds)
        if startup <= 0:
            raise ValueError("startup_timeout_seconds must be positive")
        runtime = tuple(
            _existing_directory(path, "runtime_read_roots") for path in self.runtime_read_roots
        )
        private = tuple(
            _existing_directory(path, "private_write_roots") for path in self.private_write_roots
        )
        for root in runtime:
            if _is_within(model, root) or _is_within(practice, root) or _is_within(work, root):
                raise ValueError("runtime_read_roots may not contain experiment data roots")
        for root in private:
            if any(
                _is_within(candidate, root) or _is_within(root, candidate)
                for candidate in (*roots, *runtime)
            ):
                raise ValueError("private_write_roots must be disjoint from visible/runtime roots")
        return SandboxConfig(
            model_root=model,
            practice_root=practice,
            work_root=work,
            timeout_seconds=timeout,
            memory_limit_bytes=memory,
            output_limit_chars=output,
            startup_timeout_seconds=startup,
            runtime_read_roots=runtime,
            private_write_roots=private,
        )


@dataclass(frozen=True)
class HookFactorySpec:
    """Spawn-safe description of a trusted adapter hook factory.

    ``module`` is imported and ``attribute`` is resolved as a dotted attribute.
    Calling it with ``kwargs`` must return a mapping of global names to objects.
    A factory is preferred over passing live hooks because it does not serialize
    parent state into the new worker.
    """

    module: str
    attribute: str
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.module or not all(part.isidentifier() for part in self.module.split(".")):
            raise ValueError("Hook factory module must be a dotted Python name")
        if not self.attribute or not all(part.isidentifier() for part in self.attribute.split(".")):
            raise ValueError("Hook factory attribute must be a dotted Python name")


@dataclass(frozen=True)
class SandboxExecution:
    """Result of one persistent notebook cell."""

    ok: bool
    output: str
    truncated: bool
    execution_count: int
    error_kind: str | None = None
    error_message: str | None = None
    timed_out: bool = False


class _BoundedTextBuffer(io.TextIOBase):
    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._parts: list[str] = []
        self._size = 0
        self.truncated = False

    def writable(self) -> bool:
        return True

    def write(self, value: str) -> int:
        original = str(value)
        # Match the p10c transcript surface: notebook output is ASCII and each
        # non-ASCII code point is rendered as ``?`` before truncation.
        text = original.encode("ascii", "replace").decode("ascii")
        remaining = self._limit - self._size
        if remaining > 0:
            kept = text[:remaining]
            self._parts.append(kept)
            self._size += len(kept)
        if len(text) > max(remaining, 0):
            self.truncated = True
        return len(original)

    def flush(self) -> None:
        return None

    def getvalue(self) -> str:
        return "".join(self._parts)


def _existing_directory(value: os.PathLike[str] | str, label: str) -> Path:
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"{label} must be an existing directory: {path}")
    return path


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


class _VirtualFilesystem:
    """Map public aliases to Landlock-confined real roots."""

    def __init__(
        self,
        *,
        model_root: Path,
        practice_root: Path,
        work_root: Path,
        runtime_read_roots: tuple[Path, ...],
    ) -> None:
        self._model = model_root
        self._practice = practice_root
        self._work = work_root
        self._runtime = runtime_read_roots
        self._real_open = builtins.open

    @staticmethod
    def _write_mode(mode: str) -> bool:
        return any(character in mode for character in "wax+")

    def _under(self, candidate: Path, root: Path) -> bool:
        return candidate == root or _is_within(candidate, root)

    def resolve(self, raw_path: os.PathLike[str] | str, *, write: bool) -> Path:
        if isinstance(raw_path, int):
            raise PermissionError("opening inherited file descriptors is forbidden")
        text = os.fspath(raw_path)
        if isinstance(text, bytes):
            text = os.fsdecode(text)
        public = Path(text)
        if public.is_absolute():
            parts = public.parts
            alias = parts[1] if len(parts) > 1 else ""
            suffix = parts[2:]
            if alias == "model":
                base = self._model
                writable = False
            elif alias == "practice":
                base = self._practice
                writable = False
            elif alias == "work":
                base = self._work
                writable = True
            else:
                direct = public.resolve(strict=False)
                if self._under(direct, self._model):
                    base, suffix, writable = self._model, (), False
                    candidate = direct
                elif self._under(direct, self._practice):
                    base, suffix, writable = self._practice, (), False
                    candidate = direct
                elif self._under(direct, self._work):
                    base, suffix, writable = self._work, (), True
                    candidate = direct
                elif any(self._under(direct, root) for root in self._runtime):
                    base, suffix, writable = direct, (), False
                    candidate = direct
                elif direct in (Path("/dev/null"), Path("/dev/urandom"), Path("/dev/random")):
                    base, suffix, writable = direct, (), direct == Path("/dev/null")
                    candidate = direct
                else:
                    raise PermissionError("path is outside /model, /practice, and /work")
                if write and not writable:
                    raise PermissionError("path is read-only in the analysis sandbox")
                return candidate
            candidate = base.joinpath(*suffix).resolve(strict=False)
        else:
            base = self._work
            writable = True
            candidate = base.joinpath(public).resolve(strict=False)
        if not self._under(candidate, base):
            raise PermissionError("path traversal escaped its sandbox root")
        if write and not writable:
            raise PermissionError("path is read-only in the analysis sandbox")
        return candidate

    def open(
        self,
        file: os.PathLike[str] | str,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
        closefd: bool = True,
        opener: Callable[..., int] | None = None,
    ) -> Any:
        if opener is not None:
            raise PermissionError("custom openers are forbidden in the analysis sandbox")
        if not isinstance(mode, str) or not mode:
            raise ValueError("mode must be a non-empty string")
        target = self.resolve(file, write=self._write_mode(mode))
        return self._real_open(
            target,
            mode,
            buffering=buffering,
            encoding=encoding,
            errors=errors,
            newline=newline,
            closefd=closefd,
        )

    def public(self, raw_path: os.PathLike[str] | str) -> str:
        """Return the stable experiment-visible alias for a confined real path."""

        path = Path(os.fspath(raw_path)).resolve(strict=False)
        for alias, root in (
            ("model", self._model),
            ("practice", self._practice),
            ("work", self._work),
        ):
            if self._under(path, root):
                relative = path.relative_to(root)
                suffix = relative.as_posix()
                return f"/{alias}" + (f"/{suffix}" if suffix != "." else "")
        if any(self._under(path, root) for root in self._runtime):
            return str(path)
        raise PermissionError("path is outside /model, /practice, and /work")


class _VirtualDirEntry:
    """Small editor-facing counterpart of :class:`os.DirEntry`."""

    def __init__(self, entry: os.DirEntry[str], public_parent: str) -> None:
        self._entry = entry
        self.name = entry.name
        self.path = posixpath.join(public_parent, entry.name)

    def __fspath__(self) -> str:
        return self.path

    def inode(self) -> int:
        return self._entry.inode()

    def is_dir(self, *, follow_symlinks: bool = True) -> bool:
        return self._entry.is_dir(follow_symlinks=follow_symlinks)

    def is_file(self, *, follow_symlinks: bool = True) -> bool:
        return self._entry.is_file(follow_symlinks=follow_symlinks)

    def is_symlink(self) -> bool:
        return self._entry.is_symlink()

    def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
        return self._entry.stat(follow_symlinks=follow_symlinks)


def _make_editor_module_overrides(
    virtual: _VirtualFilesystem,
) -> tuple[dict[str, ModuleType], type[Any]]:
    """Build standard-library facades with the p10c filesystem semantics.

    The reference editor used ordinary ``os``, ``pathlib`` and ``shutil`` calls
    against literal ``/model``, ``/practice`` and ``/work`` mount points.  This
    host cannot create a mount namespace, so editor imports receive narrow
    facades which translate those aliases before invoking the real standard
    library.  Landlock remains the security boundary if a facade is bypassed.
    """

    def read_path(value: os.PathLike[str] | str) -> str:
        return str(virtual.resolve(value, write=False))

    def write_path(value: os.PathLike[str] | str) -> str:
        return str(virtual.resolve(value, write=True))

    def public_absolute(value: os.PathLike[str] | str) -> str:
        text = os.fsdecode(os.fspath(value))
        if not text.startswith("/"):
            text = posixpath.join("/work", text)
        return posixpath.normpath(text)

    def visible_names(names: Any) -> list[str]:
        # ``.tmp`` is controller infrastructure, not part of the reference
        # editor's visible persistent /work directory.
        return [name for name in names if name != ".tmp"]

    path_module = ModuleType("os.path")
    for name in (
        "basename",
        "commonpath",
        "commonprefix",
        "dirname",
        "isabs",
        "join",
        "normcase",
        "normpath",
        "relpath",
        "split",
        "splitdrive",
        "splitext",
    ):
        setattr(path_module, name, getattr(posixpath, name))
    path_module.sep = "/"
    path_module.pathsep = ":"
    path_module.curdir = "."
    path_module.pardir = ".."
    path_module.extsep = "."
    path_module.devnull = "/dev/null"
    path_module.abspath = public_absolute
    path_module.realpath = lambda value, *, strict=False: virtual.public(
        virtual.resolve(value, write=False)
    )
    path_module.expanduser = lambda value: (
        posixpath.join("/work", os.fsdecode(os.fspath(value))[2:])
        if os.fsdecode(os.fspath(value)).startswith("~/")
        else "/work"
        if os.fsdecode(os.fspath(value)) == "~"
        else os.fsdecode(os.fspath(value))
    )
    path_module.expandvars = lambda value: os.fsdecode(os.fspath(value))
    path_module.exists = lambda value: Path(read_path(value)).exists()
    path_module.lexists = lambda value: os.path.lexists(read_path(value))
    path_module.isfile = lambda value: Path(read_path(value)).is_file()
    path_module.isdir = lambda value: Path(read_path(value)).is_dir()
    path_module.islink = lambda value: Path(read_path(value)).is_symlink()
    path_module.getsize = lambda value: Path(read_path(value)).stat().st_size
    path_module.getmtime = lambda value: Path(read_path(value)).stat().st_mtime
    path_module.getatime = lambda value: Path(read_path(value)).stat().st_atime
    path_module.getctime = lambda value: Path(read_path(value)).stat().st_ctime
    path_module.samefile = lambda left, right: os.path.samefile(read_path(left), read_path(right))

    environment = dict(os.environ)
    os_module = ModuleType("os")
    os_module.path = path_module
    os_module.PathLike = os.PathLike
    os_module.curdir = "."
    os_module.pardir = ".."
    os_module.sep = "/"
    os_module.altsep = None
    os_module.extsep = "."
    os_module.pathsep = ":"
    os_module.linesep = "\n"
    os_module.devnull = "/dev/null"
    os_module.name = "posix"
    os_module.environ = environment
    os_module.fspath = os.fspath
    os_module.fsencode = os.fsencode
    os_module.fsdecode = os.fsdecode
    os_module.getenv = lambda key, default=None: environment.get(key, default)
    os_module.getcwd = lambda: "/work"
    os_module.getpid = os.getpid
    os_module.cpu_count = os.cpu_count
    os_module.urandom = os.urandom
    os_module.stat = lambda value, *, dir_fd=None, follow_symlinks=True: os.stat(
        read_path(value), dir_fd=dir_fd, follow_symlinks=follow_symlinks
    )
    os_module.lstat = lambda value, *, dir_fd=None: os.lstat(read_path(value), dir_fd=dir_fd)
    os_module.listdir = lambda value=".": visible_names(os.listdir(read_path(value)))

    def scandir(value: os.PathLike[str] | str = ".") -> Any:
        public_parent = public_absolute(value)
        real_context = os.scandir(read_path(value))

        class _ScandirContext:
            def __enter__(self) -> _ScandirContext:
                real_context.__enter__()
                return self

            def __exit__(self, *arguments: Any) -> Any:
                return real_context.__exit__(*arguments)

            def __iter__(self) -> _ScandirContext:
                return self

            def __next__(self) -> _VirtualDirEntry:
                while True:
                    entry = next(real_context)
                    if entry.name != ".tmp":
                        return _VirtualDirEntry(entry, public_parent)

            def close(self) -> None:
                real_context.close()

        return _ScandirContext()

    os_module.scandir = scandir

    def walk(
        top: os.PathLike[str] | str,
        topdown: bool = True,
        onerror: Callable[[OSError], Any] | None = None,
        followlinks: bool = False,
    ) -> Any:
        real_top = read_path(top)
        for root, directories, files in os.walk(
            real_top,
            topdown=topdown,
            onerror=onerror,
            followlinks=followlinks,
        ):
            directories[:] = visible_names(directories)
            files[:] = visible_names(files)
            yield virtual.public(root), directories, files

    os_module.walk = walk
    os_module.makedirs = lambda value, mode=0o777, exist_ok=False: os.makedirs(
        write_path(value), mode=mode, exist_ok=exist_ok
    )
    os_module.mkdir = lambda value, mode=0o777, *, dir_fd=None: os.mkdir(
        write_path(value), mode=mode, dir_fd=dir_fd
    )
    os_module.remove = lambda value, *, dir_fd=None: os.remove(
        write_path(value), dir_fd=dir_fd
    )
    os_module.unlink = lambda value, *, dir_fd=None: os.unlink(
        write_path(value), dir_fd=dir_fd
    )
    os_module.rmdir = lambda value, *, dir_fd=None: os.rmdir(
        write_path(value), dir_fd=dir_fd
    )
    os_module.removedirs = lambda value: os.removedirs(write_path(value))
    os_module.rename = lambda source, destination: os.rename(
        write_path(source), write_path(destination)
    )
    os_module.replace = lambda source, destination: os.replace(
        write_path(source), write_path(destination)
    )
    os_module.chmod = lambda value, mode, *, dir_fd=None, follow_symlinks=True: os.chmod(
        write_path(value), mode, dir_fd=dir_fd, follow_symlinks=follow_symlinks
    )
    os_module.utime = lambda value, times=None, *, ns=None, dir_fd=None, follow_symlinks=True: os.utime(
        write_path(value),
        times=times,
        ns=ns,
        dir_fd=dir_fd,
        follow_symlinks=follow_symlinks,
    )

    class EditorPath:
        """A pathlib-compatible path whose displayed value stays virtual."""

        __slots__ = ("_path",)

        def __init__(self, *parts: Any) -> None:
            if not parts:
                self._path = PurePosixPath(".")
                return
            converted = [os.fspath(part) for part in parts]
            self._path = PurePosixPath(*converted)

        def __fspath__(self) -> str:
            return str(self._path)

        def __str__(self) -> str:
            return str(self._path)

        def __repr__(self) -> str:
            return f"PosixPath({str(self._path)!r})"

        def __hash__(self) -> int:
            return hash(self._path)

        def __eq__(self, other: object) -> bool:
            try:
                return self._path == PurePosixPath(os.fspath(other))  # type: ignore[arg-type]
            except TypeError:
                return False

        def __lt__(self, other: Any) -> bool:
            return str(self._path) < os.fsdecode(os.fspath(other))

        def __truediv__(self, key: Any) -> EditorPath:
            return EditorPath(self._path / os.fspath(key))

        def __rtruediv__(self, key: Any) -> EditorPath:
            return EditorPath(os.fspath(key), self._path)

        @property
        def name(self) -> str:
            return self._path.name

        @property
        def stem(self) -> str:
            return self._path.stem

        @property
        def suffix(self) -> str:
            return self._path.suffix

        @property
        def suffixes(self) -> list[str]:
            return self._path.suffixes

        @property
        def parent(self) -> EditorPath:
            return EditorPath(self._path.parent)

        @property
        def parents(self) -> tuple[EditorPath, ...]:
            return tuple(EditorPath(parent) for parent in self._path.parents)

        @property
        def parts(self) -> tuple[str, ...]:
            return self._path.parts

        def as_posix(self) -> str:
            return self._path.as_posix()

        def is_absolute(self) -> bool:
            return self._path.is_absolute()

        def joinpath(self, *others: Any) -> EditorPath:
            return EditorPath(self._path.joinpath(*(os.fspath(item) for item in others)))

        def with_name(self, name: str) -> EditorPath:
            return EditorPath(self._path.with_name(name))

        def with_suffix(self, suffix: str) -> EditorPath:
            return EditorPath(self._path.with_suffix(suffix))

        def match(self, pattern: str) -> bool:
            return self._path.match(pattern)

        def relative_to(self, other: Any, *extra: Any) -> EditorPath:
            return EditorPath(self._path.relative_to(os.fspath(other), *extra))

        def resolve(self, strict: bool = False) -> EditorPath:
            real = virtual.resolve(self, write=False)
            if strict and not real.exists():
                raise FileNotFoundError(str(self))
            return EditorPath(virtual.public(real))

        def absolute(self) -> EditorPath:
            return EditorPath(public_absolute(self))

        def expanduser(self) -> EditorPath:
            return EditorPath(path_module.expanduser(self))

        @classmethod
        def cwd(cls) -> EditorPath:
            return cls("/work")

        @classmethod
        def home(cls) -> EditorPath:
            return cls("/work")

        def exists(self) -> bool:
            return Path(read_path(self)).exists()

        def is_file(self) -> bool:
            return Path(read_path(self)).is_file()

        def is_dir(self) -> bool:
            return Path(read_path(self)).is_dir()

        def is_symlink(self) -> bool:
            return Path(read_path(self)).is_symlink()

        def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
            return os.stat(read_path(self), follow_symlinks=follow_symlinks)

        def open(
            self,
            mode: str = "r",
            buffering: int = -1,
            encoding: str | None = None,
            errors: str | None = None,
            newline: str | None = None,
        ) -> Any:
            return virtual.open(
                self,
                mode,
                buffering=buffering,
                encoding=encoding,
                errors=errors,
                newline=newline,
            )

        def read_text(self, encoding: str | None = None, errors: str | None = None) -> str:
            with self.open("r", encoding=encoding or "utf-8", errors=errors) as handle:
                return handle.read()

        def read_bytes(self) -> bytes:
            with self.open("rb") as handle:
                return handle.read()

        def write_text(
            self,
            data: str,
            encoding: str | None = None,
            errors: str | None = None,
            newline: str | None = None,
        ) -> int:
            with self.open(
                "w", encoding=encoding or "utf-8", errors=errors, newline=newline
            ) as handle:
                return handle.write(data)

        def write_bytes(self, data: bytes) -> int:
            with self.open("wb") as handle:
                return handle.write(data)

        def iterdir(self) -> Any:
            for child in Path(read_path(self)).iterdir():
                if child.name != ".tmp":
                    yield EditorPath(virtual.public(child))

        def glob(self, pattern: str) -> Any:
            if PurePosixPath(pattern).is_absolute():
                raise NotImplementedError("non-relative patterns are unsupported")
            for child in Path(read_path(self)).glob(pattern):
                yield EditorPath(virtual.public(child))

        def rglob(self, pattern: str) -> Any:
            for child in Path(read_path(self)).rglob(pattern):
                yield EditorPath(virtual.public(child))

        def mkdir(self, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
            Path(write_path(self)).mkdir(mode=mode, parents=parents, exist_ok=exist_ok)

        def unlink(self, missing_ok: bool = False) -> None:
            Path(write_path(self)).unlink(missing_ok=missing_ok)

        def rmdir(self) -> None:
            Path(write_path(self)).rmdir()

        def touch(self, mode: int = 0o666, exist_ok: bool = True) -> None:
            Path(write_path(self)).touch(mode=mode, exist_ok=exist_ok)

        def rename(self, target: Any) -> EditorPath:
            os.rename(write_path(self), write_path(target))
            return EditorPath(target)

        def replace(self, target: Any) -> EditorPath:
            os.replace(write_path(self), write_path(target))
            return EditorPath(target)

    pathlib_module = ModuleType("pathlib")
    pathlib_module.Path = EditorPath
    pathlib_module.PosixPath = EditorPath
    pathlib_module.PurePath = PurePosixPath
    pathlib_module.PurePosixPath = PurePosixPath

    shutil_module = ModuleType("shutil")
    shutil_module.Error = _stdlib_shutil.Error
    shutil_module.SameFileError = _stdlib_shutil.SameFileError
    shutil_module.SpecialFileError = _stdlib_shutil.SpecialFileError
    shutil_module.ignore_patterns = _stdlib_shutil.ignore_patterns

    def copytree(source: Any, destination: Any, *arguments: Any, **keywords: Any) -> str:
        if keywords.get("copy_function") not in (None, _stdlib_shutil.copy2):
            raise PermissionError("custom copy functions are forbidden")
        keywords.pop("copy_function", None)
        _stdlib_shutil.copytree(
            read_path(source),
            write_path(destination),
            *arguments,
            copy_function=_stdlib_shutil.copy2,
            **keywords,
        )
        return os.fsdecode(os.fspath(destination))

    shutil_module.copytree = copytree
    shutil_module.rmtree = lambda value, *args, **kwargs: _stdlib_shutil.rmtree(
        write_path(value), *args, **kwargs
    )
    shutil_module.copyfile = lambda source, destination, *, follow_symlinks=True: (
        _stdlib_shutil.copyfile(
            read_path(source), write_path(destination), follow_symlinks=follow_symlinks
        )
        and os.fsdecode(os.fspath(destination))
    )
    shutil_module.copy = lambda source, destination, *, follow_symlinks=True: (
        _stdlib_shutil.copy(
            read_path(source), write_path(destination), follow_symlinks=follow_symlinks
        )
        and os.fsdecode(os.fspath(destination))
    )
    shutil_module.copy2 = lambda source, destination, *, follow_symlinks=True: (
        _stdlib_shutil.copy2(
            read_path(source), write_path(destination), follow_symlinks=follow_symlinks
        )
        and os.fsdecode(os.fspath(destination))
    )
    shutil_module.move = lambda source, destination, *args, **kwargs: (
        _stdlib_shutil.move(read_path(source), write_path(destination), *args, **kwargs)
        and os.fsdecode(os.fspath(destination))
    )
    shutil_module.disk_usage = lambda value: _stdlib_shutil.disk_usage(read_path(value))

    stdlib_collections = importlib.import_module("collections")
    collections_module = ModuleType("collections")
    for name in (
        "ChainMap",
        "Counter",
        "OrderedDict",
        "UserDict",
        "UserList",
        "UserString",
        "defaultdict",
        "deque",
        "namedtuple",
    ):
        setattr(collections_module, name, getattr(stdlib_collections, name))

    stdlib_inspect = importlib.import_module("inspect")

    def editor_code(value: Any) -> Any:
        code = getattr(value, "__code__", value if type(value).__name__ == "code" else None)
        if code is None or getattr(code, "co_filename", None) != "<sandbox>":
            raise SandboxPolicyError(
                "inspect and dis are limited to functions created by editor cells"
            )
        return code

    inspect_module = ModuleType("inspect")

    def guarded_inspect(name: str) -> Callable[..., Any]:
        target = getattr(stdlib_inspect, name)

        def invoke(value: Any, *arguments: Any, **keywords: Any) -> Any:
            editor_code(value)
            return target(value, *arguments, **keywords)

        return invoke

    inspect_module.getsource = guarded_inspect("getsource")
    inspect_module.getsourcelines = guarded_inspect("getsourcelines")
    inspect_module.signature = guarded_inspect("signature")
    inspect_module.isfunction = lambda value: bool(
        stdlib_inspect.isfunction(value)
        and getattr(getattr(value, "__code__", None), "co_filename", None) == "<sandbox>"
    )

    stdlib_dis = importlib.import_module("dis")
    dis_module = ModuleType("dis")

    def safe_dis(value: Any = None, *arguments: Any, **keywords: Any) -> Any:
        if value is not None:
            editor_code(value)
        return stdlib_dis.dis(value, *arguments, **keywords)

    def safe_get_instructions(value: Any, *arguments: Any, **keywords: Any) -> Any:
        editor_code(value)
        return stdlib_dis.get_instructions(value, *arguments, **keywords)

    dis_module.dis = safe_dis
    dis_module.get_instructions = safe_get_instructions

    stdlib_glob = importlib.import_module("glob")
    glob_module = ModuleType("glob")

    def real_glob_pattern(value: os.PathLike[str] | str) -> str:
        pattern = os.fsdecode(os.fspath(value))
        if pattern == "/work" or pattern.startswith("/work/"):
            root, suffix = read_path("/work"), pattern[len("/work") :]
        elif pattern == "/model" or pattern.startswith("/model/"):
            root, suffix = read_path("/model"), pattern[len("/model") :]
        elif pattern == "/practice" or pattern.startswith("/practice/"):
            root, suffix = read_path("/practice"), pattern[len("/practice") :]
        elif pattern.startswith("/"):
            raise PermissionError("glob pattern is outside /model, /practice, and /work")
        else:
            root, suffix = read_path("/work"), "/" + pattern
        return root + suffix

    def safe_iglob(
        pathname: os.PathLike[str] | str,
        *,
        root_dir: os.PathLike[str] | str | None = None,
        dir_fd: int | None = None,
        recursive: bool = False,
        include_hidden: bool = False,
    ) -> Any:
        if root_dir is not None or dir_fd is not None:
            raise PermissionError("glob root_dir and dir_fd are unavailable in the sandbox")
        for item in stdlib_glob.iglob(
            real_glob_pattern(pathname),
            recursive=recursive,
            include_hidden=include_hidden,
        ):
            public = virtual.public(item)
            if not public.endswith("/.tmp") and "/.tmp/" not in public:
                yield public

    glob_module.iglob = safe_iglob
    glob_module.glob = lambda pathname, **keywords: list(safe_iglob(pathname, **keywords))
    glob_module.escape = stdlib_glob.escape
    glob_module.has_magic = stdlib_glob.has_magic

    stdlib_random = importlib.import_module("random")
    random_module = ModuleType("random")
    for name in (
        "Random",
        "betavariate",
        "choice",
        "choices",
        "expovariate",
        "gammavariate",
        "gauss",
        "getrandbits",
        "getstate",
        "lognormvariate",
        "normalvariate",
        "randbytes",
        "randint",
        "random",
        "randrange",
        "sample",
        "seed",
        "setstate",
        "shuffle",
        "triangular",
        "uniform",
        "vonmisesvariate",
        "weibullvariate",
    ):
        setattr(random_module, name, getattr(stdlib_random, name))

    stdlib_fractions = importlib.import_module("fractions")
    fractions_module = ModuleType("fractions")
    fractions_module.Fraction = stdlib_fractions.Fraction

    stdlib_statistics = importlib.import_module("statistics")
    statistics_module = ModuleType("statistics")
    for name in dir(stdlib_statistics):
        if not name.startswith("_") and name != "sys":
            setattr(statistics_module, name, getattr(stdlib_statistics, name))

    return {
        "collections": collections_module,
        "dis": dis_module,
        "fractions": fractions_module,
        "glob": glob_module,
        "inspect": inspect_module,
        "os": os_module,
        "os.path": path_module,
        "pathlib": pathlib_module,
        "random": random_module,
        "shutil": shutil_module,
        "statistics": statistics_module,
    }, EditorPath


def _make_capability_module_overrides() -> tuple[dict[str, ModuleType], dict[str, Any]]:
    """Create recursively filtered facades for editor-visible raw modules."""

    module_paths = (
        # Standard-library modules used by p10c.  Wrapping these too keeps a
        # raw module out of the editor namespace and makes the rule uniform.
        "copy",
        "decimal",
        "functools",
        "hashlib",
        "heapq",
        "itertools",
        "json",
        "math",
        "re",
        "time",
        # Scientific modules and the nested numerical namespaces intentionally
        # supported by the analysis notebook.
        "networkx",
        "numpy",
        "numpy.fft",
        "numpy.linalg",
        "numpy.polynomial",
        "numpy.random",
        "pandas",
        "scipy",
        "scipy.fft",
        "scipy.linalg",
        "scipy.signal",
        "scipy.sparse",
        "scipy.sparse.linalg",
        "scipy.spatial",
        "scipy.spatial.distance",
        "scipy.special",
        "scipy.stats",
        "sklearn",
        "sklearn.metrics",
        "sympy",
        "torch",
        "torch.fft",
        "torch.linalg",
        "torch.nn",
        "torch.nn.functional",
        "torch.special",
    )
    raw = {name: importlib.import_module(name) for name in module_paths}
    registry: dict[int, _CapabilityModule] = {}
    overrides: dict[str, ModuleType] = {}
    for name, module in raw.items():
        facade = registry.get(id(module))
        if facade is None:
            allowed = frozenset({"functional"}) if name == "torch.nn" else None
            facade = _CapabilityModule(name, module, registry, allowed_names=allowed)
            registry[id(module)] = facade
        overrides[name] = facade
    namespace = {
        "networkx": overrides["networkx"],
        "np": overrides["numpy"],
        "numpy": overrides["numpy"],
        "nx": overrides["networkx"],
        "pandas": overrides["pandas"],
        "pd": overrides["pandas"],
        "scipy": overrides["scipy"],
        "sklearn": overrides["sklearn"],
        "sympy": overrides["sympy"],
        "torch": overrides["torch"],
    }
    return overrides, namespace


_EDITOR_IMPORT_ROOTS = frozenset(
    {
        "collections",
        "copy",
        "decimal",
        "dis",
        "fractions",
        "functools",
        "glob",
        "hashlib",
        "heapq",
        "inspect",
        "itertools",
        "json",
        "math",
        "networkx",
        "numpy",
        "os",
        "pandas",
        "pathlib",
        "random",
        "re",
        "scipy",
        "shutil",
        "sklearn",
        "statistics",
        "sympy",
        "time",
        "torch",
    }
)

_BLOCKED_CALLS = frozenset(
    {
        "__import__",
        "backward",
        "breakpoint",
        "compile",
        "curve_fit",
        "delattr",
        "enable_grad",
        "eval",
        "exec",
        "fit",
        "fit_predict",
        "fit_transform",
        "input",
        "lambdify",
        "least_squares",
        "minimize",
        "parse_expr",
        "partial_fit",
        "read_pickle",
        "requires_grad_",
        "set_grad_enabled",
        "setattr",
        "sympify",
        "to_pickle",
        "train",
        "vars",
        "zero_grad",
    }
)

_BLOCKED_ATTRIBUTES = frozenset(
    {
        "autograd",
        "backward",
        "cuda",
        "grad",
        "grad_fn",
        "mps",
        "optim",
        "optimizer",
        "requires_grad",
        "requires_grad_",
        "xpu",
    }
)

_BLOCKED_IMPORT_PREFIXES = (
    "torch.autograd",
    "torch.cuda",
    "torch.distributed",
    "torch.mps",
    "torch.optim",
    "torch.xpu",
)


def _call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


class _PolicyValidator(ast.NodeVisitor):
    def _validate_module(self, module: str | None) -> None:
        if not module:
            raise SandboxPolicyError("relative imports are forbidden")
        if module.partition(".")[0] == "tokenizers":
            raise SandboxPolicyError(
                "direct tokenizers imports are unavailable; use the injected tok tokenizer"
            )
        if module.startswith(_BLOCKED_IMPORT_PREFIXES):
            raise SandboxPolicyError(f"training or accelerator import is forbidden: {module}")
        root = module.partition(".")[0]
        if root not in _EDITOR_IMPORT_ROOTS:
            raise SandboxPolicyError(f"import is not allowed in the analysis sandbox: {module}")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._validate_module(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._validate_module(node.module)
        for alias in node.names:
            if alias.name in _BLOCKED_ATTRIBUTES or alias.name in _BLOCKED_CALLS:
                raise SandboxPolicyError(f"forbidden training symbol: {alias.name}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node.func)
        if name in _BLOCKED_CALLS:
            raise SandboxPolicyError(f"forbidden dynamic, gradient, or fitting call: {name}")
        for keyword in node.keywords:
            if keyword.arg == "requires_grad":
                if not isinstance(keyword.value, ast.Constant) or keyword.value.value is not False:
                    raise SandboxPolicyError("requires_grad must remain false")
            if keyword.arg in {"device", "map_location"} and isinstance(
                keyword.value, ast.Constant
            ):
                value = str(keyword.value.value).lower()
                if any(accelerator in value for accelerator in ("cuda", "mps", "xpu")):
                    raise SandboxPolicyError("accelerator devices are forbidden")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Reject obtaining a handle to a prohibited operation as well as calling
        # it directly.  Otherwise `f = torch.set_grad_enabled; f(True)` (or an
        # estimator's `fit`) evades the call-name check through aliasing.
        if node.attr in _BLOCKED_ATTRIBUTES or node.attr in _BLOCKED_CALLS:
            raise SandboxPolicyError(
                f"forbidden gradient, optimizer, or accelerator API: {node.attr}"
            )
        if node.attr.startswith("_") and node.attr not in {"__code__", "__name__"}:
            raise SandboxPolicyError("private attribute introspection is forbidden")
        self.generic_visit(node)


def _parse_and_validate(code: str) -> ast.Module:
    if not isinstance(code, str):
        raise SandboxPolicyError("cell code must be a string")
    if len(code) > MAX_CODE_CHARS:
        raise SandboxPolicyError(f"cell exceeds the {MAX_CODE_CHARS}-character limit")
    tree = ast.parse(code, filename="<sandbox>", mode="exec")
    _PolicyValidator().visit(tree)
    return tree


def _safe_builtins(
    importer: Callable[..., Any], virtual_open: Callable[..., Any]
) -> dict[str, Any]:
    names = (
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "BaseException",
        "BlockingIOError",
        "BrokenPipeError",
        "BufferError",
        "BytesWarning",
        "ChildProcessError",
        "ConnectionError",
        "EOFError",
        "Exception",
        "FileExistsError",
        "FileNotFoundError",
        "FloatingPointError",
        "GeneratorExit",
        "ImportError",
        "ImportWarning",
        "IndexError",
        "InterruptedError",
        "IsADirectoryError",
        "KeyError",
        "KeyboardInterrupt",
        "LookupError",
        "MemoryError",
        "NameError",
        "NotADirectoryError",
        "NotImplemented",
        "NotImplementedError",
        "OSError",
        "OverflowError",
        "PermissionError",
        "RecursionError",
        "ReferenceError",
        "RuntimeError",
        "RuntimeWarning",
        "StopAsyncIteration",
        "StopIteration",
        "SyntaxError",
        "SystemError",
        "TimeoutError",
        "TypeError",
        "UnboundLocalError",
        "UnicodeError",
        "UserWarning",
        "ValueError",
        "Warning",
        "ZeroDivisionError",
        "__build_class__",
        "abs",
        "all",
        "any",
        "ascii",
        "bin",
        "bool",
        "bytearray",
        "bytes",
        "callable",
        "chr",
        "classmethod",
        "complex",
        "dict",
        "dir",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "getattr",
        "globals",
        "hash",
        "hasattr",
        "hex",
        "id",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "locals",
        "map",
        "max",
        "memoryview",
        "min",
        "next",
        "object",
        "oct",
        "ord",
        "pow",
        "print",
        "property",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "staticmethod",
        "str",
        "sum",
        "super",
        "tuple",
        "type",
        "zip",
    )
    safe = {name: getattr(builtins, name) for name in names}

    def safe_getattr(value: Any, name: str, *default: Any) -> Any:
        if not isinstance(name, str):
            raise TypeError("attribute name must be string")
        if name in _BLOCKED_ATTRIBUTES or name in _BLOCKED_CALLS:
            raise SandboxPolicyError(f"forbidden gradient, optimizer, or fitting API: {name}")
        if name.startswith("_") and name not in {"__code__", "__name__"}:
            raise SandboxPolicyError("private attribute introspection is forbidden")
        return getattr(value, name, *default)

    def safe_hasattr(value: Any, name: str) -> bool:
        try:
            safe_getattr(value, name)
        except AttributeError:
            return False
        return True

    safe["getattr"] = safe_getattr
    safe["hasattr"] = safe_hasattr
    safe["__import__"] = importer
    safe["open"] = virtual_open
    return safe


def _runtime_roots(extra: tuple[Path, ...]) -> tuple[Path, ...]:
    candidates: list[Path] = [
        Path(sys.base_prefix),
        Path("/lib"),
        Path("/usr/lib"),
        Path("/usr/share/zoneinfo"),
    ]
    for value in site.getsitepackages():
        candidates.append(Path(value))
    user_site = site.getusersitepackages()
    if isinstance(user_site, str):
        candidates.append(Path(user_site))
    candidates.extend(extra)
    roots: list[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
        except (FileNotFoundError, OSError):
            continue
        if resolved.is_dir() and resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _sanitize_environment(work_root: Path) -> None:
    locale = os.environ.get("LANG", "C.UTF-8")
    timezone = os.environ.get("TZ", "UTC")
    os.environ.clear()
    os.environ.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
            "HOME": str(work_root),
            "LANG": locale,
            "LC_ALL": locale,
            "NVIDIA_VISIBLE_DEVICES": "none",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONNOUSERSITE": "1",
            "ROCR_VISIBLE_DEVICES": "",
            "TMPDIR": str(work_root / ".tmp"),
            "TZ": timezone,
        }
    )


def _set_resource_limits(memory_limit_bytes: int) -> tuple[int, int]:
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    target = memory_limit_bytes if hard == resource.RLIM_INFINITY else min(memory_limit_bytes, hard)
    resource.setrlimit(resource.RLIMIT_AS, (target, target))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return resource.getrlimit(resource.RLIMIT_AS)


def _load_hooks(
    hooks: Mapping[str, Any] | None,
    factory: HookFactorySpec | None,
) -> dict[str, Any]:
    if factory is not None:
        module = importlib.import_module(factory.module)
        target: Any = module
        for part in factory.attribute.split("."):
            target = getattr(target, part)
        created = target(**dict(factory.kwargs))
        if not isinstance(created, Mapping):
            raise TypeError("trusted hook factory must return a mapping")
        values = dict(created)
    else:
        values = dict(hooks or {})
    reserved = {
        "__builtins__",
        "__name__",
        "np",
        "numpy",
        "pd",
        "pandas",
        "scipy",
        "sklearn",
        "sympy",
        "torch",
        "nx",
        "networkx",
        "open",
    }
    for name in values:
        if not isinstance(name, str) or not name.isidentifier() or name in reserved:
            raise ValueError(f"invalid or reserved trusted hook name: {name!r}")
    return values


def _load_scientific_modules() -> dict[str, Any]:
    import networkx
    import numpy
    import pandas
    import scipy
    import sklearn
    import sympy
    import torch

    torch.set_grad_enabled(False)
    torch.set_default_device("cpu")
    # Do not let even a trusted adapter accidentally initialize a driver.  User
    # cells cannot access ``torch.cuda`` (the AST policy rejects it), while these
    # stable false/zero probes make the CPU-only attestation side-effect free.
    torch.cuda.is_available = lambda: False
    torch.cuda.device_count = lambda: 0
    torch.cuda.is_initialized = lambda: False
    return {
        "networkx": networkx,
        "np": numpy,
        "numpy": numpy,
        "nx": networkx,
        "pandas": pandas,
        "pd": pandas,
        "scipy": scipy,
        "sklearn": sklearn,
        "sympy": sympy,
        "torch": torch,
    }


# Linux x86_64 syscall numbers.  The production host is pinned to Linux x86_64;
# fail closed on any other platform rather than silently losing isolation.
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1

_LL_EXECUTE = 1 << 0
_LL_WRITE_FILE = 1 << 1
_LL_READ_FILE = 1 << 2
_LL_READ_DIR = 1 << 3
_LL_REMOVE_DIR = 1 << 4
_LL_REMOVE_FILE = 1 << 5
_LL_MAKE_CHAR = 1 << 6
_LL_MAKE_DIR = 1 << 7
_LL_MAKE_REG = 1 << 8
_LL_MAKE_SOCK = 1 << 9
_LL_MAKE_FIFO = 1 << 10
_LL_MAKE_BLOCK = 1 << 11
_LL_MAKE_SYM = 1 << 12
_LL_REFER = 1 << 13
_LL_TRUNCATE = 1 << 14
_LL_NET_BIND_TCP = 1 << 0
_LL_NET_CONNECT_TCP = 1 << 1


class _LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def _syscall(libc: ctypes.CDLL, number: int, *arguments: Any) -> int:
    ctypes.set_errno(0)
    result = int(libc.syscall(number, *arguments))
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def _apply_landlock(
    *,
    readable_roots: tuple[Path, ...],
    writable_roots: tuple[Path, ...],
) -> int:
    if sys.platform != "linux" or os.uname().machine not in {"x86_64", "amd64"}:
        raise SandboxUnavailable("Landlock wrapper is pinned to Linux x86_64")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    try:
        abi = _syscall(
            libc,
            _SYS_LANDLOCK_CREATE_RULESET,
            None,
            0,
            _LANDLOCK_CREATE_RULESET_VERSION,
        )
    except OSError as exc:
        raise SandboxUnavailable(f"Landlock is unavailable: {exc}") from exc
    if abi < 3:
        raise SandboxUnavailable(f"Landlock ABI {abi} lacks required truncate confinement")
    handled_fs = (
        _LL_EXECUTE
        | _LL_WRITE_FILE
        | _LL_READ_FILE
        | _LL_READ_DIR
        | _LL_REMOVE_DIR
        | _LL_REMOVE_FILE
        | _LL_MAKE_CHAR
        | _LL_MAKE_DIR
        | _LL_MAKE_REG
        | _LL_MAKE_SOCK
        | _LL_MAKE_FIFO
        | _LL_MAKE_BLOCK
        | _LL_MAKE_SYM
        | _LL_REFER
        | _LL_TRUNCATE
    )
    handled_net = (_LL_NET_BIND_TCP | _LL_NET_CONNECT_TCP) if abi >= 4 else 0
    ruleset_attr = _LandlockRulesetAttr(handled_fs, handled_net)
    try:
        ruleset_fd = _syscall(
            libc,
            _SYS_LANDLOCK_CREATE_RULESET,
            ctypes.byref(ruleset_attr),
            ctypes.sizeof(ruleset_attr),
            0,
        )
    except OSError as exc:
        raise SandboxUnavailable(f"could not create Landlock ruleset: {exc}") from exc

    read_access = _LL_READ_FILE | _LL_READ_DIR
    write_access = (
        read_access
        | _LL_WRITE_FILE
        | _LL_REMOVE_DIR
        | _LL_REMOVE_FILE
        | _LL_MAKE_DIR
        | _LL_MAKE_REG
        | _LL_MAKE_SYM
        | _LL_REFER
        | _LL_TRUNCATE
    )

    def add_path(path: Path, access: int) -> None:
        flags = os.O_PATH | os.O_CLOEXEC
        path_fd = os.open(path, flags)
        try:
            effective = access
            if path.is_file():
                effective &= _LL_READ_FILE | _LL_WRITE_FILE | _LL_EXECUTE | _LL_TRUNCATE
            attribute = _LandlockPathBeneathAttr(effective, path_fd)
            _syscall(
                libc,
                _SYS_LANDLOCK_ADD_RULE,
                ruleset_fd,
                _LANDLOCK_RULE_PATH_BENEATH,
                ctypes.byref(attribute),
                0,
            )
        finally:
            os.close(path_fd)

    try:
        for root in readable_roots:
            add_path(root, read_access)
        for writable_root in writable_roots:
            add_path(writable_root, write_access)
        for safe_device in (Path("/dev/null"), Path("/dev/urandom"), Path("/dev/random")):
            if safe_device.exists():
                access = _LL_READ_FILE | (_LL_WRITE_FILE if safe_device == Path("/dev/null") else 0)
                add_path(safe_device, access)
        # PR_SET_NO_NEW_PRIVS is required before restricting the current process.
        ctypes.set_errno(0)
        if libc.prctl(38, 1, 0, 0, 0) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        _syscall(libc, _SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0)
    except OSError as exc:
        raise SandboxUnavailable(f"could not enforce Landlock ruleset: {exc}") from exc
    finally:
        os.close(ruleset_fd)
    return abi


_SECCOMP_DENIED_SYSCALLS = (
    "accept",
    "accept4",
    "add_key",
    "bind",
    "bpf",
    "chroot",
    "connect",
    "execve",
    "execveat",
    "init_module",
    "io_uring_enter",
    "io_uring_register",
    "io_uring_setup",
    "keyctl",
    "kexec_file_load",
    "kexec_load",
    "listen",
    "mount",
    "move_mount",
    "name_to_handle_at",
    "open_by_handle_at",
    "open_tree",
    "perf_event_open",
    "pidfd_getfd",
    "pivot_root",
    "process_vm_readv",
    "process_vm_writev",
    "ptrace",
    "recvfrom",
    "recvmmsg",
    "recvmsg",
    "request_key",
    "sendmmsg",
    "sendmsg",
    "sendto",
    "setns",
    "socket",
    "socketpair",
    "unshare",
    "umount2",
)


def _apply_seccomp() -> int:
    try:
        library = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    except OSError as exc:
        raise SandboxUnavailable(f"libseccomp is unavailable: {exc}") from exc
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_syscall_resolve_name.restype = ctypes.c_int
    library.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    library.seccomp_rule_add.restype = ctypes.c_int
    library.seccomp_load.argtypes = [ctypes.c_void_p]
    library.seccomp_load.restype = ctypes.c_int
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    library.seccomp_release.restype = None
    action_allow = 0x7FFF0000
    action_errno = 0x00050000 | errno.EPERM
    context = library.seccomp_init(action_allow)
    if not context:
        raise SandboxUnavailable("seccomp_init returned a null context")
    installed = 0
    try:
        for name in _SECCOMP_DENIED_SYSCALLS:
            number = library.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0:
                continue
            result = library.seccomp_rule_add(context, action_errno, number, 0)
            if result != 0:
                raise SandboxUnavailable(f"could not add seccomp rule for {name}: {-result}")
            installed += 1
        result = library.seccomp_load(context)
        if result != 0:
            raise SandboxUnavailable(f"could not load seccomp policy: {-result}")
    finally:
        library.seccomp_release(context)
    if installed == 0:
        raise SandboxUnavailable("seccomp policy installed no syscall rules")
    return installed


def _make_importer(
    real_import: Callable[..., Any], overrides: Mapping[str, ModuleType]
) -> Callable[..., Any]:
    def sandbox_import(
        name: str,
        globals: Mapping[str, Any] | None = None,
        locals: Mapping[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        # ``globals`` is attacker controlled when __import__ is called
        # directly.  Never use its claimed ``__name__`` to decide whether the
        # allowlist applies (the old implementation could be forged by passing
        # ``{"__name__": "json"}``).
        del globals, locals
        if level:
            raise SandboxPolicyError("relative imports are forbidden")
        root = name.partition(".")[0]
        if root == "tokenizers":
            raise SandboxPolicyError(
                "direct tokenizers imports are unavailable; use the injected tok tokenizer"
            )
        if root not in _EDITOR_IMPORT_ROOTS or name.startswith(_BLOCKED_IMPORT_PREFIXES):
            raise SandboxPolicyError(f"import is not allowed in the analysis sandbox: {name}")
        if name in overrides:
            return overrides[name] if fromlist else overrides.get(root, overrides[name])
        # A protected facade root may only expose nested modules which were
        # eagerly reviewed and registered above.  Never fall back to a raw
        # scientific submodule.
        if root in overrides:
            raise SandboxPolicyError(
                f"nested module is not available in the analysis sandbox: {name}"
            )
        return real_import(name, None, None, fromlist, 0)

    return sandbox_import


def _execute_tree(tree: ast.Module, namespace: dict[str, Any]) -> None:
    body = list(tree.body)
    final_expression: ast.Expr | None = None
    if body and isinstance(body[-1], ast.Expr):
        final_expression = body.pop()
    if body:
        module = ast.Module(body=body, type_ignores=tree.type_ignores)
        ast.fix_missing_locations(module)
        exec(compile(module, "<sandbox>", "exec"), namespace, namespace)
    if final_expression is not None:
        expression = ast.Expression(final_expression.value)
        ast.fix_missing_locations(expression)
        value = eval(compile(expression, "<sandbox>", "eval"), namespace, namespace)
        namespace["_"] = value
        if value is not None:
            print(repr(value))


def _format_cell_error(error: BaseException) -> tuple[str, str]:
    kind = type(error).__name__[:_SANDBOX_IPC_MAX_ERROR_KIND_CHARS]
    only = "".join(traceback.format_exception_only(type(error), error)).strip()[
        :_SANDBOX_IPC_MAX_ERROR_CHARS
    ]
    return kind, only


def _timeout_handler(signum: int, frame: Any) -> None:
    del signum, frame
    raise SandboxCellTimeout("cell exceeded its wall-clock execution limit")


def _worker_main(
    request_connection: Any,
    response_connection: Any,
    config: SandboxConfig,
    hooks: Mapping[str, Any] | None,
    factory: HookFactorySpec | None,
) -> None:
    try:
        _sanitize_environment(config.work_root)
        (config.work_root / ".tmp").mkdir(mode=0o700, exist_ok=True)
        os.chdir(config.work_root)
        rlimit = _set_resource_limits(config.memory_limit_bytes)
        trusted_hooks = _load_hooks(hooks, factory)
        scientific_raw = _load_scientific_modules()
        runtime_roots = _runtime_roots(config.runtime_read_roots)
        virtual = _VirtualFilesystem(
            model_root=config.model_root,
            practice_root=config.practice_root,
            work_root=config.work_root,
            runtime_read_roots=runtime_roots,
        )
        editor_modules, editor_path = _make_editor_module_overrides(virtual)
        capability_modules, scientific = _make_capability_module_overrides()
        editor_modules.update(capability_modules)
        real_import = builtins.__import__
        sandbox_import = _make_importer(real_import, editor_modules)
        builtins.open = virtual.open
        io.open = virtual.open
        readable_roots = tuple(
            dict.fromkeys((config.model_root, config.practice_root, *runtime_roots))
        )
        seccomp_rules = _apply_seccomp()
        landlock_abi = _apply_landlock(
            readable_roots=readable_roots,
            writable_roots=(config.work_root, *config.private_write_roots),
        )
        safe_builtins = _safe_builtins(sandbox_import, virtual.open)
        namespace: dict[str, Any] = {
            "__builtins__": MappingProxyType(safe_builtins),
            "__name__": "__sandbox__",
            "MODEL": "/model",
            "Path": editor_path,
            "WORK": "/work",
            "json": editor_modules["json"],
            "os": editor_modules["os"],
            **scientific,
            **trusted_hooks,
        }
        # The real builtins ``globals`` and ``locals`` return the mutable exec
        # dictionary, including ``__builtins__``.  p10c needs read-only lookup
        # and membership only, so expose a filtered snapshot instead.
        def namespace_view() -> Mapping[str, Any]:
            return MappingProxyType(
                {name: value for name, value in namespace.items() if not name.startswith("__")}
            )

        safe_builtins["globals"] = namespace_view
        safe_builtins["locals"] = namespace_view
        # Controller-only bookkeeping for the restart handoff.  This baseline
        # is kept outside the editor namespace, so sandbox code cannot inspect
        # or mutate it.  A namespace snapshot reports only names created by
        # notebook cells, not the preloaded scientific modules or trusted
        # hooks.
        initial_namespace_names = frozenset(namespace)
        signal.signal(signal.SIGALRM, _timeout_handler)
        _send_sandbox_response(
            response_connection,
            {
                "kind": "ready",
                "attestation": {
                    "schema_version": 1,
                    "process_start_method": "spawn",
                    "isolation": "landlock+seccomp+python-path-aliases",
                    "landlock_abi": landlock_abi,
                    "landlock_tcp_restriction": landlock_abi >= 4,
                    "seccomp_denied_syscalls": seccomp_rules,
                    "filesystem_aliases": {
                        "/model": "read-only",
                        "/practice": "read-only",
                        "/work": "read-write",
                    },
                    "literal_mount_namespace": False,
                    "private_writable_roots": len(config.private_write_roots),
                    "rlimit_as": list(rlimit),
                    "timeout_seconds": config.timeout_seconds,
                    "output_limit_chars": config.output_limit_chars,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "nvidia_visible_devices": os.environ.get("NVIDIA_VISIBLE_DEVICES"),
                    "torch_grad_enabled": bool(scientific_raw["torch"].is_grad_enabled()),
                },
            },
        )
    except BaseException as error:
        try:
            _send_sandbox_response(
                response_connection,
                {
                    "kind": "startup_error",
                    "error_kind": type(error).__name__[
                        :_SANDBOX_IPC_MAX_ERROR_KIND_CHARS
                    ],
                    "error_message": str(error)[:_SANDBOX_IPC_MAX_ERROR_CHARS],
                },
            )
        except (BrokenPipeError, EOFError, OSError, SandboxBroken):
            pass
        finally:
            request_connection.close()
            response_connection.close()
        return

    execution_count = 0
    while True:
        try:
            request = _receive_sandbox_request(request_connection)
        except SandboxBroken:
            break
        if request.get("op") == "close":
            break
        if request.get("op") == "variable_names":
            try:
                _send_sandbox_response(
                    response_connection,
                    {
                        "kind": "variable_names",
                        "names": sorted(
                            name
                            for name in namespace
                            if name not in initial_namespace_names
                            and not name.startswith("_")
                        ),
                    },
                )
            except (BrokenPipeError, EOFError, OSError, SandboxBroken):
                break
            continue
        if request.get("op") != "execute":
            continue
        execution_count += 1
        output = _BoundedTextBuffer(config.output_limit_chars)
        ok = False
        error_kind: str | None = None
        error_message: str | None = None
        timed_out = False
        try:
            for name, value in trusted_hooks.items():
                namespace[name] = value
            tree = _parse_and_validate(request.get("code"))
            signal.setitimer(signal.ITIMER_REAL, config.timeout_seconds)
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
                _execute_tree(tree, namespace)
            ok = True
        except BaseException as error:
            error_kind, error_message = _format_cell_error(error)
            timed_out = isinstance(error, SandboxCellTimeout)
            output.write(error_message)
            if not output.getvalue().endswith("\n"):
                output.write("\n")
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            _send_sandbox_response(
                response_connection,
                {
                    "kind": "execution",
                    "ok": ok,
                    "output": output.getvalue(),
                    "truncated": output.truncated,
                    "execution_count": execution_count,
                    "error_kind": error_kind,
                    "error_message": error_message,
                    "timed_out": timed_out,
                },
            )
        except (BrokenPipeError, EOFError, OSError, SandboxBroken):
            break
    request_connection.close()
    response_connection.close()


class PersistentPythonSandbox:
    """Controller for one persistent, isolated notebook worker."""

    def __init__(
        self,
        config: SandboxConfig,
        *,
        hooks: Mapping[str, Any] | None = None,
        hook_factory: HookFactorySpec | None = None,
    ) -> None:
        if hooks is not None and hook_factory is not None:
            raise ValueError("provide hooks or hook_factory, not both")
        if hook_factory is not None:
            hook_factory.validate()
        self.config = config.normalized()
        self._execution_count = 0
        self._closed = False
        self._broken = False
        context = mp.get_context("spawn")
        child_requests, parent_requests = context.Pipe(duplex=False)
        parent_responses, child_responses = context.Pipe(duplex=False)
        self._request_connection = parent_requests
        self._response_connection = parent_responses
        self._process = context.Process(
            target=_worker_main,
            args=(child_requests, child_responses, self.config, hooks, hook_factory),
            name="wsp-exp8-analysis-sandbox",
            daemon=True,
        )
        self._process.start()
        child_requests.close()
        child_responses.close()
        message = self._receive(self.config.startup_timeout_seconds)
        if message is None:
            self._hard_stop()
            raise SandboxUnavailable("sandbox worker did not become ready before startup timeout")
        if message.get("kind") != "ready":
            self._hard_stop()
            kind = message.get("error_kind", "SandboxUnavailable")
            detail = message.get("error_message", "unknown startup failure")
            raise SandboxUnavailable(f"sandbox startup failed ({kind}): {detail}")
        self.attestation = MappingProxyType(dict(message["attestation"]))

    @property
    def execution_count(self) -> int:
        """Number of execution requests made; quota enforcement belongs to the caller."""

        return self._execution_count

    @property
    def alive(self) -> bool:
        return not self._closed and not self._broken and self._process.is_alive()

    def _receive(self, timeout: float) -> Mapping[str, Any] | None:
        if not self._response_connection.poll(timeout):
            return None
        try:
            return _receive_sandbox_response(self._response_connection)
        except (EOFError, OSError, SandboxBroken) as error:
            self._broken = True
            raise SandboxBroken("sandbox worker exited without a response") from error

    def execute(self, code: str) -> SandboxExecution:
        if self._closed:
            raise SandboxBroken("sandbox is closed")
        if self._broken or not self._process.is_alive():
            self._broken = True
            raise SandboxBroken("sandbox worker is not alive")
        self._execution_count += 1
        try:
            _send_sandbox_request(
                self._request_connection, {"op": "execute", "code": code}
            )
        except (BrokenPipeError, EOFError, OSError, SandboxBroken) as error:
            self._broken = True
            raise SandboxBroken("could not send work to sandbox") from error
        # The in-worker alarm normally returns promptly.  The extra five seconds
        # cover IPC scheduling; a C extension that ignores signals is hard-killed.
        response = self._receive(self.config.timeout_seconds + 5.0)
        if response is None:
            self._broken = True
            self._hard_stop()
            return SandboxExecution(
                ok=False,
                output="SandboxCellTimeout: cell ignored the soft timeout and was terminated\n",
                truncated=False,
                execution_count=self._execution_count,
                error_kind="SandboxCellTimeout",
                error_message="cell ignored the soft timeout and was terminated",
                timed_out=True,
            )
        if response.get("kind") != "execution":
            self._broken = True
            raise SandboxBroken("sandbox returned an invalid response")
        if len(response["output"]) > self.config.output_limit_chars:
            self._broken = True
            raise SandboxBroken("sandbox output exceeded its configured bound")
        return SandboxExecution(
            ok=bool(response["ok"]),
            output=str(response["output"]),
            truncated=bool(response["truncated"]),
            execution_count=int(response["execution_count"]),
            error_kind=response.get("error_kind"),
            error_message=response.get("error_message"),
            timed_out=bool(response.get("timed_out", False)),
        )

    def variable_names(self) -> tuple[str, ...]:
        """Return live editor-created names through a controller-only IPC op.

        The query neither executes editor code nor consumes a Python execution.
        It exists solely to reproduce the p10c conversation-restart handoff.
        """

        if self._closed:
            raise SandboxBroken("sandbox is closed")
        if self._broken or not self._process.is_alive():
            self._broken = True
            raise SandboxBroken("sandbox worker is not alive")
        try:
            _send_sandbox_request(self._request_connection, {"op": "variable_names"})
        except (BrokenPipeError, EOFError, OSError, SandboxBroken) as error:
            self._broken = True
            raise SandboxBroken("could not query sandbox namespace") from error
        response = self._receive(5.0)
        if response is None:
            self._broken = True
            self._hard_stop()
            raise SandboxBroken("sandbox namespace query timed out")
        if response.get("kind") != "variable_names":
            self._broken = True
            raise SandboxBroken("sandbox returned an invalid namespace response")
        names = response.get("names")
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            self._broken = True
            raise SandboxBroken("sandbox returned invalid namespace names")
        return tuple(names)

    def _hard_stop(self) -> None:
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=2.0)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=2.0)

    def close(self) -> None:
        if self._closed:
            return
        if not self._broken and self._process.is_alive():
            try:
                _send_sandbox_request(self._request_connection, {"op": "close"})
                self._process.join(timeout=2.0)
            except (BrokenPipeError, EOFError, OSError, SandboxBroken):
                pass
        self._hard_stop()
        self._request_connection.close()
        self._response_connection.close()
        self._closed = True

    def __enter__(self) -> PersistentPythonSandbox:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback_object: Any) -> None:
        del exc_type, exc, traceback_object
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except BaseException:
            pass
