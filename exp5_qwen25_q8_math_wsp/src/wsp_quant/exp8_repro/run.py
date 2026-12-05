"""Fail-closed orchestration for the p10c Qwen2.5 Q8_0 reproduction.

The module deliberately separates three trust domains:

* the immutable, run-owned source and practice copies;
* an editor-visible sandbox containing only those copies and this run's work;
* operator-only manifests, checkpoints, accounting, and held-out data.

Creating or preflighting a run never calls a paid API.  The only paid operation
is :meth:`Experiment8Run.execute_trajectory`, and that method refuses to start
unless the hash-bound preflight record and budget preregistration are intact.
"""

from __future__ import annotations

import ast
import contextlib
import errno
import fcntl
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from wsp_quant.budget import ABSOLUTE_STOP_USD, BudgetManager
from wsp_quant.config import canonical_sha256
from wsp_quant.formats.ggml_native import GGMLBridge
from wsp_quant.secrets import OpenAICredentials

from .codex_driver import (
    HANDOFF_AFTER_TURNS,
    MAX_PYTHON_EXECUTIONS,
    REQUIRED_SUCCESSFUL_PASSES,
    BudgetedCodexCLI,
    CodexDriverError,
    EditorProtocolError,
    assert_editor_input_is_leakage_free,
    inspect_local_codex_catalog,
    parse_editor_action,
)
from .formal import (
    FORMAL_BENCHMARK_ORDER,
    FORMAL_BOOTSTRAP_RESAMPLES,
    FORMAL_CONFIDENCE,
    FORMAL_STATISTICS_SEED,
    build_formal_protocol_commitment,
    open_formal_records,
)
from .formal_runner import (
    ArtifactBinding,
    FormalSuiteRunner,
    FrozenArtifactSet,
)
from .formal_runner import (
    SessionFactory as FormalSessionFactory,
)
from .forward import (
    MATH_INSTRUCTION,
    Experiment8ForwardTool,
    GenerationSessionFactory,
    LlamaCppQ8GenerationSession,
)
from .gguf_logical import (
    FROZEN_LOGICAL_TENSORS,
    Qwen25GGUFLogicalStore,
    expected_qwen25_tensor_manifest,
)
from .reference_spec import (
    CHAT_TEMPLATE_SHA256,
    EDITOR_CREDENTIAL_SOURCE,
    EDITOR_MODEL,
    EDITOR_REASONING_EFFORT,
    EXPERIMENT_ID,
    PRACTICE_BINDINGS,
    REFERENCE_PROMPT_SHA256,
    REFERENCE_SNAPSHOT,
    REFERENCE_STATE_SHA256,
    REFERENCE_TOOL_CALLS_SHA256,
    SAMPLING,
    SOURCE_FILENAME,
    SOURCE_REPOSITORY,
    SOURCE_REVISION,
    SOURCE_SHA256,
    SOURCE_SIZE,
    adapt_initial_prompt,
    intervention_for_turn,
    sha256_file,
)
from .sandbox import (
    HookFactorySpec,
    PersistentPythonSandbox,
    SandboxBroken,
    SandboxConfig,
    SandboxExecution,
)

RUN_SCHEMA_VERSION: Final[int] = 1
RUN_TITLE: Final[str] = (
    "A model-substitution reproduction of Experiment 8 using Qwen2.5-0.5B-Instruct-GGUF Q8_0."
)
EXPECTED_COST_USD: Final[Decimal] = Decimal("16")
PROJECTED_UPPER_COST_USD: Final[Decimal] = Decimal("22")
WORST_CASE_COST_USD: Final[Decimal] = Decimal("30")
# Compatibility name used by the operator entry point.  USD 30 is the maximum
# permitted sub-experiment spend, not a prediction that completion costs USD 30.
MAX_PERMITTED_SPEND_USD: Final[Decimal] = WORST_CASE_COST_USD
SUBEXPERIMENT_CAP_USD: Final[Decimal] = Decimal("30")
RUN_SEED: Final[int] = 20261130
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
PROJECT_SOURCE_ROOT: Final[Path] = PROJECT_ROOT / "src"
ORCHESTRATION_OPERATOR_SCRIPT: Final[Path] = (
    PROJECT_ROOT / "scripts/run_exp8_p10c_qwen25_q8.py"
)
V1_SUPERSESSION_RECORD: Final[Path] = (
    PROJECT_ROOT
    / "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v1-supersession.json"
)
V1_SUPERSESSION_SHA256: Final[str] = (
    "4ade27d3654ee8ee18e2fcb03f2284d7214fc19cb3ac145214f5e41921d721f1"
)
V1_SUPERSESSION_SOURCE_SHA256: Final[str] = (
    "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
)
V2_SUPERSESSION_RECORD: Final[Path] = (
    PROJECT_ROOT
    / "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v2-supersession.json"
)
V2_SUPERSESSION_SHA256: Final[str] = (
    "82f60f2da10ad633ce791f62747aab6ce42994c0d04bfdf16d1ce721519ba523"
)
V2_SUPERSESSION_SOURCE_SHA256: Final[str] = V1_SUPERSESSION_SOURCE_SHA256
V3_SUPERSESSION_RECORD: Final[Path] = (
    PROJECT_ROOT
    / "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v3-supersession.json"
)
V3_SUPERSESSION_SHA256: Final[str] = (
    "a10ae867fac06413524b715eb70547e1b14ff1e97fc1f37d8ac251ed4b88c25b"
)
V3_SUPERSESSION_SOURCE_SHA256: Final[str] = V1_SUPERSESSION_SOURCE_SHA256
V4_SUPERSESSION_RECORD: Final[Path] = (
    PROJECT_ROOT
    / "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v4-supersession.json"
)
V4_SUPERSESSION_SHA256: Final[str] = (
    "856a0dbe28a49aa0fd5b4101b79dc8f0f16f8ff1294bf303b2042af022e9e68c"
)
V4_SUPERSESSION_SOURCE_SHA256: Final[str] = V1_SUPERSESSION_SOURCE_SHA256
V5_SUPERSESSION_RECORD: Final[Path] = (
    PROJECT_ROOT
    / "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v5-supersession.json"
)
V5_SUPERSESSION_SHA256: Final[str] = (
    "ddadf77d1a877cf42c72dfd9bf5300b69af257ba7ca6561031bf827acde47e2e"
)
V5_SUPERSESSION_SOURCE_SHA256: Final[str] = V1_SUPERSESSION_SOURCE_SHA256
PINNED_LLAMA_CPP_ROOT: Final[Path] = Path(
    "/home/jovyan/.local/share/seungho-weight-space/llama-cpp-python-0.3.38-cu128"
)
PINNED_LLAMA_CPP_BUILD_MANIFEST_SHA256: Final[str] = (
    "1c674171e31df1f2277a41dac8d30268601bf972140a95391ccf3b8c9098da38"
)
PINNED_LLAMA_CPP_NATIVE_LIBRARY_SHA256: Final[Mapping[str, str]] = {
    "libggml-cuda.so": "da4178093906a4345c1facb2ee9877f11fcc545f20fdefc5b43a38e51b85216d",
    "libllama.so": "302043041bb5e0f6abf5e2cb09c049105bc4db3f228a83ec0ee66e184f2f268c",
}
_CHECKPOINT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_VISIBLE_EDIT_TEMP_RE = re.compile(r"^\.logical-edit-[0-9a-f]{32}\.tmp$")
_EDITOR_RPC_SCHEMA_VERSION: Final[int] = 1
_EDITOR_RPC_HEADER_MAX_BYTES: Final[int] = 64 * 1024
_EDITOR_RPC_ERROR_MAX_CHARS: Final[int] = 4_096
_QWEN25_LOGICAL_SHAPES: Final[Mapping[str, tuple[int, ...]]] = {
    item.logical_name: item.logical_shape for item in expected_qwen25_tensor_manifest()
}
_EDITOR_RPC_MAX_ARRAY_BYTES: Final[int] = max(
    math.prod(shape) * 4 for shape in _QWEN25_LOGICAL_SHAPES.values()
)
_EDITOR_RPC_MAX_FRAME_BYTES: Final[int] = (
    _EDITOR_RPC_HEADER_MAX_BYTES + 1 + _EDITOR_RPC_MAX_ARRAY_BYTES
)
_HANDOFF_NOTES_CHAR_LIMIT: Final[int] = 8_000
# UTF-8 uses at most four bytes per Unicode scalar.  Three preceding bytes are
# enough to recover when the bounded read starts in the middle of a code point.
_HANDOFF_NOTES_PREFIX_BYTES: Final[int] = 3
_HANDOFF_NOTES_READ_BYTES: Final[int] = (
    4 * _HANDOFF_NOTES_CHAR_LIMIT + _HANDOFF_NOTES_PREFIX_BYTES
)
_HANDOFF_WORK_ENTRY_LIMIT: Final[int] = 4_096
_STAGES: Final[tuple[str, ...]] = (
    "initialized",
    "preflighted",
    "running",
    "awaiting_final",
    "frozen",
)
_REFERENCE_FILES: Final[tuple[str, ...]] = (
    "exp8_math/README.md",
    "exp8_math/runs/p10c/turns/t001/prompt.txt",
    "exp8_math/runs/p10c/state.json",
    "exp8_math/runs/p10c/tool_calls.jsonl",
    "exp8_math/notices/001_pass_size.txt",
    "exp8_math/notices/002_tool_facts.txt",
    "exp8_math/code/profiles.py",
    "exp8_math/code/evaluate.py",
    "exp8_math/code/mathqa.py",
    "exp8_math/code/build_ckpt.py",
    "harness/sandbox.py",
)
_UNEXPLAINED_REFUSAL: Final[str] = (
    "Your reply had no explanation, so its block was NOT run (no Python run or "
    "forward pass was used). EXPLAIN EVERY STEP. In every reply, before your code "
    "or forward block, explain in plain English (about 3 to 8 sentences): what the "
    "last result showed, what you conclude from it, what you will do now and why, "
    "and what outcome would confirm or refute your current hypothesis. In your final "
    "answer, also summarize the path that led to your edits. These explanations are "
    "read by the experimenters. Send the block again, preceded by your explanation."
)
_EARLY_FINAL_REMINDER: Final[str] = (
    "You tried to finish before using all 10 successful forward passes. Nothing in "
    "that reply was executed and no forward pass was consumed. Continue with exactly "
    "one ```python or ```forward block; after turn 52, put the required 3 to 8 sentence "
    "explanation before it. The run cannot finish early."
)
_MALFORMED_ACTION_REMINDER: Final[str] = (
    "Your preceding reply did not contain exactly one executable ```python or "
    "```forward block in the required format. Nothing was executed and no forward pass "
    "was consumed. Send one corrected block with no text after it; after turn 52, first "
    "explain the preceding result, current conclusion, next action and hypothesis, and "
    "the outcome that would falsify it."
)
_FINAL_FORMAT_REMINDER: Final[str] = (
    "All 10 successful forward passes are already used. Your preceding reply was not "
    "a valid final answer because it contained a code/forward fence. Nothing was "
    "executed. Make no edits or actions and reply with only your final evidence summary."
)


class RunError(RuntimeError):
    """A run identity, state transition, preflight, or isolation check failed."""


class PreflightError(RunError):
    """A prerequisite failed before any paid editor call."""


class ResumeAuditRequired(RunError):
    """A crash boundary is ambiguous and must not be replayed automatically."""


@dataclass(frozen=True, slots=True)
class RunConfig:
    run_root: Path
    source_artifact: Path
    reference_practice_root: Path
    formal_data_root: Path
    bridge_path: Path
    run_seed: int = RUN_SEED
    expected_cost_usd: Decimal = EXPECTED_COST_USD
    worst_case_cost_usd: Decimal = WORST_CASE_COST_USD

    def normalized(self) -> "RunConfig":
        root = self.run_root.expanduser().resolve()
        source = self.source_artifact.expanduser().resolve()
        practice = self.reference_practice_root.expanduser().resolve()
        formal = self.formal_data_root.expanduser().resolve()
        bridge = self.bridge_path.expanduser().resolve()
        if not root.is_absolute() or root in {Path("/"), Path.home()}:
            raise ValueError("run_root must be a narrow absolute path")
        if root == source or root == practice or root == formal:
            raise ValueError("run_root must be separate from all inputs")
        expected = Decimal(str(self.expected_cost_usd))
        worst = Decimal(str(self.worst_case_cost_usd))
        if not expected.is_finite() or not worst.is_finite() or expected < 0 or worst < expected:
            raise ValueError("invalid expected or maximum permitted spend")
        if worst > SUBEXPERIMENT_CAP_USD:
            raise ValueError("maximum permitted spend exceeds the USD 30 subexperiment cap")
        if type(self.run_seed) is not int or self.run_seed < 0:
            raise ValueError("run_seed must be a non-negative integer")
        return RunConfig(root, source, practice, formal, bridge, self.run_seed, expected, worst)


@dataclass(frozen=True, slots=True)
class RunPaths:
    root: Path
    model: Path
    source: Path
    practice: Path
    work: Path
    private: Path
    manifests: Path
    state: Path
    events: Path
    preflight: Path
    runtime: Path
    frozen: Path

    @classmethod
    def from_root(cls, root: Path) -> "RunPaths":
        return cls(
            root=root,
            model=root / "model",
            source=root / "model" / SOURCE_FILENAME,
            practice=root / "practice",
            work=root / "work",
            private=root / "private",
            manifests=root / "private" / "manifests",
            state=root / "private" / "state.json",
            events=root / "private" / "events.jsonl",
            preflight=root / "private" / "preflight",
            runtime=root / "private" / "runtime",
            frozen=root / "frozen",
        )


@dataclass(frozen=True, slots=True)
class PreflightEvidence:
    source_sha256: str
    source_size: int
    logical_tensor_count: int
    q8_tensor_count: int
    f32_tensor_count: int
    no_op_round_trip: bool
    structured_edit_changed: bool
    effective_delta_audited: bool
    checkpoint_restored: bool
    sandbox_isolation: str
    paired_generation_successful: bool
    successful_pass_counting: bool
    failed_pass_exclusion: bool
    forward_resume_successful: bool
    formal_locked: bool
    editor_model_available: bool
    backend_gpu_offload: bool
    backend_manifest_sha256: str
    backend_module_path: str
    backend_native_library_sha256: Mapping[str, str]
    bridge_sha256: str
    chat_template_sha256: str
    notes: tuple[str, ...] = ()


class PreflightRunner(Protocol):
    def __call__(self, run: "Experiment8Run") -> PreflightEvidence: ...


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _json_hash(value: object) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _project_relative(path: Path) -> str:
    try:
        return path.resolve(strict=True).relative_to(PROJECT_ROOT).as_posix()
    except (OSError, ValueError) as exc:
        raise RunError("orchestration source escaped the project root") from exc


def _python_module_files(module: str) -> tuple[Path, ...]:
    """Resolve one project-local module plus all package initializers it executes."""

    parts = module.split(".")
    if not parts or parts[0] != "wsp_quant" or any(
        re.fullmatch(r"[A-Za-z_]\w*", part) is None for part in parts
    ):
        return ()
    files: list[Path] = []
    cursor = PROJECT_SOURCE_ROOT
    for index, part in enumerate(parts):
        cursor /= part
        package_init = cursor / "__init__.py"
        if package_init.is_file() and not package_init.is_symlink():
            files.append(package_init)
        if index == len(parts) - 1:
            module_file = cursor.with_suffix(".py")
            if module_file.is_file() and not module_file.is_symlink():
                files.append(module_file)
    return tuple(dict.fromkeys(files))


def _module_name(path: Path) -> str | None:
    try:
        relative = path.relative_to(PROJECT_SOURCE_ROOT)
    except ValueError:
        return None
    if relative.suffix != ".py":
        return None
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) if parts else None


def _local_imports(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, UnicodeError) as exc:
        raise RunError(f"orchestration source cannot be parsed: {_project_relative(path)}") from exc
    current_module = _module_name(path)
    current_package = (
        current_module
        if path.name == "__init__.py"
        else (current_module.rpartition(".")[0] if current_module else "")
    )
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            package_parts = current_package.split(".") if current_package else []
            ascents = node.level - 1
            if ascents > len(package_parts):
                continue
            prefix = package_parts[: len(package_parts) - ascents]
            if node.module:
                prefix.extend(node.module.split("."))
            base = ".".join(prefix)
        else:
            base = node.module or ""
        if base:
            imported.add(base)
        for alias in node.names:
            candidate = f"{base}.{alias.name}" if base else alias.name
            imported.add(candidate)
    return {name for name in imported if name == "wsp_quant" or name.startswith("wsp_quant.")}


def _orchestration_implementation_manifest() -> dict[str, Any]:
    """Hash the complete project-local Python closure used by this experiment."""

    exp8_root = PROJECT_SOURCE_ROOT / "wsp_quant" / "exp8_repro"
    if not exp8_root.is_dir() or exp8_root.is_symlink():
        raise RunError("Experiment 8 implementation directory is unavailable")
    roots = sorted(exp8_root.glob("*.py")) + [ORCHESTRATION_OPERATOR_SCRIPT]
    if any(not path.is_file() or path.is_symlink() for path in roots):
        raise RunError("an orchestration implementation root is unavailable or unsafe")
    pending = list(roots)
    observed: set[Path] = set()
    while pending:
        path = pending.pop()
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(PROJECT_ROOT)
        except (OSError, ValueError) as exc:
            raise RunError("orchestration implementation path escaped the project") from exc
        if resolved in observed:
            continue
        if resolved.is_symlink() or not resolved.is_file():
            raise RunError("orchestration implementation source is unsafe")
        observed.add(resolved)
        for imported in _local_imports(resolved):
            pending.extend(_python_module_files(imported))
    file_records = []
    for path in sorted(observed, key=_project_relative):
        info = path.stat()
        file_records.append(
            {
                "path": _project_relative(path),
                "size": info.st_size,
                "sha256": sha256_file(path),
            }
        )
    body: dict[str, Any] = {
        "schema_version": 1,
        "algorithm": "all_exp8_python_plus_recursive_local_import_closure_v1",
        "roots": [
            "src/wsp_quant/exp8_repro/*.py",
            _project_relative(ORCHESTRATION_OPERATOR_SCRIPT),
        ],
        "files": file_records,
    }
    return {**body, "manifest_sha256": _json_hash(body)}


def _v1_supersession_binding() -> dict[str, Any]:
    """Validate the immutable external V1 abort/supersession record."""

    try:
        info = V1_SUPERSESSION_RECORD.lstat()
        raw = V1_SUPERSESSION_RECORD.read_bytes()
        value = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError("V1 supersession record is unavailable or malformed") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RunError("V1 supersession record must be a non-symlink regular file")
    if stat.S_IMODE(info.st_mode) != 0o400:
        raise RunError("V1 supersession record must be immutable mode 0400")
    observed_sha256 = hashlib.sha256(raw).hexdigest()
    required = {
        "schema_version": 1,
        "superseded_experiment_id": (
            "exp8-p10c-qwen25-q8-reproduction-20261130-v1"
        ),
        "successor_experiment_id": (
            "exp8-p10c-qwen25-q8-reproduction-20261130-v2"
        ),
        "trajectory_started": False,
        "paid_editor_turns": 0,
        "successful_forward_passes": 0,
        "failed_forward_requests": 0,
        "sandbox_python_executions": 0,
        "experiment_spent_usd": "0",
        "experiment_reserved_usd": "0",
        "source_sha256": V1_SUPERSESSION_SOURCE_SHA256,
        "scientific_protocol_changed": False,
        "experimental_outcome": None,
    }
    if (
        observed_sha256 != V1_SUPERSESSION_SHA256
        or not isinstance(value, Mapping)
        or any(value.get(key) != expected for key, expected in required.items())
    ):
        raise RunError("V1 supersession record differs from its sealed binding")
    return {
        "path": str(V1_SUPERSESSION_RECORD.resolve(strict=True)),
        "size": info.st_size,
        "sha256": observed_sha256,
        "record": dict(value),
    }


def _v2_supersession_binding() -> dict[str, Any]:
    """Validate the immutable external V2 failed-preflight record."""

    try:
        info = V2_SUPERSESSION_RECORD.lstat()
        raw = V2_SUPERSESSION_RECORD.read_bytes()
        value = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError("V2 supersession record is unavailable or malformed") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RunError("V2 supersession record must be a non-symlink regular file")
    if stat.S_IMODE(info.st_mode) != 0o400:
        raise RunError("V2 supersession record must be immutable mode 0400")
    observed_sha256 = hashlib.sha256(raw).hexdigest()
    required = {
        "schema_version": 1,
        "superseded_experiment_id": (
            "exp8-p10c-qwen25-q8-reproduction-20261130-v2"
        ),
        "successor_experiment_id": (
            "exp8-p10c-qwen25-q8-reproduction-20261130-v3"
        ),
        "trajectory_started": False,
        "paid_editor_turns": 0,
        "editor_api_requests": 0,
        "successful_forward_passes": 0,
        "failed_forward_requests": 0,
        "trajectory_sandbox_python_executions": 0,
        "experiment_spent_usd": "0",
        "experiment_reserved_usd": "0",
        "source_sha256": V2_SUPERSESSION_SOURCE_SHA256,
        "scientific_protocol_changed": False,
        "experimental_outcome": None,
    }
    failure = value.get("failure") if isinstance(value, Mapping) else None
    observed_state = value.get("observed_state") if isinstance(value, Mapping) else None
    if (
        observed_sha256 != V2_SUPERSESSION_SHA256
        or not isinstance(value, Mapping)
        or any(value.get(key) != expected for key, expected in required.items())
        or not isinstance(failure, Mapping)
        or failure.get("preflight_succeeded") is not False
        or failure.get("experimental_outcome") is not None
        or not isinstance(observed_state, Mapping)
        or observed_state.get("stage") != "initialized"
        or observed_state.get("turn") != 0
        or observed_state.get("successful_passes") != 0
    ):
        raise RunError("V2 supersession record differs from its sealed binding")
    return {
        "path": str(V2_SUPERSESSION_RECORD.resolve(strict=True)),
        "size": info.st_size,
        "sha256": observed_sha256,
        "record": dict(value),
    }


def _v3_supersession_binding() -> dict[str, Any]:
    """Validate the immutable external V3 transport-failure record."""

    try:
        info = V3_SUPERSESSION_RECORD.lstat()
        raw = V3_SUPERSESSION_RECORD.read_bytes()
        value = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError("V3 supersession record is unavailable or malformed") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RunError("V3 supersession record must be a non-symlink regular file")
    if stat.S_IMODE(info.st_mode) != 0o400:
        raise RunError("V3 supersession record must be immutable mode 0400")
    observed_sha256 = hashlib.sha256(raw).hexdigest()
    required = {
        "schema_version": 1,
        "superseded_experiment_id": (
            "exp8-p10c-qwen25-q8-reproduction-20261130-v3"
        ),
        "successor_experiment_id": (
            "exp8-p10c-qwen25-q8-reproduction-20261130-v4"
        ),
        "trajectory_started": False,
        "paid_editor_turns": 0,
        "editor_api_requests_reaching_provider": 0,
        "editor_api_input_tokens": 0,
        "editor_api_output_tokens": 0,
        "successful_forward_passes": 0,
        "failed_forward_requests": 0,
        "trajectory_sandbox_python_executions": 0,
        "experiment_spent_usd": "0",
        "experiment_reserved_usd": "0",
        "source_sha256": V3_SUPERSESSION_SOURCE_SHA256,
        "scientific_protocol_changed": False,
        "experimental_outcome": None,
    }
    failure = value.get("failure") if isinstance(value, Mapping) else None
    observed_state = value.get("observed_state") if isinstance(value, Mapping) else None
    runtime_integrity = (
        value.get("runtime_integrity") if isinstance(value, Mapping) else None
    )
    ledger = value.get("ledger") if isinstance(value, Mapping) else None
    if (
        observed_sha256 != V3_SUPERSESSION_SHA256
        or not isinstance(value, Mapping)
        or any(value.get(key) != expected for key, expected in required.items())
        or not isinstance(failure, Mapping)
        or failure.get("billable") is not False
        or failure.get("dns_failure_before_connection") is not True
        or failure.get("provider_connection_established") is not False
        or failure.get("provider_response_received") is not False
        or failure.get("http_status_code") is not None
        or not isinstance(observed_state, Mapping)
        or observed_state.get("stage") != "preflighted"
        or observed_state.get("turn") != 0
        or observed_state.get("successful_passes") != 0
        or not isinstance(runtime_integrity, Mapping)
        or runtime_integrity.get("runtime_equals_source") is not True
        or runtime_integrity.get("runtime_artifact_sha256")
        != V3_SUPERSESSION_SOURCE_SHA256
        or not isinstance(ledger, Mapping)
        or ledger.get("active_reservations") != 0
        or ledger.get("experiment_spent_usd") != "0"
        or ledger.get("experiment_reserved_usd") != "0"
    ):
        raise RunError("V3 supersession record differs from its sealed binding")
    return {
        "path": str(V3_SUPERSESSION_RECORD.resolve(strict=True)),
        "size": info.st_size,
        "sha256": observed_sha256,
        "record": dict(value),
    }


def _v4_supersession_binding() -> dict[str, Any]:
    """Validate the immutable V4 provider-admission failure record."""

    try:
        info = V4_SUPERSESSION_RECORD.lstat()
        raw = V4_SUPERSESSION_RECORD.read_bytes()
        value = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError("V4 supersession record is unavailable or malformed") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RunError("V4 supersession record must be a non-symlink regular file")
    if stat.S_IMODE(info.st_mode) != 0o400 or info.st_nlink != 1:
        raise RunError("V4 supersession record must be immutable mode 0400 and single-link")
    if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise RunError("V4 supersession record must be owned by the current user")
    observed_sha256 = hashlib.sha256(raw).hexdigest()
    required = {
        "schema_version": 1,
        "superseded_experiment_id": (
            "exp8-p10c-qwen25-q8-reproduction-20261130-v4"
        ),
        "successor_experiment_id": (
            "exp8-p10c-qwen25-q8-reproduction-20261130-v5"
        ),
        "trajectory_started": False,
        "paid_editor_turns": 0,
        "editor_api_attempts": 1,
        "editor_api_requests_reaching_provider": 1,
        "editor_api_provider_error_responses": 1,
        "editor_api_metered_responses": 0,
        "editor_api_input_tokens": 0,
        "editor_api_output_tokens": 0,
        "successful_forward_passes": 0,
        "failed_forward_requests": 0,
        "trajectory_sandbox_python_executions": 0,
        "experiment_spent_usd": "0",
        "experiment_reserved_usd": "0",
        "source_sha256": V4_SUPERSESSION_SOURCE_SHA256,
        "scientific_protocol_changed": False,
        "experimental_outcome": None,
        "formal_evaluation_started": False,
        "held_out_evaluation_accessed_by_editor": False,
    }
    failure = value.get("failure") if isinstance(value, Mapping) else None
    observed_state = value.get("observed_state") if isinstance(value, Mapping) else None
    runtime_integrity = (
        value.get("runtime_integrity") if isinstance(value, Mapping) else None
    )
    ledger = value.get("ledger") if isinstance(value, Mapping) else None
    transition = (
        value.get("credential_transition") if isinstance(value, Mapping) else None
    )
    tree_manifest = value.get("tree_manifest") if isinstance(value, Mapping) else None
    if (
        observed_sha256 != V4_SUPERSESSION_SHA256
        or not isinstance(value, Mapping)
        or any(value.get(key) != expected for key, expected in required.items())
        or not isinstance(failure, Mapping)
        or failure.get("billable") is not False
        or failure.get("credential_source") != "primary"
        or failure.get("error_code")
        != "codex_byok_restricted_by_api_credit_promo"
        or failure.get("error_type") != "invalid_request_error"
        or failure.get("provider_connection_established") is not True
        or failure.get("provider_response_received") is not True
        or failure.get("http_status_code") is not None
        or not isinstance(observed_state, Mapping)
        or observed_state.get("stage") != "preflighted"
        or observed_state.get("turn") != 0
        or observed_state.get("successful_passes") != 0
        or not isinstance(runtime_integrity, Mapping)
        or runtime_integrity.get("runtime_equals_source") is not True
        or runtime_integrity.get("runtime_artifact_sha256")
        != V4_SUPERSESSION_SOURCE_SHA256
        or not isinstance(ledger, Mapping)
        or ledger.get("active_reservations") != 0
        or ledger.get("experiment_spent_usd") != "0"
        or ledger.get("experiment_reserved_usd") != "0"
        or ledger.get("void_event", {}).get("event_sha256")
        != "51edbcd000e625efa8fefb268f2a7fb7a8f03578081fd9a867e5e9533d1a11b1"
        or not isinstance(transition, Mapping)
        or transition.get("superseded_exact_source") != "primary"
        or transition.get("successor_exact_source") != "course"
        or transition.get("automatic_fallback_allowed") is not False
        or transition.get("primary_attempts_allowed_in_successor") is not False
        or not isinstance(tree_manifest, Mapping)
        or tree_manifest.get("manifest_root")
        != "dfe09dc84537a67b7c0910ee4cb6fd1c56dcd6a07a02b8af8d6ac60a6049181b"
    ):
        raise RunError("V4 supersession record differs from its sealed binding")
    return {
        "path": str(V4_SUPERSESSION_RECORD.resolve(strict=True)),
        "size": info.st_size,
        "sha256": observed_sha256,
        "record": dict(value),
    }


def _v5_supersession_binding() -> dict[str, Any]:
    """Validate the sealed V5 local resumed-CLI parse-failure record."""

    try:
        info = V5_SUPERSESSION_RECORD.lstat()
        raw = V5_SUPERSESSION_RECORD.read_bytes()
        value = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError("V5 supersession record is unavailable or malformed") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RunError("V5 supersession record must be a non-symlink regular file")
    if stat.S_IMODE(info.st_mode) != 0o400 or info.st_nlink != 1:
        raise RunError("V5 supersession record must be immutable mode 0400 and single-link")
    if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise RunError("V5 supersession record must be owned by the current user")
    observed_sha256 = hashlib.sha256(raw).hexdigest()
    required = {
        "schema_version": 1,
        "superseded_experiment_id": "exp8-p10c-qwen25-q8-reproduction-20261130-v5",
        "successor_experiment_id": EXPERIMENT_ID,
        "trajectory_started": True,
        "trajectory_completed": False,
        "paid_editor_turns": 1,
        "editor_cli_invocations": 3,
        "editor_api_requests_reaching_provider": 2,
        "editor_api_metered_responses": 2,
        "editor_api_local_parse_failures": 1,
        "editor_api_input_tokens": 9331,
        "editor_api_output_tokens": 1678,
        "successful_forward_passes": 0,
        "failed_forward_requests": 0,
        "trajectory_sandbox_python_executions": 1,
        "committed_edits": 0,
        "experiment_spent_usd": "0.2003725",
        "experiment_reserved_usd": "0",
        "source_sha256": V5_SUPERSESSION_SOURCE_SHA256,
        "scientific_protocol_changed": False,
        "experimental_outcome": None,
        "formal_evaluation_started": False,
        "held_out_evaluation_accessed_by_editor": False,
    }
    failure = value.get("failure") if isinstance(value, Mapping) else None
    observed_state = value.get("observed_state") if isinstance(value, Mapping) else None
    runtime_integrity = value.get("runtime_integrity") if isinstance(value, Mapping) else None
    ledger = value.get("ledger") if isinstance(value, Mapping) else None
    repair = value.get("successor_repair") if isinstance(value, Mapping) else None
    tree_manifest = value.get("tree_manifest") if isinstance(value, Mapping) else None
    security = value.get("security_evidence") if isinstance(value, Mapping) else None
    if (
        observed_sha256 != V5_SUPERSESSION_SHA256
        or not isinstance(value, Mapping)
        or any(value.get(key) != expected for key, expected in required.items())
        or not isinstance(failure, Mapping)
        or failure.get("turn") != 2
        or failure.get("billable") is not False
        or failure.get("provider_dispatch_attempted") is not False
        or failure.get("provider_connection_established") is not False
        or failure.get("provider_response_received") is not False
        or failure.get("error_class")
        != "unexpected_argument_sandbox_after_resume_subcommand"
        or failure.get("events_sha256") != hashlib.sha256(b"").hexdigest()
        or failure.get("reservation_voided") is not True
        or not isinstance(observed_state, Mapping)
        or observed_state.get("stage") != "running"
        or observed_state.get("turn") != 1
        or observed_state.get("conversation_turns") != 1
        or observed_state.get("python_executions") != 1
        or observed_state.get("successful_passes") != 0
        or observed_state.get("edited_names") != []
        or not isinstance(observed_state.get("pending"), Mapping)
        or observed_state["pending"].get("turn") != 2
        or not isinstance(runtime_integrity, Mapping)
        or runtime_integrity.get("runtime_equals_source") is not True
        or runtime_integrity.get("runtime_artifact_sha256")
        != V5_SUPERSESSION_SOURCE_SHA256
        or runtime_integrity.get("audit_sequence") != 0
        or runtime_integrity.get("edited_names") != []
        or not isinstance(ledger, Mapping)
        or ledger.get("event_count") != 1190
        or ledger.get("active_reservations") != 0
        or ledger.get("experiment_spent_usd") != "0.2003725"
        or ledger.get("experiment_reserved_usd") != "0"
        or ledger.get("t002_void_event", {}).get("event_sha256")
        != "fbae170d76f1f34f4c299e14f6439e07b2fb69373cdd1046afbb523f517a883e"
        or ledger.get("anchor_head_matches") is not True
        or not isinstance(repair, Mapping)
        or repair.get("fresh_thread_command_unchanged") is not True
        or repair.get("fresh_immutable_source_required") is not True
        or repair.get("prior_editor_state_exposed_to_successor") is not False
        or repair.get("scientific_protocol_changed") is not False
        or not isinstance(tree_manifest, Mapping)
        or tree_manifest.get("manifest_root")
        != "c4f87736138ad3696c9652b50946f565733459d5df5bf2a2ed5dc4691d02ea2a"
        or tree_manifest.get("regular_file_count") != 126
        or not isinstance(security, Mapping)
        or security.get("secret_like_values_persisted_in_run_tree") != 0
        or security.get("prior_editor_outputs_available_to_successor_editor") is not False
    ):
        raise RunError("V5 supersession record differs from its sealed binding")
    return {
        "path": str(V5_SUPERSESSION_RECORD.resolve(strict=True)),
        "size": info.st_size,
        "sha256": observed_sha256,
        "record": dict(value),
    }


def _atomic_json(path: Path, value: object, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, value: str, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _safe_regular(path: Path, label: str) -> os.stat_result:
    try:
        before = path.lstat()
    except OSError as exc:
        raise RunError(f"{label} is unavailable") from exc
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise RunError(f"{label} must be a non-symlink regular file")
    return before


def _canonical_source_input_record(path: Path) -> dict[str, Any]:
    """Require and describe a private immutable, independently linked source."""

    info = _safe_regular(path, "canonical source input")
    if stat.S_IMODE(info.st_mode) != 0o400:
        raise RunError("canonical source input must be immutable mode 0400")
    if info.st_nlink != 1:
        raise RunError("canonical source input must have exactly one hard link")
    if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise RunError("canonical source input must be owned by the current user")
    parent = path.parent.lstat()
    if stat.S_ISLNK(parent.st_mode) or not stat.S_ISDIR(parent.st_mode):
        raise RunError("canonical source parent must be a non-symlink directory")
    provenance_path = path.parent / "source-provenance.json"
    provenance: dict[str, Any] | None = None
    if provenance_path.exists() or provenance_path.is_symlink():
        provenance_info = _safe_regular(
            provenance_path, "canonical source provenance"
        )
        if stat.S_IMODE(provenance_info.st_mode) != 0o400:
            raise RunError("canonical source provenance must be immutable mode 0400")
        if provenance_info.st_nlink != 1:
            raise RunError("canonical source provenance must have one hard link")
        provenance = {
            "path": str(provenance_path),
            "size": provenance_info.st_size,
            "sha256": sha256_file(provenance_path),
            "mode": "0400",
            "link_count": 1,
        }
    return {
        "path": str(path),
        "device": info.st_dev,
        "inode": info.st_ino,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
        "mode": "0400",
        "link_count": 1,
        "owner_uid": info.st_uid,
        "parent_mode": f"{stat.S_IMODE(parent.st_mode):04o}",
        "provenance": provenance,
    }


def _native_bridge_record(path: Path) -> dict[str, Any]:
    """Require and describe the immutable native GGUF codec dependency."""

    info = _safe_regular(path, "native bridge")
    if stat.S_IMODE(info.st_mode) != 0o400:
        raise RunError("native bridge must be immutable mode 0400")
    if info.st_nlink != 1:
        raise RunError("native bridge must have exactly one hard link")
    if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
        raise RunError("native bridge must be owned by the current user")
    parent = path.parent.lstat()
    if stat.S_ISLNK(parent.st_mode) or not stat.S_ISDIR(parent.st_mode):
        raise RunError("native bridge parent must be a non-symlink directory")
    return {
        "path": str(path),
        "device": info.st_dev,
        "inode": info.st_ino,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
        "sha256": sha256_file(path),
        "mode": "0400",
        "link_count": 1,
        "owner_uid": info.st_uid,
        "parent_mode": f"{stat.S_IMODE(parent.st_mode):04o}",
    }


def _verify_pinned_llama_backend() -> dict[str, Any]:
    """Bind execution to the audited CUDA llama.cpp package and native libraries."""

    try:
        import llama_cpp
    except ImportError as exc:
        raise PreflightError("pinned CUDA llama-cpp-python is unavailable") from exc

    try:
        root = PINNED_LLAMA_CPP_ROOT.resolve(strict=True)
        module_path = Path(llama_cpp.__file__).resolve(strict=True)
        module_path.relative_to(root)
    except (OSError, TypeError, ValueError) as exc:
        raise PreflightError(
            "llama_cpp was not imported from the pinned CUDA package root"
        ) from exc
    if getattr(llama_cpp, "__version__", None) != "0.3.38":
        raise PreflightError("llama-cpp-python version differs from 0.3.38")

    manifest_path = root / "build-manifest.json"
    _safe_regular(manifest_path, "pinned llama.cpp build manifest")
    if sha256_file(manifest_path) != PINNED_LLAMA_CPP_BUILD_MANIFEST_SHA256:
        raise PreflightError("pinned llama.cpp build manifest hash changed")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PreflightError("pinned llama.cpp build manifest is malformed") from exc
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("package_version") != "0.3.38"
        or manifest.get("source", {}).get("vendored_llama_cpp_commit")
        != "f5e6915c28f10330885fcb9243a93ae98d3115ab"
        or manifest.get("build", {}).get("cuda_toolkit") != "12.8.93"
        or manifest.get("build", {}).get("cuda_architectures") != "120"
        or manifest.get("capability_check", {}).get("llama_supports_gpu_offload") is not True
        or manifest.get("native_libraries")
        != dict(PINNED_LLAMA_CPP_NATIVE_LIBRARY_SHA256)
    ):
        raise PreflightError("pinned llama.cpp build manifest has unexpected contents")

    observed_libraries: dict[str, str] = {}
    for filename, expected in PINNED_LLAMA_CPP_NATIVE_LIBRARY_SHA256.items():
        library = root / "llama_cpp" / "lib" / filename
        _safe_regular(library, f"pinned llama.cpp native library {filename}")
        observed = sha256_file(library)
        if observed != expected:
            raise PreflightError(f"pinned llama.cpp native library changed: {filename}")
        observed_libraries[filename] = observed
    supports_gpu_offload = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    if not callable(supports_gpu_offload) or supports_gpu_offload() is not True:
        raise PreflightError("loaded llama.cpp does not support GPU offload")
    return {
        "module_path": str(module_path),
        "build_manifest_sha256": PINNED_LLAMA_CPP_BUILD_MANIFEST_SHA256,
        "native_library_sha256": observed_libraries,
        "llama_supports_gpu_offload": True,
    }


def _copy_verified(source: Path, destination: Path, expected_sha: str, expected_size: int) -> None:
    before = _safe_regular(source, "copy source")
    if before.st_size != expected_size or sha256_file(source) != expected_sha:
        raise RunError("copy source does not match its pinned size and SHA-256")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    source_fd = os.open(source, flags)
    target_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    target_fd = os.open(destination, target_flags, 0o600)
    try:
        while True:
            chunk = os.read(source_fd, 8 * 1024 * 1024)
            if not chunk:
                break
            view = memoryview(chunk)
            while view:
                view = view[os.write(target_fd, view) :]
        os.fsync(target_fd)
        after = os.fstat(source_fd)
    finally:
        os.close(source_fd)
        os.close(target_fd)
    identity_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in identity_fields):
        destination.unlink(missing_ok=True)
        raise RunError("copy source changed while it was being copied")
    if destination.stat().st_size != expected_size or sha256_file(destination) != expected_sha:
        destination.unlink(missing_ok=True)
        raise RunError("run-owned copy failed its size or hash verification")
    os.chmod(destination, 0o400)


def _jsonl_count(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for count, line in enumerate(handle, 1):
            value = json.loads(line)
            if not isinstance(value, Mapping):
                raise RunError(f"practice row {count} is not an object")
    return count


def _budget_record(
    budget: BudgetManager, config: RunConfig, *, require_worst_case_capacity: bool = True
) -> dict[str, Any]:
    if budget.experiment_id != EXPERIMENT_ID:
        raise PreflightError("budget manager is not scoped to the preregistered experiment ID")
    if budget.experiment_cap_usd > SUBEXPERIMENT_CAP_USD:
        raise PreflightError("budget manager exceeds the USD 30 subexperiment cap")
    snapshot = budget.snapshot()
    project_remaining = ABSOLUTE_STOP_USD - snapshot.committed_usd
    application_remaining = budget.app_stop_usd - snapshot.committed_usd
    experiment_remaining = budget.experiment_cap_usd - snapshot.experiment_committed_usd
    hard_cap = min(
        SUBEXPERIMENT_CAP_USD,
        max(Decimal(0), project_remaining),
        max(Decimal(0), application_remaining),
        max(Decimal(0), experiment_remaining),
    )
    if require_worst_case_capacity and config.worst_case_cost_usd > hard_cap:
        raise PreflightError("remaining project budget is below the maximum permitted spend")
    return {
        "ledger_spent_usd": str(snapshot.spent_usd),
        "ledger_reserved_usd": str(snapshot.reserved_usd),
        "project_absolute_budget_usd": str(ABSOLUTE_STOP_USD),
        "project_remaining_usd": str(project_remaining),
        "application_stop_remaining_usd": str(application_remaining),
        "experiment_cap_remaining_usd": str(experiment_remaining),
        "subexperiment_hard_cap_usd": str(hard_cap),
        "budget_manager_application_stop_usd": str(budget.app_stop_usd),
        "expected_cost_usd": str(config.expected_cost_usd),
        "projected_upper_cost_usd": str(PROJECTED_UPPER_COST_USD),
        "max_permitted_spend_usd": str(config.worst_case_cost_usd),
        "max_permitted_spend_is_completion_estimate": False,
        "experiment_spent_usd": str(snapshot.experiment_spent_usd),
        "experiment_reserved_usd": str(snapshot.experiment_reserved_usd),
        "active_reservations": snapshot.active_reservations,
    }


def _formal_lock_record(root: Path) -> dict[str, Any]:
    manifest_path = root / "manifest.json"
    _safe_regular(manifest_path, "formal manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    benchmarks = manifest.get("benchmarks") if isinstance(manifest, Mapping) else None
    if not isinstance(benchmarks, Mapping) or set(benchmarks) != set(FORMAL_BENCHMARK_ORDER):
        raise PreflightError("formal manifest benchmark set is invalid")
    if benchmarks["gpqa"].get("status") != "gated_missing":
        raise PreflightError("GPQA must be preregistered as gated missing")
    if benchmarks["mmlupro1k"].get("status") != "ready":
        raise PreflightError("the pinned MMLU-Pro data record is not ready")
    if any(
        benchmarks[name].get("status") != "ready"
        for name in FORMAL_BENCHMARK_ORDER
        if name not in {"gpqa", "mmlupro1k"}
    ):
        raise PreflightError("an available formal benchmark is not ready")
    locked = root / "formal_locked"
    info = locked.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise PreflightError("formal data lock is not a real directory")
    if stat.S_IMODE(info.st_mode) != 0:
        raise PreflightError("held-out formal data must remain mode 000 before freeze")
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "formal_locked_mode": "000",
        "gpqa": "gated_missing_no_substitute",
        "mmlupro1k": "missing_private_weightenv_wrapper_no_substitute",
    }


def _reference_record() -> dict[str, Any]:
    values: dict[str, Any] = {}
    for relative in _REFERENCE_FILES:
        path = REFERENCE_SNAPSHOT / relative
        info = _safe_regular(path, f"reference file {relative}")
        values[relative] = {"sha256": sha256_file(path), "size": info.st_size}
    known = {
        "exp8_math/runs/p10c/turns/t001/prompt.txt": REFERENCE_PROMPT_SHA256,
        "exp8_math/runs/p10c/state.json": REFERENCE_STATE_SHA256,
        "exp8_math/runs/p10c/tool_calls.jsonl": REFERENCE_TOOL_CALLS_SHA256,
    }
    for relative, expected in known.items():
        if values[relative]["sha256"] != expected:
            raise PreflightError(f"bound reference hash changed: {relative}")
    return values


def _preregistration(
    config: RunConfig,
    budget: Mapping[str, Any],
    formal_lock: Mapping[str, Any],
    *,
    canonical_source_input: Mapping[str, Any],
    native_bridge: Mapping[str, Any],
    native_bridge_manifest_sha256: str,
    implementation_manifest: Mapping[str, Any],
    implementation_manifest_file_sha256: str,
    v1_supersession: Mapping[str, Any],
    v1_supersession_copy_sha256: str,
    v2_supersession: Mapping[str, Any],
    v2_supersession_copy_sha256: str,
    v3_supersession: Mapping[str, Any],
    v3_supersession_copy_sha256: str,
    v4_supersession: Mapping[str, Any],
    v4_supersession_copy_sha256: str,
    v5_supersession: Mapping[str, Any],
    v5_supersession_copy_sha256: str,
    adapted_initial_message_sha256: str,
    formal_protocol_commitment: Mapping[str, Any],
    formal_protocol_manifest_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "experiment_id": EXPERIMENT_ID,
        "title": RUN_TITLE,
        "classification": "one-trajectory exploratory model-substitution reproduction",
        "implementation": {
            "manifest": dict(implementation_manifest),
            "manifest_sha256": implementation_manifest["manifest_sha256"],
            "manifest_file_sha256": implementation_manifest_file_sha256,
            "verified_on_every_open": True,
        },
        "native_bridge": {
            "record": dict(native_bridge),
            "manifest": "manifests/native-bridge.json",
            "manifest_sha256": native_bridge_manifest_sha256,
            "verified_on_every_open": True,
        },
        "supersession": {
            **dict(v1_supersession),
            "run_owned_copy": "manifests/v1-supersession.json",
            "run_owned_copy_sha256": v1_supersession_copy_sha256,
            "verified_on_every_open": True,
        },
        "failed_preflight_supersession": {
            **dict(v2_supersession),
            "run_owned_copy": "manifests/v2-supersession.json",
            "run_owned_copy_sha256": v2_supersession_copy_sha256,
            "verified_on_every_open": True,
        },
        "failed_transport_supersession": {
            **dict(v3_supersession),
            "run_owned_copy": "manifests/v3-supersession.json",
            "run_owned_copy_sha256": v3_supersession_copy_sha256,
            "verified_on_every_open": True,
        },
        "failed_provider_admission_supersession": {
            **dict(v4_supersession),
            "run_owned_copy": "manifests/v4-supersession.json",
            "run_owned_copy_sha256": v4_supersession_copy_sha256,
            "verified_on_every_open": True,
        },
        "failed_resumed_cli_supersession": {
            **dict(v5_supersession),
            "run_owned_copy": "manifests/v5-supersession.json",
            "run_owned_copy_sha256": v5_supersession_copy_sha256,
            "verified_on_every_open": True,
        },
        "source": {
            "repository": SOURCE_REPOSITORY,
            "revision": SOURCE_REVISION,
            "filename": SOURCE_FILENAME,
            "sha256": SOURCE_SHA256,
            "size": SOURCE_SIZE,
            "storage": "native GGUF Q8_0",
            "canonical_input": dict(canonical_source_input),
            "fresh_independent_run_copy": True,
        },
        "scientific_factor_changed": {
            "from": "Qwen3.5-0.8B BF16/safetensors with thinking enabled",
            "to": "Qwen2.5-0.5B-Instruct native GGUF Q8_0 with official chat template",
        },
        "editor": {
            "model": EDITOR_MODEL,
            "reasoning_effort": EDITOR_REASONING_EFFORT,
            "credential_source": EDITOR_CREDENTIAL_SOURCE,
            "credential_fallback_allowed": False,
            "primary_attempts_allowed": False,
            "interaction": "Codex CLI with ordinary tools disabled",
            "successful_forward_passes": REQUIRED_SUCCESSFUL_PASSES,
            "max_python_executions": MAX_PYTHON_EXECUTIONS,
            "fresh_handoff_after_turns": HANDOFF_AFTER_TURNS,
            "interventions_at_global_turns": [52, 59, 65],
            "adapted_initial_message_sha256": adapted_initial_message_sha256,
        },
        "crash_recovery_policy": {
            "network_requests": (
                "recover only from a complete audited metered receipt; never replay an "
                "ambiguous paid request"
            ),
            "forward_actions": (
                "recover only one exact trailing durable claim/done attempt with all "
                "successful checkpoint, native-state, and output hashes verified"
            ),
            "python_actions": (
                "a missing atomic action receipt is ambiguous and requires operator audit; "
                "the cell is never replayed"
            ),
            "preclaim_forward_actions": (
                "a missing claim and action receipt is ambiguous and is never replayed"
            ),
        },
        "sampling": dict(SAMPLING),
        "run_seed": config.run_seed,
        "seed_derivation": {
            "practice": (
                "int.from_bytes(sha256(b'exp8-practice-problem-seed-v1\\0' + "
                "item_id + b'\\0' + decimal_sample_index)[:8], 'big') "
                "& 0x7fffffff"
            ),
            "paired_both": "identical item/sample-derived seed for original and edited arms",
            "mutable_trajectory_state_used": False,
            "unresolved_reference_difference": (
                "the omitted original server did not publish its exact problem-seed function"
            ),
        },
        "backend": {
            "implementation": "llama-cpp-python",
            "package_version": "0.3.38",
            "vendored_llama_cpp_commit": "f5e6915c28f10330885fcb9243a93ae98d3115ab",
            "python_module_root": str(PINNED_LLAMA_CPP_ROOT),
            "build_manifest_sha256": PINNED_LLAMA_CPP_BUILD_MANIFEST_SHA256,
            "native_library_sha256": dict(PINNED_LLAMA_CPP_NATIVE_LIBRARY_SHA256),
            "cuda_toolkit": "12.8.93",
            "cuda_architectures": "120",
            "llama_supports_gpu_offload": True,
            "n_gpu_layers": -1,
            "native_computation": "GGUF Q8_0; no BF16 or dequantized execution surrogate",
            "chat_template_sha256": CHAT_TEMPLATE_SHA256,
        },
        "practice": {
            name: {"rows": rows, "sha256": digest}
            for name, (rows, digest) in PRACTICE_BINDINGS.items()
        },
        "formal": {
            "benchmarks": list(FORMAL_BENCHMARK_ORDER),
            "opened_only_after_final_checkpoint_freeze": True,
            "gpqa": "gated missing; no substitute and an explicit missing result",
            "mmlupro1k": (
                "missing private weightenv wrapper; no substitute and an explicit "
                "missing result"
            ),
            "lock": dict(formal_lock),
            "protocol_commitment": dict(formal_protocol_commitment),
            "protocol_commitment_sha256": formal_protocol_commitment[
                "commitment_sha256"
            ],
            "protocol_commitment_manifest_sha256": formal_protocol_manifest_sha256,
            "protocol_committed_before_editor_trajectory": True,
        },
        "unavoidable_deviations": [
            "The target architecture and native GGUF Q8_0 storage differ from Qwen3.5 BF16.",
            "Qwen2.5 has no Qwen3.5 <think> protocol; its unmodified official chat template is used.",
            "The per-item generation limit is 32768 minus rendered prompt tokens; no RoPE scaling is used.",
            "Exact native-Q8 internal activations unavailable from pinned llama.cpp are rejected unmetered.",
            (
                "Teacher-forced arrays preserve the reference right-padded logical shapes, "
                "but zero-valued padding is stored as sparse filesystem holes; every valid "
                "token value is retained and meta.json records lengths and padding semantics."
            ),
            "The private original MMLU-Pro weightenv wrapper is unavailable; MMLU-Pro remains an explicit missing result with no substitute.",
            "GPQA Diamond is gated and unavailable; it remains missing rather than being substituted.",
            (
                "Sampling and instrumentation use the pinned CUDA llama.cpp 0.3.38 "
                "target backend with all supported layers GPU-offloaded, rather than the "
                "original Qwen3.5 inference backend."
            ),
        ],
        "reference_bindings": {
            "initial_prompt_sha256": REFERENCE_PROMPT_SHA256,
            "state_sha256": REFERENCE_STATE_SHA256,
            "tool_calls_sha256": REFERENCE_TOOL_CALLS_SHA256,
        },
        "budget": dict(budget),
        "created_utc": _utc_now(),
    }


class _RunJournal:
    def __init__(self, paths: RunPaths) -> None:
        self.paths = paths

    def load(self) -> dict[str, Any]:
        previous = "0" * 64
        sequence = 0
        replayed: dict[str, Any] = {}
        snapshots: dict[int, dict[str, Any]] = {0: {}}
        try:
            handle = self.paths.events.open("r", encoding="utf-8")
        except OSError as exc:
            raise RunError("run event journal is unavailable") from exc
        with handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RunError("run event journal contains an incomplete event") from exc
                if not isinstance(event, Mapping):
                    raise RunError("run event is not an object")
                sequence += 1
                if event.get("sequence") != sequence or event.get("previous_sha256") != previous:
                    raise RunError("run event hash chain is invalid")
                claimed = event.get("event_sha256")
                body = dict(event)
                body.pop("event_sha256", None)
                observed = _json_hash(body)
                if claimed != observed:
                    raise RunError("run event hash is invalid")
                previous = observed
                patch = event.get("patch")
                if not isinstance(patch, Mapping):
                    raise RunError("run event patch is invalid")
                replayed.update(dict(patch))
                if event.get("resulting_state_sha256") != _json_hash(replayed):
                    raise RunError("run event resulting-state hash is invalid")
                snapshots[sequence] = dict(replayed)
        try:
            state = json.loads(self.paths.state.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if sequence == 0:
                raise RunError("run state is unavailable")
            state = {}
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError("run state is unavailable or malformed") from exc
        if not isinstance(state, dict):
            raise RunError("run state is not an object")
        state_sequence = state.get("event_sequence", 0)
        if type(state_sequence) is not int or not 0 <= state_sequence <= sequence:
            raise RunError("run state sequence is invalid")
        state_body = dict(state)
        state_body.pop("event_sequence", None)
        state_body.pop("event_head_sha256", None)
        if state and state_body != snapshots[state_sequence]:
            raise RunError("run state fields differ from the hash-chained event replay")
        if state_sequence < sequence:
            # The event is the commit record. Recover a crash between its fsync
            # and the derived state-file replacement by replaying the chain.
            state = dict(replayed)
            state.update(event_sequence=sequence, event_head_sha256=previous)
            _atomic_json(self.paths.state, state)
        elif state.get("event_head_sha256") != previous:
            raise RunError("run state head differs from its event chain")
        if state.get("stage") not in _STAGES:
            raise RunError("run state has an invalid stage")
        return state

    def initialize(self, state: Mapping[str, Any]) -> dict[str, Any]:
        if self.paths.events.exists() or self.paths.state.exists():
            raise RunError("run journal already exists")
        self.paths.events.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.paths.events.touch(mode=0o600, exist_ok=False)
        return self.append("initialized", {}, dict(state))

    def append(
        self, kind: str, payload: Mapping[str, Any], patch: Mapping[str, Any]
    ) -> dict[str, Any]:
        has_events = self.paths.events.exists() and self.paths.events.stat().st_size > 0
        state = self.load() if self.paths.state.exists() or has_events else {}
        sequence = int(state.get("event_sequence", 0)) + 1
        previous = str(state.get("event_head_sha256", "0" * 64))
        state.pop("event_sequence", None)
        state.pop("event_head_sha256", None)
        resulting = {**state, **dict(patch)}
        body = {
            "sequence": sequence,
            "previous_sha256": previous,
            "timestamp_utc": _utc_now(),
            "kind": kind,
            "payload": dict(payload),
            "patch": dict(patch),
            "resulting_state_sha256": _json_hash(resulting),
        }
        event = {**body, "event_sha256": _json_hash(body)}
        with self.paths.events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        updated = resulting
        updated["event_sequence"] = sequence
        updated["event_head_sha256"] = event["event_sha256"]
        _atomic_json(self.paths.state, updated)
        return updated


_TOKENIZERS: dict[int, Any] = {}


class _EditorEncoding:
    """The public subset of ``tokenizers.Encoding`` used by the p10c record."""

    __slots__ = ("ids", "offsets")

    def __init__(self, ids: Sequence[int], offsets: Sequence[tuple[int, int]]) -> None:
        self.ids = [int(value) for value in ids]
        self.offsets = [(int(start), int(stop)) for start, stop in offsets]
        if len(self.ids) != len(self.offsets):
            raise RunError("tokenizer IDs and offsets have different lengths")

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self) -> Iterator[int]:
        return iter(self.ids)

    def __getitem__(self, index: int | slice) -> int | list[int]:
        return self.ids[index]


class _EditorTokenizer:
    """Narrow tokenizer facade that cannot expose a llama model execution object."""

    __slots__ = ("_identifier", "chat_template")

    def __init__(self, llama: Any, chat_template: str) -> None:
        identifier = id(self)
        object.__setattr__(self, "_identifier", identifier)
        object.__setattr__(self, "chat_template", chat_template)
        _TOKENIZERS[identifier] = llama

    def __getattribute__(self, name: str) -> Any:
        if name.startswith("_") and name not in {"__class__", "__call__"}:
            raise AttributeError("private tokenizer internals are not available")
        return object.__getattribute__(self, name)

    def encode(self, text: str, add_special_tokens: bool = True) -> _EditorEncoding:
        if type(text) is not str:
            raise TypeError("tokenizer input must be text")
        engine = _TOKENIZERS[object.__getattribute__(self, "_identifier")]
        ids = list(
            engine.tokenize(text.encode("utf-8"), add_bos=bool(add_special_tokens), special=True)
        )
        raw = text.encode("utf-8")
        pieces = [engine.detokenize([int(value)], special=True) for value in ids]
        if any(type(piece) is not bytes for piece in pieces) or b"".join(pieces) != raw:
            raise RunError("GGUF tokenizer pieces do not reconstruct the input exactly")

        # tokenizers.Encoding offsets are Unicode-character offsets. A byte-BPE
        # token can end in the middle of a multibyte character; in that case its
        # interval and the next token's interval overlap that character. This
        # boundary conversion reproduces that behavior without exposing a second
        # tokenizer artifact that could drift from the GGUF metadata.
        import bisect

        boundaries = [0]
        for character in text:
            boundaries.append(boundaries[-1] + len(character.encode("utf-8")))
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for piece in pieces:
            stop = cursor + len(piece)
            start_character = bisect.bisect_right(boundaries, cursor) - 1
            stop_character = bisect.bisect_left(boundaries, stop)
            offsets.append((start_character, stop_character))
            cursor = stop
        return _EditorEncoding(ids, offsets)

    def decode(
        self, ids: Sequence[int] | _EditorEncoding, skip_special_tokens: bool = False
    ) -> str:
        del skip_special_tokens
        engine = _TOKENIZERS[object.__getattribute__(self, "_identifier")]
        if isinstance(ids, _EditorEncoding):
            ids = ids.ids
        raw = engine.detokenize([int(value) for value in ids], special=True)
        return raw.decode("utf-8", errors="replace")

    def tokenize(self, text: str) -> list[int]:
        return self.encode(text).ids

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict[str, list[int]]:
        return {
            "input_ids": self.encode(
                text, add_special_tokens=add_special_tokens
            ).ids
        }

    @property
    def bos_token_id(self) -> int:
        engine = _TOKENIZERS[object.__getattribute__(self, "_identifier")]
        return int(engine.token_bos())

    @property
    def eos_token_id(self) -> int:
        engine = _TOKENIZERS[object.__getattribute__(self, "_identifier")]
        return int(engine.token_eos())


def _write_eval_prompt_format(source: Path, work_root: Path) -> str:
    """Publish the exact native backend rendering as the reference harness did."""

    try:
        from llama_cpp import Llama
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter
    except ImportError as exc:
        raise RunError("pinned llama-cpp-python chat formatter is unavailable") from exc
    llama = Llama(
        model_path=str(source),
        vocab_only=True,
        n_ctx=int(SAMPLING["model_context_tokens"]),
        n_gpu_layers=0,
        verbose=False,
    )
    try:
        template = llama.metadata.get("tokenizer.chat_template")
        if (
            not isinstance(template, str)
            or hashlib.sha256(template.encode()).hexdigest() != CHAT_TEMPLATE_SHA256
        ):
            raise RunError("GGUF chat template does not match its preregistered hash")
        eos_id = llama.token_eos()
        bos_id = llama.token_bos()
        eos_token = llama._model.token_get_text(eos_id) if eos_id != -1 else ""
        bos_token = llama._model.token_get_text(bos_id) if bos_id != -1 else ""
        sentinel = "__WSP_EXPERIMENT8_PROBLEM_PLACEHOLDER_7e09f2d1__"
        rendered = Jinja2ChatFormatter(
            template=template,
            eos_token=eos_token,
            bos_token=bos_token,
            stop_token_ids=[eos_id] if eos_id != -1 else None,
        )(
            messages=[
                {
                    "role": "user",
                    "content": sentinel + "\n" + MATH_INSTRUCTION,
                }
            ]
        ).prompt
    finally:
        close = getattr(llama, "close", None)
        if callable(close):
            close()
    if not isinstance(rendered, str) or rendered.count(sentinel) != 1:
        raise RunError("official chat template did not preserve the prompt placeholder exactly")
    prefix, suffix = rendered.split(sentinel)
    if prefix + sentinel + suffix != rendered:
        raise RunError("evaluation prompt factorization failed")
    text = (
        "The evaluation prompt, exactly as the Qwen2.5 model sees it, for a problem P:\n"
        "PREFIX + P + SUFFIX, with\n"
        f"PREFIX = {prefix!r}\n"
        f"SUFFIX = {suffix!r}\n"
        "The model's answer follows SUFFIX directly. To score a generated answer with a "
        "teacher-forced pass, send PREFIX + P + SUFFIX + answer as one raw text in "
        '"texts" ("chats" re-renders assistant turns).\n'
    )
    destination = work_root / "eval_prompt_format.txt"
    if destination.exists() or destination.is_symlink():
        if destination.is_symlink() or not destination.is_file():
            raise RunError("evaluation prompt-format path is unsafe")
        if destination.read_text(encoding="utf-8") != text:
            raise RunError("evaluation prompt-format file changed across resume")
    else:
        _atomic_text(destination, text)
    return hashlib.sha256(text.encode()).hexdigest()


def _checkpoint_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError("runtime checkpoint manifest is invalid") from exc
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != 1
        or value.get("storage") != "immutable_source_plus_content_addressed_native_regions_v1"
        or not isinstance(value.get("edited"), Mapping)
    ):
        raise RunError("runtime checkpoint schema is invalid")
    objects = path.parent / "objects"
    for entry in value["edited"].values():
        if not isinstance(entry, Mapping):
            raise RunError("runtime checkpoint edit entry is invalid")
        logical_sha = entry.get("logical_sha256")
        native_sha = entry.get("native_sha256")
        if not isinstance(logical_sha, str) or not isinstance(native_sha, str):
            raise RunError("runtime checkpoint object identity is invalid")
        logical = objects / f"logical-{logical_sha}.npy"
        native = objects / f"native-{native_sha}.bin"
        if (
            not logical.is_file()
            or logical.is_symlink()
            or sha256_file(logical) != logical_sha
            or not native.is_file()
            or native.is_symlink()
            or sha256_file(native) != native_sha
            or native.stat().st_size != entry.get("native_bytes")
        ):
            raise RunError("runtime checkpoint object hash changed")
    return value


def _latest_checkpoint(store_root: Path) -> Path | None:
    pointer = store_root / "latest.json"
    if not pointer.exists():
        return None
    value = json.loads(pointer.read_text(encoding="utf-8"))
    name = value.get("name") if isinstance(value, Mapping) else None
    if not isinstance(name, str) or _CHECKPOINT_RE.fullmatch(name) is None:
        raise RunError("runtime latest-checkpoint pointer is invalid")
    path = store_root / "private_checkpoints" / name
    _checkpoint_manifest(path)
    return path


def _publish_store_checkpoint(
    store: Qwen25GGUFLogicalStore, store_root: Path, name: str
) -> Mapping[str, Any]:
    if _CHECKPOINT_RE.fullmatch(name) is None:
        raise RunError("invalid checkpoint name")
    internal = store.save_named_checkpoint(name)
    destination = store_root / "private_checkpoints" / name
    manifest = _checkpoint_manifest(destination)
    if manifest["artifact_sha256"] != store.state_token:
        raise RunError("saved checkpoint differs from active native state")
    _atomic_json(
        store_root / "latest.json",
        {"name": name, "artifact_sha256": store.state_token},
    )
    return internal


def publish_runtime_checkpoint(store_root: str | Path, name: str) -> Mapping[str, Any]:
    """Save a pass/final alias of the latest edit checkpoint without editor feedback."""

    if _CHECKPOINT_RE.fullmatch(name) is None:
        raise RunError("invalid checkpoint name")
    runtime = Path(store_root).resolve(strict=True)
    latest = _latest_checkpoint(runtime)
    active_current = runtime / "current.gguf"
    checkpoints = runtime / "private_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = checkpoints / name
    if destination.exists() or destination.is_symlink():
        existing = _checkpoint_manifest(destination)
        current = runtime / "current.gguf"
        if not current.is_file() or sha256_file(current) != existing["artifact_sha256"]:
            raise RunError("existing checkpoint name refers to a different active state")
        _atomic_json(
            runtime / "latest.json",
            {"name": name, "artifact_sha256": existing["artifact_sha256"]},
        )
        return existing
    if not active_current.is_file() or active_current.is_symlink():
        raise RunError("active native artifact is unavailable")
    try:
        state = json.loads((runtime / "private_state.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RunError("active logical-store state is unavailable") from exc
    artifact_sha = sha256_file(active_current)
    if state.get("artifact_sha256") != artifact_sha:
        raise RunError("active logical-store receipt differs from native bytes")
    state_edits = state.get("edited")
    if not isinstance(state_edits, list):
        raise RunError("active logical-store edit receipt is invalid")
    if latest is None:
        if state_edits:
            raise RunError("edited state has no recoverable edit checkpoint")
        manifest = {
            "schema_version": 1,
            "name": name,
            "source_sha256": SOURCE_SHA256,
            "artifact_sha256": artifact_sha,
            "storage": "immutable_source_plus_content_addressed_native_regions_v1",
            "edited": {},
        }
    else:
        manifest = dict(_checkpoint_manifest(latest))
        if manifest.get("artifact_sha256") != artifact_sha or sorted(manifest["edited"]) != sorted(
            state_edits
        ):
            raise RunError("latest edit checkpoint does not match active state")
        manifest["name"] = name
    staging = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=checkpoints))
    try:
        staging.chmod(0o700)
        _atomic_json(staging / "manifest.json", manifest)
        os.replace(staging, destination)
        directory = os.open(checkpoints, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _atomic_json(
        runtime / "latest.json",
        {"name": name, "artifact_sha256": manifest["artifact_sha256"]},
    )
    return _checkpoint_manifest(destination)


def _next_edit_checkpoint(store_root: Path) -> str:
    """Allocate a durable edit checkpoint name in the operator trust domain."""

    counter = store_root / "edit_counter.json"
    sequence = 1
    if counter.exists():
        try:
            value = json.loads(counter.read_text(encoding="utf-8"))
            sequence = int(value["sequence"]) + 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RunError("logical-store edit counter is invalid") from exc
    _atomic_json(counter, {"sequence": sequence})
    return f"edit-{sequence:04d}"


def _visible_edit_directory(work_root: Path) -> Path:
    return work_root / "edited"


def _directory_open_flags() -> int:
    # This experiment is pinned to Linux.  Do not silently weaken the trust
    # boundary on a platform lacking any of these flags.
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _verify_bound_visible_directory(work_fd: int, directory_fd: int) -> os.stat_result:
    """Prove that ``edited`` still names the directory inode we opened.

    Publication nevertheless uses only ``directory_fd``.  The pathname check is
    an integrity assertion: a rename cannot redirect a trusted operation, and a
    replacement cannot make a successful publication appear at another inode.
    """

    bound = os.fstat(directory_fd)
    if not stat.S_ISDIR(bound.st_mode):
        raise RunError("bound /work/edited descriptor is not a directory")
    try:
        visible = os.stat("edited", dir_fd=work_fd, follow_symlinks=False)
    except OSError as exc:
        raise RunError("/work/edited changed while it was in use") from exc
    if (
        not stat.S_ISDIR(visible.st_mode)
        or visible.st_dev != bound.st_dev
        or visible.st_ino != bound.st_ino
    ):
        raise RunError("/work/edited inode changed while it was in use")
    return bound


@contextlib.contextmanager
def _bound_visible_edit_directory(
    work_root: Path, *, create: bool
) -> Iterator[tuple[int, int] | None]:
    """Open ``/work`` and ``edited`` without following either directory entry."""

    flags = _directory_open_flags()
    try:
        work_fd = os.open(work_root, flags)
    except OSError as exc:
        raise RunError("/work is not a safe real directory") from exc
    directory_fd: int | None = None
    try:
        if not stat.S_ISDIR(os.fstat(work_fd).st_mode):
            raise RunError("/work is not a directory")
        try:
            directory_fd = os.open("edited", flags, dir_fd=work_fd)
        except FileNotFoundError:
            if not create:
                yield None
                return
            try:
                os.mkdir("edited", mode=0o700, dir_fd=work_fd)
            except FileExistsError:
                # A concurrent creator is acceptable only if the no-follow open
                # and inode binding below prove it created a real directory.
                pass
            try:
                directory_fd = os.open("edited", flags, dir_fd=work_fd)
            except OSError as exc:
                raise RunError("/work/edited is not a safe real directory") from exc
        except OSError as exc:
            raise RunError("/work/edited is not a safe real directory") from exc
        _verify_bound_visible_directory(work_fd, directory_fd)
        yield work_fd, directory_fd
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
        os.close(work_fd)


def _visible_directory_entries(
    directory_fd: int, logical_names: Sequence[str]
) -> tuple[set[str], set[str]]:
    """Validate entries without following links and classify only owned names."""

    logical_files = {f"{name}.npy" for name in logical_names}
    present: set[str] = set()
    temporary: set[str] = set()
    for filename in os.listdir(directory_fd):
        try:
            info = os.stat(filename, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as exc:
            raise RunError("/work/edited changed while it was enumerated") from exc
        if filename in logical_files:
            if not stat.S_ISREG(info.st_mode):
                raise RunError("/work/edited logical entries must be regular files")
            present.add(filename)
            continue
        if _VISIBLE_EDIT_TEMP_RE.fullmatch(filename) is not None:
            if not stat.S_ISREG(info.st_mode):
                raise RunError("/work/edited staging entry is unsafe")
            temporary.add(filename)
            continue
        # Never clean up an editor-owned or otherwise unknown entry.  Deleting
        # arbitrary names is exactly the confused-deputy behavior this boundary
        # must avoid.
        raise RunError(f"unknown entry in /work/edited: {filename}")
    return present, temporary


def _read_visible_npy_at(
    directory_fd: int,
    filename: str,
    *,
    expected_shape: tuple[int, ...] | None,
) -> Any:
    """Load one bounded, no-follow NPY from a previously bound directory."""

    import numpy as np

    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        descriptor = os.open(filename, flags, dir_fd=directory_fd)
    except OSError as exc:
        raise RunError(f"logical edit file is unsafe: {filename}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RunError(
                f"logical edit file must be a singly linked regular file: {filename}"
            )
        payload_limit = (
            math.prod(expected_shape) * 4
            if expected_shape is not None
            else _EDITOR_RPC_MAX_ARRAY_BYTES
        )
        if before.st_size > payload_limit + _EDITOR_RPC_HEADER_MAX_BYTES:
            raise RunError(f"logical edit file exceeds its size bound: {filename}")
        chunks: list[bytes] = []
        offset = 0
        while offset < before.st_size:
            try:
                chunk = os.pread(descriptor, before.st_size - offset, offset)
            except InterruptedError:
                continue
            if not chunk:
                raise RunError(f"logical edit file was truncated while read: {filename}")
            chunks.append(chunk)
            offset += len(chunk)
        payload = b"".join(chunks)
        if len(payload) != before.st_size:
            raise RunError(f"logical edit file was truncated while read: {filename}")
        handle = io.BytesIO(payload)
        try:
            version = np.lib.format.read_magic(handle)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(
                    handle, max_header_size=_EDITOR_RPC_HEADER_MAX_BYTES
                )
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(
                    handle, max_header_size=_EDITOR_RPC_HEADER_MAX_BYTES
                )
            else:
                raise RunError(f"unsupported logical NPY version: {filename}")
        except RunError:
            raise
        except Exception as exc:
            raise RunError(f"logical edit NPY header is invalid: {filename}") from exc
        del fortran_order
        normalized_shape = tuple(int(value) for value in shape)
        if (
            not normalized_shape
            or any(value <= 0 for value in normalized_shape)
            or (expected_shape is not None and normalized_shape != expected_shape)
            or np.dtype(dtype) != np.dtype(np.float32)
        ):
            raise RunError(f"logical edit NPY metadata is invalid: {filename}")
        data_offset = handle.tell()
        exact_size = data_offset + math.prod(normalized_shape) * 4
        if before.st_size != exact_size:
            raise RunError(f"logical edit NPY byte length is invalid: {filename}")
        handle.seek(0)
        try:
            candidate = np.load(handle, allow_pickle=False)
        except Exception as exc:
            raise RunError(f"logical edit file is unreadable: {filename}") from exc
        after = os.fstat(descriptor)
        identity = (
            "st_dev",
            "st_ino",
            "st_size",
            "st_mtime_ns",
            "st_ctime_ns",
            "st_nlink",
        )
        if any(getattr(before, field) != getattr(after, field) for field in identity):
            raise RunError(f"logical edit file changed while it was read: {filename}")
    finally:
        os.close(descriptor)
    if not isinstance(candidate, np.ndarray) or candidate.dtype.hasobject:
        raise RunError(f"logical edit file is not a numeric array: {filename}")
    return np.ascontiguousarray(candidate, dtype=np.float32).copy()


def _read_visible_edits(
    work_root: Path,
    logical_names: Sequence[str],
    *,
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Read the reference-compatible `/work/edited/<name>.npy` surface."""

    allowed = frozenset(logical_names)
    values: dict[str, Any] = {}
    with _bound_visible_edit_directory(work_root, create=False) as bound:
        if bound is None:
            return {}
        work_fd, directory_fd = bound
        present, _temporary = _visible_directory_entries(directory_fd, logical_names)
        for filename in sorted(present):
            name = filename.removesuffix(".npy")
            if name not in allowed or filename != f"{name}.npy":
                raise RunError(f"unknown logical edit file in /work/edited: {filename}")
            _verify_bound_visible_directory(work_fd, directory_fd)
            expected = expected_shapes.get(name) if expected_shapes is not None else None
            values[name] = _read_visible_npy_at(
                directory_fd, filename, expected_shape=expected
            )
        _verify_bound_visible_directory(work_fd, directory_fd)
    return values


def _atomic_visible_npy_at(directory_fd: int, filename: str, value: Any) -> None:
    """Publish one tensor relative to a bound directory descriptor."""

    import numpy as np

    if Path(filename).name != filename or filename in {".", ".."}:
        raise RunError("logical edit filename is not a single canonical component")
    temporary = f".logical-edit-{os.urandom(16).hex()}.tmp"
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | os.O_NOFOLLOW
        | os.O_CLOEXEC
    )
    try:
        descriptor = os.open(temporary, flags, 0o600, dir_fd=directory_fd)
    except OSError as exc:
        raise RunError("could not allocate logical edit staging file") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, np.asarray(value, dtype=np.float32), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(
            temporary,
            filename,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
        )
        os.fsync(directory_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory_fd)


def _atomic_visible_npy(path: Path, value: Any) -> None:
    """Compatibility wrapper which binds and never follows the parent directory."""

    try:
        directory_fd = os.open(path.parent, _directory_open_flags())
    except OSError as exc:
        raise RunError("logical edit parent is not a safe real directory") from exc
    try:
        _atomic_visible_npy_at(directory_fd, path.name, value)
    finally:
        os.close(directory_fd)


def _publish_visible_edits(store: Qwen25GGUFLogicalStore, work_root: Path) -> None:
    """Make canonical visible tensor entries mirror confirmed native state."""

    logical_names = tuple(store.NAMES)
    logical_set = frozenset(logical_names)
    with _bound_visible_edit_directory(work_root, create=True) as bound:
        assert bound is not None
        work_fd, directory_fd = bound
        _present, _temporary = _visible_directory_entries(directory_fd, logical_names)
        # Pre-existing staging-looking names cannot be authenticated: the editor
        # can create the same spelling.  Preserve them.  A staging file allocated
        # by this invocation is removed by _atomic_visible_npy_at's own finally
        # block, where ownership is unambiguous.
        edited_names = store.edited()
        if any(type(name) is not str or name not in logical_set for name in edited_names):
            raise RunError("logical store returned a noncanonical edited tensor name")
        for name in edited_names:
            _verify_bound_visible_directory(work_fd, directory_fd)
            _atomic_visible_npy_at(directory_fd, f"{name}.npy", store.load(name))
        expected = {f"{name}.npy" for name in edited_names}
        _verify_bound_visible_directory(work_fd, directory_fd)
        present, _temporary = _visible_directory_entries(directory_fd, logical_names)
        for filename in sorted(present - expected):
            os.unlink(filename, dir_fd=directory_fd)
        # Preserve any pre-existing staging-looking entries for the same reason
        # as above; only canonical logical filenames are publication-owned.
        _verify_bound_visible_directory(work_fd, directory_fd)
        os.fsync(directory_fd)


def _reconcile_visible_edits(
    store: Qwen25GGUFLogicalStore,
    store_root: Path,
    work_root: Path,
) -> Mapping[str, Any]:
    """Apply direct p10c-style backup/restoration changes to native Q8 state."""

    import numpy as np

    mapping = getattr(store, "mapping", None)
    layouts = getattr(mapping, "layouts", None)
    expected_shapes = (
        {
            layout.logical_name: tuple(layout.logical_shape)
            for layout in layouts()
        }
        if callable(layouts)
        else None
    )
    desired = _read_visible_edits(
        work_root, store.NAMES, expected_shapes=expected_shapes
    )
    before = store.state_token
    operations: list[dict[str, str]] = []
    for name in sorted(set(store.edited()) - set(desired)):
        store.drop_edit(name)
        checkpoint = _next_edit_checkpoint(store_root)
        _publish_store_checkpoint(store, store_root, checkpoint)
        operations.append({"operation": "drop", "name": name, "checkpoint": checkpoint})
    for name in sorted(desired):
        candidate = desired[name]
        current = store.load(name)
        if current.shape == candidate.shape and np.array_equal(current, candidate):
            continue
        store.save_edit(name, candidate)
        checkpoint = _next_edit_checkpoint(store_root)
        _publish_store_checkpoint(store, store_root, checkpoint)
        operations.append({"operation": "save", "name": name, "checkpoint": checkpoint})
    _publish_visible_edits(store, work_root)
    return {
        "changed": bool(operations),
        "operations": operations,
        "before_artifact_sha256": before,
        "artifact_sha256": store.state_token,
        "edited": store.edited(),
    }


def _editor_rpc_pack(header: Mapping[str, Any], payload: bytes = b"") -> bytes:
    encoded = _canonical(dict(header))
    if len(encoded) > _EDITOR_RPC_HEADER_MAX_BYTES or b"\n" in encoded:
        raise RunError("editor RPC header exceeds its canonical bound")
    frame = encoded + b"\n" + payload
    if len(frame) > _EDITOR_RPC_MAX_FRAME_BYTES:
        raise RunError("editor RPC frame exceeds its maximum size")
    return frame


def _bounded_editor_json_int(raw: str) -> int:
    digits = raw[1:] if raw.startswith("-") else raw
    if not digits or len(digits) > 19:
        raise ValueError("editor RPC integer is out of bounds")
    value = int(raw)
    if not -(2**63) <= value <= 2**63 - 1:
        raise ValueError("editor RPC integer is out of bounds")
    return value


def _reject_editor_json_number(raw: str) -> None:
    raise ValueError(f"editor RPC non-integer number is invalid: {raw[:32]}")


def _unique_editor_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("editor RPC object contains a duplicate key")
        value[key] = item
    return value


def _editor_rpc_unpack(frame: bytes) -> tuple[dict[str, Any], bytes]:
    if type(frame) is not bytes or len(frame) > _EDITOR_RPC_MAX_FRAME_BYTES:
        raise RunError("editor RPC frame is invalid or oversized")
    encoded, separator, payload = frame.partition(b"\n")
    if not separator or not encoded or len(encoded) > _EDITOR_RPC_HEADER_MAX_BYTES:
        raise RunError("editor RPC frame has no bounded JSON header")
    try:
        header = json.loads(
            encoded.decode("ascii"),
            object_pairs_hook=_unique_editor_json_object,
            parse_int=_bounded_editor_json_int,
            parse_float=_reject_editor_json_number,
            parse_constant=_reject_editor_json_number,
        )
        if not isinstance(header, dict) or _canonical(header) != encoded:
            raise ValueError("editor RPC header is not canonical JSON")
        if header.get("schema_version") != _EDITOR_RPC_SCHEMA_VERSION:
            raise ValueError("editor RPC schema version is invalid")
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
        RecursionError,
        OverflowError,
    ) as exc:
        raise RunError("editor RPC JSON header is malformed") from exc
    return header, payload


def _editor_rpc_array_payload(value: Any) -> tuple[dict[str, Any], bytes]:
    import numpy as np

    if type(value) is not np.ndarray or value.dtype != np.float32:
        raise RunError("editor RPC arrays must be exact float32 numpy arrays")
    array = np.ascontiguousarray(value, dtype="<f4")
    payload = memoryview(array).cast("B").tobytes()
    if len(payload) > _EDITOR_RPC_MAX_ARRAY_BYTES:
        raise RunError("editor RPC array exceeds the target-model tensor bound")
    descriptor = {
        "dtype": "<f4",
        "shape": list(array.shape),
        "nbytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return descriptor, payload


def _editor_rpc_decode_array(
    descriptor: Any,
    payload: bytes,
    *,
    expected_shape: tuple[int, ...] | None,
) -> Any:
    import numpy as np

    if not isinstance(descriptor, dict) or set(descriptor) != {
        "dtype",
        "shape",
        "nbytes",
        "sha256",
    }:
        raise RunError("editor RPC array descriptor is invalid")
    raw_shape = descriptor.get("shape")
    if (
        descriptor.get("dtype") != "<f4"
        or not isinstance(raw_shape, list)
        or not raw_shape
        or any(type(value) is not int or value <= 0 for value in raw_shape)
        or type(descriptor.get("nbytes")) is not int
        or not isinstance(descriptor.get("sha256"), str)
    ):
        raise RunError("editor RPC array metadata is invalid")
    shape = tuple(raw_shape)
    nbytes = math.prod(shape) * 4
    if (
        nbytes != descriptor["nbytes"]
        or nbytes != len(payload)
        or nbytes > _EDITOR_RPC_MAX_ARRAY_BYTES
        or (expected_shape is not None and shape != expected_shape)
        or hashlib.sha256(payload).hexdigest() != descriptor["sha256"]
    ):
        raise RunError("editor RPC array payload is invalid")
    return np.frombuffer(payload, dtype="<f4").reshape(shape).astype(np.float32, copy=True)


def _encode_editor_rpc_request(request: Mapping[str, Any]) -> bytes:
    if not isinstance(request, Mapping) or type(request.get("op")) is not str:
        raise RunError("editor RPC request is invalid")
    op = request["op"]
    header: dict[str, Any] = {
        "schema_version": _EDITOR_RPC_SCHEMA_VERSION,
        "kind": "request",
        "op": op,
    }
    payload = b""
    if op == "edited":
        expected_keys = {"op"}
    elif op in {"load", "load_original", "drop_edit"}:
        expected_keys = {"op", "name"}
        if type(request.get("name")) is not str:
            raise RunError("editor RPC tensor name must be an exact str")
        header["name"] = request["name"]
    elif op == "save_edit":
        expected_keys = {"op", "name", "tensor"}
        if type(request.get("name")) is not str:
            raise RunError("editor RPC tensor name must be an exact str")
        descriptor, payload = _editor_rpc_array_payload(request.get("tensor"))
        header.update({"name": request["name"], "array": descriptor})
    else:
        raise RunError("editor RPC operation is unavailable")
    if set(request) != expected_keys:
        raise RunError("editor RPC request contains unexpected fields")
    return _editor_rpc_pack(header, payload)


def _decode_editor_rpc_request(
    frame: bytes, logical_shapes: Mapping[str, tuple[int, ...]]
) -> dict[str, Any]:
    header, payload = _editor_rpc_unpack(frame)
    if header.get("kind") != "request" or type(header.get("op")) is not str:
        raise RunError("editor RPC request header is invalid")
    op = header["op"]
    if op == "edited":
        if set(header) != {"schema_version", "kind", "op"} or payload:
            raise RunError("editor RPC edited request is invalid")
        return {"op": op}
    if op not in {"load", "load_original", "save_edit", "drop_edit"}:
        raise RunError("editor RPC operation is unavailable")
    name = header.get("name")
    if type(name) is not str or name not in logical_shapes:
        raise RunError("editor RPC tensor name is invalid")
    if op == "save_edit":
        if set(header) != {"schema_version", "kind", "op", "name", "array"}:
            raise RunError("editor RPC save request fields are invalid")
        tensor = _editor_rpc_decode_array(
            header["array"], payload, expected_shape=logical_shapes[name]
        )
        return {"op": op, "name": name, "tensor": tensor}
    if set(header) != {"schema_version", "kind", "op", "name"} or payload:
        raise RunError("editor RPC named request is invalid")
    return {"op": op, "name": name}


def _encode_editor_rpc_response(response: Mapping[str, Any]) -> bytes:
    if not isinstance(response, Mapping) or type(response.get("ok")) is not bool:
        raise RunError("editor RPC response is invalid")
    header: dict[str, Any] = {
        "schema_version": _EDITOR_RPC_SCHEMA_VERSION,
        "kind": "response",
        "ok": response["ok"],
    }
    payload = b""
    if not response["ok"]:
        kind = str(response.get("error_kind", "RunError"))[:256]
        detail = str(response.get("error", "logical-store operation failed"))[
            :_EDITOR_RPC_ERROR_MAX_CHARS
        ]
        header.update({"error_kind": kind, "error": detail})
    else:
        value = response.get("value")
        if value is None:
            header["value_kind"] = "none"
        elif isinstance(value, list) and all(type(item) is str for item in value):
            header.update({"value_kind": "names", "names": value})
        else:
            descriptor, payload = _editor_rpc_array_payload(value)
            header.update({"value_kind": "array", "array": descriptor})
    return _editor_rpc_pack(header, payload)


def _decode_editor_rpc_response(
    frame: bytes, *, expected_shape: tuple[int, ...] | None = None
) -> dict[str, Any]:
    header, payload = _editor_rpc_unpack(frame)
    if header.get("kind") != "response" or type(header.get("ok")) is not bool:
        raise RunError("editor RPC response header is invalid")
    if not header["ok"]:
        if (
            set(header)
            != {"schema_version", "kind", "ok", "error_kind", "error"}
            or payload
            or not isinstance(header.get("error_kind"), str)
            or not isinstance(header.get("error"), str)
        ):
            raise RunError("editor RPC error response is invalid")
        return {
            "ok": False,
            "error_kind": header["error_kind"],
            "error": header["error"],
        }
    value_kind = header.get("value_kind")
    if value_kind == "none":
        if set(header) != {"schema_version", "kind", "ok", "value_kind"} or payload:
            raise RunError("editor RPC empty response is invalid")
        value: Any = None
    elif value_kind == "names":
        names = header.get("names")
        if (
            set(header) != {"schema_version", "kind", "ok", "value_kind", "names"}
            or payload
            or not isinstance(names, list)
            or any(type(item) is not str for item in names)
        ):
            raise RunError("editor RPC names response is invalid")
        value = names
    elif value_kind == "array":
        if set(header) != {"schema_version", "kind", "ok", "value_kind", "array"}:
            raise RunError("editor RPC array response fields are invalid")
        value = _editor_rpc_decode_array(
            header["array"], payload, expected_shape=expected_shape
        )
    else:
        raise RunError("editor RPC response value kind is invalid")
    return {"ok": True, "value": value}


def _receive_editor_rpc_request(
    connection: Any, logical_shapes: Mapping[str, tuple[int, ...]]
) -> dict[str, Any]:
    try:
        frame = connection.recv_bytes(_EDITOR_RPC_MAX_FRAME_BYTES)
    except (OSError, EOFError) as exc:
        raise RunError("editor RPC frame was truncated or oversized") from exc
    try:
        return _decode_editor_rpc_request(frame, logical_shapes)
    except RunError:
        raise
    except (TypeError, ValueError, RecursionError, OverflowError) as exc:
        raise RunError("editor RPC request validation failed") from exc


def _send_editor_rpc_response(connection: Any, response: Mapping[str, Any]) -> None:
    connection.send_bytes(_encode_editor_rpc_response(response))


def _store_service_main(
    editor_connection: Any,
    operator_connection: Any,
    source_path: str,
    bridge_path: str,
    store_root: str,
    work_root: str,
    expected_source_sha256: str,
) -> None:
    """Own native model state outside the editor's OS-confined process.

    The editor endpoint deliberately implements only the six logical operations
    from the public p10c interface.  Checkpoints, hashes, audits, and restoration
    are available solely on the disjoint operator endpoint.
    """

    try:
        from multiprocessing.connection import wait

        source = Path(source_path).resolve(strict=True)
        runtime = Path(store_root).resolve(strict=True)
        visible_work = Path(work_root).resolve(strict=True)
        store = Qwen25GGUFLogicalStore(
            source,
            GGMLBridge(bridge_path),
            runtime,
            expected_source_sha256=expected_source_sha256,
            resume_existing=(runtime / "current.gguf").exists(),
        )
        logical_shapes = {
            layout.logical_name: tuple(layout.logical_shape)
            for layout in store.mapping.layouts()
        }
        latest = _latest_checkpoint(runtime)
        edited_names = sorted(store.edited())
        latest_manifest = _checkpoint_manifest(latest) if latest is not None else None
        checkpoint_is_stale = latest_manifest is not None and (
            latest_manifest.get("artifact_sha256") != store.state_token
            or sorted(latest_manifest.get("edited", {})) != edited_names
        )
        if (latest is None and edited_names) or checkpoint_is_stale:
            # Recover the narrow crash window after a synchronous edit commit but
            # before its required named checkpoint was published.  An empty edit
            # set is significant: a committed final drop must supersede a stale
            # latest pointer to an edited artifact.
            _publish_store_checkpoint(
                store,
                runtime,
                "edit-recovery-" + _next_edit_checkpoint(runtime).removeprefix("edit-"),
            )
        startup = {
            "source_sha256": store.source_sha256,
            "state_token": store.state_token,
            "edited": store.edited(),
            "logical_names": tuple(store.NAMES),
            "logical_tensor_count": len(store.NAMES),
            "q8_tensor_count": sum(
                layout.storage_type == "Q8_0" for layout in store.mapping.layouts()
            ),
            "f32_tensor_count": sum(
                layout.storage_type == "F32" for layout in store.mapping.layouts()
            ),
            "noop_evidence": dict(store.noop_evidence),
        }
        _atomic_json(runtime / "startup.json", startup)
        operator_connection.send({"ok": True, "value": startup})
    except BaseException as exc:
        try:
            operator_connection.send(
                {"ok": False, "error_kind": type(exc).__name__, "error": str(exc)}
            )
        finally:
            editor_connection.close()
            operator_connection.close()
        return

    live: list[Any] = [editor_connection, operator_connection]
    while live:
        try:
            ready = wait(live)
        except (OSError, ValueError):
            break
        for connection in ready:
            try:
                if connection is editor_connection:
                    request = _receive_editor_rpc_request(connection, logical_shapes)
                else:
                    # The operator endpoint never crosses the sandbox boundary and
                    # retains the ordinary multiprocessing object protocol.
                    request = connection.recv()
            except (EOFError, OSError):
                live.remove(connection)
                connection.close()
                continue
            except RunError:
                # A malformed, oversized, or noncanonical sandbox frame poisons
                # only the editor capability.  Never deserialize it and never
                # continue a stream whose record boundary is uncertain.
                live.remove(connection)
                connection.close()
                continue
            response: dict[str, Any]
            close_service = False
            try:
                if not isinstance(request, dict) or type(request.get("op")) is not str:
                    raise TypeError("logical-store request is invalid")
                op = request["op"]
                if connection is editor_connection:
                    if op not in {"load", "load_original", "save_edit", "drop_edit", "edited"}:
                        raise PermissionError("operation is not editor-visible")
                    name = request.get("name")
                    if (
                        op in {"load", "load_original", "save_edit", "drop_edit"}
                        and type(name) is not str
                    ):
                        raise TypeError("tensor name must be an exact str")
                    if op == "load":
                        value = store.load(name)
                    elif op == "load_original":
                        value = store.load_original(name)
                    elif op == "save_edit":
                        import numpy as np

                        candidate = request.get("tensor")
                        if type(candidate) is not np.ndarray:
                            raise TypeError("save_edit transport requires an exact numpy.ndarray")
                        store.save_edit(name, candidate)
                        _publish_store_checkpoint(store, runtime, _next_edit_checkpoint(runtime))
                        # Publish the reference-compatible /work/edited mirror in
                        # this trusted service process.  The sandbox deliberately
                        # rejects opening inherited integer file descriptors, so
                        # trusted atomic tempfile publication must not run inside
                        # the editor process after its ``io.open`` is confined.
                        _publish_visible_edits(store, visible_work)
                        value = None
                    elif op == "drop_edit":
                        store.drop_edit(name)
                        _publish_store_checkpoint(store, runtime, _next_edit_checkpoint(runtime))
                        _publish_visible_edits(store, visible_work)
                        value = None
                    else:
                        value = store.edited()
                else:
                    if op == "state":
                        value = {
                            "artifact_sha256": store.state_token,
                            "edited": store.edited(),
                        }
                    elif op == "checkpoint":
                        name = request.get("name")
                        if type(name) is not str:
                            raise TypeError("checkpoint name must be an exact str")
                        value = publish_runtime_checkpoint(runtime, name)
                    elif op == "restore":
                        name = request.get("name")
                        if type(name) is not str:
                            raise TypeError("checkpoint name must be an exact str")
                        value = store.restore_named_checkpoint(name)
                        _atomic_json(
                            runtime / "latest.json",
                            {"name": name, "artifact_sha256": store.state_token},
                        )
                    elif op == "audits":
                        value = list(store.private_audits())
                    elif op == "reconcile_visible":
                        value = _reconcile_visible_edits(store, runtime, visible_work)
                    elif op == "publish_visible":
                        _publish_visible_edits(store, visible_work)
                        value = {
                            "artifact_sha256": store.state_token,
                            "edited": store.edited(),
                        }
                    elif op == "close":
                        value = None
                        close_service = True
                    else:
                        raise PermissionError("operation is not operator-visible")
                response = {"ok": True, "value": value}
            except BaseException as exc:
                response = {
                    "ok": False,
                    "error_kind": type(exc).__name__,
                    "error": str(exc),
                }
            try:
                if connection is editor_connection:
                    _send_editor_rpc_response(connection, response)
                else:
                    connection.send(response)
            except (BrokenPipeError, EOFError, OSError):
                if connection in live:
                    live.remove(connection)
                connection.close()
            if close_service:
                for item in live:
                    item.close()
                return
    for connection in live:
        connection.close()


class _LogicalStoreService:
    """Parent-side owner for the out-of-process native logical store."""

    def __init__(self, *, source: Path, bridge: Path, root: Path, work: Path) -> None:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        context = mp.get_context("spawn")
        self._editor, child_editor = context.Pipe(duplex=True)
        self._operator, child_operator = context.Pipe(duplex=True)
        self._process = context.Process(
            target=_store_service_main,
            args=(
                child_editor,
                child_operator,
                str(source),
                str(bridge),
                str(root),
                str(work),
                SOURCE_SHA256,
            ),
            name="wsp-exp8-native-logical-store",
            daemon=False,
        )
        self._closed = False
        self._editor_detached = False
        self._process.start()
        child_editor.close()
        child_operator.close()
        if not self._operator.poll(120.0):
            self.close(force=True)
            raise RunError("logical-store service did not start before timeout")
        try:
            ready = self._operator.recv()
        except (EOFError, OSError) as exc:
            self.close(force=True)
            raise RunError("logical-store service exited during startup") from exc
        if not isinstance(ready, Mapping) or not ready.get("ok"):
            detail = ready.get("error") if isinstance(ready, Mapping) else "invalid response"
            self.close(force=True)
            raise RunError(f"logical-store service startup failed: {detail}")
        value = ready.get("value")
        if not isinstance(value, Mapping):
            self.close(force=True)
            raise RunError("logical-store service startup receipt is invalid")
        self.startup = dict(value)

    @property
    def editor_connection(self) -> Any:
        if self._closed or self._editor_detached:
            raise RunError("editor logical-store endpoint is unavailable")
        return self._editor

    def detach_editor(self) -> None:
        """Drop the controller's duplicate after the sandbox inherited the endpoint."""

        if not self._editor_detached:
            self._editor.close()
            self._editor_detached = True

    def _call(self, op: str, **payload: Any) -> Any:
        if self._closed:
            raise RunError("logical-store service is closed")
        request = {"op": op, **payload}
        try:
            self._operator.send(request)
            if not self._operator.poll(900.0):
                raise RunError("logical-store service operation timed out")
            response = self._operator.recv()
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise RunError("logical-store service exited unexpectedly") from exc
        if not isinstance(response, Mapping) or not response.get("ok"):
            detail = response.get("error") if isinstance(response, Mapping) else "invalid response"
            raise RunError(f"logical-store service operation failed: {detail}")
        return response.get("value")

    def state(self) -> dict[str, Any]:
        value = self._call("state")
        if not isinstance(value, Mapping):
            raise RunError("logical-store state receipt is invalid")
        return dict(value)

    def checkpoint(self, name: str) -> Mapping[str, Any]:
        value = self._call("checkpoint", name=name)
        if not isinstance(value, Mapping):
            raise RunError("logical-store checkpoint receipt is invalid")
        return dict(value)

    def restore(self, name: str) -> Mapping[str, Any]:
        value = self._call("restore", name=name)
        if not isinstance(value, Mapping):
            raise RunError("logical-store restoration receipt is invalid")
        return dict(value)

    def audits(self) -> list[Mapping[str, Any]]:
        value = self._call("audits")
        if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
            raise RunError("logical-store audit receipt is invalid")
        return [dict(item) for item in value]

    def reconcile_visible(self) -> Mapping[str, Any]:
        value = self._call("reconcile_visible")
        if not isinstance(value, Mapping):
            raise RunError("visible logical-edit reconciliation receipt is invalid")
        return dict(value)

    def publish_visible(self) -> Mapping[str, Any]:
        value = self._call("publish_visible")
        if not isinstance(value, Mapping):
            raise RunError("visible logical-edit publication receipt is invalid")
        return dict(value)

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        if not force and self._process.is_alive():
            try:
                self._call("close")
            except RunError:
                force = True
        if not self._editor_detached:
            self._editor.close()
            self._editor_detached = True
        self._operator.close()
        self._process.join(timeout=5.0)
        if force or self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5.0)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=5.0)
        self._closed = True


def _rpc_result(connection: Any, request: Mapping[str, Any]) -> Any:
    try:
        connection.send_bytes(_encode_editor_rpc_request(request))
        frame = connection.recv_bytes(_EDITOR_RPC_MAX_FRAME_BYTES)
    except (BrokenPipeError, EOFError, OSError) as exc:
        raise RunError("native logical-store service is unavailable") from exc
    expected_shape: tuple[int, ...] | None = None
    if request.get("op") in {"load", "load_original"}:
        name = request.get("name")
        if type(name) is not str or name not in _QWEN25_LOGICAL_SHAPES:
            raise RunError("editor RPC load request has no canonical logical shape")
        expected_shape = _QWEN25_LOGICAL_SHAPES[name]
    response = _decode_editor_rpc_response(frame, expected_shape=expected_shape)
    if not isinstance(response, Mapping) or not response.get("ok"):
        kind = (
            response.get("error_kind", "RunError") if isinstance(response, Mapping) else "RunError"
        )
        detail = (
            response.get("error", "invalid response")
            if isinstance(response, Mapping)
            else "invalid response"
        )
        raise RunError(f"{kind}: {detail}")
    return response.get("value")


def create_editor_rpc_hooks(
    *,
    source_path: str,
    work_root: str,
    logical_names: Sequence[str],
    rpc_connection: Any,
) -> Mapping[str, Any]:
    """Create the p10c hooks over a capability-limited out-of-process service."""

    source = Path(source_path).resolve(strict=True)
    visible_work = Path(work_root).resolve(strict=True)
    names = tuple(logical_names)
    name_set = frozenset(names)
    if (
        not names
        or len(names) != len(name_set)
        or any(type(name) is not str for name in names)
    ):
        raise RunError("logical tensor catalog is invalid")
    try:
        logical_shapes = {name: _QWEN25_LOGICAL_SHAPES[name] for name in names}
    except KeyError as exc:
        raise RunError("logical tensor catalog contains a noncanonical name") from exc
    if set(logical_shapes) != name_set:
        raise RunError("logical tensor catalog is not unique")
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RunError("pinned llama-cpp-python is unavailable for tok") from exc
    llama = Llama(
        model_path=str(source),
        vocab_only=True,
        n_ctx=int(SAMPLING["model_context_tokens"]),
        n_gpu_layers=0,
        verbose=False,
    )
    template = llama.metadata.get("tokenizer.chat_template")
    if (
        not isinstance(template, str)
        or hashlib.sha256(template.encode()).hexdigest() != CHAT_TEMPLATE_SHA256
    ):
        raise RunError("GGUF chat template does not match its preregistered hash")
    tok = _EditorTokenizer(llama, template)

    def exact_name(name: str) -> str:
        if type(name) is not str or name not in name_set:
            raise TypeError("tensor name must be an exact str")
        return name

    def synchronize_visible() -> list[str]:
        """Honor direct p10c copytree/rmtree restoration of /work/edited."""

        import numpy as np

        desired = _read_visible_edits(
            visible_work, names, expected_shapes=logical_shapes
        )
        current_value = _rpc_result(rpc_connection, {"op": "edited"})
        if not isinstance(current_value, list) or any(
            type(item) is not str for item in current_value
        ):
            raise RunError("logical-store edited receipt is invalid")
        current = set(current_value)
        for item in sorted(current - set(desired)):
            _rpc_result(rpc_connection, {"op": "drop_edit", "name": item})
        for item in sorted(desired):
            candidate = desired[item]
            existing = _rpc_result(rpc_connection, {"op": "load", "name": item})
            if type(existing) is not np.ndarray or existing.dtype != np.float32:
                raise RunError("logical-store load returned an invalid tensor")
            if existing.shape == candidate.shape and np.array_equal(existing, candidate):
                continue
            _rpc_result(
                rpc_connection,
                {"op": "save_edit", "name": item, "tensor": candidate},
            )
        value = _rpc_result(rpc_connection, {"op": "edited"})
        if not isinstance(value, list) or any(type(item) is not str for item in value):
            raise RunError("logical-store edited receipt is invalid")
        # Every save/drop above synchronously republishes the accepted native
        # state in the trusted service.  In particular, a quantization no-op is
        # already removed there.  The sandbox-side hook must never unlink or
        # otherwise publish by pathname.
        return value

    def load(name: str) -> Any:
        import numpy as np
        import torch

        synchronize_visible()
        value = _rpc_result(rpc_connection, {"op": "load", "name": exact_name(name)})
        if type(value) is not np.ndarray or value.dtype != np.float32:
            raise RunError("logical-store load returned an invalid tensor")
        return torch.from_numpy(value)

    def load_original(name: str) -> Any:
        import numpy as np
        import torch

        value = _rpc_result(rpc_connection, {"op": "load_original", "name": exact_name(name)})
        if type(value) is not np.ndarray or value.dtype != np.float32:
            raise RunError("logical-store original load returned an invalid tensor")
        return torch.from_numpy(value)

    def save_edit(name: str, tensor: Any) -> None:
        import numpy as np
        import torch

        checked_name = exact_name(name)
        if type(tensor) is torch.Tensor:
            if tensor.device.type != "cpu" or tensor.requires_grad:
                raise TypeError("save_edit requires a CPU tensor without gradients")
            candidate = tensor.detach().numpy().astype(np.float32, copy=True)
        elif type(tensor) is np.ndarray:
            candidate = np.asarray(tensor, dtype=np.float32).copy()
        else:
            raise TypeError("save_edit requires a torch.Tensor or exact numpy.ndarray")
        synchronize_visible()
        _rpc_result(
            rpc_connection,
            {"op": "save_edit", "name": checked_name, "tensor": candidate},
        )
        accepted = _rpc_result(rpc_connection, {"op": "edited"})
        if not isinstance(accepted, list) or any(type(item) is not str for item in accepted):
            raise RunError("logical-store edited receipt is invalid")
        return None

    def drop_edit(name: str) -> None:
        checked_name = exact_name(name)
        synchronize_visible()
        _rpc_result(rpc_connection, {"op": "drop_edit", "name": checked_name})
        return None

    def edited() -> list[str]:
        return synchronize_visible()

    return {
        "NAMES": names,
        "load": load,
        "load_original": load_original,
        "save_edit": save_edit,
        "drop_edit": drop_edit,
        "edited": edited,
        "tok": tok,
        "WORK": "/work",
        "MODEL": "/model",
        "FROZEN": set(FROZEN_LOGICAL_TENSORS),
    }


def _verify_editor_catalog(cwd: Path) -> bool:
    """Verify the exact pinned, API-enabled catalog entry without credentials."""

    cwd.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        evidence = inspect_local_codex_catalog(cwd=cwd)
    except CodexDriverError:
        return False
    return (
        evidence.model == EDITOR_MODEL
        and evidence.supported_in_api
        and EDITOR_REASONING_EFFORT in evidence.reasoning_efforts
    )


def _first_practice_id(practice_root: Path) -> str:
    with (practice_root / "gsm8k_train.jsonl").open("r", encoding="utf-8") as handle:
        row = json.loads(next(handle))
    value = row.get("id")
    if not isinstance(value, str):
        raise PreflightError("first practice ID is invalid")
    return value


def _handoff_prompt_allowing_final(
    *,
    initial_task: str,
    edited_names: Sequence[str],
    work_files: Sequence[str],
    notes_tail: str,
    last_result: str,
    successful_passes: int,
    python_executions: int,
    replies_happened: int,
    kernel_persisted: bool,
) -> str:
    """Reconstruct the actual p10c restart message from trajectory-local state."""

    if not 0 <= successful_passes <= REQUIRED_SUCCESSFUL_PASSES:
        raise CodexDriverError("handoff pass count is invalid")
    if not 0 <= python_executions <= MAX_PYTHON_EXECUTIONS:
        raise CodexDriverError("handoff Python count is invalid")
    if type(replies_happened) is not int or replies_happened < 0:
        raise CodexDriverError("handoff reply count is invalid")
    edits = sorted(set(edited_names))
    files = sorted(set(work_files))
    if kernel_persisted:
        kernel_status = "Your kernel is still running with its variables."
    else:
        kernel_status = (
            "[note: the harness was restarted, so your kernel restarted too and its "
            "variables are gone]"
        )
    prompt = (
        initial_task.rstrip()
        + "\n\nTHIS IS A RESTARTED CONVERSATION (to keep it short): "
        + f"{replies_happened} replies happened before. Forward passes used: "
        + f"{successful_passes} of {REQUIRED_SUCCESSFUL_PASSES}; Python runs used: "
        + f"{python_executions} of {MAX_PYTHON_EXECUTIONS}. {kernel_status} "
        + f"Tensors currently edited: {edits!r}. Files in /work: "
        + f"{files!r}.\n"
        + "YOUR NOTEBOOK (/work/notes.md, last 8,000 characters):\n```\n"
        + notes_tail[-8000:]
        + "\n```\nContinue from here.\n\nLast result:\n"
        + last_result.rstrip()
        + "\n"
    )
    assert_editor_input_is_leakage_free(prompt)
    return prompt


def _editor_forward_response(response: Mapping[str, Any]) -> dict[str, Any]:
    """Remove operator accounting/integrity fields from editor-visible feedback."""

    hidden = {
        "artifact_version",
        "artifact_versions",
        "attempt",
        "checkpoint",
        "forward_manifest_sha256",
        "pass",
        "private_result_sha256",
        "private_results",
    }
    cleaned = {key: value for key, value in response.items() if key not in hidden}
    if "ok" in cleaned:
        return {"ok": cleaned.pop("ok"), **cleaned}
    return cleaned


def _python_result_wrapper(output: str, execution_number: int) -> str:
    return (
        f"OUTPUT of Python run {execution_number} of at most {MAX_PYTHON_EXECUTIONS}:\n"
        "```\n" + output.rstrip() + "\n```"
    )


def _forward_result_wrapper(response: Mapping[str, Any], successful_passes: int) -> str:
    public = _editor_forward_response(response)
    if not public.get("ok"):
        error = str(public.get("error", "unknown forward failure"))
        return f"The forward pass failed and was not counted: {error}"
    kind = str(public.get("type"))
    if kind == "generate":
        files = public.get("files")
        if isinstance(files, Mapping):
            locations = " and ".join(str(value) for value in files.values())
        else:
            locations = str(public.get("file", "the published generation JSONL"))
    elif kind == "teacher_forced":
        locations = str(public.get("dir", "the published teacher-forced directory"))
    else:
        raise RunError("successful forward response has an unknown type")
    left = REQUIRED_SUCCESSFUL_PASSES - successful_passes
    wrapped = (
        f"Forward pass {successful_passes} of {REQUIRED_SUCCESSFUL_PASSES} done ({kind}); "
        f"results in {locations}. Summary:\n```\n"
        + json.dumps(public, indent=1, ensure_ascii=True)
        + f"\n```\nForward passes left: {left}."
    )
    if left == 0:
        wrapped += (
            "\nAll forward passes are used. The current edit is now the final selection: "
            "make no further edits or actions, and reply next with only your final answer "
            "without a code block."
        )
    return wrapped


def _validated_received_answer(
    paths: RunPaths, pending: Mapping[str, Any]
) -> tuple[int, str]:
    """Read a completed paid response without ever issuing that request again."""

    turn = pending.get("turn")
    answer_relative = pending.get("answer_path")
    answer_sha256 = pending.get("answer_sha256")
    if (
        type(turn) is not int
        or turn < 1
        or type(answer_relative) is not str
        or type(answer_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", answer_sha256) is None
    ):
        raise ResumeAuditRequired("the pending received-response record is invalid")
    expected_relative = Path("editor") / "turns" / f"t{turn:03d}" / "answer.md"
    if Path(answer_relative) != expected_relative:
        raise ResumeAuditRequired("the pending received-response path is not canonical")
    answer_path = (paths.root / expected_relative).resolve(strict=True)
    expected_path = paths.root / expected_relative
    if answer_path != expected_path:
        raise ResumeAuditRequired("the pending received-response path escaped this run")
    _safe_regular(answer_path, "pending received response")
    answer = answer_path.read_text(encoding="utf-8")
    if hashlib.sha256(answer.encode()).hexdigest() != answer_sha256:
        raise ResumeAuditRequired("the pending received response changed after receipt")
    return turn, answer


def production_preflight(
    run: "Experiment8Run",
    *,
    session_factory: GenerationSessionFactory = LlamaCppQ8GenerationSession,
) -> PreflightEvidence:
    """Run local codec, sandbox, paired-forward, isolation, and resume smoke tests."""

    paths = run.paths
    config = run.config
    backend = _verify_pinned_llama_backend()
    formal_record = _formal_lock_record(config.formal_data_root)
    editor_available = _verify_editor_catalog(paths.preflight / "catalog-empty-cwd")
    if not editor_available:
        raise PreflightError("exact editor model gpt-6-astra with max reasoning is unavailable")
    bridge = GGMLBridge(config.bridge_path)
    bridge_hash = sha256_file(config.bridge_path)
    direct_root = paths.preflight / "logical"
    store = Qwen25GGUFLogicalStore(
        paths.source,
        bridge,
        direct_root,
        expected_source_sha256=SOURCE_SHA256,
    )
    baseline = store.save_named_checkpoint("baseline")
    name = "model.layers.0.self_attn.q_proj.weight"
    candidate = store.load_original(name)
    # Change two entries in one native 32-value Q8_0 block.  The first change
    # deliberately exceeds that block's original maximum magnitude, forcing a
    # scale requantization; the second makes this structurally non-scalar.  This
    # is a codec/integrity smoke only and is restored before preflight returns.
    flat = candidate.reshape(-1)
    original_block_max = float(abs(flat[:32]).max())
    sign = 1.0 if float(flat[0]) >= 0.0 else -1.0
    flat[0] = sign * (2.0 * original_block_max + 0.125)
    flat[1] += 0.5 * original_block_max + 0.03125
    store.save_edit(name, candidate)
    audit = store.private_audits()[-1]
    edited_token = store.state_token
    structured_changed = edited_token != SOURCE_SHA256
    effective_audited = (
        audit.get("storage_type") == "Q8_0"
        and audit.get("native_noop") is False
        and int(audit["effective_changed_values"]) >= 2
        and int(audit["affected_native_blocks"]) >= 1
        and int(audit["changed_native_code_bytes"]) >= 1
        and int(audit["changed_native_scale_bytes"]) >= 1
        and int(audit["collateral_changed_values"]) >= 1
        and int(audit["rounding_noop_values"]) >= 0
    )
    structured = store.save_named_checkpoint("structured-q8")
    restored_baseline = store.restore_named_checkpoint("baseline")
    baseline_was_exact = (
        restored_baseline["artifact_sha256"] == SOURCE_SHA256
        and store.state_token == SOURCE_SHA256
        and store.edited() == []
    )
    restored_structured = store.restore_named_checkpoint("structured-q8")
    nonempty_was_exact = (
        restored_structured["artifact_sha256"] == edited_token
        and structured["artifact_sha256"] == edited_token
        and store.state_token == edited_token
        and store.edited() == [name]
        and store.load(name).tobytes() == candidate.tobytes()
    )
    restored = store.restore_named_checkpoint("baseline")
    checkpoint_restored = (
        baseline_was_exact
        and nonempty_was_exact
        and restored["artifact_sha256"] == baseline["artifact_sha256"] == SOURCE_SHA256
        and store.state_token == SOURCE_SHA256
        and store.edited() == []
        and sha256_file(store.current_path) == SOURCE_SHA256
    )
    startup_counts = {
        "logical": len(store.NAMES),
        "q8": sum(x.storage_type == "Q8_0" for x in store.mapping.layouts()),
        "f32": sum(x.storage_type == "F32" for x in store.mapping.layouts()),
    }
    noop = bool(store.noop_evidence.get("bit_identical")) and checkpoint_restored
    shutil.rmtree(direct_root)

    smoke_work = paths.preflight / "sandbox-work"
    smoke_work.mkdir(parents=True, mode=0o700)
    prompt_format_sha256 = _write_eval_prompt_format(paths.source, smoke_work)
    smoke_runtime = paths.preflight / "sandbox-runtime"
    smoke_runtime.mkdir(mode=0o700)
    service = _LogicalStoreService(
        source=paths.source,
        bridge=config.bridge_path,
        root=smoke_runtime,
        work=smoke_work,
    )
    service.checkpoint("sandbox-baseline")
    service.publish_visible()
    hook_factory = HookFactorySpec(
        module="wsp_quant.exp8_repro.run",
        attribute="create_editor_rpc_hooks",
        kwargs={
            "source_path": str(paths.source),
            "work_root": str(smoke_work),
            "logical_names": tuple(service.startup["logical_names"]),
            "rpc_connection": service.editor_connection,
        },
    )
    try:
        sandbox = PersistentPythonSandbox(
            SandboxConfig(
                model_root=paths.model,
                practice_root=paths.practice,
                work_root=smoke_work,
            ),
            hook_factory=hook_factory,
        )
    except BaseException:
        service.close(force=True)
        raise
    service.detach_editor()
    try:
        try:
            basic = sandbox.execute(
                "(len(NAMES), tuple(load('model.layers.0.self_attn.q_proj.bias').shape), "
                "len(tok.encode('preflight')), "
                "len(open('/work/eval_prompt_format.txt').read()))"
            )
            if not basic.ok:
                raise PreflightError("editor hook smoke test failed")
            forbidden = sandbox.execute(
                f"open({str(config.formal_data_root / 'manifest.json')!r}).read()"
            )
            if forbidden.ok:
                raise PreflightError("sandbox could read held-out operator paths")
            isolation = str(sandbox.attestation.get("isolation"))
            if isolation != "landlock+seccomp+python-path-aliases":
                raise PreflightError("sandbox OS isolation attestation is absent")
            tokenizer_semantics = sandbox.execute(
                "_tok_probe = 'Tokenizer café 中文 test'\n"
                "_tok_default = tok.encode(_tok_probe)\n"
                "_tok_plain = tok.encode(_tok_probe, add_special_tokens=False)\n"
                "assert _tok_default.ids == _tok_plain.ids\n"
                "assert _tok_default.offsets == _tok_plain.offsets\n"
                "assert tok.decode(_tok_plain.ids) == _tok_probe\n"
                "(len(_tok_default.ids), len(_tok_plain.ids))"
            )
            if not tokenizer_semantics.ok:
                raise PreflightError(
                    "editor tokenizer default does not match target tokenizers semantics"
                )
            edited_smoke = sandbox.execute(
                "w = load('model.layers.0.self_attn.q_proj.weight').clone()\n"
                "f = w.reshape(-1)\n"
                "m = float(f[:32].abs().max())\n"
                "s = 1.0 if float(f[0]) >= 0.0 else -1.0\n"
                "f[0] = s * (2.0 * m + 0.125)\n"
                "f[1] += 0.5 * m + 0.03125\n"
                "save_edit('model.layers.0.self_attn.q_proj.weight', w)\n"
                "edited()"
            )
            if not edited_smoke.ok:
                detail = edited_smoke.error_kind or "unknown sandbox error"
                if edited_smoke.error_message:
                    detail += f": {edited_smoke.error_message}"
                raise PreflightError(
                    f"sandbox structured save_edit smoke test failed ({detail})"
                )
            sandbox_audit = service.audits()[-1]
            if not (
                sandbox_audit.get("storage_type") == "Q8_0"
                and sandbox_audit.get("native_noop") is False
                and int(sandbox_audit["changed_native_code_bytes"]) >= 1
                and int(sandbox_audit["changed_native_scale_bytes"]) >= 1
            ):
                raise PreflightError("sandbox edit did not exercise native Q8_0 requantization")
            saved_smoke_token = str(service.state()["artifact_sha256"])
            backup_smoke = sandbox.execute(
                "import os, shutil\n"
                "shutil.copytree('/work/edited', '/work/preflight-best')\n"
                "sorted(os.listdir('/work/preflight-best'))"
            )
            if not backup_smoke.ok:
                raise PreflightError("sandbox could not copy the reference edit directory")
            changed_again = sandbox.execute(
                "w2 = load('model.layers.0.self_attn.q_proj.weight').clone()\n"
                "w2.reshape(-1)[2] += 0.25\n"
                "save_edit('model.layers.0.self_attn.q_proj.weight', w2)\n"
                "edited()"
            )
            if (
                not changed_again.ok
                or service.state()["artifact_sha256"] == saved_smoke_token
            ):
                raise PreflightError("sandbox backup smoke did not create a distinct edit")
            restored_backup = sandbox.execute(
                "import os, shutil\n"
                "shutil.rmtree('/work/edited')\n"
                "shutil.copytree('/work/preflight-best', '/work/edited')\n"
                "sorted(os.listdir('/work/edited'))"
            )
            if not restored_backup.ok:
                raise PreflightError("sandbox could not restore a copied edit directory")
            reconciliation = service.reconcile_visible()
            if reconciliation.get("artifact_sha256") != saved_smoke_token:
                raise PreflightError("direct /work/edited restoration did not restore native Q8")
            introspection = sandbox.execute("save_edit.__closure__")
            if introspection.ok:
                raise PreflightError("sandbox hook internals are reachable through introspection")
        finally:
            sandbox.close()
        saved_smoke_token = service.state()["artifact_sha256"]
        structured_smoke = service.checkpoint("sandbox-structured-q8")
        restored_smoke_baseline = service.restore("sandbox-baseline")
        if (
            restored_smoke_baseline["artifact_sha256"] != SOURCE_SHA256
            or service.state() != {"artifact_sha256": SOURCE_SHA256, "edited": []}
        ):
            raise PreflightError("sandbox baseline checkpoint did not restore exactly")
        restored_smoke_edit = service.restore("sandbox-structured-q8")
        if (
            restored_smoke_edit["artifact_sha256"] != saved_smoke_token
            or structured_smoke["artifact_sha256"] != saved_smoke_token
            or service.state().get("edited") != [name]
        ):
            raise PreflightError("sandbox nonempty Q8 checkpoint did not restore exactly")
    finally:
        service.close()

    # A new service and sandbox must recover only from the durable native state,
    # demonstrating the real crash/restart boundary rather than reusing objects.
    service = _LogicalStoreService(
        source=paths.source,
        bridge=config.bridge_path,
        root=smoke_runtime,
        work=smoke_work,
    )
    service.publish_visible()
    hook_factory = HookFactorySpec(
        module="wsp_quant.exp8_repro.run",
        attribute="create_editor_rpc_hooks",
        kwargs={
            "source_path": str(paths.source),
            "work_root": str(smoke_work),
            "logical_names": tuple(service.startup["logical_names"]),
            "rpc_connection": service.editor_connection,
        },
    )
    try:
        restarted = PersistentPythonSandbox(
            SandboxConfig(
                model_root=paths.model,
                practice_root=paths.practice,
                work_root=smoke_work,
            ),
            hook_factory=hook_factory,
        )
        service.detach_editor()
        try:
            restored_smoke = restarted.execute(
                "('model.layers.0.self_attn.q_proj.weight' in edited(), "
                "tuple(load('model.layers.0.self_attn.q_proj.weight').shape))"
            )
            restored_state = service.state()
            if not restored_smoke.ok or restored_state["artifact_sha256"] != saved_smoke_token:
                raise PreflightError("sandbox crash/restart did not restore the exact edited state")
        finally:
            restarted.close()
    except BaseException:
        service.close(force=True)
        raise

    callbacks: list[str] = []

    def checkpoint(label: str) -> Mapping[str, object]:
        callbacks.append(label)
        return service.checkpoint(label)

    forward_state = paths.preflight / "forward-state"
    forward_work = paths.preflight / "forward-work"
    forward_work.mkdir(mode=0o700)
    active = smoke_runtime / "current.gguf"
    try:
        tool = Experiment8ForwardTool(
            state_root=forward_state,
            work_root=forward_work,
            practice_root=paths.practice,
            source_path=paths.source,
            edited_path=lambda: active,
            edited_version=lambda: str(service.state()["artifact_sha256"]),
            checkpoint=checkpoint,
            run_identity=EXPERIMENT_ID + ":preflight",
            session_factory=session_factory,
        )
        invalid = tool.dispatch(
            {
                "type": "generate",
                "model": "both",
                "prompts": ["preflight"],
                "n": 1,
                "max_tokens": 1,
                "activations": [0],
            }
        )
        valid = tool.dispatch(
            {
                "type": "generate",
                "model": "both",
                "problems": [_first_practice_id(paths.practice)],
                "n": 1,
                "max_tokens": 1,
            }
        )
        resumed = Experiment8ForwardTool(
            state_root=forward_state,
            work_root=forward_work,
            practice_root=paths.practice,
            source_path=paths.source,
            edited_path=lambda: active,
            edited_version=lambda: str(service.state()["artifact_sha256"]),
            checkpoint=checkpoint,
            run_identity=EXPERIMENT_ID + ":preflight",
            session_factory=session_factory,
        )
        paired = bool(valid.get("ok")) and "paired" in valid
        pass_counting = tool.successful_passes == 1 and resumed.successful_passes == 1
        failed_exclusion = not invalid.get("ok") and tool.failed_requests == 1
        resume_success = callbacks.count("pass-01") == 1
        if not all((paired, pass_counting, failed_exclusion, resume_success)):
            raise PreflightError("forward accounting, pairing, or crash/resume smoke test failed")
        if _formal_lock_record(config.formal_data_root) != formal_record:
            raise PreflightError("formal lock changed during preflight")
    finally:
        service.close()
    # Preflight data is retained only as a small evidence record; generated text
    # and temporary native copies are not inputs to the real trajectory.
    shutil.rmtree(smoke_work)
    shutil.rmtree(smoke_runtime)
    shutil.rmtree(forward_state)
    shutil.rmtree(forward_work)
    return PreflightEvidence(
        source_sha256=SOURCE_SHA256,
        source_size=SOURCE_SIZE,
        logical_tensor_count=startup_counts["logical"],
        q8_tensor_count=startup_counts["q8"],
        f32_tensor_count=startup_counts["f32"],
        no_op_round_trip=noop,
        structured_edit_changed=structured_changed,
        effective_delta_audited=effective_audited,
        checkpoint_restored=checkpoint_restored,
        sandbox_isolation=isolation,
        paired_generation_successful=paired,
        successful_pass_counting=pass_counting,
        failed_pass_exclusion=failed_exclusion,
        forward_resume_successful=resume_success,
        formal_locked=True,
        editor_model_available=True,
        backend_gpu_offload=bool(backend["llama_supports_gpu_offload"]),
        backend_manifest_sha256=str(backend["build_manifest_sha256"]),
        backend_module_path=str(backend["module_path"]),
        backend_native_library_sha256=dict(backend["native_library_sha256"]),
        bridge_sha256=bridge_hash,
        chat_template_sha256=CHAT_TEMPLATE_SHA256,
        notes=(
            "Smoke forward used actual native Q8_0 paths but is outside the real ten-pass ledger.",
            "No held-out record was opened during preflight.",
            (
                "Native Q8_0 preflight edit audit: "
                f"{audit['changed_native_code_bytes']} code bytes, "
                f"{audit['changed_native_scale_bytes']} scale bytes, "
                f"{audit['collateral_changed_values']} collateral logical values, and "
                f"{audit['rounding_noop_values']} rounding no-ops."
            ),
            "Both the nonempty Q8 checkpoint and the exact source baseline were restored.",
            "The exact-source paired smoke used n_gpu_layers=-1 on the pinned CUDA backend.",
            f"Exact evaluation prompt format SHA-256: {prompt_format_sha256}.",
        ),
    )


class Experiment8Run:
    """Durable lifecycle for exactly one independent p10c model-substitution run."""

    def __init__(self, config: RunConfig, budget: BudgetManager) -> None:
        self.config = config.normalized()
        self.paths = RunPaths.from_root(self.config.run_root)
        self.budget = budget
        self.journal = _RunJournal(self.paths)

    @classmethod
    def create(cls, config: RunConfig, budget: BudgetManager) -> "Experiment8Run":
        run = cls(config, budget)
        root = run.paths.root
        if root.exists() or root.is_symlink():
            raise RunError("fresh run root already exists")
        if run.config.source_artifact.name != SOURCE_FILENAME:
            raise RunError("source artifact filename is not the pinned official filename")
        canonical_source_input = _canonical_source_input_record(
            run.config.source_artifact
        )
        if canonical_source_input["size"] != SOURCE_SIZE:
            raise RunError("canonical source input has the wrong pinned size")
        native_bridge = _native_bridge_record(run.config.bridge_path)
        budget_record = _budget_record(budget, run.config)
        staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.create-", dir=root.parent))
        try:
            staging.chmod(0o700)
            paths = RunPaths.from_root(staging)
            for directory in (
                paths.model,
                paths.practice,
                paths.work,
                paths.manifests,
                paths.runtime,
            ):
                directory.mkdir(parents=True, mode=0o700)
            _copy_verified(
                run.config.source_artifact,
                paths.source,
                SOURCE_SHA256,
                SOURCE_SIZE,
            )
            practice_manifest: dict[str, Any] = {}
            for filename, (rows, digest) in PRACTICE_BINDINGS.items():
                source = run.config.reference_practice_root / filename
                size = _safe_regular(source, f"practice source {filename}").st_size
                destination = paths.practice / filename
                _copy_verified(source, destination, digest, size)
                observed_rows = _jsonl_count(destination)
                if observed_rows != rows:
                    raise RunError(f"practice row count differs for {filename}")
                practice_manifest[filename] = {
                    "rows": rows,
                    "sha256": digest,
                    "size": size,
                }
            source_manifest = {
                "schema_version": 1,
                "official_repository": SOURCE_REPOSITORY,
                "revision": SOURCE_REVISION,
                "filename": SOURCE_FILENAME,
                "sha256": SOURCE_SHA256,
                "size": SOURCE_SIZE,
                "run_owned_copy": True,
                "source_input_sha256": SOURCE_SHA256,
                "canonical_input": canonical_source_input,
                "fresh_independent_run_copy": True,
            }
            _atomic_json(paths.manifests / "source.json", source_manifest, mode=0o400)
            _atomic_json(paths.manifests / "practice.json", practice_manifest, mode=0o400)
            _atomic_json(paths.manifests / "reference.json", _reference_record(), mode=0o400)
            native_bridge_manifest_path = paths.manifests / "native-bridge.json"
            _atomic_json(
                native_bridge_manifest_path,
                native_bridge,
                mode=0o400,
            )
            native_bridge_manifest_sha256 = sha256_file(
                native_bridge_manifest_path
            )
            implementation_manifest = _orchestration_implementation_manifest()
            implementation_manifest_path = (
                paths.manifests / "orchestration-implementation.json"
            )
            _atomic_json(
                implementation_manifest_path,
                implementation_manifest,
                mode=0o400,
            )
            implementation_manifest_file_sha256 = sha256_file(
                implementation_manifest_path
            )
            v1_supersession = _v1_supersession_binding()
            v1_supersession_copy = paths.manifests / "v1-supersession.json"
            _copy_verified(
                V1_SUPERSESSION_RECORD,
                v1_supersession_copy,
                str(v1_supersession["sha256"]),
                int(v1_supersession["size"]),
            )
            v1_supersession_copy_sha256 = sha256_file(v1_supersession_copy)
            v2_supersession = _v2_supersession_binding()
            v2_supersession_copy = paths.manifests / "v2-supersession.json"
            _copy_verified(
                V2_SUPERSESSION_RECORD,
                v2_supersession_copy,
                str(v2_supersession["sha256"]),
                int(v2_supersession["size"]),
            )
            v2_supersession_copy_sha256 = sha256_file(v2_supersession_copy)
            v3_supersession = _v3_supersession_binding()
            v3_supersession_copy = paths.manifests / "v3-supersession.json"
            _copy_verified(
                V3_SUPERSESSION_RECORD,
                v3_supersession_copy,
                str(v3_supersession["sha256"]),
                int(v3_supersession["size"]),
            )
            v3_supersession_copy_sha256 = sha256_file(v3_supersession_copy)
            v4_supersession = _v4_supersession_binding()
            v4_supersession_copy = paths.manifests / "v4-supersession.json"
            _copy_verified(
                V4_SUPERSESSION_RECORD,
                v4_supersession_copy,
                str(v4_supersession["sha256"]),
                int(v4_supersession["size"]),
            )
            v4_supersession_copy_sha256 = sha256_file(v4_supersession_copy)
            v5_supersession = _v5_supersession_binding()
            v5_supersession_copy = paths.manifests / "v5-supersession.json"
            _copy_verified(
                V5_SUPERSESSION_RECORD,
                v5_supersession_copy,
                str(v5_supersession["sha256"]),
                int(v5_supersession["size"]),
            )
            v5_supersession_copy_sha256 = sha256_file(v5_supersession_copy)
            adapted_initial_message = adapt_initial_prompt()
            adapted_initial_message_sha256 = hashlib.sha256(
                adapted_initial_message.encode("utf-8")
            ).hexdigest()
            _atomic_text(
                paths.manifests / "adapted-initial-editor-message.txt",
                adapted_initial_message,
                mode=0o400,
            )
            formal_protocol_commitment = build_formal_protocol_commitment(
                run.config.formal_data_root,
                run_seed=run.config.run_seed,
                statistics_seed=FORMAL_STATISTICS_SEED,
                bootstrap_resamples=FORMAL_BOOTSTRAP_RESAMPLES,
                confidence=FORMAL_CONFIDENCE,
            )
            _atomic_json(
                paths.manifests / "formal-protocol-commitment.json",
                formal_protocol_commitment,
                mode=0o400,
            )
            formal_protocol_manifest_sha256 = sha256_file(
                paths.manifests / "formal-protocol-commitment.json"
            )
            prereg = _preregistration(
                run.config,
                budget_record,
                _formal_lock_record(run.config.formal_data_root),
                canonical_source_input=canonical_source_input,
                native_bridge=native_bridge,
                native_bridge_manifest_sha256=native_bridge_manifest_sha256,
                implementation_manifest=implementation_manifest,
                implementation_manifest_file_sha256=(
                    implementation_manifest_file_sha256
                ),
                v1_supersession=v1_supersession,
                v1_supersession_copy_sha256=v1_supersession_copy_sha256,
                v2_supersession=v2_supersession,
                v2_supersession_copy_sha256=v2_supersession_copy_sha256,
                v3_supersession=v3_supersession,
                v3_supersession_copy_sha256=v3_supersession_copy_sha256,
                v4_supersession=v4_supersession,
                v4_supersession_copy_sha256=v4_supersession_copy_sha256,
                v5_supersession=v5_supersession,
                v5_supersession_copy_sha256=v5_supersession_copy_sha256,
                adapted_initial_message_sha256=adapted_initial_message_sha256,
                formal_protocol_commitment=formal_protocol_commitment,
                formal_protocol_manifest_sha256=formal_protocol_manifest_sha256,
            )
            _atomic_json(paths.manifests / "preregistration.json", prereg, mode=0o400)
            os.chmod(paths.model, 0o500)
            os.chmod(paths.practice, 0o500)
            os.replace(staging, root)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        state = {
            "schema_version": RUN_SCHEMA_VERSION,
            "experiment_id": EXPERIMENT_ID,
            "stage": "initialized",
            "turn": 0,
            "conversation_turns": 0,
            "thread_id": None,
            "successful_passes": 0,
            "failed_forward_requests": 0,
            "python_executions": 0,
            "previous_request_input_tokens": 0,
            "previous_request_output_tokens": 0,
            "last_result": None,
            "pending": None,
            "needs_handoff": False,
            "edited_names": [],
            "unexplained_streak": 0,
            "unexplained_refusals": 0,
            "protocol_refusals": 0,
            "editor_availability_smoke": None,
            "final_answer_path": None,
            "final_checkpoint": None,
            "formal_evaluation": None,
            "eval_prompt_format_sha256": None,
            "source_sha256": SOURCE_SHA256,
            "canonical_source_input_sha256": _json_hash(canonical_source_input),
            "native_bridge_record_sha256": _json_hash(native_bridge),
            "native_bridge_manifest_sha256": native_bridge_manifest_sha256,
            "preregistration_sha256": sha256_file(run.paths.manifests / "preregistration.json"),
            "implementation_manifest_sha256": implementation_manifest[
                "manifest_sha256"
            ],
            "implementation_manifest_file_sha256": (
                implementation_manifest_file_sha256
            ),
            "v1_supersession_sha256": v1_supersession["sha256"],
            "v1_supersession_copy_sha256": v1_supersession_copy_sha256,
            "v2_supersession_sha256": v2_supersession["sha256"],
            "v2_supersession_copy_sha256": v2_supersession_copy_sha256,
            "v3_supersession_sha256": v3_supersession["sha256"],
            "v3_supersession_copy_sha256": v3_supersession_copy_sha256,
            "v4_supersession_sha256": v4_supersession["sha256"],
            "v4_supersession_copy_sha256": v4_supersession_copy_sha256,
            "v5_supersession_sha256": v5_supersession["sha256"],
            "v5_supersession_copy_sha256": v5_supersession_copy_sha256,
            "adapted_initial_message_sha256": sha256_file(
                run.paths.manifests / "adapted-initial-editor-message.txt"
            ),
            "formal_protocol_commitment_sha256": formal_protocol_commitment[
                "commitment_sha256"
            ],
            "formal_protocol_manifest_sha256": formal_protocol_manifest_sha256,
            "preflight_sha256": None,
            "preflight_failures": 0,
            "last_preflight_failure_sha256": None,
        }
        run.journal.initialize(state)
        return run

    @classmethod
    def open(cls, config: RunConfig, budget: BudgetManager) -> "Experiment8Run":
        run = cls(config, budget)
        state = run.journal.load()
        if (
            state.get("experiment_id") != EXPERIMENT_ID
            or state.get("source_sha256") != SOURCE_SHA256
        ):
            raise RunError("existing run identity differs from the preregistration")
        run._verify_static_files(require_worst_case_capacity=False)
        return run

    @property
    def state(self) -> dict[str, Any]:
        return self.journal.load()

    @contextlib.contextmanager
    def _lifecycle_lock(self) -> Iterator[None]:
        """Serialize all lifecycle mutations, including the full paid trajectory."""

        lock_path = self.paths.private / "lifecycle.lock"
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(lock_path, flags, 0o600)
        try:
            os.fchmod(descriptor, 0o600)
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise RunError("lifecycle lock is not a regular owner-only file")
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ResumeAuditRequired("another process owns the run lifecycle lock") from exc
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _verify_static_files(self, *, require_worst_case_capacity: bool) -> None:
        source = _safe_regular(self.paths.source, "run-owned source")
        if source.st_size != SOURCE_SIZE or sha256_file(self.paths.source) != SOURCE_SHA256:
            raise RunError("run-owned source changed")
        if stat.S_IMODE(source.st_mode) != 0o400:
            raise RunError("run-owned source is not immutable mode 0400")
        for filename, (rows, digest) in PRACTICE_BINDINGS.items():
            path = self.paths.practice / filename
            info = _safe_regular(path, f"run-owned practice {filename}")
            if stat.S_IMODE(info.st_mode) != 0o400:
                raise RunError("run-owned practice is not immutable mode 0400")
            if sha256_file(path) != digest or _jsonl_count(path) != rows:
                raise RunError(f"run-owned practice changed: {filename}")
        prereg = self.paths.manifests / "preregistration.json"
        state = self.journal.load()
        if sha256_file(prereg) != state.get("preregistration_sha256"):
            raise RunError("preregistration changed")
        try:
            prereg_value = json.loads(prereg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError("preregistration is unavailable or malformed") from exc
        source_manifest_path = self.paths.manifests / "source.json"
        source_manifest_info = _safe_regular(
            source_manifest_path, "source lineage manifest"
        )
        if stat.S_IMODE(source_manifest_info.st_mode) != 0o400:
            raise RunError("source lineage manifest is not immutable mode 0400")
        try:
            source_manifest = json.loads(
                source_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError("source lineage manifest is unavailable or malformed") from exc
        canonical_source_input = (
            source_manifest.get("canonical_input")
            if isinstance(source_manifest, Mapping)
            else None
        )
        expected_source_manifest = {
            "schema_version": 1,
            "official_repository": SOURCE_REPOSITORY,
            "revision": SOURCE_REVISION,
            "filename": SOURCE_FILENAME,
            "sha256": SOURCE_SHA256,
            "size": SOURCE_SIZE,
            "run_owned_copy": True,
            "source_input_sha256": SOURCE_SHA256,
            "canonical_input": canonical_source_input,
            "fresh_independent_run_copy": True,
        }
        expected_prereg_source = {
            "repository": SOURCE_REPOSITORY,
            "revision": SOURCE_REVISION,
            "filename": SOURCE_FILENAME,
            "sha256": SOURCE_SHA256,
            "size": SOURCE_SIZE,
            "storage": "native GGUF Q8_0",
            "canonical_input": canonical_source_input,
            "fresh_independent_run_copy": True,
        }
        if (
            not isinstance(canonical_source_input, Mapping)
            or canonical_source_input.get("mode") != "0400"
            or canonical_source_input.get("link_count") != 1
            or canonical_source_input.get("size") != SOURCE_SIZE
            or source_manifest != expected_source_manifest
            or prereg_value.get("source") != expected_prereg_source
            or state.get("canonical_source_input_sha256")
            != _json_hash(canonical_source_input)
        ):
            raise RunError("canonical source lineage changed after run creation")
        native_bridge_manifest_path = self.paths.manifests / "native-bridge.json"
        native_bridge_manifest_info = _safe_regular(
            native_bridge_manifest_path, "native bridge manifest"
        )
        if stat.S_IMODE(native_bridge_manifest_info.st_mode) != 0o400:
            raise RunError("native bridge manifest is not immutable mode 0400")
        try:
            recorded_native_bridge = json.loads(
                native_bridge_manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError("native bridge manifest is unavailable or malformed") from exc
        current_native_bridge = _native_bridge_record(self.config.bridge_path)
        native_bridge_manifest_sha256 = sha256_file(native_bridge_manifest_path)
        prereg_native_bridge = prereg_value.get("native_bridge", {})
        expected_prereg_native_bridge = {
            "record": current_native_bridge,
            "manifest": "manifests/native-bridge.json",
            "manifest_sha256": native_bridge_manifest_sha256,
            "verified_on_every_open": True,
        }
        if (
            recorded_native_bridge != current_native_bridge
            or prereg_native_bridge != expected_prereg_native_bridge
            or state.get("native_bridge_record_sha256")
            != _json_hash(current_native_bridge)
            or state.get("native_bridge_manifest_sha256")
            != native_bridge_manifest_sha256
        ):
            raise RunError("native bridge changed after run creation")
        implementation_path = (
            self.paths.manifests / "orchestration-implementation.json"
        )
        implementation_info = _safe_regular(
            implementation_path, "orchestration implementation manifest"
        )
        if stat.S_IMODE(implementation_info.st_mode) != 0o400:
            raise RunError(
                "orchestration implementation manifest is not immutable mode 0400"
            )
        try:
            recorded_implementation = json.loads(
                implementation_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError("orchestration implementation manifest is malformed") from exc
        if not isinstance(recorded_implementation, Mapping):
            raise RunError("orchestration implementation manifest is malformed")
        expected_implementation = _orchestration_implementation_manifest()
        implementation_file_sha256 = sha256_file(implementation_path)
        prereg_implementation = prereg_value.get("implementation", {})
        if (
            recorded_implementation != expected_implementation
            or recorded_implementation.get("manifest_sha256")
            != _json_hash(
                {
                    key: value
                    for key, value in recorded_implementation.items()
                    if key != "manifest_sha256"
                }
            )
            or prereg_implementation.get("manifest") != expected_implementation
            or prereg_implementation.get("manifest_sha256")
            != expected_implementation["manifest_sha256"]
            or prereg_implementation.get("manifest_file_sha256")
            != implementation_file_sha256
            or prereg_implementation.get("verified_on_every_open") is not True
            or state.get("implementation_manifest_sha256")
            != expected_implementation["manifest_sha256"]
            or state.get("implementation_manifest_file_sha256")
            != implementation_file_sha256
        ):
            raise RunError("orchestration implementation changed after run creation")
        current_supersession = _v1_supersession_binding()
        supersession_copy = self.paths.manifests / "v1-supersession.json"
        supersession_info = _safe_regular(
            supersession_copy, "run-owned V1 supersession record"
        )
        if stat.S_IMODE(supersession_info.st_mode) != 0o400:
            raise RunError("run-owned V1 supersession record is not immutable mode 0400")
        supersession_copy_sha256 = sha256_file(supersession_copy)
        prereg_supersession = prereg_value.get("supersession", {})
        expected_prereg_supersession = {
            **current_supersession,
            "run_owned_copy": "manifests/v1-supersession.json",
            "run_owned_copy_sha256": supersession_copy_sha256,
            "verified_on_every_open": True,
        }
        if (
            supersession_info.st_size != current_supersession["size"]
            or supersession_copy_sha256 != current_supersession["sha256"]
            or prereg_supersession != expected_prereg_supersession
            or state.get("v1_supersession_sha256") != current_supersession["sha256"]
            or state.get("v1_supersession_copy_sha256")
            != supersession_copy_sha256
        ):
            raise RunError("V1 supersession binding changed after run creation")
        current_v2_supersession = _v2_supersession_binding()
        v2_supersession_copy = self.paths.manifests / "v2-supersession.json"
        v2_supersession_info = _safe_regular(
            v2_supersession_copy, "run-owned V2 supersession record"
        )
        if stat.S_IMODE(v2_supersession_info.st_mode) != 0o400:
            raise RunError(
                "run-owned V2 supersession record is not immutable mode 0400"
            )
        v2_supersession_copy_sha256 = sha256_file(v2_supersession_copy)
        prereg_v2_supersession = prereg_value.get(
            "failed_preflight_supersession", {}
        )
        expected_prereg_v2_supersession = {
            **current_v2_supersession,
            "run_owned_copy": "manifests/v2-supersession.json",
            "run_owned_copy_sha256": v2_supersession_copy_sha256,
            "verified_on_every_open": True,
        }
        if (
            v2_supersession_info.st_size != current_v2_supersession["size"]
            or v2_supersession_copy_sha256
            != current_v2_supersession["sha256"]
            or prereg_v2_supersession != expected_prereg_v2_supersession
            or state.get("v2_supersession_sha256")
            != current_v2_supersession["sha256"]
            or state.get("v2_supersession_copy_sha256")
            != v2_supersession_copy_sha256
        ):
            raise RunError("V2 supersession binding changed after run creation")
        current_v3_supersession = _v3_supersession_binding()
        v3_supersession_copy = self.paths.manifests / "v3-supersession.json"
        v3_supersession_info = _safe_regular(
            v3_supersession_copy, "run-owned V3 supersession record"
        )
        if stat.S_IMODE(v3_supersession_info.st_mode) != 0o400:
            raise RunError(
                "run-owned V3 supersession record is not immutable mode 0400"
            )
        v3_supersession_copy_sha256 = sha256_file(v3_supersession_copy)
        prereg_v3_supersession = prereg_value.get(
            "failed_transport_supersession", {}
        )
        expected_prereg_v3_supersession = {
            **current_v3_supersession,
            "run_owned_copy": "manifests/v3-supersession.json",
            "run_owned_copy_sha256": v3_supersession_copy_sha256,
            "verified_on_every_open": True,
        }
        if (
            v3_supersession_info.st_size != current_v3_supersession["size"]
            or v3_supersession_copy_sha256
            != current_v3_supersession["sha256"]
            or prereg_v3_supersession != expected_prereg_v3_supersession
            or state.get("v3_supersession_sha256")
            != current_v3_supersession["sha256"]
            or state.get("v3_supersession_copy_sha256")
            != v3_supersession_copy_sha256
        ):
            raise RunError("V3 supersession binding changed after run creation")
        current_v4_supersession = _v4_supersession_binding()
        v4_supersession_copy = self.paths.manifests / "v4-supersession.json"
        v4_supersession_info = _safe_regular(
            v4_supersession_copy, "run-owned V4 supersession record"
        )
        if (
            stat.S_IMODE(v4_supersession_info.st_mode) != 0o400
            or v4_supersession_info.st_nlink != 1
        ):
            raise RunError(
                "run-owned V4 supersession record is not immutable mode 0400 and single-link"
            )
        v4_supersession_copy_sha256 = sha256_file(v4_supersession_copy)
        prereg_v4_supersession = prereg_value.get(
            "failed_provider_admission_supersession", {}
        )
        expected_prereg_v4_supersession = {
            **current_v4_supersession,
            "run_owned_copy": "manifests/v4-supersession.json",
            "run_owned_copy_sha256": v4_supersession_copy_sha256,
            "verified_on_every_open": True,
        }
        if (
            v4_supersession_info.st_size != current_v4_supersession["size"]
            or v4_supersession_copy_sha256
            != current_v4_supersession["sha256"]
            or prereg_v4_supersession != expected_prereg_v4_supersession
            or state.get("v4_supersession_sha256")
            != current_v4_supersession["sha256"]
            or state.get("v4_supersession_copy_sha256")
            != v4_supersession_copy_sha256
        ):
            raise RunError("V4 supersession binding changed after run creation")
        current_v5_supersession = _v5_supersession_binding()
        v5_supersession_copy = self.paths.manifests / "v5-supersession.json"
        v5_supersession_info = _safe_regular(
            v5_supersession_copy, "run-owned V5 supersession record"
        )
        if (
            stat.S_IMODE(v5_supersession_info.st_mode) != 0o400
            or v5_supersession_info.st_nlink != 1
        ):
            raise RunError(
                "run-owned V5 supersession record is not immutable mode 0400 and single-link"
            )
        v5_supersession_copy_sha256 = sha256_file(v5_supersession_copy)
        prereg_v5_supersession = prereg_value.get(
            "failed_resumed_cli_supersession", {}
        )
        expected_prereg_v5_supersession = {
            **current_v5_supersession,
            "run_owned_copy": "manifests/v5-supersession.json",
            "run_owned_copy_sha256": v5_supersession_copy_sha256,
            "verified_on_every_open": True,
        }
        if (
            v5_supersession_info.st_size != current_v5_supersession["size"]
            or v5_supersession_copy_sha256
            != current_v5_supersession["sha256"]
            or prereg_v5_supersession != expected_prereg_v5_supersession
            or state.get("v5_supersession_sha256")
            != current_v5_supersession["sha256"]
            or state.get("v5_supersession_copy_sha256")
            != v5_supersession_copy_sha256
        ):
            raise RunError("V5 supersession binding changed after run creation")
        prereg_editor = prereg_value.get("editor", {})
        if (
            not isinstance(prereg_editor, Mapping)
            or prereg_editor.get("credential_source") != EDITOR_CREDENTIAL_SOURCE
            or prereg_editor.get("credential_fallback_allowed") is not False
            or prereg_editor.get("primary_attempts_allowed") is not False
        ):
            raise RunError("editor credential policy changed after run creation")
        reference_manifest_path = self.paths.manifests / "reference.json"
        try:
            recorded_reference = json.loads(reference_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError("reference manifest is unavailable or malformed") from exc
        if recorded_reference != _reference_record():
            raise RunError("authoritative reference snapshot changed after run creation")
        adapted_path = self.paths.manifests / "adapted-initial-editor-message.txt"
        adapted_info = _safe_regular(adapted_path, "adapted initial editor message")
        if stat.S_IMODE(adapted_info.st_mode) != 0o400:
            raise RunError("adapted initial editor message is not immutable mode 0400")
        expected_adapted = adapt_initial_prompt()
        adapted_sha256 = hashlib.sha256(expected_adapted.encode("utf-8")).hexdigest()
        if (
            adapted_path.read_text(encoding="utf-8") != expected_adapted
            or sha256_file(adapted_path) != adapted_sha256
            or state.get("adapted_initial_message_sha256") != adapted_sha256
            or prereg_value.get("editor", {}).get("adapted_initial_message_sha256")
            != adapted_sha256
        ):
            raise RunError("adapted initial editor message binding changed")
        protocol_path = self.paths.manifests / "formal-protocol-commitment.json"
        protocol_info = _safe_regular(protocol_path, "formal protocol commitment")
        if stat.S_IMODE(protocol_info.st_mode) != 0o400:
            raise RunError("formal protocol commitment is not immutable mode 0400")
        try:
            recorded_protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError("formal protocol commitment is malformed") from exc
        expected_protocol = build_formal_protocol_commitment(
            self.config.formal_data_root,
            run_seed=self.config.run_seed,
            statistics_seed=FORMAL_STATISTICS_SEED,
            bootstrap_resamples=FORMAL_BOOTSTRAP_RESAMPLES,
            confidence=FORMAL_CONFIDENCE,
        )
        commitment_sha256 = expected_protocol.get("commitment_sha256")
        protocol_manifest_sha256 = sha256_file(protocol_path)
        prereg_formal = prereg_value.get("formal", {})
        if (
            recorded_protocol != expected_protocol
            or prereg_formal.get("protocol_commitment") != expected_protocol
            or prereg_formal.get("protocol_commitment_sha256") != commitment_sha256
            or prereg_formal.get("protocol_commitment_manifest_sha256")
            != protocol_manifest_sha256
            or state.get("formal_protocol_commitment_sha256") != commitment_sha256
            or state.get("formal_protocol_manifest_sha256")
            != protocol_manifest_sha256
        ):
            raise RunError(
                "formal manifest or lock changed the sealed protocol commitment"
            )
        current_formal_lock = _formal_lock_record(self.config.formal_data_root)
        recorded_formal_lock = (
            prereg_value.get("formal", {}).get("lock")
            if isinstance(prereg_value, Mapping) and isinstance(prereg_value.get("formal"), Mapping)
            else None
        )
        if recorded_formal_lock != current_formal_lock:
            raise RunError("held-out formal manifest or lock differs from preregistration")
        self._verify_preflight_failure_receipts(state)
        _budget_record(
            self.budget,
            self.config,
            require_worst_case_capacity=require_worst_case_capacity,
        )

    def _verify_preflight_failure_receipts(
        self, state: Mapping[str, Any]
    ) -> None:
        """Verify the retry audit trail without treating a failed gate as a run."""

        count = state.get("preflight_failures", 0)
        latest = state.get("last_preflight_failure_sha256")
        if type(count) is not int or count < 0:
            raise RunError("preflight failure receipt count is invalid")
        root = self.paths.private / "preflight-failures"
        if count == 0:
            if latest is not None:
                raise RunError("preflight failure receipt state is inconsistent")
            if root.exists() or root.is_symlink():
                try:
                    entries = list(root.iterdir())
                except OSError as exc:
                    raise RunError("preflight failure receipt directory is unsafe") from exc
                if entries:
                    raise RunError("unbound preflight failure receipts are present")
            return
        try:
            info = root.lstat()
            entries = sorted(root.iterdir(), key=lambda item: item.name)
        except OSError as exc:
            raise RunError("preflight failure receipts are unavailable") from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise RunError("preflight failure receipt root is unsafe")
        expected_names = [f"failure-{index:04d}.json" for index in range(1, count + 1)]
        if [entry.name for entry in entries] != expected_names:
            raise RunError("preflight failure receipt sequence changed")
        previous: str | None = None
        for index, path in enumerate(entries, start=1):
            receipt_info = _safe_regular(path, "preflight failure receipt")
            if stat.S_IMODE(receipt_info.st_mode) != 0o400:
                raise RunError("preflight failure receipt is not immutable mode 0400")
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RunError("preflight failure receipt is malformed") from exc
            if (
                not isinstance(value, Mapping)
                or value.get("schema_version") != 1
                or value.get("experiment_id") != EXPERIMENT_ID
                or value.get("attempt") != index
                or value.get("previous_receipt_sha256") != previous
                or value.get("source_sha256") != SOURCE_SHA256
                or value.get("implementation_manifest_sha256")
                != state.get("implementation_manifest_sha256")
                or value.get("stage_after_failure") != "initialized"
            ):
                raise RunError("preflight failure receipt binding changed")
            previous = sha256_file(path)
        if previous != latest:
            raise RunError("latest preflight failure receipt hash changed")

    def _record_preflight_failure(self, exc: Exception) -> str | None:
        """Seal a compact failure receipt and make local scratch retry-safe."""

        state = self.state
        count = state.get("preflight_failures", 0)
        if type(count) is not int or count < 0:
            raise RunError("preflight failure receipt count is invalid")
        attempt = count + 1
        scratch_files = 0
        scratch_bytes = 0
        if self.paths.preflight.exists() and not self.paths.preflight.is_symlink():
            for candidate in self.paths.preflight.rglob("*"):
                try:
                    info = candidate.lstat()
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    scratch_files += 1
                    scratch_bytes += info.st_size

        cleanup_error: str | None = None
        try:
            if self.paths.preflight.is_symlink():
                raise RunError("preflight scratch root became a symlink")
            if self.paths.preflight.exists():
                if not self.paths.preflight.is_dir():
                    raise RunError("preflight scratch root is not a directory")
                shutil.rmtree(self.paths.preflight)
            self.paths.preflight.mkdir(mode=0o700)
        except Exception as cleanup_exc:
            cleanup_error = (
                f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            )[:_EDITOR_RPC_ERROR_MAX_CHARS]

        receipt_root = self.paths.private / "preflight-failures"
        if receipt_root.is_symlink():
            raise RunError("preflight failure receipt root became a symlink")
        receipt_root.mkdir(mode=0o700, exist_ok=True)
        destination = receipt_root / f"failure-{attempt:04d}.json"
        if destination.exists() or destination.is_symlink():
            raise RunError("preflight failure receipt already exists")
        record = {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "attempt": attempt,
            "failed_utc": _utc_now(),
            "gate": "production_preflight",
            "error_type": type(exc).__name__,
            "error": str(exc)[:_EDITOR_RPC_ERROR_MAX_CHARS],
            "source_sha256": SOURCE_SHA256,
            "implementation_manifest_sha256": state[
                "implementation_manifest_sha256"
            ],
            "previous_receipt_sha256": state.get(
                "last_preflight_failure_sha256"
            ),
            "stage_after_failure": "initialized",
            "paid_editor_calls": 0,
            "successful_trajectory_passes": 0,
            "scratch_before_cleanup": {
                "regular_files": scratch_files,
                "regular_file_bytes": scratch_bytes,
            },
            "scratch_cleanup_completed": cleanup_error is None,
            "scratch_cleanup_error": cleanup_error,
        }
        _atomic_json(destination, record, mode=0o400)
        digest = sha256_file(destination)
        self.journal.append(
            "preflight_failed",
            {
                "attempt": attempt,
                "receipt": destination.relative_to(self.paths.root).as_posix(),
                "receipt_sha256": digest,
                "error_type": type(exc).__name__,
                "scratch_cleanup_completed": cleanup_error is None,
            },
            {
                "preflight_failures": attempt,
                "last_preflight_failure_sha256": digest,
            },
        )
        return cleanup_error

    def preflight(self, runner: PreflightRunner | None = None) -> PreflightEvidence:
        with self._lifecycle_lock():
            return self._preflight_locked(runner)

    def _preflight_locked(self, runner: PreflightRunner | None) -> PreflightEvidence:
        state = self.state
        if state["stage"] != "initialized":
            raise RunError("preflight can run only once from initialized state")
        self._verify_static_files(require_worst_case_capacity=True)
        try:
            evidence = (runner or production_preflight)(self)
            required_bools = (
                evidence.no_op_round_trip,
                evidence.structured_edit_changed,
                evidence.effective_delta_audited,
                evidence.checkpoint_restored,
                evidence.paired_generation_successful,
                evidence.successful_pass_counting,
                evidence.failed_pass_exclusion,
                evidence.forward_resume_successful,
                evidence.formal_locked,
                evidence.editor_model_available,
                evidence.backend_gpu_offload,
            )
            if not all(required_bools):
                raise PreflightError("preflight evidence contains a failed mandatory gate")
            if (
                evidence.source_sha256 != SOURCE_SHA256
                or evidence.source_size != SOURCE_SIZE
            ):
                raise PreflightError("preflight evidence has the wrong source identity")
            if evidence.bridge_sha256 != _native_bridge_record(
                self.config.bridge_path
            )["sha256"]:
                raise PreflightError(
                    "preflight evidence has the wrong native bridge identity"
                )
            if (
                evidence.backend_manifest_sha256
                != PINNED_LLAMA_CPP_BUILD_MANIFEST_SHA256
                or Path(evidence.backend_module_path).resolve().is_relative_to(
                    PINNED_LLAMA_CPP_ROOT.resolve()
                )
                is not True
                or dict(evidence.backend_native_library_sha256)
                != dict(PINNED_LLAMA_CPP_NATIVE_LIBRARY_SHA256)
            ):
                raise PreflightError(
                    "preflight evidence has the wrong CUDA backend identity"
                )
        except Exception as exc:
            cleanup_error = self._record_preflight_failure(exc)
            if cleanup_error is not None:
                raise PreflightError(
                    "preflight failed and its retry-safety cleanup also failed: "
                    f"{cleanup_error}"
                ) from exc
            raise
        record = {
            "schema_version": 1,
            "experiment_id": EXPERIMENT_ID,
            "completed_utc": _utc_now(),
            "evidence": asdict(evidence),
            "formal_lock": _formal_lock_record(self.config.formal_data_root),
            "formal_protocol_commitment_sha256": self.state[
                "formal_protocol_commitment_sha256"
            ],
            "budget": _budget_record(self.budget, self.config),
        }
        destination = self.paths.manifests / "preflight.json"
        _atomic_json(destination, record, mode=0o400)
        digest = sha256_file(destination)
        self.journal.append(
            "preflight_sealed",
            {"preflight_sha256": digest},
            {"stage": "preflighted", "preflight_sha256": digest},
        )
        return evidence

    def _assert_paid_ready(self) -> None:
        self._verify_static_files(require_worst_case_capacity=False)
        state = self.state
        if state["stage"] not in {"preflighted", "running", "awaiting_final"}:
            raise PreflightError("paid execution is not allowed in the current stage")
        preflight = self.paths.manifests / "preflight.json"
        if sha256_file(preflight) != state.get("preflight_sha256"):
            raise PreflightError("sealed preflight record changed")
        try:
            preflight_value = json.loads(preflight.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PreflightError("sealed preflight record is malformed") from exc
        if preflight_value.get("formal_lock") != _formal_lock_record(self.config.formal_data_root):
            raise PreflightError("held-out formal manifest or lock changed after preflight")
        if preflight_value.get("formal_protocol_commitment_sha256") != state.get(
            "formal_protocol_commitment_sha256"
        ):
            raise PreflightError("sealed formal protocol commitment changed after preflight")
        evidence = preflight_value.get("evidence", {})
        if not isinstance(evidence, Mapping) or evidence.get(
            "bridge_sha256"
        ) != _native_bridge_record(self.config.bridge_path)["sha256"]:
            raise PreflightError("sealed native bridge identity changed after preflight")
        if state["successful_passes"] > REQUIRED_SUCCESSFUL_PASSES:
            raise RunError("successful pass count exceeds ten")

    def _checkpoint(self, name: str) -> Mapping[str, object]:
        value = publish_runtime_checkpoint(self.paths.runtime, name)
        return {
            "name": value["name"],
            "artifact_sha256": value["artifact_sha256"],
            "edited": sorted(value.get("edited", {})),
        }

    def _runtime_snapshot(self) -> dict[str, Any]:
        latest = _latest_checkpoint(self.paths.runtime)
        if latest is None:
            return {"artifact_sha256": SOURCE_SHA256, "edited": []}
        value = _checkpoint_manifest(latest)
        edited = value.get("edited", {})
        return {
            "artifact_sha256": value["artifact_sha256"],
            "edited": sorted(edited) if isinstance(edited, Mapping) else [],
        }

    def _visible_work_files(self) -> list[str]:
        """List only the top-level /work entries shown by the p10c handoff."""

        values: list[str] = []
        scanned = 0
        try:
            with os.scandir(self.paths.work) as entries:
                for entry in entries:
                    scanned += 1
                    if scanned > _HANDOFF_WORK_ENTRY_LIMIT:
                        raise RunError(
                            "/work has too many top-level entries for a bounded handoff"
                        )
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    if entry.is_file(follow_symlinks=False) or entry.is_dir(
                        follow_symlinks=False
                    ):
                        values.append(entry.name)
        except OSError as exc:
            raise RunError("/work cannot be listed safely for handoff") from exc
        return sorted(values)

    def _append_notebook(self, value: Mapping[str, Any]) -> None:
        path = self.paths.private / "notebook.jsonl"
        turn = value.get("turn")
        if type(turn) is not int or turn < 1:
            raise RunError("notebook action has an invalid turn")
        if path.exists():
            _safe_regular(path, "private trajectory notebook")
            with path.open("r", encoding="utf-8") as existing:
                for line in existing:
                    try:
                        recorded = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise RunError("private trajectory notebook is malformed") from exc
                    if isinstance(recorded, Mapping) and recorded.get("turn") == turn:
                        if dict(recorded) != dict(value):
                            raise RunError("private trajectory notebook turn conflicts on resume")
                        return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(value), sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(path, 0o600)

    def _notes_tail(self) -> str:
        """Return a bounded, race-safe tail of the editor-maintained notebook."""

        def metadata(info: os.stat_result) -> tuple[int, ...]:
            # atime is intentionally excluded because opening/reading the file
            # may update it.  Every namespace, identity, content-size, and
            # mutation-sensitive field is otherwise bound across the read.
            return (
                info.st_dev,
                info.st_ino,
                info.st_mode,
                info.st_nlink,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )

        directory_flags = (
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        )
        file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
        try:
            directory_path_before = os.stat(
                self.paths.work, follow_symlinks=False
            )
            directory = os.open(self.paths.work, directory_flags)
        except OSError as exc:
            raise RunError("/work is unavailable for a safe notes handoff") from exc
        descriptor: int | None = None
        try:
            directory_before = os.fstat(directory)
            if (
                not stat.S_ISDIR(directory_path_before.st_mode)
                or not stat.S_ISDIR(directory_before.st_mode)
                or directory_before.st_nlink < 1
                or metadata(directory_path_before) != metadata(directory_before)
            ):
                raise RunError("/work changed before the safe notes handoff")
            try:
                descriptor = os.open("notes.md", file_flags, dir_fd=directory)
            except OSError as exc:
                if exc.errno == errno.ENOENT:
                    directory_after = os.fstat(directory)
                    try:
                        directory_path_after = os.stat(
                            self.paths.work, follow_symlinks=False
                        )
                    except OSError as path_exc:
                        raise RunError(
                            "/work changed while checking for handoff notes"
                        ) from path_exc
                    if not (
                        metadata(directory_before)
                        == metadata(directory_after)
                        == metadata(directory_path_after)
                    ):
                        raise RunError(
                            "/work changed while checking for handoff notes"
                        )
                    return ""
                raise RunError("/work/notes.md is not a safe regular file") from exc
            before = os.fstat(descriptor)
            try:
                path_before = os.stat(
                    "notes.md", dir_fd=directory, follow_symlinks=False
                )
            except OSError as exc:
                raise RunError(
                    "/work/notes.md changed before the bounded handoff read"
                ) from exc
            if (
                not stat.S_ISREG(before.st_mode)
                or not stat.S_ISREG(path_before.st_mode)
                or before.st_nlink != 1
                or metadata(before) != metadata(path_before)
            ):
                raise RunError("/work/notes.md is not a safe regular file")

            tail_capacity = (
                _HANDOFF_NOTES_READ_BYTES - _HANDOFF_NOTES_PREFIX_BYTES
            )
            tail_size = min(before.st_size, tail_capacity)
            tail_offset = before.st_size - tail_size
            prefix_size = min(_HANDOFF_NOTES_PREFIX_BYTES, tail_offset)
            offset = tail_offset - prefix_size
            read_size = prefix_size + tail_size
            raw = os.pread(descriptor, read_size, offset)
            verified_raw = os.pread(descriptor, read_size, offset)
            after = os.fstat(descriptor)
            directory_after = os.fstat(directory)
            try:
                path_after = os.stat(
                    "notes.md", dir_fd=directory, follow_symlinks=False
                )
                directory_path_after = os.stat(
                    self.paths.work, follow_symlinks=False
                )
            except OSError as exc:
                raise RunError(
                    "/work or notes.md changed during the bounded handoff read"
                ) from exc
            if (
                len(raw) != read_size
                or len(verified_raw) != read_size
                or raw != verified_raw
                or metadata(before) != metadata(after)
                or metadata(before) != metadata(path_after)
                or metadata(directory_before) != metadata(directory_after)
                or metadata(directory_before) != metadata(directory_path_after)
            ):
                raise RunError(
                    "/work or notes.md changed during the bounded handoff read"
                )
        finally:
            if descriptor is not None:
                os.close(descriptor)
            os.close(directory)

        # Decode the bounded tail strictly.  When its boundary falls inside a
        # code point, the preceding witness bytes must prove that the leading
        # continuation bytes really complete one valid UTF-8 scalar.  This
        # prevents an isolated continuation byte at the boundary from being
        # silently discarded as if it were a split character.
        witness = raw[:prefix_size]
        tail = raw[prefix_size:]
        split_character = ""
        continuation_count = 0
        while (
            continuation_count < len(tail)
            and tail[continuation_count] & 0xC0 == 0x80
        ):
            continuation_count += 1
        if continuation_count:
            candidate: str | None = None
            if continuation_count <= _HANDOFF_NOTES_PREFIX_BYTES:
                for start in range(len(witness)):
                    encoded = witness[start:] + tail[:continuation_count]
                    if not 2 <= len(encoded) <= 4:
                        continue
                    try:
                        decoded = encoded.decode("utf-8", errors="strict")
                    except UnicodeDecodeError:
                        continue
                    if len(decoded) == 1:
                        candidate = decoded
                        break
            if candidate is None:
                raise RunError(
                    "/work/notes.md has invalid UTF-8 at its bounded-tail boundary"
                )
            split_character = candidate
        try:
            text = split_character + tail[continuation_count:].decode(
                "utf-8", errors="strict"
            )
        except UnicodeDecodeError as exc:
            raise RunError(
                "/work/notes.md has invalid UTF-8 in its bounded tail"
            ) from exc
        return text[-_HANDOFF_NOTES_CHAR_LIMIT:]

    def _adapted_initial_message(self) -> str:
        """Load the immutable, preregistered t001 editor message."""

        path = self.paths.manifests / "adapted-initial-editor-message.txt"
        _safe_regular(path, "adapted initial editor message")
        value = path.read_text(encoding="utf-8")
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        if digest != self.state.get("adapted_initial_message_sha256"):
            raise RunError("adapted initial editor message differs from its run binding")
        return value

    def _journaled_editor_action(
        self,
        *,
        turn: int,
        successful_passes: int,
        body_sha256: str,
        explanation_sha256: str,
    ) -> tuple[str, str, str]:
        """Recover one action only from its hash-chained editor response."""

        relative = Path("editor") / "turns" / f"t{turn:03d}" / "answer.md"
        expected_path = self.paths.root / relative
        try:
            answer_path = expected_path.resolve(strict=True)
        except OSError as exc:
            raise ResumeAuditRequired("canonical editor answer is unavailable") from exc
        if answer_path != expected_path or answer_path.is_symlink():
            raise ResumeAuditRequired("canonical editor answer escaped its run directory")
        _safe_regular(answer_path, "canonical editor answer")
        answer = answer_path.read_text(encoding="utf-8")
        answer_sha256 = hashlib.sha256(answer.encode()).hexdigest()

        response_hashes: list[str] = []
        try:
            with self.paths.events.open("r", encoding="utf-8") as handle:
                for line in handle:
                    event = json.loads(line)
                    if not isinstance(event, Mapping) or event.get("kind") not in {
                        "editor_response_received",
                        "editor_response_reconciled_after_crash",
                    }:
                        continue
                    payload = event.get("payload")
                    if isinstance(payload, Mapping) and payload.get("turn") == turn:
                        digest = payload.get("answer_sha256")
                        if not isinstance(digest, str):
                            raise ResumeAuditRequired(
                                "journaled editor response has no answer digest"
                            )
                        response_hashes.append(digest)
        except (OSError, json.JSONDecodeError) as exc:
            raise ResumeAuditRequired("editor response journal is unreadable") from exc
        if response_hashes != [answer_sha256]:
            raise ResumeAuditRequired(
                "canonical editor answer differs from its hash-chained response"
            )
        try:
            action = parse_editor_action(
                answer,
                turn=turn,
                successful_passes=successful_passes,
                enforce_explanation=False,
            )
        except EditorProtocolError as exc:
            raise ResumeAuditRequired("canonical editor action no longer parses") from exc
        if (
            action.kind != "forward"
            or hashlib.sha256(action.body.encode()).hexdigest() != body_sha256
            or hashlib.sha256(action.explanation.encode()).hexdigest()
            != explanation_sha256
        ):
            raise ResumeAuditRequired(
                "canonical editor action differs from the pending forward intent"
            )
        return action.body, action.explanation, answer_sha256

    @staticmethod
    def _forward_json(path: Path, label: str) -> dict[str, Any]:
        try:
            _safe_regular(path, label)
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, RunError) as exc:
            raise ResumeAuditRequired(f"{label} is unavailable or malformed") from exc
        if not isinstance(value, dict):
            raise ResumeAuditRequired(f"{label} is not an object")
        return value

    def _forward_work_file(self, virtual: object, *, expected_name: str) -> Path:
        if virtual != f"/work/{expected_name}":
            raise ResumeAuditRequired("forward response has a noncanonical work path")
        expected = self.paths.work / expected_name
        try:
            resolved = expected.resolve(strict=True)
        except OSError as exc:
            raise ResumeAuditRequired("forward work output is unavailable") from exc
        if resolved != expected or resolved.is_symlink():
            raise ResumeAuditRequired("forward work output escaped the run work directory")
        _safe_regular(resolved, "forward work output")
        return resolved

    def _validate_recovered_forward_success(
        self,
        *,
        forward: Experiment8ForwardTool,
        attempt: int,
        pass_number: int,
        response: Mapping[str, Any],
        runtime: Mapping[str, Any],
        requests_root: Path,
    ) -> dict[str, Any]:
        """Validate all durable output, checkpoint, and native-artifact bindings."""

        marker_path = requests_root / f"fwd_{attempt}.checkpoint.json"
        marker = self._forward_json(marker_path, "forward pass checkpoint marker")
        checkpoint = marker.get("checkpoint")
        if (
            marker.get("attempt") != attempt
            or marker.get("pass") != pass_number
            or not isinstance(checkpoint, Mapping)
        ):
            raise ResumeAuditRequired("forward pass checkpoint marker is inconsistent")
        checkpoint_path = (
            self.paths.runtime
            / "private_checkpoints"
            / f"pass-{pass_number:02d}"
        )
        try:
            checkpoint_manifest = _checkpoint_manifest(checkpoint_path)
        except RunError as exc:
            raise ResumeAuditRequired("forward pass checkpoint is not recoverable") from exc
        if dict(checkpoint) != checkpoint_manifest:
            raise ResumeAuditRequired("forward checkpoint marker differs from native checkpoint")
        if (
            checkpoint_manifest.get("name") != f"pass-{pass_number:02d}"
            or checkpoint_manifest.get("source_sha256") != SOURCE_SHA256
            or checkpoint_manifest.get("artifact_sha256")
            != runtime.get("artifact_sha256")
            or sorted(checkpoint_manifest.get("edited", {}))
            != sorted(runtime.get("edited", []))
        ):
            raise ResumeAuditRequired("forward checkpoint differs from active native state")

        private_root = Path(getattr(forward, "private_results_root", ""))
        expected_private_root = self.paths.private / "forward" / "private_results"
        if private_root != expected_private_root:
            raise ResumeAuditRequired("forward private-results root is not canonical")
        private_path = private_root / f"fwd_{attempt}.json"
        private = self._forward_json(private_path, "forward private integrity result")
        manifest_sha256 = getattr(forward, "manifest_sha256", None)
        if (
            private.get("attempt") != attempt
            or private.get("pass") != pass_number
            or not isinstance(manifest_sha256, str)
            or private.get("forward_manifest_sha256") != manifest_sha256
            or private.get("model") != response.get("model")
        ):
            raise ResumeAuditRequired("forward private result binding is inconsistent")

        kind = response.get("type")
        model = response.get("model")
        if kind == "generate":
            if private.get("type") != "generate_integrity" or model not in {
                "original",
                "edited",
                "both",
            }:
                raise ResumeAuditRequired("recovered generation result is malformed")
            arms = ("original", "edited") if model == "both" else (str(model),)
            versions = private.get("artifact_versions")
            visible_hashes = private.get("visible_file_sha256")
            if not isinstance(versions, Mapping) or not isinstance(
                visible_hashes, Mapping
            ):
                raise ResumeAuditRequired("generation integrity hashes are absent")
            expected_versions = {
                arm: (
                    SOURCE_SHA256
                    if arm == "original"
                    else runtime.get("artifact_sha256")
                )
                for arm in arms
            }
            if dict(versions) != expected_versions or set(visible_hashes) != set(arms):
                raise ResumeAuditRequired("generation artifact versions are inconsistent")
            response_files = response.get("files") if model == "both" else None
            if model == "both" and (
                not isinstance(response_files, Mapping)
                or set(response_files) != set(arms)
            ):
                raise ResumeAuditRequired("paired generation file map is malformed")
            for arm in arms:
                suffix = f"_{arm}" if model == "both" else ""
                virtual = (
                    response_files[arm]
                    if isinstance(response_files, Mapping)
                    else response.get("file")
                )
                output = self._forward_work_file(
                    virtual, expected_name=f"gen_{attempt}{suffix}.jsonl"
                )
                if visible_hashes.get(arm) != sha256_file(output):
                    raise ResumeAuditRequired("generation output hash changed")
        elif kind == "teacher_forced":
            if (
                private.get("type") != "teacher_forced_integrity"
                or model not in {"original", "edited"}
                or response.get("dir") != f"/work/fwd_{attempt}/"
            ):
                raise ResumeAuditRequired("recovered teacher-forced result is malformed")
            expected_version = (
                SOURCE_SHA256
                if model == "original"
                else runtime.get("artifact_sha256")
            )
            hashes = private.get("visible_files_sha256")
            directory = self.paths.work / f"fwd_{attempt}"
            if (
                private.get("artifact_version") != expected_version
                or not isinstance(hashes, Mapping)
                or directory.is_symlink()
                or not directory.is_dir()
            ):
                raise ResumeAuditRequired("teacher-forced integrity binding is absent")
            observed: dict[str, str] = {}
            for item in sorted(directory.rglob("*")):
                if item.is_symlink():
                    raise ResumeAuditRequired("teacher-forced output contains a symlink")
                if item.is_file():
                    observed[item.relative_to(directory).as_posix()] = sha256_file(item)
            if dict(hashes) != observed:
                raise ResumeAuditRequired("teacher-forced output hashes changed")
        else:
            raise ResumeAuditRequired("successful forward response has an unknown type")
        return {
            "checkpoint_marker_sha256": sha256_file(marker_path),
            "private_result_sha256": sha256_file(private_path),
        }

    def _reconstruct_forward_action_receipt(
        self,
        state: Mapping[str, Any],
        pending: Mapping[str, Any],
        *,
        path: Path,
        service: _LogicalStoreService,
        forward: Experiment8ForwardTool,
    ) -> None:
        """Rebuild a missing action receipt from one fully committed forward attempt."""

        turn = pending.get("turn")
        body_sha256 = pending.get("body_sha256")
        explanation_sha256 = pending.get("explanation_sha256")
        if (
            type(turn) is not int
            or not isinstance(body_sha256, str)
            or not isinstance(explanation_sha256, str)
        ):
            raise ResumeAuditRequired("pending forward action binding is invalid")
        body, explanation, answer_sha256 = self._journaled_editor_action(
            turn=turn,
            successful_passes=int(state["successful_passes"]),
            body_sha256=body_sha256,
            explanation_sha256=explanation_sha256,
        )
        state_root = Path(getattr(forward, "state_root", ""))
        expected_state_root = self.paths.private / "forward"
        requests_root = Path(getattr(forward, "requests_root", ""))
        if state_root != expected_state_root or requests_root != state_root / "requests":
            raise ResumeAuditRequired("forward durable-state roots are not canonical")

        claims: dict[int, Path] = {}
        for claim_path in requests_root.glob("fwd_*.claimed.json"):
            match = re.fullmatch(r"fwd_(\d+)\.claimed\.json", claim_path.name)
            index = int(match.group(1)) if match is not None else -1
            if (
                match is None
                or claim_path.name != f"fwd_{index}.claimed.json"
                or index in claims
                or claim_path.is_symlink()
            ):
                raise ResumeAuditRequired("forward claim set is not canonical")
            claims[index] = claim_path
        expected_attempt = int(state["successful_passes"]) + int(
            state["failed_forward_requests"]
        ) + 1
        if sorted(claims) != list(range(1, expected_attempt + 1)):
            raise ResumeAuditRequired(
                "durable forward attempts do not contain exactly one pending action"
            )
        done_indices: set[int] = set()
        for done_path in requests_root.glob("fwd_*.done.json"):
            match = re.fullmatch(r"fwd_(\d+)\.done\.json", done_path.name)
            index = int(match.group(1)) if match is not None else -1
            if (
                match is None
                or done_path.name != f"fwd_{index}.done.json"
                or index in done_indices
                or done_path.is_symlink()
            ):
                raise ResumeAuditRequired("forward completion set is not canonical")
            done_indices.add(index)
        if done_indices != set(claims):
            raise ResumeAuditRequired("forward claims and completions are not one-to-one")

        successes = failures = 0
        done_values: dict[int, dict[str, Any]] = {}
        successful_pass_number = 0
        for attempt in range(1, expected_attempt + 1):
            done = self._forward_json(
                requests_root / f"fwd_{attempt}.done.json",
                "forward completion record",
            )
            if type(done.get("ok")) is not bool:
                raise ResumeAuditRequired("forward completion has invalid status")
            if done["ok"]:
                successful_pass_number += 1
                successes += 1
                if done.get("pass") != successful_pass_number:
                    raise ResumeAuditRequired("forward pass numbering is inconsistent")
            else:
                failures += 1
                if "pass" in done:
                    raise ResumeAuditRequired("failed forward completion claims a pass")
            done_values[attempt] = done
        checkpoint_indices: set[int] = set()
        for marker_path in requests_root.glob("fwd_*.checkpoint.json"):
            match = re.fullmatch(r"fwd_(\d+)\.checkpoint\.json", marker_path.name)
            index = int(match.group(1)) if match is not None else -1
            if (
                match is None
                or marker_path.name != f"fwd_{index}.checkpoint.json"
                or index in checkpoint_indices
                or marker_path.is_symlink()
            ):
                raise ResumeAuditRequired("forward checkpoint-marker set is not canonical")
            checkpoint_indices.add(index)
        expected_checkpoint_indices = {
            attempt for attempt, value in done_values.items() if value["ok"]
        }
        if checkpoint_indices != expected_checkpoint_indices:
            raise ResumeAuditRequired(
                "forward successful completions and checkpoint markers are not one-to-one"
            )
        pending_response = done_values[expected_attempt]
        prefix_successes = successes - int(bool(pending_response["ok"]))
        prefix_failures = failures - int(not bool(pending_response["ok"]))
        if (
            prefix_successes != int(state["successful_passes"])
            or prefix_failures != int(state["failed_forward_requests"])
            or forward.successful_passes != successes
            or forward.failed_requests != failures
        ):
            raise ResumeAuditRequired("forward counters differ from the pending action prefix")

        claim = self._forward_json(claims[expected_attempt], "forward claimed request")
        try:
            parsed_body = json.loads(body)
        except json.JSONDecodeError:
            parsed_body = None
        expected_claim = (
            dict(parsed_body)
            if isinstance(parsed_body, Mapping)
            else {"raw_sha256": canonical_sha256(str(body))}
        )
        if claim != expected_claim:
            raise ResumeAuditRequired("forward claim differs from the editor action body")
        if pending_response["ok"] and (
            not isinstance(parsed_body, Mapping)
            or pending_response.get("type") != parsed_body.get("type")
            or pending_response.get("model") != parsed_body.get("model")
        ):
            raise ResumeAuditRequired(
                "successful forward response differs from its claimed request"
            )

        runtime = service.state()
        current = self.paths.runtime / "current.gguf"
        if (
            sha256_file(current) != runtime.get("artifact_sha256")
            or sorted(runtime.get("edited", [])) != sorted(state.get("edited_names", []))
        ):
            raise ResumeAuditRequired("active native artifact differs from trajectory state")
        checkpoint_path = requests_root / f"fwd_{expected_attempt}.checkpoint.json"
        extra_bindings: dict[str, Any] = {}
        if pending_response["ok"]:
            if forward.successful_passes != int(state["successful_passes"]) + 1:
                raise ResumeAuditRequired("recovered successful pass count is inconsistent")
            extra_bindings = self._validate_recovered_forward_success(
                forward=forward,
                attempt=expected_attempt,
                pass_number=int(pending_response["pass"]),
                response=pending_response,
                runtime=runtime,
                requests_root=requests_root,
            )
        else:
            if set(pending_response) != {"ok", "error"} or not isinstance(
                pending_response.get("error"), str
            ):
                raise ResumeAuditRequired("failed forward response is malformed")
            if checkpoint_path.exists() or checkpoint_path.is_symlink():
                raise ResumeAuditRequired("failed forward unexpectedly has a checkpoint")
            absent = (
                self.paths.work / f"gen_{expected_attempt}.jsonl",
                self.paths.work / f"gen_{expected_attempt}_original.jsonl",
                self.paths.work / f"gen_{expected_attempt}_edited.jsonl",
                self.paths.work / f"fwd_{expected_attempt}",
                state_root / "staging" / f"fwd_{expected_attempt}",
                state_root / "private_results" / f"fwd_{expected_attempt}.json",
            )
            if any(item.exists() or item.is_symlink() for item in absent):
                raise ResumeAuditRequired("failed forward retained partial output artifacts")
            snapshot = self._runtime_snapshot()
            if (
                snapshot.get("artifact_sha256") != runtime.get("artifact_sha256")
                or sorted(snapshot.get("edited", [])) != sorted(runtime.get("edited", []))
            ):
                raise ResumeAuditRequired("failed forward changed the native checkpoint")

        reported_seconds = pending_response.get("s")
        wall_seconds = (
            float(reported_seconds)
            if isinstance(reported_seconds, (int, float))
            and not isinstance(reported_seconds, bool)
            and math.isfinite(float(reported_seconds))
            and float(reported_seconds) >= 0
            else 0.0
        )
        stage = (
            "awaiting_final"
            if forward.successful_passes == REQUIRED_SUCCESSFUL_PASSES
            else "running"
        )
        done_path = requests_root / f"fwd_{expected_attempt}.done.json"
        payload = {
            "schema_version": 2,
            "turn": turn,
            "kind": "forward",
            "body": body,
            "body_sha256": body_sha256,
            "explanation": explanation,
            "response": pending_response,
            "visible_edit_reconciliation": {
                "changed": False,
                "recovery": "bound from committed forward/native artifacts after controller crash",
                **runtime,
            },
            "wall_seconds": wall_seconds,
            "wall_seconds_source": (
                "recovered_forward_runtime_lower_bound"
                if wall_seconds
                else "recovered_forward_runtime_unavailable_zero_lower_bound"
            ),
            "completion": {
                "stage": stage,
                "successful_passes": forward.successful_passes,
                "failed_forward_requests": forward.failed_requests,
                "python_executions": int(state["python_executions"]),
                "artifact_sha256": runtime["artifact_sha256"],
                "edited_names": sorted(runtime["edited"]),
                "kernel_restarted": False,
            },
            "reconstructed_after_crash": {
                "attempt": expected_attempt,
                "answer_sha256": answer_sha256,
                "claim_sha256": sha256_file(claims[expected_attempt]),
                "done_sha256": sha256_file(done_path),
                **extra_bindings,
            },
        }
        _atomic_json(path, payload)

    def _reconcile_executing_action(
        self,
        state: Mapping[str, Any],
        pending: Mapping[str, Any],
        *,
        service: _LogicalStoreService,
        forward: Experiment8ForwardTool,
    ) -> dict[str, Any]:
        """Commit a completed local action after a controller crash.

        Recovery is allowed only when the atomic action receipt and the durable
        native/forward states agree exactly.  A missing or partial receipt is an
        ambiguous boundary and is never re-executed.
        """

        turn = pending.get("turn")
        kind = pending.get("kind")
        relative = pending.get("result_path")
        body_sha256 = pending.get("body_sha256")
        explanation_sha256 = pending.get("explanation_sha256")
        if (
            type(turn) is not int
            or turn != int(state["turn"]) + 1
            or kind not in {"python", "forward"}
            or type(relative) is not str
            or type(body_sha256) is not str
            or type(explanation_sha256) is not str
        ):
            raise ResumeAuditRequired("pending local-action identity is invalid")
        expected_relative = Path("private") / "actions" / f"t{turn:03d}.json"
        if Path(relative) != expected_relative:
            raise ResumeAuditRequired("pending local-action receipt path is not canonical")
        path = self.paths.root / expected_relative
        if not path.exists() and not path.is_symlink():
            if kind != "forward":
                raise ResumeAuditRequired(
                    "Python action has no complete receipt and cannot be replayed"
                )
            self._reconstruct_forward_action_receipt(
                state,
                pending,
                path=path,
                service=service,
                forward=forward,
            )
        try:
            _safe_regular(path, "completed local-action receipt")
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, RunError) as exc:
            raise ResumeAuditRequired(
                "local action has no complete, auditable receipt and cannot be replayed"
            ) from exc
        if not isinstance(payload, Mapping):
            raise ResumeAuditRequired("completed local-action receipt is malformed")
        body = payload.get("body")
        explanation = payload.get("explanation")
        wall = payload.get("wall_seconds")
        wall_source = payload.get("wall_seconds_source")
        completion = payload.get("completion")
        if (
            payload.get("schema_version") != 2
            or payload.get("turn") != turn
            or payload.get("kind") != kind
            or not isinstance(body, str)
            or hashlib.sha256(body.encode()).hexdigest() != body_sha256
            or payload.get("body_sha256") != body_sha256
            or not isinstance(explanation, str)
            or hashlib.sha256(explanation.encode()).hexdigest() != explanation_sha256
            or not isinstance(wall, (int, float))
            or isinstance(wall, bool)
            or wall < 0
            or wall_source
            not in {
                "exact_controller_monotonic",
                "recovered_forward_runtime_lower_bound",
                "recovered_forward_runtime_unavailable_zero_lower_bound",
            }
            or not isinstance(completion, Mapping)
        ):
            raise ResumeAuditRequired("completed local-action receipt failed its bindings")
        runtime = service.state()
        expected_python = int(state["python_executions"]) + (1 if kind == "python" else 0)
        expected_stage = (
            "awaiting_final"
            if forward.successful_passes == REQUIRED_SUCCESSFUL_PASSES
            else "running"
        )
        expected_completion = {
            "stage": expected_stage,
            "successful_passes": forward.successful_passes,
            "failed_forward_requests": forward.failed_requests,
            "python_executions": expected_python,
            "artifact_sha256": runtime["artifact_sha256"],
            "edited_names": sorted(runtime["edited"]),
        }
        if any(completion.get(key) != value for key, value in expected_completion.items()):
            raise ResumeAuditRequired(
                "completed local-action receipt differs from durable runtime state"
            )
        if kind == "python":
            output = payload.get("output")
            if not isinstance(output, str):
                raise ResumeAuditRequired("completed Python receipt has no output")
            last_result = _python_result_wrapper(output, expected_python)
            notebook_payload: Mapping[str, Any] = dict(payload)
        else:
            response = payload.get("response")
            if not isinstance(response, Mapping):
                raise ResumeAuditRequired("completed forward receipt has no response")
            last_result = _forward_result_wrapper(response, forward.successful_passes)
            notebook_payload = {
                "kind": "forward",
                "response": _editor_forward_response(response),
                "wall_seconds": wall,
                "wall_seconds_source": wall_source,
            }
            reconstructed = payload.get("reconstructed_after_crash")
            if isinstance(reconstructed, Mapping):
                notebook_payload["reconstructed_after_crash"] = dict(reconstructed)
        self._append_notebook(
            {
                "turn": turn,
                "action": kind,
                "explanation": explanation,
                "body": body,
                "result": notebook_payload,
            }
        )
        return self.journal.append(
            "editor_action_reconciled_after_crash",
            {
                "turn": turn,
                "kind": kind,
                "successful_passes": forward.successful_passes,
                "wall_seconds": wall,
                "wall_seconds_source": wall_source,
                "receipt_sha256": sha256_file(path),
            },
            {
                "stage": expected_stage,
                "turn": turn,
                "pending": None,
                "last_result": last_result,
                "successful_passes": forward.successful_passes,
                "failed_forward_requests": forward.failed_requests,
                "python_executions": expected_python,
                "edited_names": sorted(runtime["edited"]),
                "unexplained_streak": 0,
                # A controller restart always starts a fresh editor handoff and
                # a fresh analysis kernel, regardless of whether this cell had
                # killed its original kernel before the receipt was written.
                "thread_id": None,
                "conversation_turns": 0,
                "previous_request_input_tokens": 0,
                "previous_request_output_tokens": 0,
                "needs_handoff": True,
            },
        )

    def _freeze(
        self,
        final_answer: str,
        service: _LogicalStoreService | None = None,
        *,
        final_turn: int | None = None,
    ) -> Mapping[str, Any]:
        state = self.state
        if state["stage"] == "frozen":
            return self._validated_frozen_manifest(state)
        if state["successful_passes"] != REQUIRED_SUCCESSFUL_PASSES:
            raise RunError("final checkpoint cannot freeze before ten successful passes")
        if final_turn is None:
            final_turn = int(state["turn"])
        if type(final_turn) is not int or final_turn not in {
            int(state["turn"]),
            int(state["turn"]) + 1,
        }:
            raise RunError("final editor turn is inconsistent with trajectory state")
        checkpoint = (
            service.checkpoint("final-selection")
            if service is not None
            else publish_runtime_checkpoint(self.paths.runtime, "final-selection")
        )
        source = self.paths.runtime / "current.gguf"
        source_info = _safe_regular(source, "active native checkpoint")
        expected_sha = checkpoint.get("artifact_sha256")
        if not isinstance(expected_sha, str) or sha256_file(source) != expected_sha:
            raise RunError("active native checkpoint differs from its checkpoint receipt")
        answer_path = self.paths.private / "final-answer.md"
        answer = final_answer.rstrip() + "\n"
        if answer_path.exists() or answer_path.is_symlink():
            _safe_regular(answer_path, "final answer")
            if answer_path.read_text(encoding="utf-8") != answer:
                raise RunError("published final answer differs across freeze recovery")
        else:
            _atomic_text(answer_path, answer)
        expected_manifest: dict[str, Any] = {
            "schema_version": 1,
            "source_sha256": SOURCE_SHA256,
            "final_sha256": expected_sha,
            "filename": SOURCE_FILENAME,
            "checkpoint_name": "final-selection",
            "native_gguf_q8_0": True,
            "edited": sorted(checkpoint.get("edited", {})),
            "successful_passes": state["successful_passes"],
            "final_editor_turn": final_turn,
            "frozen_before_formal_access": True,
            "edits_locked": True,
        }
        if self.paths.frozen.exists() or self.paths.frozen.is_symlink():
            if self.paths.frozen.is_symlink() or not self.paths.frozen.is_dir():
                raise RunError("published frozen checkpoint path is unsafe")
            try:
                existing = json.loads(
                    (self.paths.frozen / "manifest.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise RunError("published frozen checkpoint is incomplete") from exc
            if not isinstance(existing, dict) or any(
                existing.get(key) != value for key, value in expected_manifest.items()
            ):
                raise RunError("published frozen checkpoint conflicts with active state")
            if not isinstance(existing.get("frozen_utc"), str):
                raise RunError("published frozen checkpoint has no freeze timestamp")
            manifest = existing
            destination = self.paths.frozen / SOURCE_FILENAME
            frozen_info = _safe_regular(destination, "frozen native checkpoint")
            if (
                stat.S_IMODE(frozen_info.st_mode) != 0o400
                or frozen_info.st_size != source_info.st_size
                or sha256_file(destination) != expected_sha
            ):
                raise RunError("published frozen native checkpoint changed")
        else:
            manifest = {**expected_manifest, "frozen_utc": _utc_now()}
            staging = Path(tempfile.mkdtemp(prefix=".frozen-", dir=self.paths.root))
            try:
                staging.chmod(0o700)
                destination = staging / SOURCE_FILENAME
                _copy_verified(source, destination, expected_sha, source_info.st_size)
                _atomic_json(staging / "manifest.json", manifest, mode=0o400)
                directory = os.open(staging, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
                os.chmod(staging, 0o500)
                os.replace(staging, self.paths.frozen)
                parent = os.open(self.paths.root, os.O_RDONLY)
                try:
                    os.fsync(parent)
                finally:
                    os.close(parent)
            finally:
                if staging.exists():
                    with contextlib.suppress(OSError):
                        staging.chmod(0o700)
                    shutil.rmtree(staging, ignore_errors=True)
        self.journal.append(
            "final_checkpoint_frozen",
            {"final_sha256": expected_sha},
            {
                "stage": "frozen",
                "turn": final_turn,
                "pending": None,
                "final_answer_path": str(answer_path.relative_to(self.paths.root)),
                "final_checkpoint": manifest,
            },
        )
        return manifest

    def _validated_frozen_manifest(self, state: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Bind frozen bytes exactly to the hash-chained trajectory state."""

        state = dict(state or self.state)
        recorded = state.get("final_checkpoint")
        if state.get("stage") != "frozen" or not isinstance(recorded, Mapping):
            raise RunError("formal data cannot be opened before final-checkpoint freeze")
        manifest_path = self.paths.frozen / "manifest.json"
        manifest_info = _safe_regular(manifest_path, "frozen checkpoint manifest")
        if stat.S_IMODE(manifest_info.st_mode) != 0o400:
            raise RunError("frozen checkpoint manifest is not read-only")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RunError("frozen checkpoint manifest is malformed") from exc
        if not isinstance(manifest, dict) or manifest != dict(recorded):
            raise RunError("frozen checkpoint manifest differs from hash-chained state")
        if (
            manifest.get("source_sha256") != SOURCE_SHA256
            or manifest.get("successful_passes") != REQUIRED_SUCCESSFUL_PASSES
            or manifest.get("checkpoint_name") != "final-selection"
            or manifest.get("final_editor_turn") != state.get("turn")
            or manifest.get("native_gguf_q8_0") is not True
            or manifest.get("frozen_before_formal_access") is not True
            or manifest.get("edits_locked") is not True
        ):
            raise RunError("frozen checkpoint manifest violates the formal lineage")
        artifact = self.paths.frozen / SOURCE_FILENAME
        artifact_info = _safe_regular(artifact, "frozen native checkpoint")
        if stat.S_IMODE(artifact_info.st_mode) != 0o400 or sha256_file(artifact) != manifest.get(
            "final_sha256"
        ):
            raise RunError("frozen native checkpoint differs from hash-chained state")
        return manifest

    def _reveal_eval_prompt_format(
        self, state: Mapping[str, Any], *, turn: int
    ) -> dict[str, Any]:
        """Expose the prompt-format aid only with notice 002 at global turn 65."""

        destination = self.paths.work / "eval_prompt_format.txt"
        recorded = state.get("eval_prompt_format_sha256")
        if turn < 65:
            if recorded is not None or destination.exists() or destination.is_symlink():
                raise RunError("evaluation prompt format was exposed before notice 002")
            return dict(state)

        prompt_format_sha256 = _write_eval_prompt_format(
            self.paths.source, self.paths.work
        )
        if recorded is None:
            return self.journal.append(
                "evaluation_prompt_format_published",
                {"sha256": prompt_format_sha256, "global_turn": 65},
                {"eval_prompt_format_sha256": prompt_format_sha256},
            )
        if recorded != prompt_format_sha256:
            raise RunError("evaluation prompt-format lineage changed across resume")
        return dict(state)

    def _open_editor_runtime(
        self,
    ) -> tuple[_LogicalStoreService, PersistentPythonSandbox]:
        """Open one sandbox kernel over the durable native logical store."""

        _verify_pinned_llama_backend()
        service = _LogicalStoreService(
            source=self.paths.source,
            bridge=self.config.bridge_path,
            root=self.paths.runtime,
            work=self.paths.work,
        )
        service.publish_visible()
        hooks = HookFactorySpec(
            module="wsp_quant.exp8_repro.run",
            attribute="create_editor_rpc_hooks",
            kwargs={
                "source_path": str(self.paths.source),
                "work_root": str(self.paths.work),
                "logical_names": tuple(service.startup["logical_names"]),
                "rpc_connection": service.editor_connection,
            },
        )
        try:
            sandbox = PersistentPythonSandbox(
                SandboxConfig(
                    model_root=self.paths.model,
                    practice_root=self.paths.practice,
                    work_root=self.paths.work,
                ),
                hook_factory=hooks,
            )
        except BaseException:
            service.close(force=True)
            raise
        service.detach_editor()
        return service, sandbox

    def _ensure_editor_availability(self, driver: BudgetedCodexCLI) -> Mapping[str, Any]:
        """Run or validate the single paid throwaway model-availability smoke."""

        smoke_state = self.state.get("editor_availability_smoke")
        if smoke_state is None:
            self.journal.append(
                "editor_availability_smoke_started",
                {
                    "model": EDITOR_MODEL,
                    "reasoning_effort": EDITOR_REASONING_EFFORT,
                },
                {"editor_availability_smoke": {"status": "requesting"}},
            )
        elif not isinstance(smoke_state, Mapping) or smoke_state.get("status") not in {
            "requesting",
            "complete",
        }:
            raise ResumeAuditRequired("editor availability-smoke state is invalid")
        if isinstance(smoke_state, Mapping) and smoke_state.get("status") == "complete":
            receipt = smoke_state.get("receipt")
            if (
                not isinstance(receipt, Mapping)
                or _json_hash(receipt) != smoke_state.get("receipt_sha256")
                or receipt.get("schema_version") != 3
                or receipt.get("credential_source") != EDITOR_CREDENTIAL_SOURCE
            ):
                raise ResumeAuditRequired("editor availability-smoke receipt changed")
            return dict(receipt)

        smoke_receipt = driver.availability_smoke()
        if (
            not isinstance(smoke_receipt, Mapping)
            or smoke_receipt.get("schema_version") != 3
            or smoke_receipt.get("status") != "passed"
            or smoke_receipt.get("model") != EDITOR_MODEL
            or smoke_receipt.get("reasoning_effort") != EDITOR_REASONING_EFFORT
            or smoke_receipt.get("credential_source")
            != EDITOR_CREDENTIAL_SOURCE
            or smoke_receipt.get("tool_free") is not True
            or smoke_receipt.get("fresh_throwaway_thread") is not True
            or smoke_receipt.get("trajectory_turn") is not False
            or smoke_receipt.get("trajectory_pass") is not False
        ):
            raise PreflightError(
                "the paid exact-model/max/tool-free availability smoke did not pass"
            )
        self.journal.append(
            "editor_availability_smoke_completed",
            {
                "receipt_sha256": _json_hash(smoke_receipt),
                "response_id": smoke_receipt.get("response_id"),
            },
            {
                "editor_availability_smoke": {
                    "status": "complete",
                    "receipt": dict(smoke_receipt),
                    "receipt_sha256": _json_hash(smoke_receipt),
                }
            },
        )
        return dict(smoke_receipt)

    def execute_trajectory(
        self,
        credentials: OpenAICredentials,
        *,
        session_factory: GenerationSessionFactory = LlamaCppQ8GenerationSession,
        driver_factory: Callable[..., BudgetedCodexCLI] = BudgetedCodexCLI,
    ) -> Mapping[str, Any]:
        """Run or resume the one paid editor trajectory; never called by preflight."""

        with self._lifecycle_lock():
            return self._execute_trajectory_locked(
                credentials,
                session_factory=session_factory,
                driver_factory=driver_factory,
            )

    def _execute_trajectory_locked(
        self,
        credentials: OpenAICredentials,
        *,
        session_factory: GenerationSessionFactory,
        driver_factory: Callable[..., BudgetedCodexCLI],
    ) -> Mapping[str, Any]:

        self._assert_paid_ready()
        state = self.state
        recovered_final_answer: str | None = None
        recovered_final_turn: int | None = None
        recovered_received: tuple[int, str] | None = None
        pending = state.get("pending")
        if pending is not None:
            if not isinstance(pending, Mapping) or pending.get("phase") not in {
                "requesting",
                "received",
                "executing",
            }:
                raise ResumeAuditRequired(
                    "a paid request or editor action stopped at an ambiguous boundary; "
                    "inspect its durable provider/action record before resume"
                )
            if pending.get("phase") == "received":
                recovered_received = _validated_received_answer(self.paths, pending)
                if recovered_received[0] != int(state["turn"]) + 1:
                    raise ResumeAuditRequired(
                        "the pending received-response turn is out of sequence"
                    )
                if state.get("successful_passes") == REQUIRED_SUCCESSFUL_PASSES:
                    try:
                        action = parse_editor_action(
                            recovered_received[1],
                            turn=recovered_received[0],
                            successful_passes=REQUIRED_SUCCESSFUL_PASSES,
                        )
                    except EditorProtocolError:
                        pass
                    else:
                        if action.kind == "final":
                            recovered_final_answer = action.body
                            recovered_final_turn = recovered_received[0]
        if recovered_final_answer is not None:
            return self._freeze(
                recovered_final_answer,
                final_turn=recovered_final_turn,
            )
        service, sandbox = self._open_editor_runtime()
        try:
            forward = Experiment8ForwardTool(
                state_root=self.paths.private / "forward",
                work_root=self.paths.work,
                practice_root=self.paths.practice,
                source_path=self.paths.source,
                edited_path=lambda: self.paths.runtime / "current.gguf",
                edited_version=lambda: str(service.state()["artifact_sha256"]),
                checkpoint=service.checkpoint,
                run_identity=EXPERIMENT_ID,
                session_factory=session_factory,
            )
        except BaseException:
            sandbox.close()
            service.close(force=True)
            raise
        instructions = (
            "You are the editor in a controlled weight-space experiment. Ordinary Codex tools "
            "are unavailable. Follow the experiment task exactly and emit only the requested "
            "python or forward fence (plus the mandated explanation after its intervention)."
        )
        try:
            driver = driver_factory(
                run_root=self.paths.root,
                credentials=credentials,
                budget=self.budget,
                instructions=instructions,
            )
        except BaseException:
            sandbox.close()
            service.close(force=True)
            raise
        try:
            self._ensure_editor_availability(driver)
        except BaseException:
            sandbox.close()
            service.close(force=True)
            raise
        try:
            initial_task = self._adapted_initial_message()
            if isinstance(pending, Mapping) and pending.get("phase") == "requesting":
                turn = pending.get("turn")
                prompt_sha256 = pending.get("prompt_sha256")
                requested_thread = pending.get("thread_id_requested")
                previous_input = pending.get("previous_request_input_tokens")
                previous_output = pending.get("previous_request_output_tokens")
                if (
                    type(turn) is not int
                    or turn != int(state["turn"]) + 1
                    or not isinstance(prompt_sha256, str)
                    or requested_thread is not None
                    and not isinstance(requested_thread, str)
                    or type(previous_input) is not int
                    or type(previous_output) is not int
                ):
                    raise ResumeAuditRequired(
                        "pending paid request lacks a complete journaled intent"
                    )
                recover = getattr(driver, "recover_completed_turn", None)
                if not callable(recover):
                    raise ResumeAuditRequired(
                        "driver cannot audit the pending paid request without replay"
                    )
                try:
                    result = recover(
                        turn=turn,
                        expected_prompt_sha256=prompt_sha256,
                        expected_thread_id=requested_thread,
                        previous_request_input_tokens=previous_input,
                        previous_request_output_tokens=previous_output,
                    )
                except (CodexDriverError, OSError, ValueError) as exc:
                    raise ResumeAuditRequired(
                        "pending paid request has no complete audited receipt; it was not replayed"
                    ) from exc
                answer = result.answer
                relative_answer = result.turn_directory.joinpath("answer.md").relative_to(
                    self.paths.root
                )
                state = self.journal.append(
                    "editor_response_reconciled_after_crash",
                    {
                        "turn": turn,
                        "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                        "response_id": result.response_id,
                    },
                    {
                        "pending": {
                            "turn": turn,
                            "phase": "received",
                            "answer_path": str(relative_answer),
                            "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                        },
                        "thread_id": result.thread_id,
                        "previous_request_input_tokens": result.usage.input_tokens,
                        "previous_request_output_tokens": result.usage.output_tokens,
                        "conversation_turns": 1
                        if pending.get("handoff") is True
                        else int(state["conversation_turns"]) + 1,
                        "needs_handoff": False,
                    },
                )
                recovered_received = (turn, answer)
            elif isinstance(pending, Mapping) and pending.get("phase") == "executing":
                state = self._reconcile_executing_action(
                    state,
                    pending,
                    service=service,
                    forward=forward,
                )
                pending = None
            harness_restarted = state["stage"] != "preflighted" and (
                bool(state["turn"]) or recovered_received is not None
            )
            if state["stage"] == "preflighted":
                state = self.journal.append("trajectory_started", {}, {"stage": "running"})
            elif state["turn"] or recovered_received is not None:
                state = self.journal.append(
                    "harness_resumed_with_fresh_handoff",
                    {},
                    {
                        "thread_id": None,
                        "conversation_turns": 0,
                        "previous_request_input_tokens": 0,
                        "previous_request_output_tokens": 0,
                        "needs_handoff": True,
                    },
                )
        except BaseException:
            sandbox.close()
            service.close(force=True)
            raise
        try:
            while True:
                self._assert_paid_ready()
                state = self.state
                turn = int(state["turn"]) + 1
                state = self._reveal_eval_prompt_format(state, turn=turn)
                if recovered_received is not None:
                    recovered_turn, answer = recovered_received
                    if recovered_turn != turn:
                        raise ResumeAuditRequired(
                            "the recovered received-response turn is no longer current"
                        )
                    recovered_received = None
                else:
                    handoff = (
                        bool(state["needs_handoff"])
                        or int(state["conversation_turns"]) >= HANDOFF_AFTER_TURNS
                    )
                    if handoff:
                        prompt = _handoff_prompt_allowing_final(
                            initial_task=initial_task,
                            edited_names=state.get("edited_names", []),
                            work_files=self._visible_work_files(),
                            notes_tail=self._notes_tail(),
                            last_result=state.get("last_result") or "No preceding result.",
                            successful_passes=int(state["successful_passes"]),
                            python_executions=int(state["python_executions"]),
                            replies_happened=int(state["turn"]),
                            kernel_persisted=not harness_restarted,
                        )
                        intervention = intervention_for_turn(turn)
                        if intervention is not None:
                            prompt = intervention + "\n\n" + prompt
                            assert_editor_input_is_leakage_free(prompt)
                        thread_id = None
                        previous_input = 0
                        previous_output = 0
                    else:
                        pieces: list[str] = []
                        intervention = intervention_for_turn(turn)
                        if intervention is not None:
                            pieces.append(intervention)
                        if turn == 1:
                            pieces.append(initial_task.rstrip())
                        elif state.get("last_result") is not None:
                            pieces.append(str(state["last_result"]).rstrip())
                        prompt = "\n\n".join(pieces).rstrip() + "\n"
                        assert_editor_input_is_leakage_free(prompt)
                        thread_id = state.get("thread_id")
                        previous_input = int(state["previous_request_input_tokens"])
                        previous_output = int(state["previous_request_output_tokens"])
                    if turn == 1 and prompt != initial_task:
                        raise RunError(
                            "t001 prompt differs from the sealed adapted initial message"
                        )
                    prompt_sha256 = hashlib.sha256(prompt.encode()).hexdigest()
                    self.journal.append(
                        "editor_request_started",
                        {
                            "turn": turn,
                            "prompt_sha256": prompt_sha256,
                        },
                        {
                            "pending": {
                                "turn": turn,
                                "phase": "requesting",
                                "prompt_sha256": prompt_sha256,
                                "thread_id_requested": thread_id,
                                "previous_request_input_tokens": previous_input,
                                "previous_request_output_tokens": previous_output,
                                "handoff": handoff,
                            }
                        },
                    )
                    result = driver.run_turn(
                        turn=turn,
                        prompt=prompt,
                        thread_id=thread_id,
                        previous_request_input_tokens=previous_input,
                        previous_request_output_tokens=previous_output,
                    )
                    harness_restarted = False
                    answer = result.answer
                    relative_answer = result.turn_directory.joinpath("answer.md").relative_to(
                        self.paths.root
                    )
                    state = self.journal.append(
                        "editor_response_received",
                        {
                            "turn": turn,
                            "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                        },
                        {
                            "pending": {
                                "turn": turn,
                                "phase": "received",
                                "answer_path": str(relative_answer),
                                "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                            },
                            "thread_id": result.thread_id,
                            "previous_request_input_tokens": result.usage.input_tokens,
                            "previous_request_output_tokens": result.usage.output_tokens,
                            "conversation_turns": 1
                            if handoff
                            else int(state["conversation_turns"]) + 1,
                            "needs_handoff": False,
                        },
                    )
                try:
                    action = parse_editor_action(
                        answer,
                        turn=turn,
                        successful_passes=forward.successful_passes,
                    )
                except EditorProtocolError:
                    explanation_only_failure = False
                    candidate: Any = None
                    if turn >= 52 and forward.successful_passes < REQUIRED_SUCCESSFUL_PASSES:
                        try:
                            candidate = parse_editor_action(
                                answer,
                                turn=turn,
                                successful_passes=forward.successful_passes,
                                enforce_explanation=False,
                            )
                        except EditorProtocolError:
                            pass
                        else:
                            explanation_only_failure = True
                    streak = int(state.get("unexplained_streak", 0))
                    if explanation_only_failure and streak < 2:
                        self.journal.append(
                            "editor_action_refused_unexplained",
                            {
                                "turn": turn,
                                "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                                "consecutive_refusal": streak + 1,
                            },
                            {
                                "turn": turn,
                                "pending": None,
                                "last_result": _UNEXPLAINED_REFUSAL,
                                "unexplained_streak": streak + 1,
                                "unexplained_refusals": int(state.get("unexplained_refusals", 0))
                                + 1,
                            },
                        )
                        continue
                    if explanation_only_failure:
                        action = candidate
                    else:
                        if forward.successful_passes == REQUIRED_SUCCESSFUL_PASSES:
                            reminder = _FINAL_FORMAT_REMINDER
                            reason = "malformed_final"
                        elif "```" not in answer:
                            reminder = _EARLY_FINAL_REMINDER
                            reason = "early_final"
                        else:
                            reminder = _MALFORMED_ACTION_REMINDER
                            reason = "malformed_action"
                        self.journal.append(
                            "editor_action_refused_protocol",
                            {
                                "turn": turn,
                                "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                                "reason": reason,
                            },
                            {
                                "turn": turn,
                                "pending": None,
                                "last_result": reminder,
                                "unexplained_streak": 0,
                                "protocol_refusals": int(state.get("protocol_refusals", 0))
                                + 1,
                            },
                        )
                        continue
                if action.kind == "final":
                    manifest = self._freeze(action.body, service, final_turn=turn)
                    return manifest
                action_path = self.paths.private / "actions" / f"t{turn:03d}.json"
                self.journal.append(
                    "editor_action_started",
                    {
                        "turn": turn,
                        "kind": action.kind,
                        "explanation": action.explanation,
                        "body_sha256": hashlib.sha256(action.body.encode()).hexdigest(),
                    },
                    {
                        "pending": {
                            "turn": turn,
                            "phase": "executing",
                            "kind": action.kind,
                            "result_path": str(action_path.relative_to(self.paths.root)),
                            "body_sha256": hashlib.sha256(action.body.encode()).hexdigest(),
                            "explanation_sha256": hashlib.sha256(
                                action.explanation.encode()
                            ).hexdigest(),
                        }
                    },
                )
                kernel_restarted = False
                action_started = time.monotonic()
                if action.kind == "python":
                    if int(state["python_executions"]) >= MAX_PYTHON_EXECUTIONS:
                        raise RunError("editor exceeded 300 sandboxed Python executions")
                    try:
                        execution = sandbox.execute(action.body)
                    except SandboxBroken as exc:
                        execution = SandboxExecution(
                            ok=False,
                            output=f"SandboxBroken: {exc}\n",
                            truncated=False,
                            execution_count=int(state["python_executions"]) + 1,
                            error_kind="SandboxBroken",
                            error_message=str(exc),
                        )
                    if not sandbox.alive:
                        # The native artifact and edit checkpoints live in the
                        # separate store process.  Restart both processes from
                        # that durable state, but never imply notebook variables
                        # survived the dead analysis worker.
                        sandbox.close()
                        service.close()
                        service, sandbox = self._open_editor_runtime()
                        forward.checkpoint = service.checkpoint
                        kernel_restarted = True
                        harness_restarted = True
                        visible_reconciliation: Mapping[str, Any] = {
                            "changed": False,
                            "recovery": "confirmed native state republished after dead kernel",
                            **service.state(),
                        }
                    else:
                        # The reference editor could restore a candidate by
                        # copying a saved directory over /work/edited without
                        # calling save_edit.  Reconcile only after the cell has
                        # stopped, and keep this native integrity receipt private.
                        visible_reconciliation = service.reconcile_visible()
                    payload: dict[str, Any] = {
                        "schema_version": 2,
                        "turn": turn,
                        "kind": "python",
                        "body": action.body,
                        "body_sha256": hashlib.sha256(action.body.encode()).hexdigest(),
                        "explanation": action.explanation,
                        "ok": execution.ok,
                        "output": execution.output,
                        "truncated": execution.truncated,
                        "error_kind": execution.error_kind,
                        "timed_out": execution.timed_out,
                        "visible_edit_reconciliation": dict(visible_reconciliation),
                    }
                    python_count = int(state["python_executions"]) + 1
                    last_result = _python_result_wrapper(execution.output, python_count)
                    notebook_payload = payload
                else:
                    visible_reconciliation = service.reconcile_visible()
                    response = dict(forward.dispatch(action.body))
                    editor_response = _editor_forward_response(response)
                    payload = {
                        "schema_version": 2,
                        "turn": turn,
                        "kind": "forward",
                        "body": action.body,
                        "body_sha256": hashlib.sha256(action.body.encode()).hexdigest(),
                        "explanation": action.explanation,
                        "response": response,
                        "visible_edit_reconciliation": dict(visible_reconciliation),
                    }
                    notebook_payload = {
                        "kind": "forward",
                        "response": editor_response,
                    }
                    python_count = int(state["python_executions"])
                    last_result = _forward_result_wrapper(response, forward.successful_passes)
                action_wall_seconds = time.monotonic() - action_started
                runtime = service.state()
                stage: Literal["running", "awaiting_final"] = (
                    "awaiting_final"
                    if forward.successful_passes == REQUIRED_SUCCESSFUL_PASSES
                    else "running"
                )
                payload["wall_seconds"] = action_wall_seconds
                payload["wall_seconds_source"] = "exact_controller_monotonic"
                payload["completion"] = {
                    "stage": stage,
                    "successful_passes": forward.successful_passes,
                    "failed_forward_requests": forward.failed_requests,
                    "python_executions": python_count,
                    "artifact_sha256": runtime["artifact_sha256"],
                    "edited_names": sorted(runtime["edited"]),
                    "kernel_restarted": kernel_restarted,
                }
                notebook_payload = {
                    **dict(notebook_payload),
                    "wall_seconds": action_wall_seconds,
                }
                _atomic_json(action_path, payload)
                self._append_notebook(
                    {
                        "turn": turn,
                        "action": action.kind,
                        "explanation": action.explanation,
                        "body": action.body,
                        "result": notebook_payload,
                    }
                )
                action_patch: dict[str, Any] = {
                    "stage": stage,
                    "turn": turn,
                    "pending": None,
                    "last_result": last_result,
                    "successful_passes": forward.successful_passes,
                    "failed_forward_requests": forward.failed_requests,
                    "python_executions": python_count,
                    "edited_names": sorted(runtime["edited"]),
                    "unexplained_streak": 0,
                }
                if kernel_restarted:
                    action_patch.update(
                        {
                            "thread_id": None,
                            "conversation_turns": 0,
                            "previous_request_input_tokens": 0,
                            "previous_request_output_tokens": 0,
                            "needs_handoff": True,
                        }
                    )
                self.journal.append(
                    "editor_action_completed",
                    {
                        "turn": turn,
                        "kind": action.kind,
                        "successful_passes": forward.successful_passes,
                        "wall_seconds": action_wall_seconds,
                    },
                    action_patch,
                )
        except CodexDriverError:
            # The request can be billable and the driver deliberately leaves its
            # reservation for audit.  Never retry or switch credentials here.
            raise
        finally:
            sandbox.close()
            service.close()

    @contextlib.contextmanager
    def formal_records(self, benchmark: str) -> Iterator[list[dict[str, Any]]]:
        """Open one held-out benchmark only after the native final checkpoint froze."""

        with self._lifecycle_lock():
            self._verify_static_files(require_worst_case_capacity=False)
            state = self.state
            self._validated_frozen_manifest(state)
            try:
                sealed_preflight = json.loads(
                    (self.paths.manifests / "preflight.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise RunError("sealed preflight record is unavailable") from exc
            if sealed_preflight.get("formal_lock") != _formal_lock_record(
                self.config.formal_data_root
            ):
                raise RunError("held-out formal manifest or lock changed after freeze")
            self.journal.append("formal_benchmark_opened", {"benchmark": benchmark}, {})
            with open_formal_records(self.config.formal_data_root, benchmark) as records:
                yield records

    def run_formal_suite(
        self,
        *,
        session_factory: FormalSessionFactory = LlamaCppQ8GenerationSession,
        runner_factory: Callable[..., FormalSuiteRunner] = FormalSuiteRunner,
        bootstrap_resamples: int = FORMAL_BOOTSTRAP_RESAMPLES,
        allow_non_native_test_session: bool = False,
    ) -> Mapping[str, Any]:
        """Run the full post-freeze suite from hash-chained artifact bindings.

        Neither artifact path nor digest is accepted from a caller.  Both arms
        are reconstructed exclusively from the immutable source identity and
        the final manifest sealed into the trajectory journal.
        """

        with self._lifecycle_lock():
            if bootstrap_resamples != FORMAL_BOOTSTRAP_RESAMPLES:
                raise RunError("formal bootstrap resamples differ from the sealed protocol")
            self._verify_static_files(require_worst_case_capacity=False)
            state = self.state
            manifest = self._validated_frozen_manifest(state)
            try:
                sealed_preflight = json.loads(
                    (self.paths.manifests / "preflight.json").read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise RunError("sealed preflight record is unavailable") from exc
            if sealed_preflight.get("formal_lock") != _formal_lock_record(
                self.config.formal_data_root
            ):
                raise RunError("held-out formal manifest or lock changed after freeze")

            output_root = self.paths.private / "formal-evaluation"
            summary_path = output_root / "suite_summary.json"
            formal_state = state.get("formal_evaluation")
            if isinstance(formal_state, Mapping) and formal_state.get("status") == "complete":
                expected = formal_state.get("suite_summary_sha256")
                if (
                    not isinstance(expected, str)
                    or not summary_path.is_file()
                    or summary_path.is_symlink()
                    or sha256_file(summary_path) != expected
                ):
                    raise RunError("completed formal-suite summary changed")
                value = json.loads(summary_path.read_text(encoding="utf-8"))
                if not isinstance(value, Mapping):
                    raise RunError("completed formal-suite summary is malformed")
                return dict(value)
            if formal_state is not None and (
                not isinstance(formal_state, Mapping) or formal_state.get("status") != "running"
            ):
                raise RunError("formal-suite journal state is invalid")

            source_binding = ArtifactBinding(
                arm="source",
                path=self.paths.source,
                sha256=str(state["source_sha256"]),
            )
            edited_binding = ArtifactBinding(
                arm="edited",
                path=self.paths.frozen / SOURCE_FILENAME,
                sha256=str(manifest["final_sha256"]),
            )
            frozen_binding = FrozenArtifactSet(
                source_sha256=source_binding.sha256,
                edited_sha256=edited_binding.sha256,
                checkpoint_name=str(manifest["checkpoint_name"]),
                successful_passes=int(manifest["successful_passes"]),
                frozen=bool(manifest["frozen_before_formal_access"]),
                edits_locked=bool(manifest["edits_locked"]),
            )
            lineage = {
                "source_sha256": source_binding.sha256,
                "edited_sha256": edited_binding.sha256,
                "checkpoint_name": frozen_binding.checkpoint_name,
                "successful_passes": frozen_binding.successful_passes,
                "frozen_manifest_sha256": sha256_file(self.paths.frozen / "manifest.json"),
                "formal_protocol_commitment_sha256": state[
                    "formal_protocol_commitment_sha256"
                ],
            }
            if formal_state is None:
                state = self.journal.append(
                    "formal_suite_started",
                    lineage,
                    {
                        "formal_evaluation": {
                            "status": "running",
                            **lineage,
                        }
                    },
                )
            else:
                recorded_lineage = {key: formal_state.get(key) for key in lineage}
                if recorded_lineage != lineage:
                    raise RunError("formal-suite resume lineage changed")

            runner = runner_factory(
                data_root=self.config.formal_data_root,
                output_root=output_root,
                source=source_binding,
                edited=edited_binding,
                frozen=frozen_binding,
                run_seed=self.config.run_seed,
                session_factory=session_factory,
                bootstrap_resamples=bootstrap_resamples,
                statistics_seed=FORMAL_STATISTICS_SEED,
                expected_protocol_commitment_sha256=str(
                    state["formal_protocol_commitment_sha256"]
                ),
                allow_non_native_test_session=allow_non_native_test_session,
            )
            result = runner.run()
            if not isinstance(result, Mapping):
                raise RunError("formal-suite runner returned a malformed summary")
            gpqa = result.get("gpqa")
            if not isinstance(gpqa, Mapping) or gpqa.get("status") != "gated_missing":
                raise RunError("formal-suite runner did not preserve GPQA as gated missing")
            mmlupro = result.get("mmlupro1k")
            if (
                not isinstance(mmlupro, Mapping)
                or mmlupro.get("status") != "missing_private_weightenv_wrapper"
                or mmlupro.get("substitution") is not None
            ):
                raise RunError(
                    "formal-suite runner did not preserve MMLU-Pro as missing without substitution"
                )
            if not summary_path.is_file() or summary_path.is_symlink():
                raise RunError("formal-suite runner did not publish its suite summary")
            summary_sha = sha256_file(summary_path)
            self.journal.append(
                "formal_suite_completed",
                {**lineage, "suite_summary_sha256": summary_sha},
                {
                    "formal_evaluation": {
                        "status": "complete",
                        **lineage,
                        "suite_summary_path": str(summary_path.relative_to(self.paths.root)),
                        "suite_summary_sha256": summary_sha,
                    }
                },
            )
            return dict(result)


__all__ = [
    "EXPECTED_COST_USD",
    "RUN_TITLE",
    "SUBEXPERIMENT_CAP_USD",
    "MAX_PERMITTED_SPEND_USD",
    "WORST_CASE_COST_USD",
    "Experiment8Run",
    "PreflightError",
    "PreflightEvidence",
    "ResumeAuditRequired",
    "RunConfig",
    "RunError",
    "RunPaths",
    "create_editor_rpc_hooks",
    "production_preflight",
    "publish_runtime_checkpoint",
]
