#!/usr/bin/env python3
"""Operator CLI for the sealed Experiment 8 p10c model-substitution run.

All paths and scientific settings are pinned here.  Only ``trajectory`` loads
the owner-only credential file or enters a paid code path.  Standard output is
limited to small JSON status receipts; prompts, responses, generations, and
credentials remain in the owner-only run tree.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import stat
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, TextIO

# The workstation's ordinary user-site llama-cpp-python build is CPU-only.  Re-exec
# the operator once, before importing the experiment package, so every command that
# can reach target-model inference is bound to the audited CUDA build and its pinned
# native dependencies.  Importing this module in tests remains side-effect free.
_BACKEND_BOOTSTRAP_SENTINEL = "WSP_EXP8_PINNED_BACKEND_BOOTSTRAPPED"
_PINNED_LLAMA_ROOT_TEXT = (
    "/home/jovyan/.local/share/seungho-weight-space/llama-cpp-python-0.3.38-cu128"
)
_PROJECT_SRC_TEXT = "/home/jovyan/seungho/src"
_PINNED_NVIDIA_LIBRARY_DIRS = (
    "/opt/conda/lib/python3.13/site-packages/nvidia/cuda_runtime/lib",
    "/opt/conda/lib/python3.13/site-packages/nvidia/cublas/lib",
    "/opt/conda/lib/python3.13/site-packages/nvidia/cuda_nvrtc/lib",
    "/opt/conda/lib/python3.13/site-packages/nvidia/nvjitlink/lib",
)


def _prepend_env_path(current: str | None, entries: Sequence[str]) -> str:
    values = [*entries]
    if current:
        values.extend(part for part in current.split(os.pathsep) if part)
    return os.pathsep.join(dict.fromkeys(values))


if __name__ == "__main__" and os.environ.get(_BACKEND_BOOTSTRAP_SENTINEL) != "1":
    bootstrap_env = os.environ.copy()
    bootstrap_env[_BACKEND_BOOTSTRAP_SENTINEL] = "1"
    bootstrap_env["PYTHONPATH"] = _prepend_env_path(
        bootstrap_env.get("PYTHONPATH"),
        (_PINNED_LLAMA_ROOT_TEXT, _PROJECT_SRC_TEXT),
    )
    bootstrap_env["LD_LIBRARY_PATH"] = _prepend_env_path(
        bootstrap_env.get("LD_LIBRARY_PATH"), _PINNED_NVIDIA_LIBRARY_DIRS
    )
    os.execve(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]], bootstrap_env)

# Keep imports and report aggregation from starting a large BLAS worker pool.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from wsp_quant.budget import (  # noqa: E402
    ABSOLUTE_STOP_USD,
    DEFAULT_LEDGER_PATH,
    GLOBAL_APP_STOP_USD,
    MAX_EXPERIMENT_CAP_USD,
    BudgetManager,
)
from wsp_quant.exp8_repro.reference_spec import (  # noqa: E402
    EDITOR_CREDENTIAL_SOURCE,
    EDITOR_MODEL,
    EDITOR_REASONING_EFFORT,
    EXPERIMENT_ID,
    SOURCE_FILENAME,
    SOURCE_SHA256,
)
from wsp_quant.exp8_repro.run import (  # noqa: E402
    EXPECTED_COST_USD,
    PROJECTED_UPPER_COST_USD,
    RUN_TITLE,
    SUBEXPERIMENT_CAP_USD,
    WORST_CASE_COST_USD,
    Experiment8Run,
    RunConfig,
)
from wsp_quant.secrets import DEFAULT_ENV_PATH, load_openai_credentials  # noqa: E402

PROJECT_ROOT: Final[Path] = Path("/home/jovyan/seungho")
RUN_ROOT: Final[Path] = (
    PROJECT_ROOT / "runs/exp8-p10c-qwen25-q8-reproduction-20261130-v6"
)
SOURCE_ARTIFACT: Final[Path] = (
    PROJECT_ROOT
    / "artifacts/official/Qwen2.5-0.5B-Instruct-GGUF/"
    "9217f5db79a29953eb74d5343926648285ec7e67/"
    "qwen2.5-0.5b-instruct-q8_0.gguf"
)
SOURCE_PROVENANCE: Final[Path] = SOURCE_ARTIFACT.with_name("source-provenance.json")
REFERENCE_PRACTICE_ROOT: Final[Path] = (
    PROJECT_ROOT / "lm_understand-logs-main/exp8_math/practice"
)
FORMAL_DATA_ROOT: Final[Path] = PROJECT_ROOT / "data/exp8_repro_formal_v1"
BRIDGE_PATH: Final[Path] = (
    PROJECT_ROOT
    / "build/ggml-wsp-f5e6915c28f10330885fcb9243a93ae98d3115ab/"
    "libggml_wsp_bridge.so"
)
BRIDGE_SHA256: Final[str] = (
    "3650f4d832723b7e8592c98be835f0dfde9f300c0e1fac0c4cd7a5f4bd1822f0"
)
BRIDGE_SIZE: Final[int] = 30_984
FORMAL_OUTPUT_ROOT_NAME: Final[str] = "formal-evaluation"
REPORT_JSON_NAME: Final[str] = "exp8-p10c-qwen25-q8-report.json"
REPORT_MARKDOWN_NAME: Final[str] = "exp8-p10c-qwen25-q8-report.md"
REPORT_MANIFEST_NAME: Final[str] = "report-manifest.json"
_MAX_SMALL_ARTIFACT_BYTES: Final[int] = 64 * 1024 * 1024


def _emit(value: Mapping[str, object], *, stream: TextIO = sys.stdout) -> None:
    """Emit an intentionally small operator receipt, never experiment text."""

    stream.write(json.dumps(dict(value), sort_keys=True, ensure_ascii=True) + "\n")
    stream.flush()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_pins() -> None:
    if EXPERIMENT_ID != "exp8-p10c-qwen25-q8-reproduction-20261130-v6":
        raise RuntimeError("experiment identity pin changed")
    if EDITOR_MODEL != "gpt-6-astra" or EDITOR_REASONING_EFFORT != "max":
        raise RuntimeError("editor configuration pin changed")
    if EDITOR_CREDENTIAL_SOURCE != "course":
        raise RuntimeError("editor credential source pin changed")
    if SOURCE_SHA256 != "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e":
        raise RuntimeError("source artifact pin changed")
    expected_source = Path(
        "/home/jovyan/seungho/artifacts/official/"
        "Qwen2.5-0.5B-Instruct-GGUF/"
        "9217f5db79a29953eb74d5343926648285ec7e67/"
        "qwen2.5-0.5b-instruct-q8_0.gguf"
    )
    if SOURCE_ARTIFACT != expected_source:
        raise RuntimeError("canonical source path pin changed")
    source_info = SOURCE_ARTIFACT.lstat()
    parent_info = SOURCE_ARTIFACT.parent.lstat()
    provenance_info = SOURCE_PROVENANCE.lstat()
    if (
        stat.S_ISLNK(source_info.st_mode)
        or not stat.S_ISREG(source_info.st_mode)
        or stat.S_IMODE(source_info.st_mode) != 0o400
        or source_info.st_nlink != 1
        or source_info.st_size != 675_710_816
        or stat.S_ISLNK(parent_info.st_mode)
        or not stat.S_ISDIR(parent_info.st_mode)
        or stat.S_IMODE(parent_info.st_mode) != 0o500
        or stat.S_ISLNK(provenance_info.st_mode)
        or not stat.S_ISREG(provenance_info.st_mode)
        or stat.S_IMODE(provenance_info.st_mode) != 0o400
        or provenance_info.st_nlink != 1
        or _sha256(SOURCE_PROVENANCE)
        != "d6598136340266d38b3c5f3ff5748f3827ee781accb0843dd3b70915f323d407"
    ):
        raise RuntimeError("canonical source immutability or provenance pin changed")
    expected_bridge = Path(
        "/home/jovyan/seungho/build/"
        "ggml-wsp-f5e6915c28f10330885fcb9243a93ae98d3115ab/"
        "libggml_wsp_bridge.so"
    )
    bridge_info = BRIDGE_PATH.lstat()
    bridge_parent_info = BRIDGE_PATH.parent.lstat()
    if (
        BRIDGE_PATH != expected_bridge
        or stat.S_ISLNK(bridge_info.st_mode)
        or not stat.S_ISREG(bridge_info.st_mode)
        or stat.S_IMODE(bridge_info.st_mode) != 0o400
        or bridge_info.st_nlink != 1
        or bridge_info.st_size != BRIDGE_SIZE
        or stat.S_ISLNK(bridge_parent_info.st_mode)
        or not stat.S_ISDIR(bridge_parent_info.st_mode)
        or stat.S_IMODE(bridge_parent_info.st_mode) != 0o500
        or _sha256(BRIDGE_PATH) != BRIDGE_SHA256
    ):
        raise RuntimeError("native bridge identity or immutability pin changed")
    if DEFAULT_LEDGER_PATH != Path(
        "/home/jovyan/.local/state/seungho-weight-space/openai-budget.jsonl"
    ):
        raise RuntimeError("project ledger path pin changed")
    if DEFAULT_ENV_PATH != Path("/home/jovyan/.config/seungho-weight-space/openai.env"):
        raise RuntimeError("credential path pin changed")
    if SUBEXPERIMENT_CAP_USD != Decimal("30") or MAX_EXPERIMENT_CAP_USD != Decimal("30"):
        raise RuntimeError("subexperiment budget cap pin changed")


def _run_config() -> RunConfig:
    return RunConfig(
        run_root=RUN_ROOT,
        source_artifact=SOURCE_ARTIFACT,
        reference_practice_root=REFERENCE_PRACTICE_ROOT,
        formal_data_root=FORMAL_DATA_ROOT,
        bridge_path=BRIDGE_PATH,
        expected_cost_usd=EXPECTED_COST_USD,
        worst_case_cost_usd=WORST_CASE_COST_USD,
    )


def _budget_manager() -> BudgetManager:
    """Return the sole authorized, experiment-scoped project ledger view."""

    return BudgetManager(
        DEFAULT_LEDGER_PATH,
        app_stop_usd=GLOBAL_APP_STOP_USD,
        absolute_stop_usd=ABSOLUTE_STOP_USD,
        experiment_id=EXPERIMENT_ID,
        experiment_cap_usd=SUBEXPERIMENT_CAP_USD,
    )


def _budget_view(budget: BudgetManager) -> dict[str, object]:
    snapshot = budget.snapshot()
    project_remaining = max(Decimal(0), ABSOLUTE_STOP_USD - snapshot.committed_usd)
    app_remaining = max(Decimal(0), budget.app_stop_usd - snapshot.committed_usd)
    experiment_remaining = max(
        Decimal(0), budget.experiment_cap_usd - snapshot.experiment_committed_usd
    )
    return {
        "ledger_spent_usd": str(snapshot.spent_usd),
        "ledger_reserved_usd": str(snapshot.reserved_usd),
        "project_remaining_usd": str(project_remaining),
        "application_stop_remaining_usd": str(app_remaining),
        "experiment_spent_usd": str(snapshot.experiment_spent_usd),
        "experiment_reserved_usd": str(snapshot.experiment_reserved_usd),
        "experiment_remaining_usd": str(experiment_remaining),
        "active_reservations": snapshot.active_reservations,
        "expected_cost_usd": str(EXPECTED_COST_USD),
        "conservative_planning_upper_usd": str(PROJECTED_UPPER_COST_USD),
        "maximum_permitted_experiment_spend_usd": str(WORST_CASE_COST_USD),
        "hard_cap_usd": str(min(SUBEXPERIMENT_CAP_USD, project_remaining, experiment_remaining)),
    }


def _open_run(budget: BudgetManager) -> Experiment8Run:
    if not RUN_ROOT.exists() or RUN_ROOT.is_symlink() or not RUN_ROOT.is_dir():
        raise RuntimeError("the pinned run has not been safely created")
    return Experiment8Run.open(_run_config(), budget)


@contextlib.contextmanager
def _operator_lock() -> Iterator[None]:
    """Prevent two invocations of this operator CLI from racing each other."""

    if not RUN_ROOT.exists() or RUN_ROOT.is_symlink() or not RUN_ROOT.is_dir():
        raise RuntimeError("the pinned run has not been safely created")
    private = RUN_ROOT / "private"
    if not private.exists() or private.is_symlink() or not private.is_dir():
        raise RuntimeError("the pinned run has no safe private directory")
    path = private / "operator-cli.lock"
    descriptor = os.open(
        path,
        os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        os.fchmod(descriptor, 0o600)
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise RuntimeError("operator lock is not a regular file")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another operator command is already active") from exc
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _safe_json(path: Path) -> dict[str, Any]:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise RuntimeError("operator artifact is not a safe regular file")
    if info.st_size > _MAX_SMALL_ARTIFACT_BYTES:
        raise RuntimeError("operator artifact is unexpectedly large")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError("operator artifact is not a JSON object")
    return value


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _artifact_record(path: Path) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("report input is not a regular non-symlink file")
    resolved = path.resolve(strict=True)
    try:
        relative = resolved.relative_to(RUN_ROOT.resolve(strict=True)).as_posix()
    except ValueError:
        relative = resolved.as_posix()
    return {"path": relative, "sha256": _sha256(resolved), "bytes": resolved.stat().st_size}


def _editor_usage() -> dict[str, object]:
    smoke_records: list[Path] = []
    smoke = RUN_ROOT / "private/editor-availability-smoke/run.json"
    if smoke.exists():
        smoke_records.append(smoke)
    trajectory_records: list[Path] = []
    turns = RUN_ROOT / "editor/turns"
    if turns.exists():
        trajectory_records.extend(sorted(turns.glob("t[0-9][0-9][0-9]/run.json")))
    response_ids: set[str] = set()
    def aggregate(records: Sequence[Path]) -> dict[str, object]:
        totals = {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "output_tokens": 0,
        }
        cost = Decimal(0)
        wall = 0.0
        for path in records:
            record = _safe_json(path)
            if record.get("model") != EDITOR_MODEL or record.get("reasoning_effort") != "max":
                raise RuntimeError("editor receipt has a different model configuration")
            usage = record.get("usage")
            if not isinstance(usage, Mapping):
                raise RuntimeError("editor receipt has no metered usage")
            for field in totals:
                value = usage.get(field)
                if type(value) is not int or value < 0:
                    raise RuntimeError("editor receipt usage is invalid")
                totals[field] += value
            cost += Decimal(str(record.get("cost_usd")))
            wall += float(record.get("wall_seconds", 0.0))
            response = record.get("response_id")
            if not isinstance(response, str) or not response or response in response_ids:
                raise RuntimeError("editor receipt response identity is invalid")
            response_ids.add(response)
        return {
            "requests": len(records),
            "usage": totals,
            "receipt_cost_usd": str(cost),
            "wall_seconds": wall,
        }

    smoke_usage = aggregate(smoke_records)
    trajectory_usage = aggregate(trajectory_records)
    all_usage = {
        field: int(smoke_usage["usage"][field]) + int(trajectory_usage["usage"][field])  # type: ignore[index]
        for field in ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens")
    }
    cost = Decimal(str(smoke_usage["receipt_cost_usd"])) + Decimal(
        str(trajectory_usage["receipt_cost_usd"])
    )
    return {
        "metered_requests_with_complete_receipts": len(smoke_records) + len(trajectory_records),
        "unique_response_ids": len(response_ids),
        "availability_smoke": smoke_usage,
        "trajectory": trajectory_usage,
        "usage": all_usage,
        "receipt_cost_usd": str(cost),
        "editor_wall_seconds": float(smoke_usage["wall_seconds"])
        + float(trajectory_usage["wall_seconds"]),
    }


def _audit_summary() -> dict[str, object]:
    root = RUN_ROOT / "private/runtime/private_audit"
    if not root.exists():
        return {"events": 0, "artifact": None}
    paths = sorted(root.glob("event-[0-9][0-9][0-9][0-9].json"))
    sum_fields = (
        "requested_changed_values",
        "effective_changed_values",
        "requested_effective_values",
        "rounding_noop_values",
        "collateral_changed_values",
        "affected_rows",
        "affected_columns",
        "affected_native_blocks",
        "changed_native_code_bytes",
        "changed_native_scale_bytes",
        "changed_native_value_bytes",
    )
    totals = {field: 0 for field in sum_fields}
    logical_names: set[str] = set()
    native_noops = 0
    edit_events = 0
    for index, path in enumerate(paths, 1):
        value = _safe_json(path)
        if value.get("sequence") != index:
            raise RuntimeError("quantization audit sequence is not contiguous")
        name = value.get("logical_name")
        if isinstance(name, str):
            logical_names.add(name)
        if value.get("event") in {"save_edit", "drop_edit"}:
            edit_events += 1
            native_noops += int(value.get("native_noop") is True)
            for field in sum_fields:
                amount = value.get(field, 0)
                if type(amount) is not int or amount < 0:
                    raise RuntimeError("quantization audit count is invalid")
                totals[field] += amount
    manifest = RUN_ROOT / "private/runtime/private_checkpoints/final-selection/manifest.json"
    retained: list[str] = []
    if manifest.exists():
        value = _safe_json(manifest)
        edited = value.get("edited")
        if not isinstance(edited, Mapping):
            raise RuntimeError("final checkpoint edit manifest is invalid")
        retained = sorted(str(name) for name in edited)
    return {
        "events": len(paths),
        "edit_events": edit_events,
        "unique_logical_tensors_touched": sorted(logical_names),
        "retained_logical_tensors": retained,
        "native_noop_requests": native_noops,
        "cumulative_counts": totals,
        "artifact": (
            _artifact_record(manifest) if manifest.exists() else None
        ),
    }


def _read_exact_region(path: Path, offset: int, size: int) -> bytes:
    with path.open("rb") as handle:
        handle.seek(offset)
        value = handle.read(size)
    if len(value) != size:
        raise RuntimeError("short native GGUF tensor region")
    return value


def _build_change_summary(
    run: Experiment8Run, cumulative_audit: Mapping[str, object]
) -> dict[str, object]:
    """Reconstruct retained and trajectory-unique logical/native changes.

    This runs only after final freeze.  It uses the operator-only content-addressed
    checkpoint objects, so the extra integrity telemetry was never available to
    the editor during selection.
    """

    import numpy as np

    from wsp_quant.exp8_repro.gguf_logical import Qwen25GGUFLogicalMapping
    from wsp_quant.formats.ggml_native import GGMLBridge

    bridge = GGMLBridge(BRIDGE_PATH)
    mapping = Qwen25GGUFLogicalMapping.from_source(run.paths.source, bridge)
    checkpoint_root = RUN_ROOT / "private/runtime/private_checkpoints"
    object_root = checkpoint_root / "objects"
    final_manifest_path = checkpoint_root / "final-selection/manifest.json"
    final_manifest = _safe_json(final_manifest_path)
    if (
        final_manifest.get("source_sha256") != SOURCE_SHA256
        or not isinstance(final_manifest.get("edited"), Mapping)
    ):
        raise RuntimeError("final native checkpoint manifest is invalid")

    pairs_by_name: dict[str, set[tuple[str, str]]] = {}
    manifests = sorted(checkpoint_root.glob("*/manifest.json"))
    for manifest_path in manifests:
        manifest = _safe_json(manifest_path)
        edited = manifest.get("edited")
        if manifest.get("source_sha256") != SOURCE_SHA256 or not isinstance(edited, Mapping):
            raise RuntimeError("native checkpoint lineage is invalid")
        for name, raw_entry in edited.items():
            if not isinstance(name, str) or not isinstance(raw_entry, Mapping):
                raise RuntimeError("native checkpoint edit entry is invalid")
            logical_sha = raw_entry.get("logical_sha256")
            native_sha = raw_entry.get("native_sha256")
            if (
                not isinstance(logical_sha, str)
                or len(logical_sha) != 64
                or not isinstance(native_sha, str)
                or len(native_sha) != 64
            ):
                raise RuntimeError("native checkpoint object identity is invalid")
            pairs_by_name.setdefault(name, set()).add((logical_sha, native_sha))

    final_pairs: dict[str, set[tuple[str, str]]] = {}
    for name, raw_entry in final_manifest["edited"].items():
        if not isinstance(name, str) or not isinstance(raw_entry, Mapping):
            raise RuntimeError("final checkpoint edit entry is invalid")
        logical_sha = raw_entry.get("logical_sha256")
        native_sha = raw_entry.get("native_sha256")
        if not isinstance(logical_sha, str) or not isinstance(native_sha, str):
            raise RuntimeError("final checkpoint object identity is invalid")
        final_pairs[name] = {(logical_sha, native_sha)}

    total_stored_values = sum(layout.n_elements for layout in mapping.layouts())
    total_tied_unique_values = sum(
        layout.n_elements
        for layout in mapping.layouts()
        if layout.logical_name != "lm_head.weight"
    )
    total_editable_values = sum(
        layout.n_elements for layout in mapping.layouts() if not layout.frozen
    )
    if (
        total_stored_values != 630_167_424
        or total_tied_unique_values != 494_032_768
        or total_editable_values != 357_897_216
    ):
        raise RuntimeError("logical parameter denominators differ from the pinned architecture")

    def load_pair(
        name: str, logical_sha: str, native_sha: str
    ) -> tuple[np.ndarray, bytes]:
        layout = mapping.by_logical(name)
        logical_path = object_root / f"logical-{logical_sha}.npy"
        native_path = object_root / f"native-{native_sha}.bin"
        if (
            logical_path.is_symlink()
            or native_path.is_symlink()
            or not logical_path.is_file()
            or not native_path.is_file()
            or _sha256(logical_path) != logical_sha
            or _sha256(native_path) != native_sha
        ):
            raise RuntimeError("checkpoint object is missing or changed")
        requested = np.load(logical_path, allow_pickle=False)
        requested = np.asarray(requested, dtype=np.float32)
        native = native_path.read_bytes()
        if requested.shape != layout.logical_shape or len(native) != layout.n_bytes:
            raise RuntimeError("checkpoint object shape or length is invalid")
        return requested, native

    def decode(layout: Any, raw: bytes) -> np.ndarray:
        if layout.storage_type == "F32":
            values = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
        else:
            values = bridge.dequantize_blocks(layout.quant_type, raw)
        if values.size != layout.n_elements or not np.all(np.isfinite(values)):
            raise RuntimeError("native checkpoint object failed logical decoding")
        return values.reshape(layout.logical_shape)

    def summarize(
        pairs: Mapping[str, set[tuple[str, str]]], *, include_delta_norms: bool
    ) -> dict[str, object]:
        fields = (
            "requested_changed_values",
            "effective_changed_values",
            "requested_effective_values",
            "rounding_noop_values",
            "collateral_changed_values",
            "affected_rows",
            "affected_columns",
            "affected_native_blocks",
            "changed_native_code_bytes",
            "changed_native_scale_bytes",
            "changed_native_scale_entries",
            "changed_native_value_bytes",
        )
        totals = {field: 0 for field in fields}
        norm_squares = {
            "requested_delta_l2": 0.0,
            "effective_delta_l2": 0.0,
            "requested_vs_effective_error_l2": 0.0,
        }
        per_tensor: dict[str, object] = {}
        for name in sorted(pairs):
            layout = mapping.by_logical(name)
            source_raw = _read_exact_region(
                run.paths.source, layout.data_offset, layout.n_bytes
            )
            original = decode(layout, source_raw)
            requested_union = np.zeros(layout.logical_shape, dtype=np.bool_)
            effective_union = np.zeros(layout.logical_shape, dtype=np.bool_)
            requested_effective_union = np.zeros(layout.logical_shape, dtype=np.bool_)
            rounding_union = np.zeros(layout.logical_shape, dtype=np.bool_)
            collateral_union = np.zeros(layout.logical_shape, dtype=np.bool_)
            native_byte_union = np.zeros(layout.n_bytes, dtype=np.bool_)
            requested_delta_squares = 0.0
            effective_delta_squares = 0.0
            error_delta_squares = 0.0
            for logical_sha, native_sha in sorted(pairs[name]):
                requested, native = load_pair(name, logical_sha, native_sha)
                effective = decode(layout, native)
                requested_mask = requested != original
                effective_mask = effective != original
                requested_union |= requested_mask
                effective_union |= effective_mask
                requested_effective_union |= requested_mask & effective_mask
                rounding_union |= requested_mask & ~effective_mask
                collateral_union |= ~requested_mask & effective_mask
                native_byte_union |= np.frombuffer(native, dtype=np.uint8) != np.frombuffer(
                    source_raw, dtype=np.uint8
                )
                if include_delta_norms:
                    requested_delta = requested.astype(np.float64) - original
                    effective_delta = effective.astype(np.float64) - original
                    error_delta = requested.astype(np.float64) - effective
                    requested_delta_squares += float(np.dot(requested_delta.ravel(), requested_delta.ravel()))
                    effective_delta_squares += float(np.dot(effective_delta.ravel(), effective_delta.ravel()))
                    error_delta_squares += float(np.dot(error_delta.ravel(), error_delta.ravel()))
            if len(layout.logical_shape) == 2:
                affected_rows = int(np.count_nonzero(effective_union.any(axis=1)))
                affected_columns = int(np.count_nonzero(effective_union.any(axis=0)))
            else:
                affected_rows = int(bool(np.any(effective_union)))
                affected_columns = int(np.count_nonzero(effective_union))
            if layout.storage_type == "Q8_0":
                roles = np.asarray(bridge.byte_roles(layout.quant_type), dtype=np.uint8)
                native_matrix = native_byte_union.reshape(-1, layout.quant_type.type_size)
                changed_code_bytes = int(np.count_nonzero(native_matrix[:, roles == 1]))
                changed_scale_bytes = int(np.count_nonzero(native_matrix[:, roles == 2]))
                changed_scale_entries = int(
                    np.count_nonzero(native_matrix[:, roles == 2].any(axis=1))
                )
                changed_value_bytes = 0
                affected_blocks = int(np.count_nonzero(native_matrix.any(axis=1)))
            else:
                changed_code_bytes = 0
                changed_scale_bytes = 0
                changed_scale_entries = 0
                changed_value_bytes = int(np.count_nonzero(native_byte_union))
                affected_blocks = int(np.count_nonzero(effective_union))
            tensor = {
                "storage_type": layout.storage_type,
                "logical_shape": list(layout.logical_shape),
                "logical_values": layout.n_elements,
                "committed_state_pairs": len(pairs[name]),
                "requested_changed_values": int(np.count_nonzero(requested_union)),
                "effective_changed_values": int(np.count_nonzero(effective_union)),
                "requested_effective_values": int(
                    np.count_nonzero(requested_effective_union)
                ),
                "rounding_noop_values": int(np.count_nonzero(rounding_union)),
                "collateral_changed_values": int(np.count_nonzero(collateral_union)),
                "affected_rows": affected_rows,
                "affected_columns": affected_columns,
                "affected_native_blocks": affected_blocks,
                "changed_native_code_bytes": changed_code_bytes,
                "changed_native_scale_bytes": changed_scale_bytes,
                "changed_native_scale_entries": changed_scale_entries,
                "changed_native_value_bytes": changed_value_bytes,
            }
            if include_delta_norms:
                tensor.update(
                    {
                        "requested_delta_l2": requested_delta_squares**0.5,
                        "effective_delta_l2": effective_delta_squares**0.5,
                        "requested_vs_effective_error_l2": error_delta_squares**0.5,
                    }
                )
                norm_squares["requested_delta_l2"] += requested_delta_squares
                norm_squares["effective_delta_l2"] += effective_delta_squares
                norm_squares["requested_vs_effective_error_l2"] += error_delta_squares
            for field in fields:
                totals[field] += int(tensor[field])
            per_tensor[name] = tensor
        result: dict[str, object] = {
            "affected_logical_tensors": sorted(pairs),
            "affected_logical_tensor_count": len(pairs),
            **totals,
            "percentage_of_tied_unique_model_parameters_effectively_changed": (
                100.0 * totals["effective_changed_values"] / total_tied_unique_values
            ),
            "percentage_of_physical_gguf_logical_values_effectively_changed": (
                100.0 * totals["effective_changed_values"] / total_stored_values
            ),
            "percentage_of_editable_parameters_effectively_changed": (
                100.0 * totals["effective_changed_values"] / total_editable_values
            ),
            "per_tensor": per_tensor,
        }
        if include_delta_norms:
            result.update({key: value**0.5 for key, value in norm_squares.items()})
        return result

    cumulative_counts = cumulative_audit.get("cumulative_counts", {})
    if not isinstance(cumulative_counts, Mapping):
        raise RuntimeError("cumulative quantization audit is malformed")
    return {
        "schema_version": 1,
        "source_sha256": SOURCE_SHA256,
        "final_sha256": run.state.get("final_checkpoint", {}).get("final_sha256"),
        "parameter_denominators": {
            "stored_logical_values_including_duplicate_tied_head": total_stored_values,
            "tied_unique_model_parameters": total_tied_unique_values,
            "editable_model_parameters": total_editable_values,
            "percentage_denominator_definition": (
                "all logical model parameters with the byte-duplicated tied lm_head counted once"
            ),
        },
        "retained_final_checkpoint": summarize(final_pairs, include_delta_norms=True),
        "unique_across_committed_checkpoints": summarize(
            pairs_by_name, include_delta_norms=False
        ),
        "cumulative_committed_edit_events": {
            "event_count": cumulative_audit.get("edit_events", 0),
            "native_noop_requests": cumulative_audit.get("native_noop_requests", 0),
            "counter_semantics": (
                "sum of per-event target-versus-immediate-precommit-effective-Q8 counters; "
                "coordinates can repeat and therefore are intentionally not called unique"
            ),
            **{key: int(value) for key, value in cumulative_counts.items()},
        },
        "checkpoint_manifests_examined": len(manifests),
        "method": (
            "post-freeze reconstruction from immutable source plus every content-addressed "
            "logical/native checkpoint pair; this telemetry was not editor-visible"
        ),
    }


def _read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("required JSONL audit artifact is unavailable")
    values: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError("JSONL audit artifact contains a non-object")
            values.append(value)
    return values


def _write_trajectory_index(
    run: Experiment8Run,
    suite: Mapping[str, Any],
    editor_usage: Mapping[str, object],
) -> Path:
    """Independently reconcile turns, actions, attempts, passes, and runtimes."""

    state = run.state
    turn_root = RUN_ROOT / "editor/turns"
    turn_directories = sorted(turn_root.glob("t[0-9][0-9][0-9]"))
    expected_turns = int(state.get("turn", -1))
    if len(turn_directories) != expected_turns or expected_turns <= 0:
        raise RuntimeError("editor turn directories do not reconcile with frozen state")
    turns: list[dict[str, object]] = []
    seen_response_ids: set[str] = set()
    for number, directory in enumerate(turn_directories, 1):
        if directory.name != f"t{number:03d}" or directory.is_symlink():
            raise RuntimeError("editor turn sequence is not contiguous")
        required = (
            "prompt.md",
            "answer.md",
            "request-intent.json",
            "reservation.json",
            "events.jsonl",
            "stderr.log",
            "run.json",
        )
        if any(not directory.joinpath(name).is_file() for name in required):
            raise RuntimeError("editor turn receipt set is incomplete")
        receipt = _safe_json(directory / "run.json")
        response_id = receipt.get("response_id")
        if (
            receipt.get("turn") != number
            or not isinstance(response_id, str)
            or response_id in seen_response_ids
        ):
            raise RuntimeError("editor turn receipt identity is invalid")
        seen_response_ids.add(response_id)
        answer = directory / "answer.md"
        if _sha256(answer) != receipt.get("answer_sha256"):
            raise RuntimeError("editor answer differs from its metered receipt")
        turns.append(
            {
                "turn": number,
                "thread_id": receipt.get("thread_id"),
                "response_id": response_id,
                "prompt_sha256": receipt.get("prompt_sha256"),
                "answer_sha256": receipt.get("answer_sha256"),
                "input_tokens": receipt.get("usage", {}).get("input_tokens"),
                "output_tokens": receipt.get("usage", {}).get("output_tokens"),
                "cost_usd": receipt.get("cost_usd"),
                "wall_seconds": receipt.get("wall_seconds"),
            }
        )

    adapted_path = RUN_ROOT / "private/manifests/adapted-initial-editor-message.txt"
    if adapted_path.is_symlink() or not adapted_path.is_file():
        raise RuntimeError("sealed adapted initial editor message is unavailable")
    if (turn_directories[0] / "prompt.md").read_bytes() != adapted_path.read_bytes():
        raise RuntimeError("turn 1 differs from the sealed adapted initial editor message")

    action_paths = sorted((RUN_ROOT / "private/actions").glob("t[0-9][0-9][0-9].json"))
    actions: list[dict[str, object]] = []
    python_count = 0
    forward_count = 0
    action_wall_seconds = 0.0
    for path in action_paths:
        value = _safe_json(path)
        turn = int(path.stem[1:])
        kind = value.get("kind")
        if kind not in {"python", "forward"}:
            raise RuntimeError("editor action has an invalid kind")
        python_count += int(kind == "python")
        forward_count += int(kind == "forward")
        wall = value.get("wall_seconds")
        if isinstance(wall, bool) or not isinstance(wall, (int, float)) or wall < 0:
            raise RuntimeError("editor action lacks durable wall-time telemetry")
        action_wall_seconds += float(wall)
        actions.append(
            {
                "turn": turn,
                "kind": kind,
                "ok": value.get("ok") if kind == "python" else value.get("response", {}).get("ok"),
                "wall_seconds": float(wall),
                "artifact": _artifact_record(path),
            }
        )
    if python_count != state.get("python_executions"):
        raise RuntimeError("Python action count does not reconcile with frozen state")

    request_root = RUN_ROOT / "private/forward/requests"
    done_paths = sorted(
        request_root.glob("fwd_*.done.json"),
        key=lambda path: int(path.name[4:].split(".", 1)[0]),
    )
    attempts: list[dict[str, object]] = []
    successes = 0
    failures = 0
    for attempt, done_path in enumerate(done_paths, 1):
        if done_path.name != f"fwd_{attempt}.done.json":
            raise RuntimeError("forward-attempt sequence is not contiguous")
        claimed = request_root / f"fwd_{attempt}.claimed.json"
        if not claimed.is_file() or claimed.is_symlink():
            raise RuntimeError("forward attempt has no immutable claimed request")
        done = _safe_json(done_path)
        ok = done.get("ok") is True
        if ok:
            successes += 1
            if done.get("pass") != successes:
                raise RuntimeError("successful forward-pass sequence is invalid")
            checkpoint = request_root / f"fwd_{attempt}.checkpoint.json"
            pass_manifest = (
                RUN_ROOT
                / "private/runtime/private_checkpoints"
                / f"pass-{successes:02d}"
                / "manifest.json"
            )
            if not checkpoint.is_file() or not pass_manifest.is_file():
                raise RuntimeError("successful forward pass has no recoverable checkpoint")
        else:
            failures += 1
        attempts.append(
            {
                "attempt": attempt,
                "successful": ok,
                "pass": done.get("pass"),
                "claimed_request": _artifact_record(claimed),
                "result": _artifact_record(done_path),
            }
        )
    if (
        successes != 10
        or successes != state.get("successful_passes")
        or failures != state.get("failed_forward_requests")
        or forward_count != len(attempts)
    ):
        raise RuntimeError("forward attempts do not reconcile with the ten-pass frozen state")

    final_answer = RUN_ROOT / "private/final-answer.md"
    frozen_manifest = RUN_ROOT / "frozen/manifest.json"
    if not final_answer.is_file() or not frozen_manifest.is_file():
        raise RuntimeError("final answer or frozen manifest is unavailable")
    if final_answer.read_text(encoding="utf-8") != (
        turn_directories[-1].joinpath("answer.md").read_text(encoding="utf-8").rstrip()
        + "\n"
    ):
        raise RuntimeError("frozen final answer differs from the last editor response")
    frozen = _safe_json(frozen_manifest)
    if frozen.get("successful_passes") != 10 or frozen.get("final_sha256") != state.get(
        "final_checkpoint", {}
    ).get("final_sha256"):
        raise RuntimeError("final answer/frozen checkpoint lineage is invalid")

    events = _read_jsonl_objects(RUN_ROOT / "private/events.jsonl")
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for event in events:
        by_kind.setdefault(str(event.get("kind")), []).append(event)

    def event_span(start_kind: str, stop_kind: str) -> float | None:
        starts = by_kind.get(start_kind, [])
        stops = by_kind.get(stop_kind, [])
        if not starts or not stops:
            return None
        start = datetime.fromisoformat(str(starts[0]["timestamp_utc"]))
        stop = datetime.fromisoformat(str(stops[-1]["timestamp_utc"]))
        return (stop - start).total_seconds()

    formal_latency = 0.0
    benchmarks = suite.get("benchmarks", {})
    if not isinstance(benchmarks, Mapping):
        raise RuntimeError("formal suite benchmark summary is malformed")
    for value in benchmarks.values():
        if not isinstance(value, Mapping) or value.get("status") != "complete":
            continue
        for arm in ("source", "edited"):
            formal_latency += float(value[arm]["generation"]["latency_seconds_total"])
    runtime = {
        "editor_api_wall_seconds": float(editor_usage["editor_wall_seconds"]),
        "sandbox_and_practice_action_wall_seconds": action_wall_seconds,
        "formal_generation_latency_seconds": formal_latency,
        "sum_of_metered_operation_seconds": (
            float(editor_usage["editor_wall_seconds"])
            + action_wall_seconds
            + formal_latency
        ),
        "trajectory_wall_clock_span_seconds": event_span(
            "trajectory_started", "final_checkpoint_frozen"
        ),
        "formal_wall_clock_span_seconds": event_span(
            "formal_suite_started", "formal_suite_completed"
        ),
        "span_note": (
            "wall-clock spans include waits and any crash/resume gaps; the metered-operation "
            "sum adds durable API, action, and per-generation timings and excludes orchestration overhead"
        ),
    }
    payload = {
        "schema_version": 1,
        "turns": turns,
        "actions": actions,
        "forward_attempts": attempts,
        "successful_forward_passes": successes,
        "failed_forward_requests": failures,
        "python_executions": python_count,
        "final_answer": _artifact_record(final_answer),
        "frozen_manifest": _artifact_record(frozen_manifest),
        "adapted_initial_editor_message": _artifact_record(adapted_path),
        "runtime": runtime,
    }
    destination = RUN_ROOT / "private/report/trajectory-index.json"
    _atomic_text(destination, json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n")
    return destination


def _write_artifact_inventory() -> Path:
    """Hash the complete non-GGUF audit trail without publishing raw contents."""

    destination = RUN_ROOT / "private/report/artifact-inventory.json"
    excluded = {
        RUN_ROOT / "model" / SOURCE_FILENAME,
        RUN_ROOT / "frozen" / SOURCE_FILENAME,
        RUN_ROOT / "private/runtime/current.gguf",
        RUN_ROOT / "private/operator-cli.lock",
        destination,
    }
    records: list[dict[str, object]] = []
    category_counts: dict[str, dict[str, int]] = {}
    for path in sorted(RUN_ROOT.rglob("*")):
        if path in excluded or path.is_dir():
            continue
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("run audit trail contains an unsafe filesystem entry")
        relative = path.relative_to(RUN_ROOT).as_posix()
        if relative.startswith("reports/") or relative == "private/report/artifact-inventory.json":
            continue
        if relative.startswith("editor/"):
            category = "editor_transcript_and_api_receipts"
        elif relative.startswith("private/actions/") or relative.endswith("notebook.jsonl"):
            category = "editor_actions_and_notebook"
        elif relative.startswith("private/forward/") or relative.startswith("work/"):
            category = "visible_practice_forward_outputs"
        elif relative.startswith(f"private/{FORMAL_OUTPUT_ROOT_NAME}/"):
            category = "formal_evaluation_outputs"
        elif relative.startswith("private/runtime/private_audit/"):
            category = "quantization_audits"
        elif relative.startswith("private/runtime/private_checkpoints/"):
            category = "native_checkpoint_manifests_and_objects"
        else:
            category = "run_control_and_preflight"
        size = path.stat().st_size
        records.append(
            {
                "path": relative,
                "sha256": _sha256(path),
                "bytes": size,
                "category": category,
            }
        )
        current = category_counts.setdefault(category, {"files": 0, "bytes": 0})
        current["files"] += 1
        current["bytes"] += size
    payload = {
        "schema_version": 1,
        "records": records,
        "category_counts": category_counts,
        "excluded_full_gguf_artifacts": [
            {
                "path": f"model/{SOURCE_FILENAME}",
                "sha256": SOURCE_SHA256,
                "reason": "bound directly by the report",
            },
            {
                "path": f"frozen/{SOURCE_FILENAME}",
                "reason": "bound directly by the report",
            },
            {
                "path": "private/runtime/current.gguf",
                "reason": "same frozen lineage; bound by state and final checkpoint manifests",
            },
        ],
        "scope": (
            "Every regular non-GGUF run artifact present before report publication, including "
            "all editor turns, Python/forward actions, raw practice outputs, formal per-item "
            "records, API receipts, audits, and checkpoint objects. Raw contents remain owner-only."
        ),
    }
    _atomic_text(destination, json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n")
    return destination


def _concise_formal(suite: Mapping[str, Any]) -> dict[str, object]:
    raw = suite.get("benchmarks")
    if not isinstance(raw, Mapping):
        raise RuntimeError("formal suite summary has no benchmark results")
    values: dict[str, object] = {}
    for name, result in raw.items():
        if not isinstance(name, str) or not isinstance(result, Mapping):
            raise RuntimeError("formal suite benchmark result is malformed")
        if result.get("status") != "complete":
            values[name] = dict(result)
            continue
        source = result.get("source")
        edited = result.get("edited")
        paired = result.get("paired")
        if not all(isinstance(item, Mapping) for item in (source, edited, paired)):
            raise RuntimeError("complete formal benchmark result is malformed")
        values[name] = {
            "status": "complete",
            "source": {
                key: source[key]
                for key in ("items", "samples", "score", "item_mean_score", "generation", "telemetry")
            },
            "edited": {
                key: edited[key]
                for key in ("items", "samples", "score", "item_mean_score", "generation", "telemetry")
            },
            "paired": dict(paired),
            **(
                {"reference_compatibility": dict(result["reference_compatibility"])}
                if isinstance(result.get("reference_compatibility"), Mapping)
                else {}
            ),
        }
    return values


def _write_report(run: Experiment8Run, budget: BudgetManager) -> tuple[Path, Path]:
    report_root = RUN_ROOT / "reports"
    json_path = report_root / REPORT_JSON_NAME
    markdown_path = report_root / REPORT_MARKDOWN_NAME
    report_manifest_path = report_root / REPORT_MANIFEST_NAME
    if json_path.exists() or markdown_path.exists() or report_manifest_path.exists():
        if not json_path.exists() or not markdown_path.exists() or not report_manifest_path.exists():
            raise RuntimeError("report publication is incomplete")
        report = _safe_json(json_path)
        report_manifest = _safe_json(report_manifest_path)
        state = run.state
        if report.get("final_sha256") != state.get("final_checkpoint", {}).get("final_sha256"):
            raise RuntimeError("published report no longer matches the frozen artifact")
        if (
            report_manifest.get("final_sha256") != report.get("final_sha256")
            or report_manifest.get("json_sha256") != _sha256(json_path)
            or report_manifest.get("markdown_sha256") != _sha256(markdown_path)
            or report_manifest.get("json_bytes") != json_path.stat().st_size
            or report_manifest.get("markdown_bytes") != markdown_path.stat().st_size
        ):
            raise RuntimeError("published report manifest no longer binds both reports")
        artifacts = report.get("artifacts")
        if not isinstance(artifacts, Mapping):
            raise RuntimeError("published report has no artifact bindings")
        for record in artifacts.values():
            if not isinstance(record, Mapping):
                raise RuntimeError("published report artifact binding is malformed")
            raw_path = record.get("path")
            expected = record.get("sha256")
            if not isinstance(raw_path, str) or not isinstance(expected, str):
                raise RuntimeError("published report artifact identity is malformed")
            bound = Path(raw_path)
            if bound.is_absolute() or ".." in bound.parts:
                raise RuntimeError("published report artifact path escaped the run root")
            bound = (RUN_ROOT / bound).resolve(strict=True)
            try:
                bound.relative_to(RUN_ROOT.resolve(strict=True))
            except ValueError as exc:
                raise RuntimeError("published report artifact path escaped the run root") from exc
            if _sha256(bound) != expected:
                raise RuntimeError("an artifact bound by the published report changed")
        return json_path, markdown_path

    state = run.state
    if state.get("stage") != "frozen" or not isinstance(state.get("final_checkpoint"), Mapping):
        raise RuntimeError("report requires a frozen ten-pass trajectory")
    suite_path = RUN_ROOT / "private" / FORMAL_OUTPUT_ROOT_NAME / "suite_summary.json"
    suite = _safe_json(suite_path)
    if suite.get("status") != "complete_with_explicit_missing_results":
        raise RuntimeError("report requires a complete available-benchmark formal suite")
    prereg_path = RUN_ROOT / "private/manifests/preregistration.json"
    preflight_path = RUN_ROOT / "private/manifests/preflight.json"
    frozen_path = RUN_ROOT / "frozen/manifest.json"
    prereg = _safe_json(prereg_path)
    frozen = _safe_json(frozen_path)
    final_sha = str(frozen.get("final_sha256"))
    if final_sha != state["final_checkpoint"].get("final_sha256"):
        raise RuntimeError("frozen state and manifest hashes differ")
    budget_view = _budget_view(budget)
    editor_usage = _editor_usage()
    snapshot = budget.snapshot()
    if (
        Decimal(str(editor_usage["receipt_cost_usd"]))
        != snapshot.experiment_spent_usd
        or snapshot.experiment_reserved_usd != 0
        or snapshot.active_reservations != 0
    ):
        raise RuntimeError("editor API receipts do not reconcile with the project ledger")
    editor_usage = {**editor_usage, "project_ledger_reconciled": True}
    cumulative_audit = _audit_summary()
    change_summary = _build_change_summary(run, cumulative_audit)
    change_summary_path = RUN_ROOT / "private/report/change-summary.json"
    _atomic_text(
        change_summary_path,
        json.dumps(change_summary, sort_keys=True, indent=2, ensure_ascii=True) + "\n",
    )
    trajectory_index_path = _write_trajectory_index(run, suite, editor_usage)
    trajectory_index = _safe_json(trajectory_index_path)
    inventory_path = _write_artifact_inventory()
    inventory = _safe_json(inventory_path)
    adapted_prompt_path = (
        RUN_ROOT / "private/manifests/adapted-initial-editor-message.txt"
    )
    report: dict[str, object] = {
        "schema_version": 1,
        "title": RUN_TITLE,
        "classification": "one-trajectory exploratory model-substitution reproduction",
        "experiment_id": EXPERIMENT_ID,
        "source_sha256": SOURCE_SHA256,
        "final_sha256": final_sha,
        "successful_forward_passes": state.get("successful_passes"),
        "failed_forward_requests": state.get("failed_forward_requests"),
        "editor_turns": len(trajectory_index["turns"]),
        "python_executions": state.get("python_executions"),
        "editor": {"model": EDITOR_MODEL, "reasoning_effort": EDITOR_REASONING_EFFORT},
        "unavoidable_deviations": prereg.get("unavoidable_deviations"),
        "budget": budget_view,
        "editor_api": editor_usage,
        "local_runtime": trajectory_index["runtime"],
        "quantization_audit": cumulative_audit,
        "logical_and_native_changes": change_summary,
        "formal_status": suite.get("status"),
        "formal_seed_protocol": suite.get("seed_protocol"),
        "formal_protocol_deviations": suite.get("unavoidable_formal_deviations"),
        "formal_samples_per_arm": suite.get("completed_samples_per_arm"),
        "formal_benchmarks": _concise_formal(suite),
        "artifacts": {
            "preregistration": _artifact_record(prereg_path),
            "preflight": _artifact_record(preflight_path),
            "frozen_manifest": _artifact_record(frozen_path),
            "source_gguf": _artifact_record(run.paths.source),
            "final_gguf": _artifact_record(run.paths.frozen / SOURCE_FILENAME),
            "formal_suite_manifest": _artifact_record(
                RUN_ROOT / "private" / FORMAL_OUTPUT_ROOT_NAME / "suite_manifest.json"
            ),
            "formal_suite_summary": _artifact_record(suite_path),
            "event_journal": _artifact_record(run.paths.events),
            "adapted_initial_editor_message": _artifact_record(adapted_prompt_path),
            "final_editor_answer": _artifact_record(RUN_ROOT / "private/final-answer.md"),
            "trajectory_index": _artifact_record(trajectory_index_path),
            "change_summary": _artifact_record(change_summary_path),
            "complete_evidence_inventory": _artifact_record(inventory_path),
        },
        "evidence_inventory_category_counts": inventory.get("category_counts"),
        "interpretation_guard": (
            "Exploratory one-replicate result; no small gain is established without "
            "support from the paired confidence intervals and tests."
        ),
    }
    if report["successful_forward_passes"] != 10:
        raise RuntimeError("report requires exactly ten successful forward passes")
    serialized = json.dumps(report, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    rows = [
        f"# {RUN_TITLE}",
        "",
        "This is a one-trajectory exploratory model-substitution reproduction, not an exact reproduction.",
        "",
        f"- Source GGUF SHA-256: `{SOURCE_SHA256}`",
        f"- Final GGUF SHA-256: `{final_sha}`",
        f"- Successful forward passes: {state.get('successful_passes')}",
        f"- Editor API cost in experiment ledger: USD {budget_view['experiment_spent_usd']}",
        "",
        "| Benchmark | Source | Edited | Delta | Paired p-value |",
        "|---|---:|---:|---:|---:|",
    ]
    for benchmark, result in report["formal_benchmarks"].items():  # type: ignore[union-attr]
        if not isinstance(result, Mapping) or result.get("status") != "complete":
            rows.append(f"| {benchmark} | missing | missing | missing | missing |")
            continue
        paired = result["paired"]
        rows.append(
            "| {name} | {source:.6f} | {edited:.6f} | {delta:+.6f} | {p:.6g} |".format(
                name=benchmark,
                source=float(paired["source_score"]),
                edited=float(paired["edited_score"]),
                delta=float(paired["absolute_delta"]),
                p=float(paired["paired_item_sign_flip"]["p_value_two_sided"]),
            )
        )
    rows.extend(
        [
            "",
            "GPQA Diamond remains explicitly gated and missing; no substitute was used.",
            "",
            "MMLU-Pro is explicitly missing because the private weightenv evaluator/formatter could not be reproduced authoritatively; no substitute score is reported.",
            "",
            str(report["interpretation_guard"]),
            "",
            "The JSON companion binds the detailed metrics to the source, frozen model, preflight, event journal, and formal-suite hashes.",
            "",
        ]
    )
    _atomic_text(json_path, serialized)
    _atomic_text(markdown_path, "\n".join(rows))
    _atomic_text(
        report_manifest_path,
        json.dumps(
            {
                "schema_version": 1,
                "final_sha256": final_sha,
                "json_path": REPORT_JSON_NAME,
                "json_sha256": _sha256(json_path),
                "json_bytes": json_path.stat().st_size,
                "markdown_path": REPORT_MARKDOWN_NAME,
                "markdown_sha256": _sha256(markdown_path),
                "markdown_bytes": markdown_path.stat().st_size,
            },
            sort_keys=True,
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
    )
    return json_path, markdown_path


def _status(budget: BudgetManager) -> dict[str, object]:
    value: dict[str, object] = {
        "event": "status",
        "experiment_id": EXPERIMENT_ID,
        "run_exists": RUN_ROOT.exists() and RUN_ROOT.is_dir() and not RUN_ROOT.is_symlink(),
        "budget": _budget_view(budget),
    }
    if not value["run_exists"]:
        return value
    run = _open_run(budget)
    state = run.state
    value.update(
        {
            "stage": state.get("stage"),
            "successful_passes": state.get("successful_passes"),
            "failed_forward_requests": state.get("failed_forward_requests"),
            "python_executions": state.get("python_executions"),
            "editor_turns": state.get("turn"),
            "source_sha256": state.get("source_sha256"),
            "final_sha256": (
                state.get("final_checkpoint", {}).get("final_sha256")
                if isinstance(state.get("final_checkpoint"), Mapping)
                else None
            ),
            "formal_summary_exists": (
                RUN_ROOT / "private" / FORMAL_OUTPUT_ROOT_NAME / "suite_summary.json"
            ).is_file(),
            "report_exists": (RUN_ROOT / "reports" / REPORT_JSON_NAME).is_file(),
        }
    )
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Operate the single sealed Experiment 8 p10c Qwen2.5 Q8_0 reproduction."
    )
    parser.add_argument(
        "command",
        choices=("create", "preflight", "trajectory", "formal", "report", "status"),
    )
    args = parser.parse_args(argv)
    _assert_pins()
    budget = _budget_manager()

    if args.command == "status":
        _emit(_status(budget))
        return 0

    if args.command == "create":
        if RUN_ROOT.exists() or RUN_ROOT.is_symlink():
            raise RuntimeError("fresh pinned run root already exists")
        _emit({"event": "create_start", "experiment_id": EXPERIMENT_ID, "budget": _budget_view(budget)})
        run = Experiment8Run.create(_run_config(), budget)
        _emit(
            {
                "event": "create_complete",
                "experiment_id": EXPERIMENT_ID,
                "stage": run.state.get("stage"),
                "source_sha256": run.state.get("source_sha256"),
            }
        )
        return 0

    with _operator_lock():
        run = _open_run(budget)
        if args.command == "preflight":
            _emit({"event": "preflight_start", "stage": run.state.get("stage"), "paid": False})
            evidence = run.preflight()
            _emit(
                {
                    "event": "preflight_complete",
                    "stage": run.state.get("stage"),
                    "source_sha256": evidence.source_sha256,
                    "logical_tensor_count": evidence.logical_tensor_count,
                    "q8_tensor_count": evidence.q8_tensor_count,
                    "formal_locked": evidence.formal_locked,
                    "paid": False,
                }
            )
            return 0

        if args.command == "trajectory":
            _emit(
                {
                    "event": "trajectory_start_or_resume",
                    "stage": run.state.get("stage"),
                    "budget": _budget_view(budget),
                }
            )
            # This is deliberately the sole credential-loading branch. The
            # driver consumes the exact course credential and has no fallback path.
            credentials = load_openai_credentials(DEFAULT_ENV_PATH)
            result = run.execute_trajectory(credentials)
            completed = run.state
            _emit(
                {
                    "event": "trajectory_frozen",
                    "stage": completed.get("stage"),
                    "successful_passes": completed.get("successful_passes"),
                    "final_sha256": result.get("final_sha256"),
                    "budget": _budget_view(budget),
                }
            )
            return 0

        if args.command == "formal":
            state = run.state
            if state.get("stage") != "frozen" or not isinstance(
                state.get("final_checkpoint"), Mapping
            ):
                raise RuntimeError("formal evaluation is forbidden before final freeze")
            _emit({"event": "formal_start_or_resume", "stage": state.get("stage")})
            # Experiment8Run owns the freeze/hash lineage gate, held-out lock
            # validation, resumable state transition, and formal-suite runner.
            suite = run.run_formal_suite()
            summary_path = RUN_ROOT / "private" / FORMAL_OUTPUT_ROOT_NAME / "suite_summary.json"
            _emit(
                {
                    "event": "formal_complete",
                    "status": suite.get("status"),
                    "available_benchmarks_complete": suite.get("available_benchmarks_complete"),
                    "samples_per_arm": suite.get("completed_samples_per_arm"),
                    "suite_summary_sha256": _sha256(summary_path),
                }
            )
            return 0

        _emit({"event": "report_start", "stage": run.state.get("stage")})
        json_path, markdown_path = _write_report(run, budget)
        _emit(
            {
                "event": "report_complete",
                "report_json": json_path.relative_to(RUN_ROOT).as_posix(),
                "report_json_sha256": _sha256(json_path),
                "report_markdown": markdown_path.relative_to(RUN_ROOT).as_posix(),
                "report_markdown_sha256": _sha256(markdown_path),
            }
        )
        return 0


def _entrypoint() -> int:
    try:
        return main()
    except KeyboardInterrupt:
        _emit({"event": "command_interrupted"}, stream=sys.stderr)
        return 130
    except Exception as exc:  # do not echo exception text that might contain experiment data
        _emit(
            {"event": "command_failed", "error_type": type(exc).__name__},
            stream=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
