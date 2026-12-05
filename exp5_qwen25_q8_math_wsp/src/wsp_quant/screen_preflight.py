"""Read-only storage preflight for one round-10 to round-25 continuation.

This module deliberately does not construct a :class:`StudyRun`, a model
toolbox, or an API client.  It only reads the named checkpoint and filesystem
metadata, so an operator can run it before allowing any paid request.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCREEN_CONDITIONS = (
    "bf16",
    "gguf_q8_0",
    "awq_int4",
    "gptq_int4",
    "gptq_int8",
)
PACKED_SCREEN_CONDITIONS = frozenset(SCREEN_CONDITIONS) - {"bf16"}
HEADROOM_BYTES = 512 * 1024**2
_MAX_CHECKPOINT_RECORD_BYTES = 16 * 1024**2
_OPERATION = "screen_round25_continuation_storage_preflight"


class ScreenPreflightError(ValueError):
    """Raised for an unsafe or malformed preflight input."""


def _failure_report(
    run: str | os.PathLike[str],
    condition: str,
    message: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "operation": _OPERATION,
        "status": "fail",
        "passed": False,
        "condition": condition,
        "run_root": str(Path(run).expanduser().absolute()),
        "blockers": [{"code": "invalid_preflight_input", "message": message}],
    }


def _assert_no_symlink_components(root: Path, relative: Path, *, label: str) -> None:
    candidate = root
    for component in relative.parts:
        candidate /= component
        try:
            mode = candidate.lstat().st_mode
        except OSError as exc:
            raise ScreenPreflightError(f"{label} is unavailable: {candidate}") from exc
        if stat.S_ISLNK(mode):
            raise ScreenPreflightError(f"{label} must not traverse a symlink: {candidate}")


def _run_root(raw_run: str | os.PathLike[str]) -> Path:
    lexical = Path(raw_run).expanduser().absolute()
    try:
        info = lexical.lstat()
    except OSError as exc:
        raise ScreenPreflightError(f"run root is unavailable: {lexical}") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise ScreenPreflightError("run root must be a real directory, not a symlink")
    return lexical.resolve(strict=True)


def _run_owned_file(
    root: Path,
    raw_path: str | os.PathLike[str],
    *,
    label: str,
) -> Path:
    path = Path(raw_path).expanduser()
    lexical = path.absolute() if path.is_absolute() else root / path
    lexical = Path(os.path.abspath(lexical))
    try:
        relative = lexical.relative_to(root)
    except ValueError as exc:
        raise ScreenPreflightError(f"{label} must be inside the run root") from exc
    _assert_no_symlink_components(root, relative, label=label)
    resolved = lexical.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:  # pragma: no cover - defensive after component checks
        raise ScreenPreflightError(f"{label} resolved outside the run root") from exc
    info = resolved.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ScreenPreflightError(f"{label} must be a regular file")
    return resolved


def _load_checkpoint_context(
    run: str | os.PathLike[str],
    condition: str,
    resume_checkpoint: str | os.PathLike[str] | None,
) -> tuple[Path, Path, Path, int, bool]:
    if condition not in SCREEN_CONDITIONS:
        allowed = ", ".join(SCREEN_CONDITIONS)
        raise ScreenPreflightError(f"condition must be one of: {allowed}")

    root = _run_root(run)
    session_id = f"pilot-{condition}-r1-31415"
    expected_checkpoint = root / "editor_checkpoints" / session_id / "round-0010.json"
    raw_checkpoint = resume_checkpoint or expected_checkpoint
    checkpoint = _run_owned_file(root, raw_checkpoint, label="resume checkpoint")
    if checkpoint != expected_checkpoint:
        raise ScreenPreflightError(
            "resume checkpoint must be the exact registered pilot round-10 path"
        )
    checkpoint_size = checkpoint.stat().st_size
    if checkpoint_size <= 0 or checkpoint_size > _MAX_CHECKPOINT_RECORD_BYTES:
        raise ScreenPreflightError("resume checkpoint has an unsafe record size")
    try:
        with checkpoint.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ScreenPreflightError("resume checkpoint is not valid UTF-8 JSON") from exc
    if not isinstance(payload, Mapping):
        raise ScreenPreflightError("resume checkpoint JSON must be an object")

    expected = {
        "condition": condition,
        "phase": "pilot",
        "replicate": 1,
        "run_id": 31415,
        "round_target": 10,
        "session_id": session_id,
        "resumable_editor": True,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ScreenPreflightError(
                f"resume checkpoint {key!r} does not match the round-25 continuation"
            )

    artifact = payload.get("artifact")
    if not isinstance(artifact, Mapping):
        raise ScreenPreflightError("resume checkpoint has no artifact object")
    packed = condition in PACKED_SCREEN_CONDITIONS
    expected_kind = "reloadable_packed" if packed else "reloadable_bf16"
    if artifact.get("kind") != expected_kind:
        raise ScreenPreflightError("resume checkpoint artifact kind is incompatible")
    current = artifact.get("current")
    if not isinstance(current, Mapping) or not isinstance(current.get("path"), str):
        raise ScreenPreflightError("resume checkpoint has no current artifact path")
    raw_artifact = Path(current["path"])
    if raw_artifact.is_absolute() or any(part in {"", ".", ".."} for part in raw_artifact.parts):
        raise ScreenPreflightError("current artifact path must be a normalized run-relative path")
    artifact_path = _run_owned_file(root, raw_artifact, label="current checkpoint artifact")
    artifact_size = artifact_path.stat().st_size
    if artifact_size <= 0:
        raise ScreenPreflightError("current checkpoint artifact must not be empty")
    return root, checkpoint, artifact_path, artifact_size, packed


def _filesystem_snapshot(path: Path) -> dict[str, int | str]:
    usage = shutil.disk_usage(path)
    return {
        "path": str(path),
        "device_id": int(path.stat().st_dev),
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
    }


def screen_continuation_storage_preflight(
    run: str | os.PathLike[str],
    condition: str,
    *,
    resume_checkpoint: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Return a structured, read-only capacity decision for one continuation.

    ``S`` is the byte size of the materialized artifact named by the exact
    round-10 resume checkpoint.  Packed runs require ``3*S + 512 MiB`` on the
    run filesystem and ``S + 512 MiB`` on the system temporary filesystem.
    BF16 does not create packed copy-on-write versions, so its run floor is the
    fixed 512 MiB headroom; its small checkpoint artifact is still included in
    the temporary floor.
    """

    try:
        root, checkpoint, artifact, artifact_size, packed = _load_checkpoint_context(
            run,
            condition,
            resume_checkpoint,
        )
        temp_root = Path(tempfile.gettempdir()).resolve(strict=True)
        if not temp_root.is_dir():
            raise ScreenPreflightError("system temporary path is not a directory")
        run_fs = _filesystem_snapshot(root)
        temp_fs = _filesystem_snapshot(temp_root)
    except (OSError, ScreenPreflightError) as exc:
        return _failure_report(run, condition, str(exc))

    run_required = HEADROOM_BYTES + (3 * artifact_size if packed else 0)
    temp_required = HEADROOM_BYTES + artifact_size
    run_free = int(run_fs["free_bytes"])
    temp_free = int(temp_fs["free_bytes"])
    run_passed = run_free >= run_required
    temp_passed = temp_free >= temp_required
    run_fs.update(
        required_bytes=run_required,
        deficit_bytes=max(0, run_required - run_free),
        passed=run_passed,
    )
    temp_fs.update(
        required_bytes=temp_required,
        deficit_bytes=max(0, temp_required - temp_free),
        passed=temp_passed,
    )

    shared_filesystem = run_fs["device_id"] == temp_fs["device_id"]
    shared_check: dict[str, int | bool] | None = None
    shared_passed = True
    if shared_filesystem:
        shared_required = run_required + temp_required
        shared_free = min(run_free, temp_free)
        shared_passed = shared_free >= shared_required
        shared_check = {
            "required_bytes": shared_required,
            "free_bytes": shared_free,
            "deficit_bytes": max(0, shared_required - shared_free),
            "passed": shared_passed,
        }

    blockers: list[dict[str, Any]] = []
    if not run_passed:
        blockers.append(
            {
                "code": "insufficient_run_filesystem_space",
                "required_bytes": run_required,
                "free_bytes": run_free,
                "deficit_bytes": run_required - run_free,
            }
        )
    if not temp_passed:
        blockers.append(
            {
                "code": "insufficient_system_temp_space",
                "required_bytes": temp_required,
                "free_bytes": temp_free,
                "deficit_bytes": temp_required - temp_free,
            }
        )
    if not shared_passed:
        assert shared_check is not None
        blockers.append(
            {
                "code": "insufficient_shared_filesystem_space",
                **shared_check,
            }
        )

    passed = not blockers
    return {
        "schema_version": 1,
        "operation": _OPERATION,
        "status": "pass" if passed else "fail",
        "passed": passed,
        "condition": condition,
        "packed_condition": packed,
        "run_root": str(root),
        "resume_checkpoint": str(checkpoint),
        "source_artifact": str(artifact),
        "source_artifact_bytes": artifact_size,
        "formula": {
            "headroom_bytes": HEADROOM_BYTES,
            "run_filesystem": "3*S + 512 MiB" if packed else "512 MiB",
            "system_temp_filesystem": "S + 512 MiB",
        },
        "filesystems": {
            "run": run_fs,
            "system_temp": temp_fs,
            "same_device": shared_filesystem,
            "shared_capacity_check": shared_check,
        },
        "blockers": blockers,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m wsp_quant.screen_preflight",
        description=(
            "Read-only storage preflight for one exact pilot-round-10 to "
            "screen-round-25 continuation; performs no API call or run mutation."
        ),
    )
    parser.add_argument("run")
    parser.add_argument("condition")
    parser.add_argument(
        "--resume-checkpoint",
        help=(
            "Exact round-10 checkpoint record; defaults to the registered "
            "pilot condition/replicate-1/run-31415 path"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = screen_continuation_storage_preflight(
        args.run,
        args.condition,
        resume_checkpoint=args.resume_checkpoint,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] is True else 2


if __name__ == "__main__":  # pragma: no cover - exercised through main
    raise SystemExit(main())
