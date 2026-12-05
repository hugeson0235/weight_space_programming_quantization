"""Durable, leakage-safe quality-gate evidence for the math WSP run.

The capture path deliberately stages every artifact before publishing it.  A
failed lint, compilation, or test invocation therefore cannot overwrite the
last complete evidence record.  This module never opens the sealed formal data
tree and never advances the experiment state machine.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.metadata
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import canonical_sha256, file_sha256
from .wsp_math_run import MathRunStage, MathStudyRun


class QualityGateError(RuntimeError):
    """The quality gates failed or could not be captured safely."""


@dataclasses.dataclass(frozen=True, slots=True)
class GateCommand:
    name: str
    argv: tuple[str, ...]
    display: str
    log_name: str


_SOURCE_ROOTS = ("src", "scripts", "tests")
_SOURCE_SUFFIXES = frozenset({".py", ".sh"})
_MINIMUM_TESTS = 493
_SAFE_ENVIRONMENT = {
    "LC_ALL": "C.UTF-8",
    "NO_COLOR": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": "src",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    "TZ": "UTC",
}


def quality_source_manifest(project_root: Path) -> tuple[Mapping[str, Any], ...]:
    """Return the deterministic set of code files covered by the gates."""

    root = project_root.resolve(strict=True)
    paths: list[Path] = [root / "pyproject.toml"]
    for relative_root in _SOURCE_ROOTS:
        directory = root / relative_root
        if not directory.is_dir():
            raise QualityGateError(f"quality source directory is missing: {relative_root}")
        paths.extend(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and not path.is_symlink()
            and path.suffix in _SOURCE_SUFFIXES
            and "__pycache__" not in path.parts
        )
    records: list[Mapping[str, Any]] = []
    for path in sorted(set(paths), key=lambda value: value.relative_to(root).as_posix()):
        if not path.is_file() or path.is_symlink():
            raise QualityGateError(f"quality source is missing or unsafe: {path}")
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    return tuple(records)


def quality_source_manifest_sha256(project_root: Path) -> tuple[str, int]:
    records = quality_source_manifest(project_root)
    return canonical_sha256(records), len(records)


def parse_pytest_junit(path: Path) -> Mapping[str, int]:
    """Parse the single aggregate suite emitted by pytest's JUnit writer."""

    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise QualityGateError(f"invalid pytest JUnit XML: {path}") from exc
    if root.tag == "testsuite":
        suites = [root]
    elif root.tag == "testsuites":
        suites = list(root.findall("./testsuite"))
    else:
        raise QualityGateError(f"unexpected JUnit root element: {root.tag}")
    if len(suites) != 1:
        raise QualityGateError("pytest JUnit must contain exactly one aggregate testsuite")
    suite = suites[0]
    result: dict[str, int] = {}
    for key in ("tests", "failures", "errors", "skipped"):
        raw = suite.attrib.get(key)
        try:
            value = int(raw) if raw is not None else None
        except ValueError as exc:
            raise QualityGateError(f"JUnit {key} is not an integer") from exc
        if value is None or value < 0:
            raise QualityGateError(f"JUnit {key} is absent or negative")
        result[key] = value
    return result


def _commands(staging: Path) -> tuple[GateCommand, ...]:
    junit = staging / "pytest.xml"
    return (
        GateCommand(
            name="ruff",
            argv=(sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"),
            display="python -m ruff check src tests scripts",
            log_name="ruff.log",
        ),
        GateCommand(
            name="compile",
            argv=(sys.executable, "-m", "compileall", "-q", "-f", "src", "scripts"),
            display="python -m compileall -q -f src scripts",
            log_name="compileall.log",
        ),
        GateCommand(
            name="pytest",
            argv=(
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--maxfail=1",
                "-p",
                "no:cacheprovider",
                f"--junitxml={junit}",
            ),
            display=(
                "python -m pytest -q --maxfail=1 -p no:cacheprovider "
                "--junitxml=<run>/preflight/test-gates/pytest.xml"
            ),
            log_name="pytest.log",
        ),
    )


def _run_command(
    command: GateCommand,
    *,
    project_root: Path,
    staging: Path,
) -> tuple[int, float]:
    environment = os.environ.copy()
    environment.update(_SAFE_ENVIRONMENT)
    if command.name == "compile":
        environment.pop("PYTHONDONTWRITEBYTECODE", None)
        environment["PYTHONPYCACHEPREFIX"] = str(staging / "pycache")
    log_path = staging / command.log_name
    started = time.monotonic()
    with log_path.open("wb") as log:
        completed = subprocess.run(
            command.argv,
            cwd=project_root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log.flush()
        os.fsync(log.fileno())
    return completed.returncode, time.monotonic() - started


def _snapshot_run(run: MathStudyRun) -> Mapping[str, Any]:
    state = run.state
    return {
        "stage": run.stage.value,
        "heldout_opened": state.get("heldout_opened"),
        "state_sha256": file_sha256(run.state_path),
        "events_sha256": file_sha256(run.events_path),
        "trajectory_namespace_absent": not (run.root / "trajectories").exists(),
        "formal_evaluation_namespace_absent": not (run.root / "formal_evaluation").exists(),
    }


def _require_capture_state(run: MathStudyRun) -> Mapping[str, Any]:
    snapshot = _snapshot_run(run)
    formal_root = run.root / "data" / "math_v2" / "formal_locked"
    if (
        run.stage is not MathRunStage.DATA_READY
        or snapshot["heldout_opened"] is not False
        or snapshot["trajectory_namespace_absent"] is not True
        or snapshot["formal_evaluation_namespace_absent"] is not True
        or (run.root / "preflight" / "validation.json").exists()
        or not formal_root.is_dir()
        or stat.S_IMODE(formal_root.stat().st_mode) != 0
    ):
        raise QualityGateError("quality capture requires the sealed data_ready preflight state")
    return snapshot


def verify_quality_gate_evidence(
    run: MathStudyRun,
    record: Mapping[str, Any],
    *,
    project_root: Path,
    minimum_tests: int,
) -> Mapping[str, int]:
    """Verify a published record against its artifacts, code, and sealed run."""

    body = dict(record)
    digest = body.pop("record_sha256", None)
    source_sha256, source_file_count = quality_source_manifest_sha256(project_root)
    expected_artifacts = {
        "ruff_log": "preflight/test-gates/ruff.log",
        "compile_log": "preflight/test-gates/compileall.log",
        "pytest_log": "preflight/test-gates/pytest.log",
        "pytest_junit": "preflight/test-gates/pytest.xml",
    }
    for key, relative in expected_artifacts.items():
        path = run.root / relative
        if (
            record.get(key) != relative
            or not path.is_file()
            or record.get(f"{key}_sha256") != file_sha256(path)
            or record.get(f"{key}_size") != path.stat().st_size
        ):
            raise QualityGateError(f"quality artifact is missing or changed: {key}")
    junit_summary = parse_pytest_junit(run.root / expected_artifacts["pytest_junit"])
    pytest_summary = record.get("pytest")
    snapshot = _require_capture_state(run)
    if (
        digest != canonical_sha256(body)
        or record.get("schema_version") != 2
        or not isinstance(pytest_summary, Mapping)
        or dict(pytest_summary) != junit_summary
        or junit_summary["tests"] < minimum_tests
        or record.get("minimum_required_tests") != minimum_tests
        or junit_summary["failures"] != 0
        or junit_summary["errors"] != 0
        or record.get("pytest_exit_code") != 0
        or record.get("ruff_exit_code") != 0
        or record.get("compile_exit_code") != 0
        or record.get("quality_source_manifest_sha256") != source_sha256
        or record.get("quality_source_file_count") != source_file_count
        or record.get("run_stage_before") != MathRunStage.DATA_READY.value
        or record.get("run_stage_after") != MathRunStage.DATA_READY.value
        or record.get("run_state_sha256_before") != snapshot["state_sha256"]
        or record.get("run_state_sha256_after") != snapshot["state_sha256"]
        or record.get("run_events_sha256_before") != snapshot["events_sha256"]
        or record.get("run_events_sha256_after") != snapshot["events_sha256"]
        or record.get("heldout_opened") is not False
        or record.get("trajectory_namespace_absent") is not True
        or record.get("formal_evaluation_namespace_absent") is not True
    ):
        raise QualityGateError("durable quality-gate evidence is incomplete or stale")
    return junit_summary


def _archive_existing(directory: Path, names: Sequence[str]) -> None:
    existing = [directory / name for name in names if (directory / name).is_file()]
    if not existing:
        return
    identity = canonical_sha256(
        tuple(
            {"name": path.name, "size": path.stat().st_size, "sha256": file_sha256(path)}
            for path in sorted(existing)
        )
    )
    archive = directory / "superseded" / identity
    archive.mkdir(parents=True, exist_ok=True, mode=0o700)
    for path in existing:
        destination = archive / path.name
        if destination.exists():
            if file_sha256(destination) != file_sha256(path):
                raise QualityGateError("quality-gate archive identity collision")
            continue
        shutil.copy2(path, destination)
        os.chmod(destination, 0o400)


def _atomic_publish(
    directory: Path,
    staging: Path,
    evidence: Mapping[str, Any],
) -> None:
    artifact_names = ("ruff.log", "compileall.log", "pytest.log", "pytest.xml")
    _archive_existing(directory, (*artifact_names, "evidence.json"))
    encoded = (json.dumps(evidence, sort_keys=True, indent=2) + "\n").encode("utf-8")
    staged_evidence = staging / "evidence.json"
    staged_evidence.write_bytes(encoded)
    with staged_evidence.open("rb") as handle:
        os.fsync(handle.fileno())
    for name in artifact_names:
        source = staging / name
        os.chmod(source, 0o600)
        os.replace(source, directory / name)
    os.chmod(staged_evidence, 0o600)
    # Publish the self-authenticating record last.  A crash before this replace
    # leaves an old record whose artifact hashes no longer validate.
    os.replace(staged_evidence, directory / "evidence.json")
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def capture_quality_gates(run: MathStudyRun, *, project_root: Path) -> Path:
    """Run and atomically publish ruff, compileall, and the complete pytest suite."""

    project_root = project_root.resolve(strict=True)
    before = _require_capture_state(run)
    manifest_before, source_count = quality_source_manifest_sha256(project_root)
    directory = run.root / "preflight" / "test-gates"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(tempfile.mkdtemp(prefix=".capture-", dir=directory))
    commands = _commands(staging)
    results: dict[str, tuple[int, float]] = {}
    published = False
    try:
        for command in commands:
            results[command.name] = _run_command(
                command,
                project_root=project_root,
                staging=staging,
            )
            if results[command.name][0] != 0:
                raise QualityGateError(
                    f"{command.name} failed; staged logs retained at {staging}"
                )
        junit = staging / "pytest.xml"
        pytest_summary = parse_pytest_junit(junit)
        if pytest_summary["failures"] != 0 or pytest_summary["errors"] != 0:
            raise QualityGateError(f"pytest JUnit reports a failure; logs retained at {staging}")
        if pytest_summary["tests"] < _MINIMUM_TESTS:
            raise QualityGateError(
                f"pytest collected fewer than {_MINIMUM_TESTS} tests; logs retained at {staging}"
            )
        after = _require_capture_state(run)
        manifest_after, count_after = quality_source_manifest_sha256(project_root)
        if before != after:
            raise QualityGateError(f"experiment state changed during gates; logs retained at {staging}")
        if manifest_before != manifest_after or source_count != count_after:
            raise QualityGateError(f"source tree changed during gates; logs retained at {staging}")

        artifact_paths = {
            "ruff_log": staging / "ruff.log",
            "compile_log": staging / "compileall.log",
            "pytest_log": staging / "pytest.log",
            "pytest_junit": junit,
        }
        body: dict[str, Any] = {
            "schema_version": 2,
            "captured_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "coverage_claim": "behavioral regression gates only; no line-coverage claim",
            "python_version": sys.version.split()[0],
            "tool_versions": {
                "pytest": importlib.metadata.version("pytest"),
                "ruff": importlib.metadata.version("ruff"),
            },
            "execution_environment": dict(_SAFE_ENVIRONMENT),
            "minimum_required_tests": _MINIMUM_TESTS,
            "quality_source_manifest_sha256": manifest_after,
            "quality_source_file_count": count_after,
            "run_stage_before": before["stage"],
            "run_stage_after": after["stage"],
            "run_state_sha256_before": before["state_sha256"],
            "run_state_sha256_after": after["state_sha256"],
            "run_events_sha256_before": before["events_sha256"],
            "run_events_sha256_after": after["events_sha256"],
            "heldout_opened": False,
            "trajectory_namespace_absent": True,
            "formal_evaluation_namespace_absent": True,
            "ruff_command": commands[0].display,
            "ruff_exit_code": results["ruff"][0],
            "ruff_runtime_seconds": round(results["ruff"][1], 6),
            "compile_command": commands[1].display,
            "compile_exit_code": results["compile"][0],
            "compile_runtime_seconds": round(results["compile"][1], 6),
            "full_pytest_command": commands[2].display,
            "pytest_exit_code": results["pytest"][0],
            "pytest_runtime_seconds": round(results["pytest"][1], 6),
            "pytest": dict(pytest_summary),
        }
        published_names = {
            "ruff_log": "ruff.log",
            "compile_log": "compileall.log",
            "pytest_log": "pytest.log",
            "pytest_junit": "pytest.xml",
        }
        for key, path in artifact_paths.items():
            body[key] = f"preflight/test-gates/{published_names[key]}"
            body[f"{key}_sha256"] = file_sha256(path)
            body[f"{key}_size"] = path.stat().st_size
        evidence = {**body, "record_sha256": canonical_sha256(body)}
        _atomic_publish(directory, staging, evidence)
        published = True
        return directory / "evidence.json"
    finally:
        # A failed capture is deliberately retained for diagnosis.  A successful
        # capture has moved every durable artifact out, leaving only disposable
        # bytecode beneath the private staging directory.
        if published:
            shutil.rmtree(staging)


__all__ = [
    "QualityGateError",
    "capture_quality_gates",
    "parse_pytest_junit",
    "quality_source_manifest",
    "quality_source_manifest_sha256",
    "verify_quality_gate_evidence",
]
