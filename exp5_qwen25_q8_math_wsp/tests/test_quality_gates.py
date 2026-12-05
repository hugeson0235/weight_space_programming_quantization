from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

import pytest

from wsp_quant.config import canonical_sha256
from wsp_quant.quality_gates import (
    QualityGateError,
    capture_quality_gates,
    parse_pytest_junit,
    verify_quality_gate_evidence,
)
from wsp_quant.wsp_math_run import MathRunStage


class _Run:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir()
        self.stage = MathRunStage.DATA_READY
        self.state_path = root / "state.json"
        self.events_path = root / "events.jsonl"
        self.state_path.write_text(
            json.dumps({"stage": "data_ready", "heldout_opened": False}),
            encoding="utf-8",
        )
        self.events_path.write_text('{"event":"fixture"}\n', encoding="utf-8")
        formal = root / "data" / "math_v2" / "formal_locked"
        formal.mkdir(parents=True)
        os.chmod(formal, 0)

    @property
    def state(self) -> Mapping[str, Any]:
        return json.loads(self.state_path.read_text(encoding="utf-8"))


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    for relative in ("src/package", "scripts", "tests"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding="utf-8")
    (root / "src" / "package" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "scripts" / "operator.py").write_text("VALUE = 2\n", encoding="utf-8")
    (root / "scripts" / "bridge.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    (root / "tests" / "test_fixture.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    return root


def _successful_runner(command, *, project_root: Path, staging: Path):
    del project_root
    (staging / command.log_name).write_text(f"{command.name} passed\n", encoding="utf-8")
    if command.name == "pytest":
        (staging / "pytest.xml").write_text(
            '<testsuites><testsuite tests="500" failures="0" errors="0" skipped="2" />'
            "</testsuites>",
            encoding="utf-8",
        )
    return 0, 0.25


def _restore_formal_permissions(run: _Run) -> None:
    os.chmod(run.root / "data" / "math_v2" / "formal_locked", 0o700)


def test_capture_publishes_self_authenticating_evidence_without_state_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wsp_quant import quality_gates as target

    run = _Run(tmp_path / "run")
    project = _project(tmp_path)
    monkeypatch.setattr(target, "_run_command", _successful_runner)
    try:
        evidence_path = capture_quality_gates(run, project_root=project)  # type: ignore[arg-type]
        record = json.loads(evidence_path.read_text(encoding="utf-8"))
        body = dict(record)
        digest = body.pop("record_sha256")
        assert digest == canonical_sha256(body)
        assert record["schema_version"] == 2
        assert record["pytest"] == {
            "tests": 500,
            "failures": 0,
            "errors": 0,
            "skipped": 2,
        }
        assert record["run_state_sha256_before"] == record["run_state_sha256_after"]
        assert record["run_events_sha256_before"] == record["run_events_sha256_after"]
        assert verify_quality_gate_evidence(
            run,  # type: ignore[arg-type]
            record,
            project_root=project,
            minimum_tests=493,
        ) == record["pytest"]
        assert run.stage is MathRunStage.DATA_READY
        assert run.state["heldout_opened"] is False
    finally:
        _restore_formal_permissions(run)


def test_capture_failure_does_not_replace_existing_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wsp_quant import quality_gates as target

    run = _Run(tmp_path / "run")
    project = _project(tmp_path)
    gates = run.root / "preflight" / "test-gates"
    gates.mkdir(parents=True)
    previous = b'{"historical":true}\n'
    (gates / "evidence.json").write_bytes(previous)

    def fail_runner(command, *, project_root: Path, staging: Path):
        del project_root
        (staging / command.log_name).write_text("lint failed\n", encoding="utf-8")
        return 1, 0.1

    monkeypatch.setattr(target, "_run_command", fail_runner)
    try:
        with pytest.raises(QualityGateError, match="ruff failed"):
            capture_quality_gates(run, project_root=project)  # type: ignore[arg-type]
        assert (gates / "evidence.json").read_bytes() == previous
        failed = list(gates.glob(".capture-*"))
        assert len(failed) == 1
        assert (failed[0] / "ruff.log").is_file()
    finally:
        _restore_formal_permissions(run)


def test_published_evidence_rejects_junit_or_source_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wsp_quant import quality_gates as target

    run = _Run(tmp_path / "run")
    project = _project(tmp_path)
    monkeypatch.setattr(target, "_run_command", _successful_runner)
    try:
        path = capture_quality_gates(run, project_root=project)  # type: ignore[arg-type]
        record = json.loads(path.read_text(encoding="utf-8"))
        junit = run.root / "preflight" / "test-gates" / "pytest.xml"
        junit.write_text(
            '<testsuites><testsuite tests="500" failures="1" errors="0" skipped="0" />'
            "</testsuites>",
            encoding="utf-8",
        )
        with pytest.raises(QualityGateError, match="pytest_junit"):
            verify_quality_gate_evidence(
                run,  # type: ignore[arg-type]
                record,
                project_root=project,
                minimum_tests=493,
            )

        # Restore the captured artifact, then prove that post-capture code edits
        # also invalidate the evidence.
        (junit).write_text(
            '<testsuites><testsuite tests="500" failures="0" errors="0" skipped="2" />'
            "</testsuites>",
            encoding="utf-8",
        )
        (project / "src" / "package" / "module.py").write_text("VALUE = 9\n", encoding="utf-8")
        with pytest.raises(QualityGateError, match="incomplete or stale"):
            verify_quality_gate_evidence(
                run,  # type: ignore[arg-type]
                record,
                project_root=project,
                minimum_tests=493,
            )
    finally:
        _restore_formal_permissions(run)


def test_parse_pytest_junit_rejects_multiple_aggregate_suites(tmp_path: Path) -> None:
    path = tmp_path / "pytest.xml"
    path.write_text(
        '<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0" />'
        '<testsuite tests="1" failures="0" errors="0" skipped="0" /></testsuites>',
        encoding="utf-8",
    )
    with pytest.raises(QualityGateError, match="exactly one"):
        parse_pytest_junit(path)
