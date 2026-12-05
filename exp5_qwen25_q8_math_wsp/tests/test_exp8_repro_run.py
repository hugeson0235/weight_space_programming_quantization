from __future__ import annotations

import builtins
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import stat
import struct
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wsp_quant.budget import BudgetManager, TokenUsage
from wsp_quant.exp8_repro import forward as forward_module
from wsp_quant.exp8_repro import run as run_module
from wsp_quant.exp8_repro import sandbox as sandbox_module
from wsp_quant.exp8_repro.run import (
    Experiment8Run,
    PreflightError,
    PreflightEvidence,
    ResumeAuditRequired,
    RunConfig,
    RunError,
    publish_runtime_checkpoint,
)
from wsp_quant.exp8_repro.sandbox import SandboxExecution
from wsp_quant.inference import GenerationResult
from wsp_quant.secrets import OpenAICredentials


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_pickle_probe_marker(path: str) -> dict[str, str]:
    """A pickle gadget used only to prove editor frames are never unpickled."""

    Path(path).write_text("pickle executed", encoding="utf-8")
    return {"op": "edited"}


class _MaliciousEditorFrame:
    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (_write_pickle_probe_marker, (str(self.marker),))


@pytest.fixture()
def run_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        run_module,
        "_verify_pinned_llama_backend",
        lambda: {
            "module_path": str(
                run_module.PINNED_LLAMA_CPP_ROOT / "llama_cpp" / "__init__.py"
            ),
            "build_manifest_sha256": (
                run_module.PINNED_LLAMA_CPP_BUILD_MANIFEST_SHA256
            ),
            "native_library_sha256": dict(
                run_module.PINNED_LLAMA_CPP_NATIVE_LIBRARY_SHA256
            ),
            "llama_supports_gpu_offload": True,
        },
    )
    source = tmp_path / run_module.SOURCE_FILENAME
    source.write_bytes(b"native-q8-test-artifact")
    source_sha = _sha(source)
    monkeypatch.setattr(run_module, "SOURCE_SHA256", source_sha)
    monkeypatch.setattr(run_module, "SOURCE_SIZE", source.stat().st_size)
    source.chmod(0o400)

    practice = tmp_path / "reference-practice"
    practice.mkdir()
    bindings: dict[str, tuple[int, str]] = {}
    for filename, source_name in (
        ("gsm8k_train.jsonl", "gsm8k"),
        ("math_train.jsonl", "math"),
        ("aime.jsonl", "aime"),
    ):
        path = practice / filename
        _write_jsonl(
            path,
            [
                {
                    "id": f"{source_name}_1",
                    "source": source_name,
                    "problem": "1+1?",
                    "answer": "2",
                    "solution": "two",
                }
            ],
        )
        bindings[filename] = (1, _sha(path))
    monkeypatch.setattr(run_module, "PRACTICE_BINDINGS", bindings)

    formal = tmp_path / "formal"
    locked = formal / "formal_locked"
    locked.mkdir(parents=True)
    benchmark_records: dict[str, dict[str, object]] = {}
    for name in run_module.FORMAL_BENCHMARK_ORDER:
        if name == "gpqa":
            benchmark_records[name] = {"status": "gated_missing"}
            continue
        path = locked / f"{name}.jsonl"
        _write_jsonl(path, [{"id": f"{name}_1"}])
        benchmark_records[name] = {"status": "ready", "sha256": _sha(path)}
    manifest = {
        "schema_version": 1,
        "benchmark_order": list(run_module.FORMAL_BENCHMARK_ORDER),
        "benchmarks": benchmark_records,
    }
    (formal / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    os.chmod(locked, 0o000)

    bridge = tmp_path / "bridge.so"
    bridge.write_bytes(b"test bridge")
    os.chmod(bridge, 0o400)
    ledger = tmp_path / "budget.jsonl"
    budget = BudgetManager(
        ledger,
        experiment_id=run_module.EXPERIMENT_ID,
        experiment_cap_usd=30,
    )
    config = RunConfig(
        run_root=tmp_path / "new-run",
        source_artifact=source,
        reference_practice_root=practice,
        formal_data_root=formal,
        bridge_path=bridge,
    )
    return config, budget, source, practice, formal


def _evidence() -> PreflightEvidence:
    return PreflightEvidence(
        source_sha256=run_module.SOURCE_SHA256,
        source_size=run_module.SOURCE_SIZE,
        logical_tensor_count=291,
        q8_tensor_count=170,
        f32_tensor_count=121,
        no_op_round_trip=True,
        structured_edit_changed=True,
        effective_delta_audited=True,
        checkpoint_restored=True,
        sandbox_isolation="landlock+seccomp+python-path-aliases",
        paired_generation_successful=True,
        successful_pass_counting=True,
        failed_pass_exclusion=True,
        forward_resume_successful=True,
        formal_locked=True,
        editor_model_available=True,
        backend_gpu_offload=True,
        backend_manifest_sha256=run_module.PINNED_LLAMA_CPP_BUILD_MANIFEST_SHA256,
        backend_module_path=str(
            run_module.PINNED_LLAMA_CPP_ROOT / "llama_cpp" / "__init__.py"
        ),
        backend_native_library_sha256=dict(
            run_module.PINNED_LLAMA_CPP_NATIVE_LIBRARY_SHA256
        ),
        bridge_sha256=hashlib.sha256(b"test bridge").hexdigest(),
        chat_template_sha256=run_module.CHAT_TEMPLATE_SHA256,
    )


def test_create_makes_fresh_immutable_copies_and_preregisters_budget(run_inputs) -> None:
    config, budget, source, practice, _ = run_inputs
    run = Experiment8Run.create(config, budget)
    assert run.paths.source.read_bytes() == source.read_bytes()
    assert stat.S_IMODE(run.paths.source.stat().st_mode) == 0o400
    for filename in run_module.PRACTICE_BINDINGS:
        copied = run.paths.practice / filename
        assert copied.read_bytes() == (practice / filename).read_bytes()
        assert stat.S_IMODE(copied.stat().st_mode) == 0o400
    prereg = json.loads((run.paths.manifests / "preregistration.json").read_text(encoding="utf-8"))
    assert prereg["title"] == run_module.RUN_TITLE
    assert prereg["budget"]["subexperiment_hard_cap_usd"] == "30"
    assert prereg["formal"]["gpqa"].startswith("gated missing")
    assert prereg["formal"]["mmlupro1k"].startswith(
        "missing private weightenv wrapper"
    )
    assert prereg["formal"]["lock"]["manifest_sha256"] == _sha(
        config.formal_data_root / "manifest.json"
    )
    assert prereg["backend"]["package_version"] == "0.3.38"
    assert prereg["backend"]["vendored_llama_cpp_commit"] == (
        "f5e6915c28f10330885fcb9243a93ae98d3115ab"
    )
    assert prereg["backend"]["python_module_root"] == str(
        run_module.PINNED_LLAMA_CPP_ROOT
    )
    assert prereg["backend"]["build_manifest_sha256"] == (
        run_module.PINNED_LLAMA_CPP_BUILD_MANIFEST_SHA256
    )
    assert prereg["backend"]["native_library_sha256"] == dict(
        run_module.PINNED_LLAMA_CPP_NATIVE_LIBRARY_SHA256
    )
    assert prereg["backend"]["llama_supports_gpu_offload"] is True
    assert prereg["backend"]["n_gpu_layers"] == -1
    assert prereg["seed_derivation"]["mutable_trajectory_state_used"] is False
    assert prereg["budget"]["projected_upper_cost_usd"] == "22"
    assert prereg["budget"]["max_permitted_spend_usd"] == "30"
    assert prereg["budget"]["max_permitted_spend_is_completion_estimate"] is False
    assert prereg["editor"] == {
        "adapted_initial_message_sha256": run.state[
            "adapted_initial_message_sha256"
        ],
        "fresh_handoff_after_turns": 40,
        "interaction": "Codex CLI with ordinary tools disabled",
        "interventions_at_global_turns": [52, 59, 65],
        "max_python_executions": 300,
        "model": "gpt-6-astra",
        "reasoning_effort": "max",
        "credential_source": "course",
        "credential_fallback_allowed": False,
        "primary_attempts_allowed": False,
        "successful_forward_passes": 10,
    }
    assert "missing claim" in prereg["crash_recovery_policy"][
        "preclaim_forward_actions"
    ]
    assert "never replayed" in prereg["crash_recovery_policy"]["python_actions"]
    adapted = run.paths.manifests / "adapted-initial-editor-message.txt"
    assert stat.S_IMODE(adapted.stat().st_mode) == 0o400
    assert _sha(adapted) == run.state["adapted_initial_message_sha256"]
    commitment_path = run.paths.manifests / "formal-protocol-commitment.json"
    commitment = json.loads(commitment_path.read_text(encoding="utf-8"))
    assert commitment["commitment_sha256"] == run.state[
        "formal_protocol_commitment_sha256"
    ]
    assert _sha(commitment_path) == run.state["formal_protocol_manifest_sha256"]
    assert prereg["formal"]["protocol_commitment_manifest_sha256"] == _sha(
        commitment_path
    )
    assert commitment["run_seed"] == run_module.RUN_SEED
    assert commitment["seed_protocol"]["protocol_id"] == "sha256_coordinate_seed_v1"
    assert commitment["statistics"]["base_seed"] == run_module.FORMAL_STATISTICS_SEED
    implementation_path = (
        run.paths.manifests / "orchestration-implementation.json"
    )
    implementation = json.loads(implementation_path.read_text(encoding="utf-8"))
    implementation_paths = [entry["path"] for entry in implementation["files"]]
    assert stat.S_IMODE(implementation_path.stat().st_mode) == 0o400
    assert implementation_paths == sorted(implementation_paths)
    assert all(not Path(path).is_absolute() for path in implementation_paths)
    assert "src/wsp_quant/exp8_repro/run.py" in implementation_paths
    assert "src/wsp_quant/exp8_repro/formal.py" in implementation_paths
    assert "src/wsp_quant/inference.py" in implementation_paths
    assert "src/wsp_quant/ifeval_official.py" in implementation_paths
    assert "scripts/run_exp8_p10c_qwen25_q8.py" in implementation_paths
    assert implementation["manifest_sha256"] == run.state[
        "implementation_manifest_sha256"
    ]
    assert _sha(implementation_path) == run.state[
        "implementation_manifest_file_sha256"
    ]
    assert prereg["implementation"]["manifest"] == implementation
    assert prereg["implementation"]["verified_on_every_open"] is True
    bridge_manifest_path = run.paths.manifests / "native-bridge.json"
    bridge_manifest = json.loads(bridge_manifest_path.read_text(encoding="utf-8"))
    assert stat.S_IMODE(bridge_manifest_path.stat().st_mode) == 0o400
    assert bridge_manifest["sha256"] == hashlib.sha256(b"test bridge").hexdigest()
    assert bridge_manifest["mode"] == "0400"
    assert bridge_manifest["link_count"] == 1
    assert prereg["native_bridge"] == {
        "record": bridge_manifest,
        "manifest": "manifests/native-bridge.json",
        "manifest_sha256": _sha(bridge_manifest_path),
        "verified_on_every_open": True,
    }
    assert run.state["native_bridge_record_sha256"] == run_module._json_hash(
        bridge_manifest
    )
    assert run.state["native_bridge_manifest_sha256"] == _sha(
        bridge_manifest_path
    )
    source_manifest = json.loads(
        (run.paths.manifests / "source.json").read_text(encoding="utf-8")
    )
    assert source_manifest["canonical_input"]["mode"] == "0400"
    assert source_manifest["canonical_input"]["link_count"] == 1
    assert source_manifest["fresh_independent_run_copy"] is True
    assert prereg["source"]["canonical_input"] == source_manifest[
        "canonical_input"
    ]
    assert run.state["canonical_source_input_sha256"] == run_module._json_hash(
        source_manifest["canonical_input"]
    )
    supersession_copy = run.paths.manifests / "v1-supersession.json"
    assert stat.S_IMODE(supersession_copy.stat().st_mode) == 0o400
    assert supersession_copy.read_bytes() == run_module.V1_SUPERSESSION_RECORD.read_bytes()
    assert _sha(supersession_copy) == run_module.V1_SUPERSESSION_SHA256
    assert prereg["supersession"]["sha256"] == run.state[
        "v1_supersession_sha256"
    ]
    assert prereg["supersession"]["run_owned_copy_sha256"] == run.state[
        "v1_supersession_copy_sha256"
    ]
    assert prereg["supersession"]["verified_on_every_open"] is True
    v2_supersession_copy = run.paths.manifests / "v2-supersession.json"
    assert stat.S_IMODE(v2_supersession_copy.stat().st_mode) == 0o400
    assert (
        v2_supersession_copy.read_bytes()
        == run_module.V2_SUPERSESSION_RECORD.read_bytes()
    )
    assert _sha(v2_supersession_copy) == run_module.V2_SUPERSESSION_SHA256
    assert prereg["failed_preflight_supersession"]["sha256"] == run.state[
        "v2_supersession_sha256"
    ]
    assert prereg["failed_preflight_supersession"][
        "run_owned_copy_sha256"
    ] == run.state["v2_supersession_copy_sha256"]
    assert prereg["failed_preflight_supersession"][
        "verified_on_every_open"
    ] is True
    v3_supersession_copy = run.paths.manifests / "v3-supersession.json"
    assert stat.S_IMODE(v3_supersession_copy.stat().st_mode) == 0o400
    assert (
        v3_supersession_copy.read_bytes()
        == run_module.V3_SUPERSESSION_RECORD.read_bytes()
    )
    assert _sha(v3_supersession_copy) == run_module.V3_SUPERSESSION_SHA256
    assert prereg["failed_transport_supersession"]["sha256"] == run.state[
        "v3_supersession_sha256"
    ]
    assert prereg["failed_transport_supersession"][
        "run_owned_copy_sha256"
    ] == run.state["v3_supersession_copy_sha256"]
    assert prereg["failed_transport_supersession"][
        "verified_on_every_open"
    ] is True
    v4_supersession_copy = run.paths.manifests / "v4-supersession.json"
    assert stat.S_IMODE(v4_supersession_copy.stat().st_mode) == 0o400
    assert v4_supersession_copy.stat().st_nlink == 1
    assert (
        v4_supersession_copy.read_bytes()
        == run_module.V4_SUPERSESSION_RECORD.read_bytes()
    )
    assert _sha(v4_supersession_copy) == run_module.V4_SUPERSESSION_SHA256
    assert prereg["failed_provider_admission_supersession"]["sha256"] == run.state[
        "v4_supersession_sha256"
    ]
    assert prereg["failed_provider_admission_supersession"][
        "run_owned_copy_sha256"
    ] == run.state["v4_supersession_copy_sha256"]
    assert prereg["failed_provider_admission_supersession"][
        "verified_on_every_open"
    ] is True
    v5_supersession_copy = run.paths.manifests / "v5-supersession.json"
    assert stat.S_IMODE(v5_supersession_copy.stat().st_mode) == 0o400
    assert v5_supersession_copy.stat().st_nlink == 1
    assert (
        v5_supersession_copy.read_bytes()
        == run_module.V5_SUPERSESSION_RECORD.read_bytes()
    )
    assert _sha(v5_supersession_copy) == run_module.V5_SUPERSESSION_SHA256
    assert prereg["failed_resumed_cli_supersession"]["sha256"] == run.state[
        "v5_supersession_sha256"
    ]
    assert prereg["failed_resumed_cli_supersession"][
        "run_owned_copy_sha256"
    ] == run.state["v5_supersession_copy_sha256"]
    assert prereg["failed_resumed_cli_supersession"][
        "verified_on_every_open"
    ] is True
    assert prereg["editor"]["credential_source"] == "course"
    assert prereg["editor"]["credential_fallback_allowed"] is False
    assert prereg["editor"]["primary_attempts_allowed"] is False
    assert run.state["stage"] == "initialized"

    # The run copy is independent of later reference-pool changes.
    os.chmod(practice / "gsm8k_train.jsonl", 0o600)
    (practice / "gsm8k_train.jsonl").write_text("changed\n", encoding="utf-8")
    assert (
        _sha(run.paths.practice / "gsm8k_train.jsonl")
        == run_module.PRACTICE_BINDINGS["gsm8k_train.jsonl"][1]
    )


def test_create_rejects_a_writable_canonical_source(run_inputs) -> None:
    config, budget, source, *_ = run_inputs
    source.chmod(0o600)
    with pytest.raises(RunError, match="immutable mode 0400"):
        Experiment8Run.create(config, budget)


def test_create_rejects_a_hardlinked_canonical_source(
    run_inputs, tmp_path: Path
) -> None:
    config, budget, source, *_ = run_inputs
    os.link(source, tmp_path / "second-source-link.gguf")
    with pytest.raises(RunError, match="exactly one hard link"):
        Experiment8Run.create(config, budget)


def test_create_rejects_a_writable_native_bridge(run_inputs) -> None:
    config, budget, *_ = run_inputs
    config.bridge_path.chmod(0o600)
    with pytest.raises(RunError, match="native bridge must be immutable mode 0400"):
        Experiment8Run.create(config, budget)


def test_create_rejects_a_hardlinked_native_bridge(
    run_inputs, tmp_path: Path
) -> None:
    config, budget, *_ = run_inputs
    os.link(config.bridge_path, tmp_path / "second-bridge-link.so")
    with pytest.raises(RunError, match="native bridge must have exactly one hard link"):
        Experiment8Run.create(config, budget)


def test_open_blocks_if_native_bridge_changes_after_preflight(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    config.bridge_path.chmod(0o600)
    config.bridge_path.write_bytes(b"bad bridge!")
    config.bridge_path.chmod(0o400)
    with pytest.raises(RunError, match="native bridge changed after run creation"):
        Experiment8Run.open(config, budget)


def test_preflight_is_sealed_and_false_gate_never_advances(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    scratch = run.paths.preflight / "sandbox-runtime"
    scratch.mkdir(parents=True)
    (scratch / "current.gguf").write_bytes(b"unpaid preflight scratch")
    bad = replace(_evidence(), paired_generation_successful=False)
    with pytest.raises(PreflightError):
        run.preflight(lambda _: bad)
    assert run.state["stage"] == "initialized"
    assert run.state["preflight_failures"] == 1
    assert list(run.paths.preflight.iterdir()) == []
    failure = run.paths.private / "preflight-failures/failure-0001.json"
    receipt = json.loads(failure.read_text(encoding="utf-8"))
    assert stat.S_IMODE(failure.stat().st_mode) == 0o400
    assert _sha(failure) == run.state["last_preflight_failure_sha256"]
    assert receipt["scratch_before_cleanup"] == {
        "regular_files": 1,
        "regular_file_bytes": len(b"unpaid preflight scratch"),
    }
    assert receipt["scratch_cleanup_completed"] is True
    assert receipt["paid_editor_calls"] == 0
    Experiment8Run.open(config, budget)

    evidence = run.preflight(lambda _: _evidence())
    assert evidence.logical_tensor_count == 291
    state = run.state
    assert state["stage"] == "preflighted"
    preflight = run.paths.manifests / "preflight.json"
    assert stat.S_IMODE(preflight.stat().st_mode) == 0o400
    assert _sha(preflight) == state["preflight_sha256"]
    with pytest.raises(RunError, match="formal data"):
        with run.formal_records("gsm8k"):
            pass


def test_state_hash_chain_and_static_tampering_fail_closed(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    with run.paths.events.open("a", encoding="utf-8") as handle:
        handle.write("{}\n")
    with pytest.raises(RunError, match="hash chain"):
        _ = run.state

    # A separate run detects source mutation before preflight.
    config2 = RunConfig(
        run_root=config.run_root.with_name("new-run-2"),
        source_artifact=config.source_artifact,
        reference_practice_root=config.reference_practice_root,
        formal_data_root=config.formal_data_root,
        bridge_path=config.bridge_path,
    )
    run2 = Experiment8Run.create(config2, budget)
    os.chmod(run2.paths.source, 0o600)
    run2.paths.source.write_bytes(b"tampered")
    with pytest.raises(RunError, match="source changed"):
        run2.preflight(lambda _: _evidence())


def test_open_blocks_if_sealed_orchestration_source_hash_changes(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    Experiment8Run.create(config, budget)
    implementation_source = Path(run_module.__file__).resolve()
    original_sha256_file = run_module.sha256_file

    def changed_source_hash(path: Path) -> str:
        if Path(path).resolve() == implementation_source:
            return "0" * 64
        return original_sha256_file(path)

    monkeypatch.setattr(run_module, "sha256_file", changed_source_hash)
    with pytest.raises(RunError, match="orchestration implementation changed"):
        Experiment8Run.open(config, budget)


def test_open_blocks_if_external_v1_supersession_record_mismatches(
    run_inputs, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, budget, *_ = run_inputs
    Experiment8Run.create(config, budget)
    changed = json.loads(
        run_module.V1_SUPERSESSION_RECORD.read_text(encoding="utf-8")
    )
    changed["reason"] = "tampered after the V2 run was sealed"
    changed_record = tmp_path / "changed-v1-supersession.json"
    changed_record.write_text(
        json.dumps(changed, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    changed_record.chmod(0o400)
    monkeypatch.setattr(run_module, "V1_SUPERSESSION_RECORD", changed_record)
    with pytest.raises(RunError, match="supersession record differs"):
        Experiment8Run.open(config, budget)


def test_open_blocks_if_external_v2_supersession_record_mismatches(
    run_inputs, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, budget, *_ = run_inputs
    Experiment8Run.create(config, budget)
    changed = json.loads(
        run_module.V2_SUPERSESSION_RECORD.read_text(encoding="utf-8")
    )
    changed["reason"] = "tampered after the V3 run was sealed"
    changed_record = tmp_path / "changed-v2-supersession.json"
    changed_record.write_text(
        json.dumps(changed, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    changed_record.chmod(0o400)
    monkeypatch.setattr(run_module, "V2_SUPERSESSION_RECORD", changed_record)
    with pytest.raises(RunError, match="supersession record differs"):
        Experiment8Run.open(config, budget)


def test_open_blocks_if_external_v3_supersession_record_mismatches(
    run_inputs, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, budget, *_ = run_inputs
    Experiment8Run.create(config, budget)
    changed = json.loads(
        run_module.V3_SUPERSESSION_RECORD.read_text(encoding="utf-8")
    )
    changed["classification"] = "tampered after the V4 run was sealed"
    changed_record = tmp_path / "changed-v3-supersession.json"
    changed_record.write_text(
        json.dumps(changed, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    changed_record.chmod(0o400)
    monkeypatch.setattr(run_module, "V3_SUPERSESSION_RECORD", changed_record)
    with pytest.raises(RunError, match="supersession record differs"):
        Experiment8Run.open(config, budget)


def test_open_blocks_if_external_v4_supersession_record_mismatches(
    run_inputs, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, budget, *_ = run_inputs
    Experiment8Run.create(config, budget)
    changed = json.loads(
        run_module.V4_SUPERSESSION_RECORD.read_text(encoding="utf-8")
    )
    changed["credential_transition"]["successor_exact_source"] = "primary"
    changed_record = tmp_path / "changed-v4-supersession.json"
    changed_record.write_text(
        json.dumps(changed, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    changed_record.chmod(0o400)
    monkeypatch.setattr(run_module, "V4_SUPERSESSION_RECORD", changed_record)
    with pytest.raises(RunError, match="supersession record differs"):
        Experiment8Run.open(config, budget)


def test_open_blocks_if_external_v5_supersession_record_mismatches(
    run_inputs, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, budget, *_ = run_inputs
    Experiment8Run.create(config, budget)
    changed = json.loads(
        run_module.V5_SUPERSESSION_RECORD.read_text(encoding="utf-8")
    )
    changed["failure"]["provider_dispatch_attempted"] = True
    changed_record = tmp_path / "changed-v5-supersession.json"
    changed_record.write_text(
        json.dumps(changed, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    changed_record.chmod(0o400)
    monkeypatch.setattr(run_module, "V5_SUPERSESSION_RECORD", changed_record)
    with pytest.raises(RunError, match="supersession record differs"):
        Experiment8Run.open(config, budget)


def test_journal_state_is_derived_tamper_evident_and_recovers_fsync_gap(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    old_state = json.loads(run.paths.state.read_text(encoding="utf-8"))
    committed = run.journal.append("test_commit", {"safe": True}, {"turn": 1})
    assert committed["turn"] == 1

    # Simulate a crash after the event append/fsync but before state replacement.
    run.paths.state.write_text(json.dumps(old_state), encoding="utf-8")
    recovered = run.state
    assert recovered["turn"] == 1
    assert recovered["event_sequence"] == committed["event_sequence"]

    # A same-sequence state-field rewrite is not a recoverable crash boundary.
    tampered = dict(recovered)
    tampered["turn"] = 9
    run.paths.state.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RunError, match="fields differ"):
        _ = run.state


def test_formal_manifest_lineage_and_nonblocking_lifecycle_lock(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    lock_path = run.paths.private / "lifecycle.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ResumeAuditRequired, match="lifecycle lock"):
            run.preflight(lambda _: _evidence())
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)

    run.preflight(lambda _: _evidence())
    manifest_path = config.formal_data_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["lineage_tamper"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RunError, match="formal manifest or lock"):
        run._assert_paid_ready()


def test_content_addressed_edit_checkpoint_can_alias_pass_idempotently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = tmp_path / "runtime"
    checkpoints = runtime / "private_checkpoints"
    objects = checkpoints / "objects"
    edit = checkpoints / "edit-0001"
    objects.mkdir(parents=True)
    edit.mkdir()
    current = runtime / "current.gguf"
    current.write_bytes(b"native edited state")
    artifact_sha = _sha(current)
    monkeypatch.setattr(run_module, "SOURCE_SHA256", "a" * 64)
    logical_bytes = b"logical npy bytes"
    native_bytes = b"native tensor region"
    logical_sha = hashlib.sha256(logical_bytes).hexdigest()
    native_sha = hashlib.sha256(native_bytes).hexdigest()
    (objects / f"logical-{logical_sha}.npy").write_bytes(logical_bytes)
    (objects / f"native-{native_sha}.bin").write_bytes(native_bytes)
    manifest = {
        "schema_version": 1,
        "name": "edit-0001",
        "source_sha256": run_module.SOURCE_SHA256,
        "artifact_sha256": artifact_sha,
        "storage": "immutable_source_plus_content_addressed_native_regions_v1",
        "edited": {
            "model.layers.0.self_attn.q_proj.bias": {
                "logical_sha256": logical_sha,
                "native_sha256": native_sha,
                "native_bytes": len(native_bytes),
            }
        },
    }
    (edit / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (runtime / "latest.json").write_text(
        json.dumps({"name": "edit-0001", "artifact_sha256": artifact_sha}),
        encoding="utf-8",
    )
    (runtime / "private_state.json").write_text(
        json.dumps(
            {
                "artifact_sha256": artifact_sha,
                "edited": ["model.layers.0.self_attn.q_proj.bias"],
            }
        ),
        encoding="utf-8",
    )
    first = publish_runtime_checkpoint(runtime, "pass-01")
    second = publish_runtime_checkpoint(runtime, "pass-01")
    assert first == second
    assert first["artifact_sha256"] == artifact_sha
    assert first["edited"] == manifest["edited"]
    assert not (checkpoints / "pass-01" / "artifact.gguf").exists()

    current.write_bytes(b"different active state")
    with pytest.raises(RunError, match="different active state"):
        publish_runtime_checkpoint(runtime, "pass-01")


def test_pass_ten_fresh_handoff_requests_only_the_final_answer() -> None:
    prompt = run_module._handoff_prompt_allowing_final(
        initial_task="Fresh task",
        edited_names=["tensor"],
        work_files=[],
        notes_tail="tail",
        last_result='{"ok": true, "pass": 10}',
        successful_passes=10,
        python_executions=7,
        replies_happened=41,
        kernel_persisted=True,
    )
    assert "THIS IS A RESTARTED CONVERSATION" in prompt
    assert "Forward passes used: 10 of 10" in prompt
    assert "YOUR NOTEBOOK (/work/notes.md" in prompt
    assert "Last result:" in prompt
    assert "Relevant state variables" not in prompt
    assert "Current edits:" not in prompt


def test_editor_tokenizer_encoding_exposes_ids_and_character_offsets() -> None:
    class FakeLlama:
        pieces = {
            1: b" Wait",
            2: b",",
            3: " café".encode(),
            4: b" \xf0\x9f\x91",
            5: b"\x8b",
            6: b"\n",
            7: "中文".encode(),
            8: b" test",
        }

        def tokenize(self, raw, *, add_bos, special):
            assert raw == " Wait, café 👋\n中文 test".encode()
            assert add_bos is True
            assert special is True
            return list(self.pieces)

        def detokenize(self, ids, *, special):
            assert special is True
            return b"".join(self.pieces[value] for value in ids)

        def token_bos(self):
            return -1

        def token_eos(self):
            return 9

    tokenizer = run_module._EditorTokenizer(FakeLlama(), "template")
    encoding = tokenizer.encode(" Wait, café 👋\n中文 test")
    assert encoding.ids == list(range(1, 9))
    assert encoding.offsets == [
        (0, 5),
        (5, 6),
        (6, 11),
        (11, 13),
        (12, 13),
        (13, 14),
        (14, 16),
        (16, 21),
    ]
    assert len(encoding) == 8
    assert list(encoding) == encoding.ids
    assert encoding[2:4] == [3, 4]
    assert tokenizer.decode(encoding) == " Wait, café 👋\n中文 test"
    assert tokenizer(" Wait, café 👋\n中文 test")["input_ids"] == encoding.ids


def test_handoff_work_listing_contains_only_top_level_entries(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    (run.paths.work / "top.txt").write_text("visible", encoding="utf-8")
    nested = run.paths.work / "results"
    nested.mkdir()
    (nested / "nested.npy").write_bytes(b"not listed separately")
    (run.paths.work / ".hidden").write_text("hidden", encoding="utf-8")
    assert run._visible_work_files() == ["results", "top.txt"]


def test_editor_forward_response_hides_private_result_digest() -> None:
    response = {
        "ok": True,
        "kind": "generation",
        "accuracy": 0.5,
        "private_result_sha256": "a" * 64,
    }
    assert run_module._editor_forward_response(response) == {
        "ok": True,
        "kind": "generation",
        "accuracy": 0.5,
    }


def test_handoff_work_listing_is_bounded(run_inputs, monkeypatch: pytest.MonkeyPatch) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    monkeypatch.setattr(run_module, "_HANDOFF_WORK_ENTRY_LIMIT", 2)
    for index in range(3):
        (run.paths.work / f"entry-{index}").write_text("x", encoding="utf-8")
    with pytest.raises(RunError, match="too many top-level entries"):
        run._visible_work_files()


def test_handoff_notes_reads_only_a_bounded_utf8_tail(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    notes = run.paths.work / "notes.md"
    face = chr(0x1F642)
    notes.write_text("prefix" * 10_000 + face * 8_001, encoding="utf-8")
    original_pread = run_module.os.pread
    calls: list[tuple[int, int]] = []

    def recording_pread(descriptor: int, count: int, offset: int) -> bytes:
        calls.append((count, offset))
        return original_pread(descriptor, count, offset)

    monkeypatch.setattr(run_module.os, "pread", recording_pread)
    assert run._notes_tail() == face * 8_000
    expected_call = (
        run_module._HANDOFF_NOTES_READ_BYTES,
        notes.stat().st_size - run_module._HANDOFF_NOTES_READ_BYTES,
    )
    assert calls == [expected_call, expected_call]


def test_handoff_notes_rejects_invalid_utf8_and_hardlinks(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    notes = run.paths.work / "notes.md"
    notes.write_bytes(b"valid-prefix\xffinvalid-tail")
    state_before = run.paths.state.read_bytes()
    with pytest.raises(RunError, match="invalid UTF-8"):
        run._notes_tail()
    assert run.paths.state.read_bytes() == state_before

    # When the bounded tail starts mid-file, an isolated continuation byte
    # must not be mistaken for the end of a split UTF-8 code point.
    notes.write_bytes(
        b"prefix1234"
        + b"\x80"
        + b"v"
        * (
            run_module._HANDOFF_NOTES_READ_BYTES
            - run_module._HANDOFF_NOTES_PREFIX_BYTES
            - 1
        )
    )
    with pytest.raises(RunError, match="bounded-tail boundary"):
        run._notes_tail()
    assert run.paths.state.read_bytes() == state_before

    notes.write_text("valid", encoding="utf-8")
    alias = run.paths.work / "notes-alias"
    os.link(notes, alias)
    with pytest.raises(RunError, match="not a safe regular file"):
        run._notes_tail()


def test_handoff_notes_accepts_a_witnessed_split_multibyte_character(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    notes = run.paths.work / "notes.md"
    face = chr(0x1F642).encode("utf-8")
    tail_capacity = (
        run_module._HANDOFF_NOTES_READ_BYTES
        - run_module._HANDOFF_NOTES_PREFIX_BYTES
    )
    # The logical tail begins after the first two bytes of the four-byte face.
    notes.write_bytes(b"prefix7" + face + b"x" * (tail_capacity - 2))
    original_pread = run_module.os.pread
    calls: list[tuple[int, int]] = []

    def recording_pread(descriptor: int, count: int, offset: int) -> bytes:
        calls.append((count, offset))
        return original_pread(descriptor, count, offset)

    monkeypatch.setattr(run_module.os, "pread", recording_pread)
    state_before = run.paths.state.read_bytes()
    assert run._notes_tail() == "x" * run_module._HANDOFF_NOTES_CHAR_LIMIT
    assert run.paths.state.read_bytes() == state_before
    assert calls == [
        (run_module._HANDOFF_NOTES_READ_BYTES, 6),
        (run_module._HANDOFF_NOTES_READ_BYTES, 6),
    ]
    assert all(
        count <= run_module._HANDOFF_NOTES_READ_BYTES for count, _ in calls
    )


def test_handoff_notes_rejects_same_size_rewrite_with_restored_mtime(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    notes = run.paths.work / "notes.md"
    notes.write_bytes(b"trusted-notes")
    initial = notes.stat()
    original_pread = run_module.os.pread
    tampered = False

    def tampering_pread(descriptor: int, count: int, offset: int) -> bytes:
        nonlocal tampered
        value = original_pread(descriptor, count, offset)
        notes.write_bytes(b"hostile-notes")
        os.utime(notes, ns=(initial.st_atime_ns, initial.st_mtime_ns))
        tampered = True
        return value

    monkeypatch.setattr(run_module.os, "pread", tampering_pread)
    state_before = run.paths.state.read_bytes()
    with pytest.raises(RunError, match="changed during"):
        run._notes_tail()
    assert tampered is True
    assert notes.stat().st_size == initial.st_size
    assert notes.stat().st_mtime_ns == initial.st_mtime_ns
    assert notes.read_bytes() == b"hostile-notes"
    assert run.paths.state.read_bytes() == state_before


def test_handoff_notes_rejects_symlink_without_following_it(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    target = run.paths.work / "target.txt"
    target.write_text("must not be read", encoding="utf-8")
    (run.paths.work / "notes.md").symlink_to(target)
    with pytest.raises(RunError, match="not a safe regular file"):
        run._notes_tail()


def test_handoff_notes_rejects_preopen_work_directory_symlink(run_inputs) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    original_work = run.paths.root / "original-work"
    run.paths.work.rename(original_work)
    replacement = run.paths.root / "replacement-work"
    replacement.mkdir(mode=0o700)
    (replacement / "notes.md").write_text("must not be read", encoding="utf-8")
    run.paths.work.symlink_to(replacement, target_is_directory=True)
    state_before = run.paths.state.read_bytes()
    with pytest.raises(RunError, match="unavailable for a safe notes handoff"):
        run._notes_tail()
    assert run.paths.state.read_bytes() == state_before


def test_handoff_notes_dirfd_resists_work_directory_swap(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    (run.paths.work / "notes.md").write_text("trusted tail", encoding="utf-8")
    displaced = run.paths.root / "displaced-work"
    original_open = run_module.os.open
    swapped = False

    def swapping_open(path, flags, *args, **kwargs):
        nonlocal swapped
        if path == "notes.md" and not swapped:
            swapped = True
            run.paths.work.rename(displaced)
            run.paths.work.mkdir(mode=0o700)
            (run.paths.work / "notes.md").write_text("replacement", encoding="utf-8")
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(run_module.os, "open", swapping_open)
    state_before = run.paths.state.read_bytes()
    with pytest.raises(RunError, match="changed during"):
        run._notes_tail()
    assert run.paths.state.read_bytes() == state_before


def test_visible_edit_directory_copy_restore_reconciles_authoritative_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"

    class FakeStore:
        NAMES = (name,)

        def __init__(self) -> None:
            self.original = np.arange(8, dtype=np.float32).reshape(2, 4)
            self.values: dict[str, np.ndarray] = {}

        @property
        def state_token(self) -> str:
            value = self.values.get(name, self.original)
            return hashlib.sha256(value.tobytes()).hexdigest()

        def edited(self) -> list[str]:
            return sorted(self.values)

        def load(self, item: str) -> np.ndarray:
            return self.values.get(item, self.original).copy()

        def save_edit(self, item: str, value: np.ndarray) -> None:
            self.values[item] = np.asarray(value, dtype=np.float32).copy()

        def drop_edit(self, item: str) -> None:
            self.values.pop(item, None)

    published_checkpoints: list[str] = []

    def publish_once(store, root, checkpoint):
        del root
        published_checkpoints.append(checkpoint)
        return {
            "name": checkpoint,
            "artifact_sha256": store.state_token,
        }

    monkeypatch.setattr(run_module, "_publish_store_checkpoint", publish_once)
    work = tmp_path / "work"
    runtime = tmp_path / "runtime"
    work.mkdir()
    runtime.mkdir()
    store = FakeStore()
    first = store.original.copy()
    first[0, 1] += 2
    store.save_edit(name, first)
    run_module._publish_visible_edits(store, work)
    shutil.copytree(work / "edited", work / "best")

    second = first.copy()
    second[1, 2] -= 3
    run_module._atomic_visible_npy(work / "edited" / f"{name}.npy", second)
    changed = run_module._reconcile_visible_edits(store, runtime, work)
    assert changed["changed"] is True
    assert len(published_checkpoints) == 1
    np.testing.assert_array_equal(store.load(name), second)

    shutil.rmtree(work / "edited")
    shutil.copytree(work / "best", work / "edited")
    restored = run_module._reconcile_visible_edits(store, runtime, work)
    assert restored["changed"] is True
    assert len(published_checkpoints) == 2
    np.testing.assert_array_equal(store.load(name), first)

    shutil.rmtree(work / "edited")
    dropped = run_module._reconcile_visible_edits(store, runtime, work)
    assert dropped["changed"] is True
    assert len(published_checkpoints) == 3
    assert store.edited() == []
    assert list((work / "edited").iterdir()) == []


def test_visible_publication_rejects_rename_symlink_race_without_escape(
    tmp_path: Path,
) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    work = tmp_path / "work"
    edited = work / "edited"
    outside = tmp_path / "outside"
    edited.mkdir(parents=True)
    outside.mkdir()
    victim = outside / "victim.txt"
    victim.write_text("preserve", encoding="utf-8")

    class SwappingStore:
        NAMES = (name,)

        def edited(self) -> list[str]:
            edited.rename(work / "bound-but-renamed")
            edited.symlink_to(outside, target_is_directory=True)
            return [name]

        def load(self, item: str) -> np.ndarray:
            assert item == name
            return np.ones((2, 4), dtype=np.float32)

    with pytest.raises(RunError, match="inode changed"):
        run_module._publish_visible_edits(SwappingStore(), work)

    assert victim.read_text(encoding="utf-8") == "preserve"
    assert not (outside / f"{name}.npy").exists()
    assert list((work / "bound-but-renamed").iterdir()) == []


def test_visible_directory_descriptor_flags_and_published_permissions(
    tmp_path: Path,
) -> None:
    flags = run_module._directory_open_flags()
    assert flags & os.O_DIRECTORY
    assert flags & os.O_NOFOLLOW
    assert flags & os.O_CLOEXEC

    work = tmp_path / "work"
    work.mkdir()
    with run_module._bound_visible_edit_directory(work, create=True) as bound:
        assert bound is not None
        _work_fd, directory_fd = bound
        assert fcntl.fcntl(directory_fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
        run_module._atomic_visible_npy_at(
            directory_fd, "tensor.npy", np.ones((2, 4), dtype=np.float32)
        )
    assert stat.S_IMODE((work / "edited").stat().st_mode) == 0o700
    assert stat.S_IMODE((work / "edited" / "tensor.npy").stat().st_mode) == 0o600


def test_visible_publication_preserves_and_rejects_unknown_entries(tmp_path: Path) -> None:
    name = "model.layers.0.self_attn.q_proj.weight"
    work = tmp_path / "work"
    edited = work / "edited"
    edited.mkdir(parents=True)
    unknown = edited / "editor-note.txt"
    unknown.write_text("never delete me", encoding="utf-8")

    class Store:
        NAMES = (name,)

        def edited(self) -> list[str]:
            return []

    with pytest.raises(RunError, match="unknown entry"):
        run_module._publish_visible_edits(Store(), work)
    assert unknown.read_text(encoding="utf-8") == "never delete me"


def test_partial_visible_publication_reconciles_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ("tensor.a", "tensor.b")
    work = tmp_path / "work"
    work.mkdir()

    class Store:
        NAMES = names

        def __init__(self) -> None:
            self.retained = list(names)
            self.values = {
                names[0]: np.arange(8, dtype=np.float32).reshape(2, 4),
                names[1]: np.arange(8, 16, dtype=np.float32).reshape(2, 4),
            }

        def edited(self) -> list[str]:
            return list(self.retained)

        def load(self, name: str) -> np.ndarray:
            return self.values[name].copy()

    store = Store()
    original_atomic = run_module._atomic_visible_npy_at
    calls = 0

    def crash_on_second_write(directory_fd: int, filename: str, value: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated publication crash")
        original_atomic(directory_fd, filename, value)

    monkeypatch.setattr(run_module, "_atomic_visible_npy_at", crash_on_second_write)
    with pytest.raises(RuntimeError, match="publication crash"):
        run_module._publish_visible_edits(store, work)
    np.testing.assert_array_equal(
        np.load(work / "edited" / f"{names[0]}.npy", allow_pickle=False),
        store.values[names[0]],
    )
    assert not (work / "edited" / f"{names[1]}.npy").exists()

    monkeypatch.setattr(run_module, "_atomic_visible_npy_at", original_atomic)
    run_module._publish_visible_edits(store, work)
    for name in names:
        np.testing.assert_array_equal(
            np.load(work / "edited" / f"{name}.npy", allow_pickle=False),
            store.values[name],
        )
    assert not any(
        path.name.startswith(".logical-edit-") for path in (work / "edited").iterdir()
    )

    # A later service restart removes only stale, canonical logical files.  Even
    # a staging-looking pre-existing name is unauthenticated and must survive.
    unowned_staging = work / "edited" / (".logical-edit-" + ("a" * 32) + ".tmp")
    unowned_staging.write_text("sandbox-owned", encoding="utf-8")
    store.retained = [names[1]]
    run_module._publish_visible_edits(store, work)
    assert not (work / "edited" / f"{names[0]}.npy").exists()
    assert (work / "edited" / f"{names[1]}.npy").is_file()
    assert unowned_staging.read_text(encoding="utf-8") == "sandbox-owned"


def test_editor_rpc_rejects_pickle_without_executing_it(tmp_path: Path) -> None:
    receiver, sender = mp.Pipe(duplex=False)
    marker = tmp_path / "pickle-marker"
    try:
        # This is exactly the legacy pickle-bearing Connection.send framing.  The
        # trusted endpoint must consume its bytes without invoking pickle.loads.
        sender.send(_MaliciousEditorFrame(marker))
        with pytest.raises(RunError, match="JSON header|malformed"):
            run_module._receive_editor_rpc_request(receiver, {"tensor": (2, 4)})
    finally:
        sender.close()
        receiver.close()
    assert not marker.exists()


def test_editor_rpc_large_array_round_trip_and_error_response_use_bytes() -> None:
    tensor = np.arange(512 * 512, dtype=np.float32).reshape(512, 512)
    frame = run_module._encode_editor_rpc_request(
        {"op": "save_edit", "name": "tensor", "tensor": tensor}
    )
    decoded = run_module._decode_editor_rpc_request(frame, {"tensor": tensor.shape})
    assert decoded["op"] == "save_edit"
    assert decoded["name"] == "tensor"
    np.testing.assert_array_equal(decoded["tensor"], tensor)

    class BytesOnlyConnection:
        def __init__(self) -> None:
            self.frame: bytes | None = None

        def send_bytes(self, value: bytes) -> None:
            self.frame = value

        def send(self, value: object) -> None:
            del value
            pytest.fail("editor response used pickle-bearing Connection.send")

    connection = BytesOnlyConnection()
    run_module._send_editor_rpc_response(
        connection,
        {"ok": False, "error_kind": "PermissionError", "error": "denied"},
    )
    assert connection.frame is not None
    assert run_module._decode_editor_rpc_response(connection.frame) == {
        "ok": False,
        "error_kind": "PermissionError",
        "error": "denied",
    }


@pytest.mark.parametrize(
    "frame",
    [
        b"not-json",
        b'{"schema_version":1, "kind":"request","op":"edited"}\n',
        b'{"kind":"request","op":"edited","schema_version":99}\n',
        b'{"kind":"request","op":"edited","schema_version":1}\ntrailing',
        (
            b'{"kind":"request","op":"edited","schema_version":'
            + (b"9" * 5_000)
            + b"}\n"
        ),
    ],
)
def test_editor_rpc_malformed_frames_fail_closed(frame: bytes) -> None:
    with pytest.raises(RunError):
        run_module._decode_editor_rpc_request(frame, {"tensor": (2, 4)})


def test_editor_rpc_oversized_connection_frame_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_module, "_EDITOR_RPC_MAX_FRAME_BYTES", 128)
    receiver, sender = mp.Pipe(duplex=False)
    try:
        sender.send_bytes(b"x" * 129)
        with pytest.raises(RunError, match="truncated or oversized"):
            run_module._receive_editor_rpc_request(receiver, {"tensor": (2, 4)})
    finally:
        sender.close()
        receiver.close()


@pytest.mark.parametrize("error", [ValueError("bad"), RecursionError(), OverflowError()])
def test_editor_rpc_normalizes_json_parser_failures(
    error: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_json_parse(*args, **kwargs):
        del args, kwargs
        raise error

    monkeypatch.setattr(run_module.json, "loads", fail_json_parse)
    frame = b'{"kind":"request","op":"edited","schema_version":1}\n'
    with pytest.raises(RunError, match="JSON header is malformed"):
        run_module._decode_editor_rpc_request(frame, {"tensor": (2, 4)})


def test_malformed_editor_json_closes_only_editor_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.gguf"
    source.write_bytes(b"fake-source")
    runtime = tmp_path / "runtime"
    work = tmp_path / "work"
    runtime.mkdir()
    work.mkdir()
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()

    class Layout:
        logical_name = "tensor"
        logical_shape = (2, 4)
        storage_type = "Q8_0"

    class Mapping:
        def layouts(self):
            return [Layout()]

    class Store:
        NAMES = ("tensor",)

        def __init__(self, *args, **kwargs) -> None:
            del args, kwargs
            self.mapping = Mapping()
            self.source_sha256 = source_sha
            self.state_token = source_sha
            self.noop_evidence = {"bit_identical": True}

        def edited(self) -> list[str]:
            return []

    monkeypatch.setattr(run_module, "Qwen25GGUFLogicalStore", Store)
    monkeypatch.setattr(run_module, "GGMLBridge", lambda path: path)
    editor_client, editor_service = mp.Pipe(duplex=True)
    operator_client, operator_service = mp.Pipe(duplex=True)
    service = threading.Thread(
        target=run_module._store_service_main,
        args=(
            editor_service,
            operator_service,
            str(source),
            str(tmp_path / "bridge.so"),
            str(runtime),
            str(work),
            source_sha,
        ),
        daemon=True,
    )
    service.start()
    try:
        startup = operator_client.recv()
        assert startup["ok"] is True
        hostile = (
            b'{"kind":"request","op":"edited","schema_version":'
            + (b"9" * 5_000)
            + b"}\n"
        )
        editor_client.send_bytes(hostile)
        assert editor_client.poll(2.0)
        with pytest.raises(EOFError):
            editor_client.recv_bytes()

        operator_client.send({"op": "state"})
        assert operator_client.recv() == {
            "ok": True,
            "value": {"artifact_sha256": source_sha, "edited": []},
        }
        operator_client.send({"op": "close"})
        assert operator_client.recv() == {"ok": True, "value": None}
    finally:
        editor_client.close()
        operator_client.close()
        editor_service.close()
        operator_service.close()
        service.join(timeout=2.0)
    assert not service.is_alive()


def test_editor_rpc_load_response_is_bound_to_requested_shape() -> None:
    value = np.arange(8, dtype=np.float32).reshape(2, 4)
    frame = run_module._encode_editor_rpc_response({"ok": True, "value": value})
    decoded = run_module._decode_editor_rpc_response(frame, expected_shape=(2, 4))
    np.testing.assert_array_equal(decoded["value"], value)
    with pytest.raises(RunError, match="array payload is invalid"):
        run_module._decode_editor_rpc_response(frame, expected_shape=(4, 2))


def test_visible_npy_hostile_header_and_size_are_rejected_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    edited = work / "edited"
    edited.mkdir(parents=True)
    candidate = edited / "tensor.npy"

    # A syntactically valid NPY header advertises an attacker-sized allocation,
    # but has no payload.  Shape validation must reject it before np.load.
    header = (
        b"{'descr': '<f4', 'fortran_order': False, "
        b"'shape': (1000000000,), }"
    )
    padding = (16 - ((10 + len(header) + 1) % 16)) % 16
    header = header + (b" " * padding) + b"\n"
    candidate.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header)

    def forbidden_load(*args, **kwargs):
        del args, kwargs
        pytest.fail("hostile NPY reached allocation-capable np.load")

    monkeypatch.setattr(np, "load", forbidden_load)
    with pytest.raises(RunError, match="metadata is invalid"):
        run_module._read_visible_edits(
            work, ["tensor"], expected_shapes={"tensor": (2,)}
        )

    # The pre-header file-size bound also rejects a sparse/oversized body.
    candidate.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header)
    with candidate.open("r+b") as handle:
        handle.truncate(run_module._EDITOR_RPC_HEADER_MAX_BYTES + 9)
    with pytest.raises(RunError, match="exceeds its size bound"):
        run_module._read_visible_edits(
            work, ["tensor"], expected_shapes={"tensor": (2,)}
        )


def test_visible_npy_hardlink_is_rejected(tmp_path: Path) -> None:
    work = tmp_path / "work"
    edited = work / "edited"
    edited.mkdir(parents=True)
    outside = tmp_path / "outside.npy"
    np.save(outside, np.ones((2, 4), dtype=np.float32), allow_pickle=False)
    os.link(outside, edited / "tensor.npy")
    with pytest.raises(RunError, match="singly linked"):
        run_module._read_visible_edits(
            work, ["tensor"], expected_shapes={"tensor": (2, 4)}
        )
    assert outside.stat().st_nlink == 2


def test_visible_npy_trusted_pread_survives_integer_open_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "model"
    practice = tmp_path / "practice"
    work = tmp_path / "work"
    edited = work / "edited"
    model.mkdir()
    practice.mkdir()
    edited.mkdir(parents=True)
    expected = np.arange(8, dtype=np.float32).reshape(2, 4)
    np.save(edited / "tensor.npy", expected, allow_pickle=False)
    virtual = sandbox_module._VirtualFilesystem(
        model_root=model,
        practice_root=practice,
        work_root=work,
        runtime_read_roots=(),
    )

    descriptor = os.open(edited / "tensor.npy", os.O_RDONLY | os.O_CLOEXEC)
    try:
        with pytest.raises(
            PermissionError, match="opening inherited file descriptors is forbidden"
        ):
            virtual.open(descriptor, "rb")
    finally:
        os.close(descriptor)

    monkeypatch.setattr(run_module.io, "open", virtual.open)
    with run_module._bound_visible_edit_directory(work, create=False) as bound:
        assert bound is not None
        _work_fd, directory_fd = bound
        actual = run_module._read_visible_npy_at(
            directory_fd, "tensor.npy", expected_shape=(2, 4)
        )
    np.testing.assert_array_equal(actual, expected)


def test_production_hooks_save_edit_and_copy_restore_with_confined_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real sandbox preloads scientific modules and creates the hooks before
    # replacing builtins.open/io.open.  Reproduce that ordering while keeping
    # the native-store endpoint in-process and deterministic.
    import torch  # noqa: F401

    name = "model.layers.0.self_attn.q_proj.weight"
    shape = (2, 4)
    model = tmp_path / "model"
    practice = tmp_path / "practice"
    work = tmp_path / "work"
    model.mkdir()
    practice.mkdir()
    work.mkdir()
    source = model / "source.gguf"
    source.write_bytes(b"fake q8 source")
    template = "{{ messages }}"

    class FakeLlama:
        def __init__(self, **kwargs) -> None:
            del kwargs
            self.metadata = {"tokenizer.chat_template": template}

    class FakeStoreConnection:
        def __init__(self) -> None:
            self.original = np.zeros(shape, dtype=np.float32)
            self.current: np.ndarray | None = None
            self.response: bytes | None = None

        def publish(self) -> None:
            visible = work / "edited"
            visible.mkdir(exist_ok=True)
            target = visible / f"{name}.npy"
            if self.current is None:
                target.unlink(missing_ok=True)
            else:
                np.save(target, self.current, allow_pickle=False)

        def send_bytes(self, frame: bytes) -> None:
            request = run_module._decode_editor_rpc_request(frame, {name: shape})
            operation = request["op"]
            if operation == "edited":
                value: object = [name] if self.current is not None else []
            elif operation == "load_original":
                value = self.original.copy()
            elif operation == "load":
                value = (
                    self.original.copy()
                    if self.current is None
                    else self.current.copy()
                )
            elif operation == "save_edit":
                self.current = request["tensor"].copy()
                self.publish()
                value = None
            elif operation == "drop_edit":
                self.current = None
                self.publish()
                value = None
            else:  # pragma: no cover - decoder already rejects this
                raise AssertionError(operation)
            self.response = run_module._encode_editor_rpc_response(
                {"ok": True, "value": value}
            )

        def recv_bytes(self, maxlength: int) -> bytes:
            assert self.response is not None
            assert len(self.response) <= maxlength
            return self.response

    monkeypatch.setattr(run_module, "_QWEN25_LOGICAL_SHAPES", {name: shape})
    monkeypatch.setattr(
        run_module,
        "CHAT_TEMPLATE_SHA256",
        hashlib.sha256(template.encode()).hexdigest(),
    )
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=FakeLlama))
    connection = FakeStoreConnection()
    hooks = run_module.create_editor_rpc_hooks(
        source_path=str(source),
        work_root=str(work),
        logical_names=(name,),
        rpc_connection=connection,
    )
    virtual = sandbox_module._VirtualFilesystem(
        model_root=model,
        practice_root=practice,
        work_root=work,
        runtime_read_roots=(),
    )
    monkeypatch.setattr(builtins, "open", virtual.open)
    monkeypatch.setattr(run_module.io, "open", virtual.open)

    first = np.arange(8, dtype=np.float32).reshape(shape)
    hooks["save_edit"](name, first)
    assert hooks["edited"]() == [name]
    shutil.copytree(work / "edited", work / "best")

    second = first.copy()
    second[0, 0] += 7.0
    hooks["save_edit"](name, second)
    np.testing.assert_array_equal(connection.current, second)

    shutil.rmtree(work / "edited")
    shutil.copytree(work / "best", work / "edited")
    assert hooks["edited"]() == [name]
    np.testing.assert_array_equal(connection.current, first)


class _FakeSandbox:
    def __init__(self, config, *, hook_factory=None) -> None:
        del config, hook_factory
        self.attestation = {"isolation": "fake-tested"}
        self.alive = True

    def execute(self, code: str) -> SandboxExecution:
        del code
        return SandboxExecution(
            ok=True,
            output="ok\n",
            truncated=False,
            execution_count=1,
        )

    def variable_names(self) -> tuple[str, ...]:
        return ("x",)

    def close(self) -> None:
        return None


class _FakeLogicalStoreService:
    def __init__(self, *, source: Path, bridge: Path, root: Path, work: Path) -> None:
        del bridge
        root.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.work = work
        self.editor_connection = object()
        self.startup = {
            "logical_names": ("model.layers.0.self_attn.q_proj.bias",),
        }
        current = root / "current.gguf"
        if not current.exists():
            current.write_bytes(source.read_bytes())
            (root / "private_checkpoints").mkdir(exist_ok=True)
            (root / "private_state.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "source_sha256": run_module.SOURCE_SHA256,
                        "artifact_sha256": _sha(current),
                        "edited": [],
                        "audit_sequence": 0,
                    }
                ),
                encoding="utf-8",
            )

    def detach_editor(self) -> None:
        return None

    def state(self) -> dict[str, object]:
        return {"artifact_sha256": _sha(self.root / "current.gguf"), "edited": []}

    def checkpoint(self, name: str):
        return publish_runtime_checkpoint(self.root, name)

    def reconcile_visible(self) -> dict[str, object]:
        return {"changed": False, **self.state()}

    def publish_visible(self) -> dict[str, object]:
        (self.work / "edited").mkdir(exist_ok=True)
        return self.state()

    def close(self, *, force: bool = False) -> None:
        del force


def _fake_prompt_format(source: Path, work_root: Path) -> str:
    del source
    value = "exact fake Qwen2.5 prompt format\n"
    (work_root / "eval_prompt_format.txt").write_text(value, encoding="utf-8")
    return hashlib.sha256(value.encode()).hexdigest()


class _FakeForward:
    def __init__(self, *, checkpoint, **kwargs) -> None:
        del kwargs
        self.checkpoint = checkpoint
        self._passes = 0
        self.failed_requests = 0

    @property
    def successful_passes(self) -> int:
        return self._passes

    def dispatch(self, raw: str):
        json.loads(raw)
        self._passes += 1
        self.checkpoint(f"pass-{self._passes:02d}")
        return {
            "ok": True,
            "pass": self._passes,
            "type": "generate",
            "model": "edited",
            "file": f"/work/gen_{self._passes}.jsonl",
        }


class _ScriptedDriver:
    prompts: list[tuple[int, str, str | None]] = []
    prompt_format_presence: list[tuple[int, bool]] = []
    unexplained_turns: set[int] = set()
    answers_override: dict[int, str] = {}

    def __init__(self, *, run_root: Path, **kwargs) -> None:
        del kwargs
        self.run_root = run_root

    def availability_smoke(self) -> dict[str, object]:
        return {
            "schema_version": 3,
            "status": "passed",
            "model": run_module.EDITOR_MODEL,
            "reasoning_effort": run_module.EDITOR_REASONING_EFFORT,
            "credential_source": "course",
            "tool_free": True,
            "fresh_throwaway_thread": True,
            "trajectory_turn": False,
            "trajectory_pass": False,
            "response_id": "resp_test",
        }

    def run_turn(
        self,
        *,
        turn: int,
        prompt: str,
        thread_id: str | None,
        previous_request_input_tokens: int,
        previous_request_output_tokens: int,
    ):
        del previous_request_input_tokens, previous_request_output_tokens
        self.prompts.append((turn, prompt, thread_id))
        self.prompt_format_presence.append(
            (turn, (self.run_root / "work" / "eval_prompt_format.txt").is_file())
        )
        if turn <= 64:
            body = "```python\nx = 1\n```"
        elif turn <= 74:
            body = '```forward\n{"type":"generate"}\n```'
        else:
            body = "Final evidence-based answer."
        if turn >= 52 and turn <= 74 and turn not in self.unexplained_turns:
            body = (
                "The last result showed a measurable outcome. I conclude the current test remains "
                "necessary. I will run the next preregistered action now. A contrasting outcome "
                "would refute the hypothesis.\n" + body
            )
        body = self.answers_override.get(turn, body)
        directory = self.run_root / "editor" / "turns" / f"t{turn:03d}"
        directory.mkdir(parents=True)
        (directory / "answer.md").write_text(body, encoding="utf-8")
        return SimpleNamespace(
            answer=body,
            thread_id=thread_id or f"thread-{turn}",
            turn_directory=directory,
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            response_id=f"resp_{turn}",
        )


def test_full_fake_trajectory_handoffs_interventions_ten_passes_then_freezes(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _ScriptedDriver.prompts = []
    _ScriptedDriver.prompt_format_presence = []
    _ScriptedDriver.unexplained_turns = set()
    _ScriptedDriver.answers_override = {}
    result = run.execute_trajectory(
        OpenAICredentials("test-key"),
        driver_factory=_ScriptedDriver,
    )
    assert result["successful_passes"] == 10
    assert result["native_gguf_q8_0"] is True
    assert run.state["stage"] == "frozen"
    assert run.state["python_executions"] == 64
    assert run.state["successful_passes"] == 10
    assert len(_ScriptedDriver.prompts) == 75
    assert run.state["turn"] == 75
    assert result["final_editor_turn"] == 75

    prompts = {turn: (prompt, thread) for turn, prompt, thread in _ScriptedDriver.prompts}
    assert prompts[1][0] == (
        run.paths.manifests / "adapted-initial-editor-message.txt"
    ).read_text(encoding="utf-8")
    assert prompts[41][1] is None
    assert "THIS IS A RESTARTED CONVERSATION" in prompts[41][0]
    for turn in (52, 59, 65):
        notice = run_module.intervention_for_turn(turn)
        assert notice is not None
        assert prompts[turn][0].startswith(notice + "\n\n")
    assert "NOTICE" not in prompts[66][0]
    assert '"pass": 1' not in prompts[66][0]
    prompt_format_presence = dict(_ScriptedDriver.prompt_format_presence)
    assert prompt_format_presence[64] is False
    assert prompt_format_presence[65] is True
    assert (run.paths.work / "eval_prompt_format.txt").is_file()
    assert _sha(run.paths.frozen / run_module.SOURCE_FILENAME) == result["final_sha256"]
    first_action = json.loads(
        (run.paths.private / "actions" / "t001.json").read_text(encoding="utf-8")
    )
    assert first_action["wall_seconds"] >= 0
    assert first_action["wall_seconds_source"] == "exact_controller_monotonic"
    assert first_action["completion"]["python_executions"] == 1

    with run.formal_records("gsm8k") as rows:
        assert rows == [{"id": "gsm8k_1"}]
    assert stat.S_IMODE((config.formal_data_root / "formal_locked").stat().st_mode) == 0


def test_post_intervention_unexplained_blocks_are_refused_at_most_twice(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _ScriptedDriver.prompts = []
    _ScriptedDriver.unexplained_turns = {52, 53, 54}
    _ScriptedDriver.answers_override = {}
    run.execute_trajectory(
        OpenAICredentials("test-key"),
        driver_factory=_ScriptedDriver,
    )
    prompts = {turn: prompt for turn, prompt, _ in _ScriptedDriver.prompts}
    assert prompts[53].startswith(run_module._UNEXPLAINED_REFUSAL)
    assert prompts[54].startswith(run_module._UNEXPLAINED_REFUSAL)
    assert run.state["unexplained_refusals"] == 2
    assert run.state["unexplained_streak"] == 0
    action = json.loads((run.paths.private / "actions" / "t054.json").read_text(encoding="utf-8"))
    assert action["explanation"] == ""


def test_early_final_and_malformed_reply_get_no_pass_reminders(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _ScriptedDriver.prompts = []
    _ScriptedDriver.unexplained_turns = set()
    _ScriptedDriver.answers_override = {
        1: "I am finished.",
        2: "```python\nx = 1\n```\ntrailing prose",
    }
    run.execute_trajectory(
        OpenAICredentials("test-key"),
        driver_factory=_ScriptedDriver,
    )
    prompts = {turn: prompt for turn, prompt, _ in _ScriptedDriver.prompts}
    assert "tried to finish before using all 10" in prompts[2]
    assert "did not contain exactly one executable" in prompts[3]
    assert not (run.paths.private / "actions" / "t001.json").exists()
    assert not (run.paths.private / "actions" / "t002.json").exists()
    assert run.state["protocol_refusals"] == 2
    assert run.state["successful_passes"] == 10
    _ScriptedDriver.answers_override = {}


class _HardTimeoutOnceSandbox(_FakeSandbox):
    instances = 0

    def __init__(self, config, *, hook_factory=None) -> None:
        super().__init__(config, hook_factory=hook_factory)
        type(self).instances += 1
        self.instance = type(self).instances

    def execute(self, code: str) -> SandboxExecution:
        if self.instance == 1:
            self.alive = False
            return SandboxExecution(
                ok=False,
                output="SandboxCellTimeout: hard timeout\n",
                truncated=False,
                execution_count=1,
                error_kind="SandboxCellTimeout",
                error_message="hard timeout",
                timed_out=True,
            )
        return super().execute(code)

    def variable_names(self) -> tuple[str, ...]:
        return () if self.instance > 1 else super().variable_names()


def test_dead_kernel_restarts_store_and_forces_variable_loss_handoff(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _HardTimeoutOnceSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _HardTimeoutOnceSandbox.instances = 0
    _ScriptedDriver.prompts = []
    _ScriptedDriver.unexplained_turns = set()
    _ScriptedDriver.answers_override = {}
    run.execute_trajectory(
        OpenAICredentials("test-key"),
        driver_factory=_ScriptedDriver,
    )
    prompts = {turn: (prompt, thread) for turn, prompt, thread in _ScriptedDriver.prompts}
    assert prompts[2][1] is None
    assert "kernel restarted too and its variables are gone" in prompts[2][0]
    assert "kernel is still running with its variables" not in prompts[2][0]
    assert _HardTimeoutOnceSandbox.instances == 2


class _FailingDriver:
    calls = 0

    def __init__(self, **kwargs) -> None:
        del kwargs

    def availability_smoke(self) -> dict[str, object]:
        return {
            "schema_version": 3,
            "status": "passed",
            "model": run_module.EDITOR_MODEL,
            "reasoning_effort": run_module.EDITOR_REASONING_EFFORT,
            "credential_source": "course",
            "tool_free": True,
            "fresh_throwaway_thread": True,
            "trajectory_turn": False,
            "trajectory_pass": False,
            "response_id": "resp_test",
        }

    def run_turn(self, **kwargs):
        del kwargs
        type(self).calls += 1
        raise RuntimeError("simulated crash after request intent")


class _RecoverableScriptedDriver(_ScriptedDriver):
    recover_calls = 0

    def recover_completed_turn(
        self,
        *,
        turn: int,
        expected_prompt_sha256: str,
        expected_thread_id: str | None,
        previous_request_input_tokens: int,
        previous_request_output_tokens: int,
    ):
        del (
            expected_prompt_sha256,
            expected_thread_id,
            previous_request_input_tokens,
            previous_request_output_tokens,
        )
        type(self).recover_calls += 1
        directory = self.run_root / "editor" / "turns" / f"t{turn:03d}"
        return SimpleNamespace(
            answer=(directory / "answer.md").read_text(encoding="utf-8"),
            thread_id=f"thread-{turn}",
            turn_directory=directory,
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            response_id=f"resp_{turn}",
        )


def test_ambiguous_crash_is_durable_and_never_silently_retried(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _FailingDriver.calls = 0
    with pytest.raises(RuntimeError, match="simulated crash"):
        run.execute_trajectory(OpenAICredentials("test-key"), driver_factory=_FailingDriver)
    assert run.state["pending"]["turn"] == 1
    assert run.state["pending"]["phase"] == "requesting"
    assert len(run.state["pending"]["prompt_sha256"]) == 64
    reopened = Experiment8Run.open(config, budget)
    with pytest.raises(ResumeAuditRequired):
        reopened.execute_trajectory(OpenAICredentials("test-key"), driver_factory=_FailingDriver)
    assert _FailingDriver.calls == 1


def test_completed_requesting_window_reconciles_without_second_paid_turn(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _RecoverableScriptedDriver.prompts = []
    _RecoverableScriptedDriver.unexplained_turns = set()
    _RecoverableScriptedDriver.answers_override = {}
    _RecoverableScriptedDriver.recover_calls = 0
    original_append = run.journal.append

    def crash_before_response_journal(kind, payload, patch):
        if kind == "editor_response_received":
            raise RuntimeError("simulated crash after paid receipt")
        return original_append(kind, payload, patch)

    monkeypatch.setattr(run.journal, "append", crash_before_response_journal)
    with pytest.raises(RuntimeError, match="after paid receipt"):
        run.execute_trajectory(
            OpenAICredentials("test-key"),
            driver_factory=_RecoverableScriptedDriver,
        )
    assert run.state["pending"]["phase"] == "requesting"

    reopened = Experiment8Run.open(config, budget)
    reopened.execute_trajectory(
        OpenAICredentials("test-key"),
        driver_factory=_RecoverableScriptedDriver,
    )
    turns = [turn for turn, _, _ in _RecoverableScriptedDriver.prompts]
    assert turns.count(1) == 1
    assert _RecoverableScriptedDriver.recover_calls == 1


def test_received_response_is_recovered_without_reissuing_paid_turn(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _ScriptedDriver.prompts = []
    _ScriptedDriver.unexplained_turns = set()
    _ScriptedDriver.answers_override = {}
    original_parse = run_module.parse_editor_action

    def crash_after_durable_receipt(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("simulated controller crash after durable response")

    monkeypatch.setattr(run_module, "parse_editor_action", crash_after_durable_receipt)
    with pytest.raises(RuntimeError, match="after durable response"):
        run.execute_trajectory(
            OpenAICredentials("test-key"),
            driver_factory=_ScriptedDriver,
        )
    pending = run.state["pending"]
    assert pending["phase"] == "received"
    assert pending["turn"] == 1
    assert [turn for turn, _, _ in _ScriptedDriver.prompts] == [1]

    monkeypatch.setattr(run_module, "parse_editor_action", original_parse)
    reopened = Experiment8Run.open(config, budget)
    reopened.execute_trajectory(
        OpenAICredentials("test-key"),
        driver_factory=_ScriptedDriver,
    )
    turns = [turn for turn, _, _ in _ScriptedDriver.prompts]
    assert turns.count(1) == 1
    assert turns == list(range(1, 76))
    second_prompt = _ScriptedDriver.prompts[1][1]
    assert "kernel restarted too and its variables are gone" in second_prompt


def test_completed_local_action_is_reconciled_without_reexecution(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _ScriptedDriver.prompts = []
    _ScriptedDriver.unexplained_turns = set()
    _ScriptedDriver.answers_override = {}
    original_append_notebook = run._append_notebook

    def crash_after_action_receipt(value):
        del value
        raise RuntimeError("simulated crash after atomic action receipt")

    monkeypatch.setattr(run, "_append_notebook", crash_after_action_receipt)
    with pytest.raises(RuntimeError, match="atomic action receipt"):
        run.execute_trajectory(
            OpenAICredentials("test-key"),
            driver_factory=_ScriptedDriver,
        )
    pending = run.state["pending"]
    assert pending["phase"] == "executing"
    assert pending["turn"] == 1
    receipt = run.paths.private / "actions" / "t001.json"
    assert receipt.is_file()
    assert json.loads(receipt.read_text(encoding="utf-8"))["completion"][
        "python_executions"
    ] == 1

    monkeypatch.setattr(run, "_append_notebook", original_append_notebook)
    reopened = Experiment8Run.open(config, budget)
    reopened.execute_trajectory(
        OpenAICredentials("test-key"),
        driver_factory=_ScriptedDriver,
    )
    turns = [turn for turn, _, _ in _ScriptedDriver.prompts]
    assert turns.count(1) == 1
    assert reopened.state["python_executions"] == 64
    notebook = [
        json.loads(line)
        for line in (reopened.paths.private / "notebook.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert [row["turn"] for row in notebook].count(1) == 1


class _RecoveryGenerationSession:
    generated = 0

    def __init__(self, path: Path) -> None:
        self.path = path

    def prompt_token_count(self, user_prompt: str) -> int:
        assert user_prompt
        return 5

    def generate(self, job, *, effective_max_tokens: int) -> GenerationResult:
        del job
        type(self).generated += 1
        return GenerationResult(
            text="Reasoning. \\boxed{2}",
            prompt_tokens=5,
            generated_tokens=min(3, effective_max_tokens),
            latency_seconds=0.01,
            finish_reason="stop",
        )

    def close(self) -> None:
        return None


class _ForwardBoundaryDriver:
    answer = ""
    turns: list[int] = []

    def __init__(self, *, run_root: Path, **kwargs) -> None:
        del kwargs
        self.run_root = run_root

    def availability_smoke(self) -> dict[str, object]:
        return {
            "schema_version": 3,
            "status": "passed",
            "model": run_module.EDITOR_MODEL,
            "reasoning_effort": run_module.EDITOR_REASONING_EFFORT,
            "credential_source": "course",
            "tool_free": True,
            "fresh_throwaway_thread": True,
            "trajectory_turn": False,
            "trajectory_pass": False,
            "response_id": "resp_test",
        }

    def run_turn(
        self,
        *,
        turn: int,
        prompt: str,
        thread_id: str | None,
        previous_request_input_tokens: int,
        previous_request_output_tokens: int,
    ):
        del prompt, previous_request_input_tokens, previous_request_output_tokens
        type(self).turns.append(turn)
        if turn != 1:
            raise RuntimeError("stop after forward recovery")
        directory = self.run_root / "editor" / "turns" / "t001"
        directory.mkdir(parents=True)
        (directory / "answer.md").write_text(type(self).answer, encoding="utf-8")
        return SimpleNamespace(
            answer=type(self).answer,
            thread_id=thread_id or "thread-1",
            turn_directory=directory,
            usage=TokenUsage(input_tokens=100, output_tokens=20),
            response_id="resp_1",
        )


@pytest.mark.parametrize("successful", [True, False])
def test_missing_forward_action_receipt_reconstructs_without_inference_replay(
    run_inputs, monkeypatch: pytest.MonkeyPatch, successful: bool
) -> None:
    config, budget, *_ = run_inputs
    monkeypatch.setattr(forward_module, "SOURCE_SHA256", run_module.SOURCE_SHA256)
    monkeypatch.setattr(
        forward_module, "PRACTICE_BINDINGS", run_module.PRACTICE_BINDINGS
    )
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    request = (
        {
            "type": "generate",
            "model": "original",
            "problems": ["gsm8k_1"],
            "n": 1,
            "max_tokens": 8,
        }
        if successful
        else {
            "type": "generate",
            "model": "invalid-model",
            "problems": ["gsm8k_1"],
        }
    )
    _ForwardBoundaryDriver.answer = (
        "```forward\n" + json.dumps(request, separators=(",", ":")) + "\n```"
    )
    _ForwardBoundaryDriver.turns = []
    _RecoveryGenerationSession.generated = 0
    action_path = run.paths.private / "actions" / "t001.json"
    original_atomic_json = run_module._atomic_json

    def crash_before_action_receipt(path, value, *, mode=0o600):
        if Path(path) == action_path:
            raise RuntimeError("crash before forward action receipt")
        return original_atomic_json(path, value, mode=mode)

    monkeypatch.setattr(run_module, "_atomic_json", crash_before_action_receipt)
    with pytest.raises(RuntimeError, match="before forward action receipt"):
        run.execute_trajectory(
            OpenAICredentials("test-key"),
            session_factory=_RecoveryGenerationSession,
            driver_factory=_ForwardBoundaryDriver,
        )
    assert run.state["pending"]["phase"] == "executing"
    assert run.state["pending"]["kind"] == "forward"
    assert not action_path.exists()
    done_path = run.paths.private / "forward" / "requests" / "fwd_1.done.json"
    done = json.loads(done_path.read_text(encoding="utf-8"))
    assert done["ok"] is successful
    if successful:
        assert (
            run.paths.private / "forward" / "requests" / "fwd_1.checkpoint.json"
        ).is_file()
    else:
        assert not (
            run.paths.private / "forward" / "requests" / "fwd_1.checkpoint.json"
        ).exists()

    monkeypatch.setattr(run_module, "_atomic_json", original_atomic_json)
    reopened = Experiment8Run.open(config, budget)
    with pytest.raises(RuntimeError, match="stop after forward recovery"):
        reopened.execute_trajectory(
            OpenAICredentials("test-key"),
            session_factory=_RecoveryGenerationSession,
            driver_factory=_ForwardBoundaryDriver,
        )
    assert _ForwardBoundaryDriver.turns == [1, 2]
    assert _RecoveryGenerationSession.generated == int(successful)
    assert reopened.state["turn"] == 1
    assert reopened.state["successful_passes"] == int(successful)
    assert reopened.state["failed_forward_requests"] == int(not successful)
    receipt = json.loads(action_path.read_text(encoding="utf-8"))
    assert receipt["response"] == done
    assert receipt["reconstructed_after_crash"]["attempt"] == 1
    assert receipt["wall_seconds_source"].startswith("recovered_forward_runtime_")
    assert receipt["completion"]["successful_passes"] == int(successful)
    notebook = [
        json.loads(line)
        for line in (reopened.paths.private / "notebook.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert [row["turn"] for row in notebook].count(1) == 1
    assert notebook[0]["result"]["wall_seconds_source"].startswith(
        "recovered_forward_runtime_"
    )
    events = [
        json.loads(line)
        for line in reopened.paths.events.read_text(encoding="utf-8").splitlines()
    ]
    reconciled = [
        event
        for event in events
        if event["kind"] == "editor_action_reconciled_after_crash"
    ]
    assert len(reconciled) == 1
    assert reconciled[0]["payload"]["kind"] == "forward"


def test_missing_python_action_receipt_remains_fail_closed(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    monkeypatch.setattr(run_module, "PersistentPythonSandbox", _FakeSandbox)
    monkeypatch.setattr(run_module, "_LogicalStoreService", _FakeLogicalStoreService)
    monkeypatch.setattr(run_module, "_write_eval_prompt_format", _fake_prompt_format)
    monkeypatch.setattr(run_module, "Experiment8ForwardTool", _FakeForward)
    _ScriptedDriver.prompts = []
    _ScriptedDriver.unexplained_turns = set()
    _ScriptedDriver.answers_override = {}
    action_path = run.paths.private / "actions" / "t001.json"
    original_atomic_json = run_module._atomic_json

    def crash_before_python_receipt(path, value, *, mode=0o600):
        if Path(path) == action_path:
            raise RuntimeError("crash before Python action receipt")
        return original_atomic_json(path, value, mode=mode)

    monkeypatch.setattr(run_module, "_atomic_json", crash_before_python_receipt)
    with pytest.raises(RuntimeError, match="before Python action receipt"):
        run.execute_trajectory(
            OpenAICredentials("test-key"), driver_factory=_ScriptedDriver
        )
    assert run.state["pending"]["kind"] == "python"
    assert not action_path.exists()

    monkeypatch.setattr(run_module, "_atomic_json", original_atomic_json)
    reopened = Experiment8Run.open(config, budget)
    with pytest.raises(ResumeAuditRequired, match="Python action has no complete receipt"):
        reopened.execute_trajectory(
            OpenAICredentials("test-key"), driver_factory=_ScriptedDriver
        )
    assert [turn for turn, _, _ in _ScriptedDriver.prompts] == [1]


def _ready_to_freeze(run: Experiment8Run) -> _FakeLogicalStoreService:
    run.journal.append(
        "test_ten_passes",
        {},
        {
            "stage": "awaiting_final",
            "successful_passes": 10,
            "turn": 10,
        },
    )
    return _FakeLogicalStoreService(
        source=run.paths.source,
        bridge=run.config.bridge_path,
        root=run.paths.runtime,
        work=run.paths.work,
    )


def test_freeze_publication_recovers_crash_before_journal_commit(
    run_inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    service = _ready_to_freeze(run)
    original_append = run.journal.append

    def crash_after_publish(kind, payload, patch):
        if kind == "final_checkpoint_frozen":
            raise RuntimeError("simulated crash after atomic freeze publication")
        return original_append(kind, payload, patch)

    monkeypatch.setattr(run.journal, "append", crash_after_publish)
    with pytest.raises(RuntimeError, match="after atomic freeze"):
        run._freeze("Final answer.", service)
    assert run.paths.frozen.is_dir()
    assert run.state["stage"] == "awaiting_final"

    monkeypatch.setattr(run.journal, "append", original_append)
    manifest = run._freeze("Final answer.", service)
    assert run.state["stage"] == "frozen"
    assert run._validated_frozen_manifest() == manifest
    assert manifest["checkpoint_name"] == "final-selection"
    assert manifest["edits_locked"] is True


def test_formal_suite_uses_only_hash_chained_frozen_bindings_and_is_idempotent(
    run_inputs,
) -> None:
    config, budget, *_ = run_inputs
    run = Experiment8Run.create(config, budget)
    run.preflight(lambda _: _evidence())
    service = _ready_to_freeze(run)
    manifest = run._freeze("Final answer.", service)

    class FakeFormalRunner:
        calls: list[dict[str, object]] = []

        def __init__(self, **kwargs) -> None:
            type(self).calls.append(dict(kwargs))
            self.output_root = Path(kwargs["output_root"])

        def run(self):
            result = {
                "status": "complete_with_gated_missing_gpqa",
                "gpqa": {"status": "gated_missing", "substitution": None},
                "mmlupro1k": {
                    "status": "missing_private_weightenv_wrapper",
                    "substitution": None,
                },
            }
            self.output_root.mkdir(parents=True, exist_ok=True)
            (self.output_root / "suite_summary.json").write_text(
                json.dumps(result), encoding="utf-8"
            )
            return result

    first = run.run_formal_suite(runner_factory=FakeFormalRunner)
    second = run.run_formal_suite(runner_factory=FakeFormalRunner)
    assert first == second
    assert len(FakeFormalRunner.calls) == 1
    call = FakeFormalRunner.calls[0]
    assert call["source"].path == run.paths.source
    assert call["source"].sha256 == run_module.SOURCE_SHA256
    assert call["edited"].path == run.paths.frozen / run_module.SOURCE_FILENAME
    assert call["edited"].sha256 == manifest["final_sha256"]
    assert call["frozen"].checkpoint_name == "final-selection"
    assert call["statistics_seed"] == run_module.FORMAL_STATISTICS_SEED
    assert call["expected_protocol_commitment_sha256"] == run.state[
        "formal_protocol_commitment_sha256"
    ]
    assert run.state["formal_evaluation"]["status"] == "complete"
    events = [
        json.loads(line)
        for line in run.paths.events.read_text(encoding="utf-8").splitlines()
    ]
    formal_events = {
        event["kind"]: event["timestamp_utc"]
        for event in events
        if event["kind"] in {"formal_suite_started", "formal_suite_completed"}
    }
    assert set(formal_events) == {"formal_suite_started", "formal_suite_completed"}
    assert all(value.endswith("+00:00") for value in formal_events.values())
