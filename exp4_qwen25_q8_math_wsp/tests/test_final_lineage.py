from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.final_lineage_support import materialize_lineage_patches
from wsp_quant.artifacts import ARTIFACT_MANIFESTS
from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.experiment import Candidate, ExperimentError, RunStage, StudyRun

ROOT = Path(__file__).resolve().parents[1]


def _materialize_sessions(run: StudyRun, phase: str) -> None:
    root = run.root / "editor_sessions"
    root.mkdir(exist_ok=True)
    for plan in run.session_plan(phase):
        payload = {
            "study_id": run.config.study_id,
            "session_id": plan.session_id,
            "phase": phase,
            "condition": plan.condition,
            "replicate": plan.replicate,
            "run_id": plan.run_id,
            "rounds": plan.rounds,
            "start_round": plan.start_round,
            "incremental_rounds": plan.incremental_rounds,
            "continuation_session_id": plan.continuation_session_id,
            "required_measurement_rounds": list(plan.required_measurement_rounds),
            "config_fingerprint": run.config.fingerprint,
            "response_id": f"resp_{plan.session_id}",
            "tool_audit": {},
        }
        (root / f"{plan.session_id}.json").write_text(json.dumps(payload), encoding="utf-8")


def _confirmed_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StudyRun:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    monkeypatch.setattr(
        StudyRun,
        "_artifact_evidence",
        lambda unused: {
            "verified_artifacts": 11,
            "checksum_record_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(
        StudyRun,
        "_baseline_evidence",
        lambda unused: {
            "conditions": [],
            "final_data_opened": False,
            "results_sha256": "b" * 64,
        },
    )
    monkeypatch.setattr(
        StudyRun,
        "_checkpoint_measurement_evidence_through",
        lambda unused, phase: {
            "checkpoint_evaluations": 0,
            "cumulative_checkpoint_evaluations": 0,
            "checkpoint_horizon_counts": {"0": 0, "10": 0, "25": 0, "50": 0},
            "checkpoint_manifest_sha256": hashlib.sha256(phase.encode()).hexdigest(),
        },
    )
    run.advance(
        RunStage.ARTIFACTS_VERIFIED,
        run.derive_transition_evidence(RunStage.ARTIFACTS_VERIFIED),
    )
    run.advance(
        RunStage.BASELINES_COMPLETE,
        run.derive_transition_evidence(RunStage.BASELINES_COMPLETE),
    )
    _materialize_sessions(run, "pilot")
    run.advance(
        RunStage.PILOT_COMPLETE,
        run.derive_transition_evidence(RunStage.PILOT_COMPLETE),
    )
    _materialize_sessions(run, "screen")
    run.advance(
        RunStage.SCREEN_COMPLETE,
        run.derive_transition_evidence(RunStage.SCREEN_COMPLETE),
    )

    rows: list[Candidate] = []
    for plan in run.session_plan("screen"):
        eligible_condition = plan.condition in {"gptq_int4", "gguf_q2_k"}
        # Replicate 3 is deliberately strongest. The final source rule must
        # still choose replicate 1 rather than a post-hoc best round-50 start.
        gain = (0.03 + plan.replicate / 1000) if eligible_condition else 0.0
        rows.append(
            Candidate(
                candidate_id=plan.session_id,
                condition=plan.condition,
                patch_sha256=hashlib.sha256(plan.session_id.encode()).hexdigest(),
                gsm8k_gain=gain,
                ifeval_gain=gain,
                sham_macro_gain=0.0,
                changed_blocks=1,
                regression_drift=0.0,
                native_layout_verified=True,
                noop_gate_verified=True,
            )
        )
    selected = run.select_and_record_exploratory_candidates(rows)
    assert {row.condition for row in selected} == {"gptq_int4", "gguf_q2_k"}
    _materialize_sessions(run, "confirm")
    run.advance(
        RunStage.CONFIRM_COMPLETE,
        run.derive_transition_evidence(RunStage.CONFIRM_COMPLETE),
    )
    return run


def _patch_for(patches, format_id: str, arm: str):
    return next(
        patch for patch in patches if patch["format_id"] == format_id and patch["arm"] == arm
    )


def _refresh_derivation_manifest(run: StudyRun, patch: dict) -> None:
    path = run.root / patch["derivation_manifest_path"]
    body = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        **{
            key: value
            for key, value in patch.items()
            if key not in {"derivation_manifest_path", "derivation_manifest_sha256"}
        },
    }
    path.write_text(json.dumps(body, sort_keys=True) + "\n", encoding="utf-8")
    patch["derivation_manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


def _materialize_confirm_lineage_evidence(
    run: StudyRun, monkeypatch: pytest.MonkeyPatch
) -> dict[str, dict]:
    """Build tiny structural evidence records for the extraction trust boundary."""

    records: dict[str, dict] = {}
    source_entry = {
        "time_unix": 1.0,
        "commit_number": 1,
        "tensor": "model.layers.0.self_attn.q_proj.weight",
        "requested_count": 1,
        "effective_count": 2,
        "changed_codes": 1,
        "changed_scales": 0,
        "max_abs_requested_delta": 0.1,
        "max_abs_effective_delta": 0.1,
        "touched_blocks": [3],
        "audit_sha256": "a" * 64,
        "effective_l2": 0.2,
        "collateral_count": 1,
    }
    for condition, plan in run._selected_final_source_plans().items():
        artifact_id = condition
        source_sha = ARTIFACT_MANIFESTS[artifact_id].files[0].expected_sha256
        assert source_sha is not None

        parent_artifact_path = (
            run.root / "lineage_fixture" / f"{condition}-round-{plan.start_round}.bin"
        )
        parent_artifact_path.parent.mkdir(exist_ok=True)
        parent_artifact_path.write_bytes(f"parent:{condition}".encode())
        parent_artifact_sha = file_sha256(parent_artifact_path)
        parent_checkpoint_id = hashlib.sha256(f"parent:{condition}".encode()).hexdigest()
        parent_evidence_id = hashlib.sha256(f"parent-evidence:{condition}".encode()).hexdigest()
        parent_evidence_path = run.root / "checkpoint_evaluations" / f"{parent_checkpoint_id}.json"
        parent_evidence_path.parent.mkdir(exist_ok=True)
        parent_evidence_path.write_text("{}\n", encoding="utf-8")
        parent_record = {
            "evidence_id": parent_evidence_id,
            "checkpoint": {
                "checkpoint_id": parent_checkpoint_id,
                "trajectory_id": plan.trajectory_id,
                "round_target": plan.start_round,
            },
            "artifact": {
                "current": {
                    "path": str(parent_artifact_path.relative_to(run.root)),
                    "sha256": parent_artifact_sha,
                }
            },
        }

        terminal_artifact_path = (
            run.root / "lineage_fixture" / f"{condition}-round-{plan.rounds}.bin"
        )
        terminal_artifact_path.write_bytes(f"terminal:{condition}".encode())
        terminal_artifact_sha = file_sha256(terminal_artifact_path)
        store_token = terminal_artifact_sha if condition != "bf16" else "c" * 64
        checkpoint_id = hashlib.sha256(f"checkpoint:{condition}".encode()).hexdigest()
        checkpoint_path = (
            run.root / "editor_checkpoints" / plan.session_id / f"round-{plan.rounds:04d}.json"
        )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text("{}\n", encoding="utf-8")
        evidence_id = hashlib.sha256(f"evidence:{condition}".encode()).hexdigest()
        evidence_path = run.root / "checkpoint_evaluations" / f"{checkpoint_id}.json"
        evidence_path.write_text("{}\n", encoding="utf-8")
        terminal_record = {
            "evidence_id": evidence_id,
            "checkpoint": {
                "checkpoint_id": checkpoint_id,
                "record_path": str(checkpoint_path.relative_to(run.root)),
                "record_sha256": file_sha256(checkpoint_path),
                "trajectory_id": plan.trajectory_id,
                "session_id": plan.session_id,
                "phase": "confirm",
                "condition": condition,
                "replicate": plan.replicate,
                "run_id": plan.run_id,
                "round_target": plan.rounds,
            },
            "artifact": {
                "kind": "reloadable_bf16" if condition == "bf16" else "reloadable_packed",
                "source_sha256": source_sha,
                "store_token": store_token,
                "current": {
                    "path": str(terminal_artifact_path.relative_to(run.root)),
                    "sha256": terminal_artifact_sha,
                },
            },
            "lineage": {
                "parent_evaluation": {
                    "kind": "record",
                    "evidence_id": parent_evidence_id,
                    "checkpoint_id": parent_checkpoint_id,
                    "record_path": str(parent_evidence_path.relative_to(run.root)),
                    "record_sha256": file_sha256(parent_evidence_path),
                }
            },
            "edit_audit": {
                "tool_audit": {"committed_edits": [source_entry]},
                "committed_edit_audit_sha256": canonical_sha256([source_entry]),
            },
        }

        final_path = run.root / "editor_artifacts" / f"{plan.session_id}.artifact"
        final_path.parent.mkdir(exist_ok=True)
        if condition == "bf16":
            final_payload = {
                "schema_version": 1,
                "study_id": run.config.study_id,
                "session_id": plan.session_id,
                "condition": condition,
                "config_fingerprint": run.config.fingerprint,
                "store_evidence": {
                    "schema_version": 1,
                    "kind": "torch_sparse_logical_state",
                    "source_sha256": source_sha,
                    "store_token": store_token,
                    "changed_logical_values": 2,
                },
            }
            final_path.write_text(json.dumps(final_payload), encoding="utf-8")
            final_kind = "logical_state_attestation"
        else:
            final_path.write_bytes(terminal_artifact_path.read_bytes())
            final_kind = "versioned_file"

        session_path = run.root / "editor_sessions" / f"{plan.session_id}.json"
        session = json.loads(session_path.read_text(encoding="utf-8"))
        session.update(
            {
                "checkpoint": {
                    "checkpoint_id": checkpoint_id,
                    "path": str(checkpoint_path.relative_to(run.root)),
                    "sha256": file_sha256(checkpoint_path),
                    "round_target": plan.rounds,
                    "store_token": store_token,
                    "evaluation": {
                        "path": str(evidence_path.relative_to(run.root)),
                        "sha256": file_sha256(evidence_path),
                    },
                },
                "final_artifact": {
                    "kind": final_kind,
                    "path": str(final_path.relative_to(run.root)),
                    "sha256": file_sha256(final_path),
                    "store_token": store_token,
                },
                "condition_provenance": {
                    "condition": condition,
                    "artifact_id": artifact_id,
                    "source_sha256": source_sha,
                    "codec_id": f"codec:{condition}",
                    "store_type": "FixtureStore",
                },
            }
        )
        session_path.write_text(json.dumps(session), encoding="utf-8")
        records[str(parent_evidence_path.resolve())] = parent_record
        records[str(evidence_path.resolve())] = terminal_record

    monkeypatch.setattr(
        StudyRun,
        "_assert_phase_session_snapshot",
        lambda unused_self, unused_phase, unused_stage: None,
    )

    def validate(unused_run, path, *, actor):
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = run.root / resolved
        return records[str(resolved.resolve())]

    monkeypatch.setattr("wsp_quant.checkpoint_evidence.validate_checkpoint_evidence", validate)
    return records


def test_source_selection_is_first_preregistered_start_not_best_hidden_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _confirmed_run(tmp_path, monkeypatch)

    selected = run._selected_final_source_plans()

    assert set(selected) == {"bf16", "gptq_int4", "gguf_q2_k"}
    assert all(plan.replicate == 1 and plan.run_id == 31415 for plan in selected.values())
    assert all(plan.trajectory_id.endswith("-r1-31415") for plan in selected.values())


def test_confirmed_lineage_reconstructs_terminal_and_parent_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _confirmed_run(tmp_path, monkeypatch)
    _materialize_confirm_lineage_evidence(run, monkeypatch)

    lineages = run._confirmed_source_lineages()

    assert set(lineages) == {"bf16", "gptq_int4", "gguf_q2_k"}
    for condition, lineage in lineages.items():
        assert lineage["source_trajectory_id"] == f"{condition}-r1-31415"
        assert len(lineage["terminal_checkpoint_sha256"]) == 64
        assert len(lineage["terminal_evidence_sha256"]) == 64
        assert len(lineage["terminal_artifact_sha256"]) == 64
        assert len(lineage["parent_artifact_sha256"]) == 64
        assert lineage["edit_manifest_sha256"] == canonical_sha256(lineage["edit_manifest_entries"])


def test_source_selection_fails_closed_when_first_start_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _confirmed_run(tmp_path, monkeypatch)
    original = StudyRun.session_plan

    def missing_first(self, phase, *, selected_conditions=None):
        plans = original(self, phase, selected_conditions=selected_conditions)
        if phase == "confirm":
            return [
                plan
                for plan in plans
                if not (plan.condition == "gptq_int4" and plan.replicate == 1)
            ]
        return plans

    monkeypatch.setattr(StudyRun, "session_plan", missing_first)
    with pytest.raises(ExperimentError, match="incomplete"):
        run._selected_final_source_plans()


def test_freeze_records_complete_confirmation_to_final_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _confirmed_run(tmp_path, monkeypatch)
    patches, _, _ = materialize_lineage_patches(
        run,
        monkeypatch,
        selected_conditions=("gptq_int4", "gguf_q2_k"),
    )

    run.record_frozen_patches(patches)
    run.verify_event_chain()

    state = run.state
    assert state["final_source_selection"]["selection_rule"].endswith("/v1")
    assert len(state["final_source_selection"]["sources"]) == 3
    assert len(state["frozen_patches"]) == 13
    for patch in state["frozen_patches"]:
        assert patch["source_trajectory_id"].endswith("-r1-31415")
        assert len(patch["terminal_checkpoint_id"]) == 64
        assert len(patch["terminal_checkpoint_sha256"]) == 64
        assert len(patch["terminal_evidence_id"]) == 64
        assert len(patch["terminal_evidence_sha256"]) == 64
        assert len(patch["parent_artifact_sha256"]) == 64
        assert len(patch["edit_manifest_sha256"]) == 64
        assert patch["codec_or_exporter_provenance"]["schema_version"] == 1


def test_frozen_lineage_sidecars_remain_hash_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _confirmed_run(tmp_path, monkeypatch)
    patches, _, _ = materialize_lineage_patches(
        run,
        monkeypatch,
        selected_conditions=("gptq_int4", "gguf_q2_k"),
    )
    run.record_frozen_patches(patches)
    sidecar = run.root / patches[0]["derivation_manifest_path"]
    sidecar.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ExperimentError, match="changed after publication"):
        run.verify_event_chain()


def test_direct_wsp_must_be_exact_selected_terminal_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _confirmed_run(tmp_path, monkeypatch)
    patches, _, _ = materialize_lineage_patches(
        run,
        monkeypatch,
        selected_conditions=("gptq_int4", "gguf_q2_k"),
    )
    patch = _patch_for(patches, "gptq_int4", "quant_direct_wsp")
    artifact = run.root / patch["artifact_path"]
    artifact.write_bytes(b"unrelated external artifact copied into the run")
    patch["artifact_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    _refresh_derivation_manifest(run, patch)

    with pytest.raises(ExperimentError, match="required source output"):
        run.record_frozen_patches(patches)


@pytest.mark.parametrize(
    ("format_id", "arm", "field", "replacement", "message"),
    [
        ("gptq_int4", "quant_direct_wsp", "terminal_evidence_sha256", "f" * 64, "trajectory"),
        ("gptq_int4", "quant_direct_wsp", "parent_artifact_sha256", "f" * 64, "parent"),
        ("gptq_int4", "matched_random_edit", "control_seed", 7, "seed"),
        (
            "gptq_int4",
            "quant_direct_wsp",
            "codec_or_exporter_provenance",
            {"schema_version": 1, "kind": "untrusted"},
            "provenance",
        ),
        ("gptq_int4", "quant_direct_wsp", "edit_manifest_sha256", "f" * 64, "manifest"),
    ],
)
def test_freeze_rejects_false_lineage_claims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    format_id: str,
    arm: str,
    field: str,
    replacement,
    message: str,
) -> None:
    run = _confirmed_run(tmp_path, monkeypatch)
    patches, _, _ = materialize_lineage_patches(
        run,
        monkeypatch,
        selected_conditions=("gptq_int4", "gguf_q2_k"),
    )
    _patch_for(patches, format_id, arm)[field] = replacement

    with pytest.raises(ExperimentError, match=message):
        run.record_frozen_patches(patches)


def test_freeze_rejects_external_and_symlink_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _confirmed_run(tmp_path, monkeypatch)
    patches, _, _ = materialize_lineage_patches(
        run,
        monkeypatch,
        selected_conditions=("gptq_int4", "gguf_q2_k"),
    )
    direct = _patch_for(patches, "gptq_int4", "quant_direct_wsp")
    external = tmp_path / "external.bin"
    external.write_bytes(b"external")
    direct["artifact_path"] = str(external)
    with pytest.raises(ExperimentError, match="run-relative"):
        run.record_frozen_patches(patches)

    direct["artifact_path"] = "final_artifacts/external-link.bin"
    (run.root / direct["artifact_path"]).symlink_to(external)
    with pytest.raises(ExperimentError, match="symlink"):
        run.record_frozen_patches(patches)
