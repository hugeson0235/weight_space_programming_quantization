from __future__ import annotations

import dataclasses
import hashlib
import json
import stat
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import pytest

import wsp_quant.checkpoint_evidence as checkpoint_evidence
from wsp_quant.artifacts import ARTIFACT_MANIFESTS
from wsp_quant.cli import main
from wsp_quant.config import canonical_json, canonical_sha256, file_sha256
from wsp_quant.datasets import Example, fingerprint_examples, write_jsonl_atomic
from wsp_quant.experiment import Candidate, ExperimentError, RunStage, StudyRun

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ScreenCase:
    run: StudyRun
    evidence_paths: dict[str, Path]
    patch_paths: dict[str, Path]
    task_ids: dict[str, list[str]]
    checkpoint_evidence: dict[str, dict[str, Any]]

    def payload(self, session_id: str) -> dict[str, Any]:
        return json.loads(self.evidence_paths[session_id].read_text(encoding="utf-8"))

    def write_payload(self, session_id: str, payload: dict[str, Any]) -> None:
        self.evidence_paths[session_id].write_text(
            json.dumps(payload, sort_keys=True), encoding="utf-8"
        )


def _commit(number: int, tensor: str, blocks: list[int]) -> dict[str, Any]:
    return {
        "time_unix": float(number),
        "commit_number": number,
        "tensor": tensor,
        "requested_count": len(blocks),
        "effective_count": len(blocks),
        "changed_codes": len(blocks),
        "changed_scales": 0,
        "max_abs_requested_delta": 0.01,
        "max_abs_effective_delta": 0.01,
        "touched_blocks": blocks,
        "audit_sha256": hashlib.sha256(f"{tensor}:{blocks}".encode()).hexdigest(),
        "effective_l2": 0.01,
        "collateral_count": 0,
    }


def _tool_audit(condition: str, replicate: int) -> dict[str, Any]:
    active_blocks = 1 if condition == "gptq_int4" else 2 if condition == "gguf_q2_k" else 1
    tensor = f"model.layers.{replicate}.{condition}.weight"
    committed_edits = [
        _commit(1, tensor, list(range(active_blocks))),
        _commit(2, tensor, [99]),
        {"time_unix": 3.0, "action": "restore_last_commit"},
    ]
    return {
        "probe_rounds": 1,
        "probe_sequences": 2,
        "analysis_calls": 1,
        "commits": 2,
        "effective_logical_edits_conservative": active_blocks + 1,
        "unique_logical_weights": active_blocks + 1,
        "audit_sha256": canonical_sha256(committed_edits),
        "committed_edits": committed_edits,
    }


def _score_rows(
    item_ids: list[str],
    *,
    candidate_gain: int,
    sham_gain: int,
    negative_flips: int,
) -> list[dict[str, Any]]:
    positive_flips = candidate_gain + negative_flips
    assert negative_flips + positive_flips + sham_gain <= len(item_ids)
    return [
        {
            "item_id": item_id,
            "baseline": index < negative_flips,
            "candidate": negative_flips <= index < negative_flips + positive_flips,
            "sham": (
                index < negative_flips
                or negative_flips + positive_flips
                <= index
                < negative_flips + positive_flips + sham_gain
            ),
        }
        for index, item_id in enumerate(item_ids)
    ]


def _fake_checkpoint_evidence(
    session_id: str,
    condition: str,
    replicate: int,
    run_id: int,
    task_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    def task_record(task: str, score_key: str) -> dict[str, Any]:
        return {
            "items": [
                {
                    "item_id": row["item_id"],
                    "score": (
                        bool(row[score_key])
                        if task == "gsm8k"
                        else {"prompt_strict": bool(row[score_key])}
                    ),
                }
                for row in task_rows[task]
            ]
        }

    baseline_tasks = {task: task_record(task, "baseline") for task in ("gsm8k", "ifeval_synthetic")}
    candidate_tasks = {
        task: task_record(task, "candidate") for task in ("gsm8k", "ifeval_synthetic")
    }
    deltas: dict[str, float] = {}
    regressions: dict[str, float] = {}
    for task in ("gsm8k", "ifeval_synthetic"):
        rows = task_rows[task]
        deltas[task] = sum(float(row["candidate"]) - float(row["baseline"]) for row in rows) / len(
            rows
        )
        regressions[task] = sum(
            float(row["baseline"] and not row["candidate"]) for row in rows
        ) / len(rows)
    deltas["macro"] = (deltas["gsm8k"] + deltas["ifeval_synthetic"]) / 2
    regressions["macro"] = (regressions["gsm8k"] + regressions["ifeval_synthetic"]) / 2
    trajectory_id = f"{condition}-r{replicate}-{run_id}"
    round_zero_id = hashlib.sha256(f"round-zero:{session_id}".encode()).hexdigest()
    terminal_id = hashlib.sha256(f"terminal:{session_id}".encode()).hexdigest()
    return {
        "terminal_record": {
            "evidence_id": terminal_id,
            "checkpoint": {
                "session_id": session_id,
                "condition": condition,
                "replicate": replicate,
                "run_id": run_id,
                "trajectory_id": trajectory_id,
                "round_target": 25,
            },
            "tasks": candidate_tasks,
            "comparisons": {
                "delta_from_round_zero": deltas,
                "one_sided_regression_from_round_zero": regressions,
            },
        },
        "terminal_sha256": terminal_id,
        "round_zero_record": {
            "evidence_id": round_zero_id,
            "checkpoint": {
                "session_id": session_id,
                "condition": condition,
                "replicate": replicate,
                "run_id": run_id,
                "trajectory_id": trajectory_id,
                "round_target": 0,
            },
            "tasks": baseline_tasks,
        },
        "round_zero_sha256": round_zero_id,
    }


def _write_hidden_data(run: StudyRun) -> tuple[dict[str, str], dict[str, list[str]]]:
    data_root = run.root / "data"
    development = data_root / "development"
    task_examples = {
        "gsm8k_hidden": [
            Example(f"gsm-hidden-{index:04d}", f"GSM prompt {index}", str(index))
            for index in range(512)
        ],
        "ifeval_synthetic_hidden": [
            Example(
                f"ifeval-hidden-{index:04d}",
                f"IFEval prompt {index}",
                metadata={"constraints": []},
            )
            for index in range(512)
        ],
    }
    filenames = {
        "gsm8k_hidden": "gsm8k-hidden.jsonl",
        "ifeval_synthetic_hidden": "ifeval-synthetic-hidden.jsonl",
    }
    files: dict[str, Any] = {}
    fingerprints: dict[str, str] = {}
    task_ids: dict[str, list[str]] = {}
    for name, examples in task_examples.items():
        path = development / filenames[name]
        write_jsonl_atomic(path, examples)
        fingerprint = fingerprint_examples(name, "hidden", examples)
        files[name] = {
            "path": str(path.relative_to(data_root)),
            **dataclasses.asdict(fingerprint),
        }
        fingerprints[name] = fingerprint.sha256
        task_ids["gsm8k" if name == "gsm8k_hidden" else "ifeval_synthetic"] = [
            item.example_id for item in examples
        ]

    manifest = {
        "schema_version": 1,
        "seed": run.config.seed,
        "sources": {
            "gsm8k": {
                "repo_id": run.config.raw["data"]["gsm8k"]["repo_id"],
                "revision": run.config.raw["data"]["gsm8k"]["revision"],
            },
            "ifeval": {
                "repo_id": run.config.raw["data"]["ifeval_final"]["repo_id"],
                "revision": run.config.raw["data"]["ifeval_final"]["revision"],
            },
        },
        "files": files,
    }
    manifest_path = data_root / "dataset-manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")

    # The screen selector only consumes the two development records, but it must
    # reach them through the immutable manifest registration in run state.
    state = dict(run.state)
    dataset_record = {
        "path": str(manifest_path.relative_to(run.root)),
        "sha256": file_sha256(manifest_path),
        "fingerprints": {"gsm8k": "1" * 64, "ifeval": "2" * 64},
    }
    state["dataset_manifest"] = dataset_record
    state["stage"] = RunStage.SCREEN_COMPLETE.value
    (run.root / StudyRun.STATE_FILE).write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
    run._append_event("dataset_manifest_registered", dataset_record)
    for source, target in (
        (RunStage.PREREGISTERED, RunStage.ARTIFACTS_VERIFIED),
        (RunStage.ARTIFACTS_VERIFIED, RunStage.BASELINES_COMPLETE),
        (RunStage.BASELINES_COMPLETE, RunStage.PILOT_COMPLETE),
    ):
        run._append_event(
            "stage_advanced",
            {
                "from": source.value,
                "to": target.value,
                "evidence": run.seal_evidence({"fixture_stage": target.value}),
            },
        )
    return fingerprints, task_ids


def _make_screen_case(tmp_path: Path, *, snapshot_sessions: bool = True) -> ScreenCase:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    run._checkpoint_measurement_evidence_through = MethodType(  # type: ignore[method-assign]
        lambda self, phase: {
            "checkpoint_evaluations": 0,
            "cumulative_checkpoint_evaluations": 0,
            "checkpoint_horizon_counts": {"0": 0, "10": 0, "25": 0, "50": 0},
            "checkpoint_manifest_sha256": hashlib.sha256(phase.encode()).hexdigest(),
        },
        run,
    )
    dataset_fingerprints, task_ids = _write_hidden_data(run)
    session_root = run.root / "editor_sessions"
    evidence_root = run.root / "screen_evaluations"
    patch_root = run.root / "screen_patches"
    session_root.mkdir()
    evidence_root.mkdir()
    patch_root.mkdir()
    evidence_paths: dict[str, Path] = {}
    patch_paths: dict[str, Path] = {}
    checkpoint_evidence: dict[str, dict[str, Any]] = {}

    for plan in run.session_plan("screen"):
        audit = _tool_audit(plan.condition, plan.replicate)
        patch_path = patch_root / f"{plan.session_id}.patch"
        if plan.condition == "bf16":
            store_token = hashlib.sha256(f"store:{plan.session_id}".encode()).hexdigest()
            attestation = {
                "schema_version": 1,
                "study_id": run.config.study_id,
                "session_id": plan.session_id,
                "condition": "bf16",
                "config_fingerprint": run.config.fingerprint,
                "store_evidence": {
                    "schema_version": 1,
                    "kind": "torch_sparse_logical_state",
                    "source_sha256": ARTIFACT_MANIFESTS["bf16"].files[0].expected_sha256,
                    "store_token": store_token,
                    "changed_logical_values": 0,
                },
            }
            patch_path.write_text(json.dumps(attestation, sort_keys=True), encoding="utf-8")
            artifact_kind = "logical_state_attestation"
        else:
            patch_path.write_bytes(f"patch:{plan.session_id}".encode())
            artifact_kind = "versioned_file"
        patch_sha256 = file_sha256(patch_path)
        if plan.condition != "bf16":
            store_token = patch_sha256
        patch_paths[plan.session_id] = patch_path
        session_payload = {
            "schema_version": 1,
            "study_id": run.config.study_id,
            "session_id": plan.session_id,
            "phase": "screen",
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
            "tool_audit": audit,
            "final_artifact": {
                "kind": artifact_kind,
                "path": str(patch_path.relative_to(run.root)),
                "sha256": patch_sha256,
                "store_token": store_token,
            },
        }
        session_path = session_root / f"{plan.session_id}.json"
        session_path.write_text(json.dumps(session_payload, sort_keys=True), encoding="utf-8")

        if plan.condition == "gptq_int4":
            gsm_successes, ifeval_successes, sham_successes = 18, 14, 2
            negative_flips = 102
        elif plan.condition == "gguf_q2_k":
            gsm_successes = ifeval_successes = 16
            sham_successes = 2
            negative_flips = 51
        else:
            gsm_successes = ifeval_successes = 4
            sham_successes = 0
            negative_flips = 0

        task_rows = {
            "gsm8k": _score_rows(
                task_ids["gsm8k"],
                candidate_gain=gsm_successes,
                sham_gain=sham_successes,
                negative_flips=negative_flips,
            ),
            "ifeval_synthetic": _score_rows(
                task_ids["ifeval_synthetic"],
                candidate_gain=ifeval_successes,
                sham_gain=sham_successes,
                negative_flips=negative_flips,
            ),
        }
        checkpoint_evidence[plan.session_id] = _fake_checkpoint_evidence(
            plan.session_id,
            plan.condition,
            plan.replicate,
            plan.run_id,
            task_rows,
        )

        binding = {
            "session_id": plan.session_id,
            "condition": plan.condition,
            "config_fingerprint": run.config.fingerprint,
            "editor_session_sha256": file_sha256(session_path),
            "dataset_fingerprints": dict(dataset_fingerprints),
        }
        evaluation = {
            "schema_version": 2,
            "study_id": run.config.study_id,
            "phase": "screen",
            "session_id": plan.session_id,
            "condition": plan.condition,
            "replicate": plan.replicate,
            "run_id": plan.run_id,
            "config_fingerprint": run.config.fingerprint,
            "editor_session_sha256": file_sha256(session_path),
            "dataset_fingerprints": dict(dataset_fingerprints),
            "patch": {
                "path": str(patch_path.relative_to(run.root)),
                "sha256": patch_sha256,
                **binding,
            },
            "gates": {
                "native_layout_verified": True,
                "noop_gate_verified": True,
            },
            "tasks": task_rows,
        }
        evidence_path = evidence_root / f"{plan.session_id}.json"
        evidence_path.write_text(json.dumps(evaluation, sort_keys=True), encoding="utf-8")
        evidence_paths[plan.session_id] = evidence_path

    def screen_checkpoint_evidence(
        _self: StudyRun,
        _session: dict[str, Any],
        plan: Any,
        *,
        final_store_token: str,
    ) -> dict[str, Any]:
        assert len(final_store_token) == 64
        return checkpoint_evidence[plan.session_id]

    run._screen_checkpoint_evidence = MethodType(  # type: ignore[method-assign]
        screen_checkpoint_evidence,
        run,
    )
    case = ScreenCase(run, evidence_paths, patch_paths, task_ids, checkpoint_evidence)
    if snapshot_sessions:
        _snapshot_screen_sessions(case)
    return case


def _snapshot_screen_sessions(case: ScreenCase) -> None:
    case.run._append_event(
        "stage_advanced",
        {
            "from": RunStage.PILOT_COMPLETE.value,
            "to": RunStage.SCREEN_COMPLETE.value,
            "evidence": case.run.seal_evidence(case.run._editor_phase_evidence("screen")),
        },
    )


@pytest.fixture
def screen_case(tmp_path: Path) -> ScreenCase:
    return _make_screen_case(tmp_path)


def _first_session(case: ScreenCase, condition: str = "gptq_int4") -> str:
    return next(
        plan.session_id for plan in case.run.session_plan("screen") if plan.condition == condition
    )


def test_confirmatory_selection_recomputes_paired_metrics_and_audit_blocks(
    screen_case: ScreenCase,
) -> None:
    rows = screen_case.run.candidates_from_screen_evidence()
    gptq_row = next(
        row for row in rows if row.candidate_id == _first_session(screen_case, "gptq_int4")
    )
    assert gptq_row.gsm8k_gain == pytest.approx(18 / 512)
    assert gptq_row.ifeval_gain == pytest.approx(14 / 512)
    assert gptq_row.sham_macro_gain == pytest.approx(2 / 512)
    assert gptq_row.regression_drift == pytest.approx(102 / 512)
    # The second commit touched block 99 and was restored. Only the active first
    # commit can contribute to the derived changed-block count.
    assert gptq_row.changed_blocks == 1

    selected = screen_case.run.select_and_record_candidates(count=2)
    assert [row.condition for row in selected] == ["gptq_int4", "gguf_q2_k"]
    assert selected[0].gsm8k_gain == pytest.approx(18 / 512)
    assert selected[0].ifeval_gain == pytest.approx(14 / 512)
    assert selected[0].sham_macro_gain == pytest.approx(2 / 512)


def test_selection_publishes_complete_owner_only_hash_bound_accounting(
    screen_case: ScreenCase,
) -> None:
    selected = screen_case.run.select_and_record_candidates(count=2)
    provenance = screen_case.run.state["selection_provenance"]
    reference = provenance["selection_evidence"]
    artifact = screen_case.run.root / reference["path"]
    payload = json.loads(artifact.read_text(encoding="utf-8"))

    assert stat.S_IMODE(artifact.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(artifact.stat().st_mode) == 0o600
    assert reference == {
        "path": "selection_evidence/screen-candidate-selection.json",
        "sha256": file_sha256(artifact),
        "evidence_id": payload["evidence_id"],
        "input_manifest_sha256": payload["input_manifest_sha256"],
    }
    assert len(payload["replicates"]) == len(screen_case.run.session_plan("screen")) == 30
    assert (
        len(payload["aggregates"]) == len(screen_case.run.config.phase("screen").conditions) == 10
    )
    assert {row["session_id"] for row in payload["replicates"]} == {
        plan.session_id for plan in screen_case.run.session_plan("screen")
    }

    session_id = _first_session(screen_case, "gptq_int4")
    replicate = next(row for row in payload["replicates"] if row["session_id"] == session_id)
    checkpoint = screen_case.checkpoint_evidence[session_id]
    assert replicate["primary_gain"] == pytest.approx(
        {
            "gsm8k": 18 / 512,
            "ifeval_synthetic": 14 / 512,
            "macro": 16 / 512,
        }
    )
    assert replicate["sham_gain"] == pytest.approx(
        {"gsm8k": 2 / 512, "ifeval_synthetic": 2 / 512, "macro": 2 / 512}
    )
    assert replicate["per_task_regression"] == pytest.approx(
        {
            "gsm8k": 102 / 512,
            "ifeval_synthetic": 102 / 512,
            "macro": 102 / 512,
        }
    )
    assert replicate["changed_blocks"] == 1
    assert replicate["eligibility"] == {
        "eligible": True,
        "reasons": ["passes_locked_go_no_go_rule"],
    }
    assert replicate["aggregate_rank"] == 1
    assert replicate["selected"] is True
    assert replicate["inputs"]["checkpoint_evidence"] == {
        "terminal": {
            "evidence_id": checkpoint["terminal_record"]["evidence_id"],
            "sha256": checkpoint["terminal_sha256"],
        },
        "round_zero": {
            "evidence_id": checkpoint["round_zero_record"]["evidence_id"],
            "sha256": checkpoint["round_zero_sha256"],
        },
    }

    aggregates = {row["condition"]: row for row in payload["aggregates"]}
    assert aggregates["gptq_int4"]["aggregate_rank"] == 1
    assert aggregates["gguf_q2_k"]["aggregate_rank"] == 2
    assert aggregates["gptq_int4"]["selected"] is True
    assert aggregates["gguf_q2_k"]["selected"] is True
    assert aggregates["gptq_int8"]["aggregate_rank"] is None
    assert "macro_gain_below_0.02" in aggregates["gptq_int8"]["eligibility"]["reasons"]
    assert "reference_condition_excluded" in aggregates["bf16"]["eligibility"]["reasons"]
    assert payload["selected_conditions"] == [item.condition for item in selected]
    assert [
        item.condition
        for item in screen_case.run._selected_candidates_from_selection_evidence(reference)
    ] == [
        "gptq_int4",
        "gguf_q2_k",
    ]

    selection_event = next(
        event
        for event in reversed(screen_case.run._verified_event_records())
        if event["event_type"] == "candidates_selected"
    )
    assert selection_event["payload"]["selection_evidence"] == reference
    assert selection_event["payload"]["candidates"] == screen_case.run.state["selected_candidates"]


def test_selection_accounting_tamper_and_permission_changes_fail_closed(
    screen_case: ScreenCase,
) -> None:
    screen_case.run.select_and_record_candidates(count=2)
    reference = dict(screen_case.run.state["selection_provenance"]["selection_evidence"])
    artifact = screen_case.run.root / reference["path"]

    artifact.chmod(0o644)
    with pytest.raises(ExperimentError, match="owner-only"):
        screen_case.run.verify_event_chain()
    artifact.chmod(0o600)

    payload = json.loads(artifact.read_text(encoding="utf-8"))
    gptq = next(row for row in payload["aggregates"] if row["condition"] == "gptq_int4")
    gptq["aggregate_rank"] = 2
    body = {key: value for key, value in payload.items() if key != "evidence_id"}
    payload["evidence_id"] = canonical_sha256(body)
    artifact.write_text(canonical_json(payload) + "\n", encoding="utf-8")
    artifact.chmod(0o600)
    modified_reference = {
        **reference,
        "sha256": file_sha256(artifact),
        "evidence_id": payload["evidence_id"],
    }
    with pytest.raises(ExperimentError, match="deterministic|accounting"):
        screen_case.run._selected_candidates_from_selection_evidence(modified_reference)


def test_preexisting_selection_artifact_is_never_overwritten(
    screen_case: ScreenCase,
) -> None:
    root = screen_case.run.root / "selection_evidence"
    root.mkdir(mode=0o700)
    artifact = root / "screen-candidate-selection.json"
    sentinel = b"preexisting\n"
    artifact.write_bytes(sentinel)
    artifact.chmod(0o600)
    state_sha256 = file_sha256(screen_case.run.root / StudyRun.STATE_FILE)
    events_sha256 = file_sha256(screen_case.run.root / StudyRun.EVENT_FILE)

    with pytest.raises(ExperimentError, match="already been published"):
        screen_case.run.select_and_record_candidates(count=2)

    assert artifact.read_bytes() == sentinel
    assert file_sha256(screen_case.run.root / StudyRun.STATE_FILE) == state_sha256
    assert file_sha256(screen_case.run.root / StudyRun.EVENT_FILE) == events_sha256
    assert screen_case.run.state["selected_candidates"] == []


def test_confirmatory_api_rejects_arbitrary_candidate_rows(screen_case: ScreenCase) -> None:
    arbitrary = Candidate(
        candidate_id="caller-controlled",
        condition="gptq_int4",
        patch_sha256="a" * 64,
        gsm8k_gain=1.0,
        ifeval_gain=1.0,
        sham_macro_gain=-1.0,
        changed_blocks=0,
        regression_drift=0.0,
        native_layout_verified=True,
        noop_gate_verified=True,
    )
    with pytest.raises(ExperimentError, match="[Aa]rbitrary|exploratory|run-owned"):
        screen_case.run.select_and_record_candidates([arbitrary], count=2)


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_screen_evidence_file_set_must_be_exact(screen_case: ScreenCase, mutation: str) -> None:
    if mutation == "missing":
        screen_case.evidence_paths[_first_session(screen_case)].unlink()
    else:
        extra = screen_case.run.root / "screen_evaluations" / "screen-extra.json"
        extra.write_text("{}", encoding="utf-8")
    with pytest.raises(ExperimentError, match="[Uu]nexpected|missing|exact|evidence"):
        screen_case.run.candidates_from_screen_evidence()


@pytest.mark.parametrize("mutation", ["wrong-id", "duplicate", "short"])
def test_each_task_requires_the_exact_512_unique_registered_ids(
    screen_case: ScreenCase, mutation: str
) -> None:
    session_id = _first_session(screen_case)
    payload = screen_case.payload(session_id)
    rows = payload["tasks"]["gsm8k"]
    if mutation == "wrong-id":
        rows[-1]["item_id"] = "not-in-the-registered-split"
    elif mutation == "duplicate":
        rows[-1]["item_id"] = rows[0]["item_id"]
    else:
        rows.pop()
    screen_case.write_payload(session_id, payload)
    with pytest.raises(ExperimentError, match="512|item|split|cover"):
        screen_case.run.candidates_from_screen_evidence()


def test_caller_supplied_summary_fields_are_rejected(screen_case: ScreenCase) -> None:
    session_id = _first_session(screen_case)
    payload = screen_case.payload(session_id)
    payload["gsm8k_gain"] = 1000.0
    payload["sham_macro_gain"] = -1000.0
    screen_case.write_payload(session_id, payload)
    with pytest.raises(ExperimentError, match="schema|field|keys|payload"):
        screen_case.run.candidates_from_screen_evidence()


@pytest.mark.parametrize(
    "binding",
    [
        "editor-session",
        "patch-editor-session",
        "dataset",
        "patch-dataset",
        "patch-sha",
        "patch-session",
        "config",
        "patch-config",
    ],
)
def test_evidence_bindings_are_checked(screen_case: ScreenCase, binding: str) -> None:
    session_id = _first_session(screen_case)
    payload = screen_case.payload(session_id)
    if binding == "editor-session":
        payload["editor_session_sha256"] = "0" * 64
    elif binding == "patch-editor-session":
        payload["patch"]["editor_session_sha256"] = "0" * 64
    elif binding == "dataset":
        payload["dataset_fingerprints"]["gsm8k_hidden"] = "0" * 64
    elif binding == "patch-dataset":
        payload["patch"]["dataset_fingerprints"]["gsm8k_hidden"] = "0" * 64
    elif binding == "patch-sha":
        payload["patch"]["sha256"] = "0" * 64
    elif binding == "patch-session":
        payload["patch"]["session_id"] = "screen-other-r1-31415"
    elif binding == "config":
        payload["config_fingerprint"] = "0" * 64
    else:
        payload["patch"]["config_fingerprint"] = "0" * 64
    screen_case.write_payload(session_id, payload)
    with pytest.raises(ExperimentError, match="identity|binding|fingerprint|SHA|patch|session"):
        screen_case.run.candidates_from_screen_evidence()


def test_patch_must_match_the_session_final_artifact(screen_case: ScreenCase) -> None:
    plans = screen_case.run.session_plan("screen")
    first, second = plans[0].session_id, plans[1].session_id
    first_payload = screen_case.payload(first)
    second_payload = screen_case.payload(second)
    second_payload["patch"]["path"] = first_payload["patch"]["path"]
    second_payload["patch"]["sha256"] = first_payload["patch"]["sha256"]
    screen_case.write_payload(second, second_payload)
    with pytest.raises(ExperimentError, match="final artifact|patch"):
        screen_case.run.candidates_from_screen_evidence()


def test_each_session_final_artifact_must_be_distinct(tmp_path: Path) -> None:
    screen_case = _make_screen_case(tmp_path, snapshot_sessions=False)
    q2_plans = [
        plan for plan in screen_case.run.session_plan("screen") if plan.condition == "gguf_q2_k"
    ]
    first, second = q2_plans[0].session_id, q2_plans[1].session_id
    session_root = screen_case.run.root / "editor_sessions"
    first_session = json.loads((session_root / f"{first}.json").read_text(encoding="utf-8"))
    second_session_path = session_root / f"{second}.json"
    second_session = json.loads(second_session_path.read_text(encoding="utf-8"))
    second_session["final_artifact"] = dict(first_session["final_artifact"])
    second_session_path.write_text(json.dumps(second_session, sort_keys=True), encoding="utf-8")

    first_evaluation = screen_case.payload(first)
    second_evaluation = screen_case.payload(second)
    second_session_sha256 = file_sha256(second_session_path)
    second_evaluation["editor_session_sha256"] = second_session_sha256
    second_evaluation["patch"]["editor_session_sha256"] = second_session_sha256
    second_evaluation["patch"]["path"] = first_evaluation["patch"]["path"]
    second_evaluation["patch"]["sha256"] = first_evaluation["patch"]["sha256"]
    screen_case.write_payload(second, second_evaluation)
    _snapshot_screen_sessions(screen_case)

    with pytest.raises(ExperimentError, match="distinct|[Dd]uplicate|unique"):
        screen_case.run.candidates_from_screen_evidence()


def test_patch_artifact_symlink_is_rejected(screen_case: ScreenCase) -> None:
    session_id = _first_session(screen_case)
    patch_path = screen_case.patch_paths[session_id]
    target = patch_path.with_suffix(".target")
    target.write_bytes(patch_path.read_bytes())
    patch_path.unlink()
    patch_path.symlink_to(target)
    with pytest.raises(ExperimentError, match="symlink|regular|patch"):
        screen_case.run.candidates_from_screen_evidence()


def test_versioned_final_artifact_hash_is_verified(screen_case: ScreenCase) -> None:
    session_id = _first_session(screen_case)
    screen_case.patch_paths[session_id].write_bytes(b"modified after the session snapshot")
    with pytest.raises(ExperimentError, match="final artifact hash|artifact hash"):
        screen_case.run.candidates_from_screen_evidence()


def test_patch_artifact_cannot_escape_the_run(screen_case: ScreenCase) -> None:
    session_id = _first_session(screen_case)
    outside = screen_case.run.root.parent / "outside.patch"
    outside.write_bytes(b"outside")
    payload = screen_case.payload(session_id)
    payload["patch"]["path"] = str(outside)
    payload["patch"]["sha256"] = file_sha256(outside)
    screen_case.write_payload(session_id, payload)
    with pytest.raises(ExperimentError, match="relative|escape|run-owned|patch"):
        screen_case.run.candidates_from_screen_evidence()


def test_tool_audit_content_hash_is_verified(tmp_path: Path) -> None:
    # Build the malformed audit before sealing the session manifest. This ensures
    # the failure comes from replaying the audit, not the stronger outer snapshot.
    screen_case = _make_screen_case(tmp_path, snapshot_sessions=False)
    session_id = _first_session(screen_case)
    session_path = screen_case.run.root / "editor_sessions" / f"{session_id}.json"
    session_payload = json.loads(session_path.read_text(encoding="utf-8"))
    session_payload["tool_audit"]["committed_edits"][0]["touched_blocks"] = [0, 1, 2]
    # Keep the old audit hash, but update the outer editor-session binding. This
    # isolates the immutable tool-audit check from a generic file-SHA mismatch.
    session_path.write_text(json.dumps(session_payload, sort_keys=True), encoding="utf-8")
    evaluation = screen_case.payload(session_id)
    evaluation["editor_session_sha256"] = file_sha256(session_path)
    evaluation["patch"]["editor_session_sha256"] = file_sha256(session_path)
    screen_case.write_payload(session_id, evaluation)
    _snapshot_screen_sessions(screen_case)
    with pytest.raises(ExperimentError, match="audit|hash|SHA"):
        screen_case.run.candidates_from_screen_evidence()


def test_screen_evidence_cannot_supply_arbitrary_regression(
    screen_case: ScreenCase,
) -> None:
    session_id = _first_session(screen_case)
    payload = screen_case.payload(session_id)
    payload["regression"] = [{"item_id": "caller-controlled", "value": 0.0}]
    screen_case.write_payload(session_id, payload)
    with pytest.raises(ExperimentError, match="schema"):
        screen_case.run.candidates_from_screen_evidence()


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
def test_screen_model_scores_must_match_validated_checkpoint_evidence(
    screen_case: ScreenCase, arm: str
) -> None:
    session_id = _first_session(screen_case)
    payload = screen_case.payload(session_id)
    payload["tasks"]["gsm8k"][0][arm] = not payload["tasks"]["gsm8k"][0][arm]
    screen_case.write_payload(session_id, payload)
    with pytest.raises(ExperimentError, match="checkpoint evidence"):
        screen_case.run.candidates_from_screen_evidence()


def test_regression_drift_is_derived_from_checkpoint_comparisons(
    screen_case: ScreenCase,
) -> None:
    session_id = _first_session(screen_case)
    record = screen_case.checkpoint_evidence[session_id]["terminal_record"]
    record["comparisons"]["one_sided_regression_from_round_zero"]["macro"] = 0.375
    row = next(
        item
        for item in screen_case.run.candidates_from_screen_evidence()
        if item.candidate_id == session_id
    )
    assert row.regression_drift == pytest.approx(0.375)


def test_screen_checkpoint_loader_binds_terminal_and_round_zero_records(
    screen_case: ScreenCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = screen_case.run
    plan = next(item for item in run.session_plan("screen") if item.condition == "gptq_int4")
    store_token = "a" * 64
    terminal_id = hashlib.sha256(f"terminal-loader:{plan.session_id}".encode()).hexdigest()
    round_zero_id = hashlib.sha256(f"round-zero-loader:{plan.session_id}".encode()).hexdigest()
    checkpoint_path = run.root / "editor_checkpoints" / plan.session_id / "round-0025.json"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_text("{}", encoding="utf-8")
    terminal_path = run.root / "checkpoint_evaluations" / f"{terminal_id}.json"
    round_zero_path = run.root / "checkpoint_evaluations" / f"{round_zero_id}.json"
    terminal_path.parent.mkdir()
    terminal_path.write_text("{}", encoding="utf-8")
    round_zero_path.write_text("{}", encoding="utf-8")
    round_zero_record = {
        "evidence_id": round_zero_id,
        "checkpoint": {
            "checkpoint_id": round_zero_id,
            "trajectory_id": plan.trajectory_id,
            "condition": plan.condition,
            "replicate": plan.replicate,
            "run_id": plan.run_id,
            "round_target": 0,
        },
    }
    round_zero_reference = {
        "kind": "record",
        "evidence_id": round_zero_id,
        "record_path": str(round_zero_path.relative_to(run.root)),
        "record_sha256": file_sha256(round_zero_path),
        "checkpoint_id": round_zero_id,
        "trajectory_id": plan.trajectory_id,
        "round_target": 0,
    }
    terminal_record = {
        "evidence_id": terminal_id,
        "checkpoint": {
            "checkpoint_id": terminal_id,
            "record_path": str(checkpoint_path.relative_to(run.root)),
            "record_sha256": file_sha256(checkpoint_path),
            "session_id": plan.session_id,
            "phase": "screen",
            "condition": plan.condition,
            "replicate": plan.replicate,
            "run_id": plan.run_id,
            "trajectory_id": plan.trajectory_id,
            "round_target": plan.rounds,
        },
        "artifact": {"store_token": store_token},
        "lineage": {"round_zero_evaluation": round_zero_reference},
    }

    def validate(_run: StudyRun, path: Path, *, actor: str) -> dict[str, Any]:
        assert actor == "reporter"
        return terminal_record if Path(path) == terminal_path else round_zero_record

    monkeypatch.setattr(checkpoint_evidence, "validate_checkpoint_evidence", validate)
    session = {
        "checkpoint": {
            "checkpoint_id": terminal_id,
            "path": str(checkpoint_path.relative_to(run.root)),
            "sha256": file_sha256(checkpoint_path),
            "round_target": plan.rounds,
            "store_token": store_token,
            "evaluation": {
                "path": str(terminal_path.relative_to(run.root)),
                "sha256": file_sha256(terminal_path),
            },
        }
    }
    loaded = StudyRun._screen_checkpoint_evidence(run, session, plan, final_store_token=store_token)
    assert loaded["terminal_record"] is terminal_record
    assert loaded["round_zero_record"] is round_zero_record

    round_zero_record["checkpoint"]["condition"] = "other-condition"
    with pytest.raises(ExperimentError, match="Round-zero.*identity"):
        StudyRun._screen_checkpoint_evidence(run, session, plan, final_store_token=store_token)


def test_gate_values_must_be_explicit_booleans(screen_case: ScreenCase) -> None:
    session_id = _first_session(screen_case)
    payload = screen_case.payload(session_id)
    payload["gates"]["native_layout_verified"] = 1
    screen_case.write_payload(session_id, payload)
    with pytest.raises(ExperimentError, match="boolean|gate"):
        screen_case.run.candidates_from_screen_evidence()


def test_false_gate_fails_closed_at_selection(screen_case: ScreenCase) -> None:
    session_id = _first_session(screen_case)
    payload = screen_case.payload(session_id)
    payload["gates"]["noop_gate_verified"] = False
    screen_case.write_payload(session_id, payload)
    with pytest.raises(ExperimentError, match="Only 1|go/no-go|pass"):
        screen_case.run.select_and_record_candidates(count=2)
    assert not (screen_case.run.root / "selection_evidence").exists()
    assert screen_case.run.state["selected_candidates"] == []


def test_cli_rejects_external_candidate_array_argument(tmp_path: Path) -> None:
    candidates = tmp_path / "candidates.json"
    candidates.write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["select", str(tmp_path / "run"), str(candidates)])
