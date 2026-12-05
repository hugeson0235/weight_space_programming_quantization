"""Immutable preregistration and staged experiment state machine."""

from __future__ import annotations

import dataclasses
import enum
import fcntl
import hashlib
import json
import math
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean
from typing import Any

from .artifacts import (
    ARTIFACT_MANIFESTS,
    ArtifactVerificationError,
    resolve_checksum_artifact_path,
    validate_checksum_record_identity,
)
from .budget import DEFAULT_LEDGER_PATH, BudgetError, BudgetManager, BudgetPhase
from .config import (
    StudyConfig,
    canonical_json,
    canonical_sha256,
    file_sha256,
    load_model_config,
    load_study_config,
)
from .datasets import DatasetError, fingerprint_examples, read_jsonl
from .harness import (
    FINALIZATION_ACTION,
    HarnessError,
    finalization_restore_applied,
)


class ExperimentError(RuntimeError):
    """Raised when a run attempts an invalid or non-preregistered transition."""


class RunStage(str, enum.Enum):
    PREREGISTERED = "preregistered"
    ARTIFACTS_VERIFIED = "artifacts_verified"
    BASELINES_COMPLETE = "baselines_complete"
    PILOT_COMPLETE = "pilot_complete"
    SCREEN_COMPLETE = "screen_complete"
    CONFIRM_COMPLETE = "confirm_complete"
    PATCHES_FROZEN = "patches_frozen"
    FINAL_COMPLETE = "final_complete"


_NEXT_STAGE: Mapping[RunStage, RunStage] = {
    RunStage.PREREGISTERED: RunStage.ARTIFACTS_VERIFIED,
    RunStage.ARTIFACTS_VERIFIED: RunStage.BASELINES_COMPLETE,
    RunStage.BASELINES_COMPLETE: RunStage.PILOT_COMPLETE,
    RunStage.PILOT_COMPLETE: RunStage.SCREEN_COMPLETE,
    RunStage.SCREEN_COMPLETE: RunStage.CONFIRM_COMPLETE,
    RunStage.CONFIRM_COMPLETE: RunStage.PATCHES_FROZEN,
    RunStage.PATCHES_FROZEN: RunStage.FINAL_COMPLETE,
}


@dataclasses.dataclass(frozen=True, slots=True)
class EditorSessionPlan:
    phase: str
    condition: str
    replicate: int
    run_id: int
    rounds: int
    start_round: int = 0
    continuation_session_id: str | None = None
    required_measurement_rounds: tuple[int, ...] = ()

    @property
    def session_id(self) -> str:
        return f"{self.phase}-{self.condition}-r{self.replicate}-{self.run_id}"

    @property
    def trajectory_id(self) -> str:
        """Stable identity for one independent start across phase checkpoints."""

        return f"{self.condition}-r{self.replicate}-{self.run_id}"

    @property
    def incremental_rounds(self) -> int:
        return self.rounds - self.start_round

    @property
    def starts_fresh(self) -> bool:
        return self.continuation_session_id is None


@dataclasses.dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: str
    condition: str
    patch_sha256: str
    gsm8k_gain: float
    ifeval_gain: float
    sham_macro_gain: float
    changed_blocks: int
    regression_drift: float
    native_layout_verified: bool
    noop_gate_verified: bool

    @property
    def macro_gain(self) -> float:
        return (self.gsm8k_gain + self.ifeval_gain) / 2.0

    @property
    def eligible(self) -> bool:
        return (
            self.native_layout_verified
            and self.noop_gate_verified
            and self.macro_gain >= 0.02
            and self.gsm8k_gain >= -0.01
            and self.ifeval_gain >= -0.01
            and self.macro_gain > self.sham_macro_gain
        )


_SESSION_RUN_IDS = (31415, 27182, 16180)
_BASELINE_CONDITIONS = {
    "bf16",
    "gguf_q2_k",
    "gguf_q3_k_m",
    "gguf_q4_k_m",
    "gguf_q5_k_m",
    "gguf_q6_k",
    "gguf_q8_0",
    "gguf_fp16",
    "awq_int4",
    "gptq_int4",
    "gptq_int8",
}

_SCREEN_EVIDENCE_KEYS = {
    "schema_version",
    "study_id",
    "phase",
    "session_id",
    "condition",
    "replicate",
    "run_id",
    "config_fingerprint",
    "editor_session_sha256",
    "dataset_fingerprints",
    "patch",
    "gates",
    "tasks",
}
_SCREEN_DATASET_KEYS = ("gsm8k_hidden", "ifeval_synthetic_hidden")
_SCREEN_TASK_KEYS = ("gsm8k", "ifeval_synthetic")
_SCREEN_SELECTION_RULE = "macro_gain>=.02; per_task>=-.01; beats_sham; native+noop gates/v1"
_SCREEN_SELECTION_EVIDENCE_PATH = "selection_evidence/screen-candidate-selection.json"
_RUN_OWNED_SELECTION_MODE = "run_owned_hidden_evidence"

# Confirmation deliberately runs three independent starts. Final artifacts must
# not be chosen by looking for the best round-50 hidden score: the source is the
# first preregistered start for each condition, identified by its locked
# replicate/run ordinal. Keeping the rule as a named protocol constant also
# makes the choice part of every frozen arm's durable lineage.
_FINAL_SOURCE_SELECTION_RULE = "lowest_preregistered_replicate_then_run_id_then_trajectory_id/v1"
_FINAL_SOURCE_AMENDMENT_ID = "final-source-selection-rule/v1"
_PILOT_EXECUTION_AMENDMENT_ID = "five-condition-round10-deferred-evaluation/v1"
_PILOT_EXECUTION_POLICY: Mapping[str, Any] = {
    "schema_version": 1,
    "phase": "pilot",
    "conditions": [
        "bf16",
        "gguf_q8_0",
        "awq_int4",
        "gptq_int4",
        "gptq_int8",
    ],
    "replicates": 1,
    "target_round": 10,
    "checkpoint_rounds": [0, 10],
    "evaluation_timing": "after_all_terminal_checkpoints",
    "planned_editor_cost_usd": "3.75",
}
_SCREEN_EXECUTION_AMENDMENT_ID = "five-condition-round25-continuation/v1"
_SCREEN_EXECUTION_POLICY: Mapping[str, Any] = {
    "schema_version": 1,
    "phase": "screen",
    "conditions": [
        "bf16",
        "gguf_q8_0",
        "awq_int4",
        "gptq_int4",
        "gptq_int8",
    ],
    "replicates": 1,
    "continues_from": "pilot",
    "continuation_start_round": 10,
    "target_round": 25,
    "checkpoint_rounds": [25],
    "evaluation_timing": "after_all_terminal_checkpoints",
    "planned_cumulative_editor_cost_usd": "11.25",
    "planned_incremental_editor_cost_usd": "7.50",
}
_EMPTY_EDIT_MANIFEST_SHA256 = canonical_sha256([])
_EFFECTIVE_EDIT_KEYS = {
    "tensor",
    "requested_count",
    "effective_count",
    "changed_codes",
    "changed_scales",
    "max_abs_requested_delta",
    "max_abs_effective_delta",
    "touched_blocks",
    "audit_sha256",
    "effective_l2",
    "collateral_count",
}
_FROZEN_PATCH_KEYS = {
    "format_id",
    "arm",
    "artifact_sha256",
    "artifact_path",
    "source_selection_rule",
    "source_selection_sha256",
    "source_trajectory_id",
    "terminal_checkpoint_id",
    "terminal_checkpoint_sha256",
    "terminal_evidence_id",
    "terminal_evidence_sha256",
    "parent_artifact_sha256",
    "edit_manifest_path",
    "edit_manifest_sha256",
    "derivation_type",
    "codec_or_exporter_provenance",
    "control_seed",
    "matching_audit",
    "derivation_manifest_path",
    "derivation_manifest_sha256",
}


class StudyRun:
    """Durable state with config hashes and a tamper-evident transition log."""

    STATE_FILE = "state.json"
    EVENT_FILE = "events.jsonl"
    LOCK_FILE = ".run.lock"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        if not (self.root / self.STATE_FILE).is_file():
            raise ExperimentError(f"Not an initialized study run: {self.root}")

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        experiment_config: str | Path,
        model_config: str | Path,
    ) -> "StudyRun":
        experiment_source = Path(experiment_config).expanduser().resolve()
        model_source = Path(model_config).expanduser().resolve()
        # Validate both source contracts before creating a partially initialized
        # run directory. The copies are validated again after publication.
        load_study_config(experiment_source)
        load_model_config(model_source)

        destination = Path(root).expanduser().resolve()
        if destination.exists() and any(destination.iterdir()):
            raise ExperimentError(f"Run directory is not empty: {destination}")
        destination.mkdir(parents=True, exist_ok=True, mode=0o700)
        destination.chmod(0o700)
        registered = destination / "preregistration"
        registered.mkdir(mode=0o755)

        experiment_copy = registered / "experiment.yaml"
        model_copy = registered / "models.yaml"
        shutil.copyfile(experiment_source, experiment_copy)
        shutil.copyfile(model_source, model_copy)
        experiment_copy.chmod(0o444)
        model_copy.chmod(0o444)

        config = load_study_config(experiment_copy)
        load_model_config(model_copy)
        now = time.time()
        state = {
            "schema_version": 1,
            "study_id": config.study_id,
            "stage": RunStage.PREREGISTERED.value,
            "created_unix": now,
            "updated_unix": now,
            "experiment_config_sha256": file_sha256(experiment_copy),
            "model_config_sha256": file_sha256(model_copy),
            "final_source_selection_rule": _FINAL_SOURCE_SELECTION_RULE,
            "protocol_amendments": [],
            "pilot_execution_policy": None,
            "pilot_execution_amendment": None,
            "screen_execution_policy": None,
            "screen_execution_amendment": None,
            "selected_candidates": [],
            "final_source_selection": None,
            "frozen_patches": [],
            "final_opened": False,
            "dataset_manifest": None,
        }
        _atomic_json(destination / cls.STATE_FILE, state)
        (destination / cls.EVENT_FILE).touch(mode=0o600)
        (destination / cls.LOCK_FILE).touch(mode=0o600)
        run = cls(destination)
        run._append_event(
            "preregistered",
            {
                "study_id": config.study_id,
                "config_fingerprint": config.fingerprint,
                "experiment_config_sha256": state["experiment_config_sha256"],
                "model_config_sha256": state["model_config_sha256"],
                "final_source_selection_rule": state["final_source_selection_rule"],
            },
        )
        return run

    @property
    def config(self) -> StudyConfig:
        self.assert_preregistration_integrity()
        return load_study_config(self.root / "preregistration" / "experiment.yaml")

    @property
    def state(self) -> Mapping[str, Any]:
        with (self.root / self.STATE_FILE).open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @property
    def stage(self) -> RunStage:
        return RunStage(str(self.state["stage"]))

    def assert_preregistration_integrity(self) -> None:
        state = self.state
        expected = {
            "experiment_config_sha256": self.root / "preregistration" / "experiment.yaml",
            "model_config_sha256": self.root / "preregistration" / "models.yaml",
        }
        for field, path in expected.items():
            observed = file_sha256(path)
            if observed != state[field]:
                raise ExperimentError(f"Preregistration integrity failure: {path.name}")

    def require_final_source_selection_rule(self) -> None:
        """Fail closed before editor/freeze work when the final-source rule is absent."""

        self.verify_event_chain()
        if self.state.get("final_source_selection_rule") != _FINAL_SOURCE_SELECTION_RULE:
            raise ExperimentError(
                "Final source-selection rule is not active; run the explicit "
                "pre-editor protocol amendment first"
            )

    def pilot_execution_policy(self) -> Mapping[str, Any] | None:
        """Return the exact run-bound pilot overlay, if one was explicitly recorded."""

        raw = self.state.get("pilot_execution_policy")
        if raw is None:
            return None
        if not isinstance(raw, Mapping) or dict(raw) != dict(_PILOT_EXECUTION_POLICY):
            raise ExperimentError("Pilot execution policy state is invalid")
        return dict(raw)

    def screen_execution_policy(self) -> Mapping[str, Any] | None:
        """Return the exact run-bound screen overlay, if explicitly recorded."""

        raw = self.state.get("screen_execution_policy")
        if raw is None:
            return None
        if not isinstance(raw, Mapping) or dict(raw) != dict(_SCREEN_EXECUTION_POLICY):
            raise ExperimentError("Screen execution policy state is invalid")
        return dict(raw)

    def defers_checkpoint_evaluation(self, phase: str) -> bool:
        policy = (
            self.pilot_execution_policy()
            if phase == "pilot"
            else self.screen_execution_policy()
            if phase == "screen"
            else None
        )
        return bool(
            policy is not None
            and policy.get("evaluation_timing") == "after_all_terminal_checkpoints"
        )

    def amend_pilot_execution_policy(self, *, execute: bool = False) -> Mapping[str, Any]:
        """Record the user-authorized five-path, terminal-only pilot overlay.

        The immutable preregistration remains untouched. This append-only overlay
        is allowed only after all baselines and native gates are sealed and before
        any paid editor/checkpoint output exists.
        """

        if type(execute) is not bool:
            raise ExperimentError("Pilot amendment execute flag must be boolean")
        self.assert_preregistration_integrity()
        with self._locked():
            self.verify_event_chain()
            state = dict(self.state)
            active = state.get("pilot_execution_policy")
            if active is not None:
                if active != _PILOT_EXECUTION_POLICY:
                    raise ExperimentError("A different pilot execution policy is already active")
                return {
                    "schema_version": 1,
                    "amendment_id": _PILOT_EXECUTION_AMENDMENT_ID,
                    "status": "already_active",
                    "executed": False,
                    "eligible": True,
                    "policy": dict(_PILOT_EXECUTION_POLICY),
                    "policy_sha256": canonical_sha256(_PILOT_EXECUTION_POLICY),
                }

            events = self._verified_event_records()
            evidence, blockers = self._pilot_execution_amendment_prerequisites(events, state)
            payload = {
                "schema_version": 1,
                "amendment_id": _PILOT_EXECUTION_AMENDMENT_ID,
                "original_preregistration_event_sha256": events[0]["event_sha256"],
                "config_fingerprint": self.config.fingerprint,
                "policy": dict(_PILOT_EXECUTION_POLICY),
                "policy_sha256": canonical_sha256(_PILOT_EXECUTION_POLICY),
                "prerequisite_evidence": evidence,
                "prerequisite_evidence_sha256": canonical_sha256(evidence),
            }
            report: dict[str, Any] = {
                "schema_version": 1,
                "amendment_id": _PILOT_EXECUTION_AMENDMENT_ID,
                "status": "eligible" if not blockers else "ineligible",
                "executed": False,
                "eligible": not blockers,
                "blockers": blockers,
                "policy": dict(_PILOT_EXECUTION_POLICY),
                "policy_sha256": payload["policy_sha256"],
                "prerequisite_evidence": evidence,
                "prerequisite_evidence_sha256": payload["prerequisite_evidence_sha256"],
                "event_payload_sha256": canonical_sha256(payload),
            }
            if not execute:
                return report
            if blockers:
                raise ExperimentError(
                    "Pilot amendment prerequisites failed: " + "; ".join(blockers)
                )

            event_path = self.root / self.EVENT_FILE
            original_event_bytes = event_path.stat().st_size
            event_sha256 = self._append_event("pilot_execution_amended", payload)
            amendment = {
                "schema_version": 1,
                "amendment_id": _PILOT_EXECUTION_AMENDMENT_ID,
                "event_sha256": event_sha256,
                "payload_sha256": canonical_sha256(payload),
            }
            state["pilot_execution_policy"] = dict(_PILOT_EXECUTION_POLICY)
            state["pilot_execution_amendment"] = amendment
            state["updated_unix"] = time.time()
            try:
                _atomic_json(self.root / self.STATE_FILE, state)
            except Exception:
                with event_path.open("r+b") as handle:
                    handle.truncate(original_event_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                raise
            self.verify_event_chain()
            return {
                **report,
                "status": "applied",
                "executed": True,
                "event_sha256": event_sha256,
                "state_sha256": file_sha256(self.root / self.STATE_FILE),
            }

    def _pilot_execution_amendment_prerequisites(
        self,
        events: Sequence[Mapping[str, Any]],
        state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], list[str]]:
        protected_directories = (
            "editor_work",
            "editor_sessions",
            "editor_checkpoints",
            "editor_checkpoint_artifacts",
            "editor_artifacts",
            "checkpoint_evaluations",
            "screen_evaluations",
            "selection_evidence",
            "final_artifacts",
            "final_artifact_derivations",
            "final_predictions",
            "final_evaluation",
        )
        protected_counts: dict[str, int] = {}
        blockers: list[str] = []
        for name in protected_directories:
            path = self.root / name
            if not path.exists() and not path.is_symlink():
                protected_counts[name] = 0
                continue
            if path.is_symlink() or not path.is_dir():
                protected_counts[name] = -1
                blockers.append(f"{name} is not a regular run-owned directory")
                continue
            protected_counts[name] = sum(1 for _ in path.rglob("*"))
            if protected_counts[name]:
                blockers.append(f"{name} is not empty")

        owner_paths = {
            "run_root": self.root,
            "state": self.root / self.STATE_FILE,
            "events": self.root / self.EVENT_FILE,
            "lock": self.root / self.LOCK_FILE,
        }
        owner_only: dict[str, bool] = {}
        effective_uid = os.geteuid()
        for name, path in owner_paths.items():
            try:
                metadata = path.lstat()
            except OSError:
                owner_only[name] = False
                blockers.append(f"{name} path is unavailable")
                continue
            expected_type = path.is_dir() if name == "run_root" else path.is_file()
            safe = (
                not path.is_symlink()
                and expected_type
                and metadata.st_uid == effective_uid
                and metadata.st_mode & 0o077 == 0
            )
            owner_only[name] = safe
            if not safe:
                blockers.append(f"{name} path is not owner-only")

        stage = str(state.get("stage", ""))
        if stage != RunStage.BASELINES_COMPLETE.value:
            blockers.append("stage is not baselines_complete")
        if state.get("final_opened") is not False:
            blockers.append("final data was opened")
        if state.get("selected_candidates") != []:
            blockers.append("candidate selection already exists")
        if state.get("frozen_patches") != []:
            blockers.append("frozen artifacts already exist")
        if state.get("pilot_execution_amendment") is not None:
            blockers.append("another pilot execution amendment is already recorded")

        baseline_hashes: dict[str, str | None] = {}
        gate_hashes: dict[str, str | None] = {}
        for condition in _PILOT_EXECUTION_POLICY["conditions"]:
            baseline = self.root / "baselines" / f"{condition}.json"
            if baseline.is_symlink() or not baseline.is_file():
                baseline_hashes[str(condition)] = None
                blockers.append(f"sealed baseline is unavailable: {condition}")
            else:
                baseline_hashes[str(condition)] = file_sha256(baseline)

            gate = self.root / "native_editability_gates" / f"{condition}.json"
            if gate.is_symlink() or not gate.is_file():
                gate_hashes[str(condition)] = None
                blockers.append(f"native gate is unavailable: {condition}")
                continue
            gate_hashes[str(condition)] = file_sha256(gate)
            try:
                gate_payload = _load_json_object(gate, f"native gate {condition}")
            except ExperimentError as exc:
                blockers.append(str(exc))
                continue
            gate_status = gate_payload.get("gate")
            if condition == "bf16":
                valid_gate = (
                    isinstance(gate_status, Mapping)
                    and gate_status.get("status") == "not_applicable"
                )
            else:
                valid_gate = (
                    isinstance(gate_status, Mapping)
                    and gate_status.get("status") == "pass"
                    and gate_status.get("editor_eligible") is True
                )
            if not valid_gate:
                blockers.append(f"condition is not editor eligible: {condition}")

        evidence = {
            "study_id": state.get("study_id"),
            "stage": stage,
            "final_opened": state.get("final_opened"),
            "selected_candidates": len(state.get("selected_candidates", [])),
            "frozen_patches": len(state.get("frozen_patches", [])),
            "protected_output_entries": protected_counts,
            "baseline_sha256": baseline_hashes,
            "native_gate_sha256": gate_hashes,
            "event_count_before": len(events),
            "event_head_before": events[-1].get("event_sha256"),
            "owner_only_paths": owner_only,
        }
        return evidence, blockers

    def amend_screen_execution_policy(self, *, execute: bool = False) -> Mapping[str, Any]:
        """Record the exact five-path round-10 to round-25 continuation overlay.

        This is an append-only authorization at ``pilot_complete``. It neither
        modifies the immutable preregistration nor starts an editor/evaluator.
        A dry run is the default and does not write run or budget state.
        """

        if type(execute) is not bool:
            raise ExperimentError("Screen amendment execute flag must be boolean")
        self.assert_preregistration_integrity()
        with self._locked():
            self.verify_event_chain()
            state = dict(self.state)
            active = state.get("screen_execution_policy")
            if active is not None:
                if active != _SCREEN_EXECUTION_POLICY:
                    raise ExperimentError("A different screen execution policy is already active")
                return {
                    "schema_version": 1,
                    "amendment_id": _SCREEN_EXECUTION_AMENDMENT_ID,
                    "status": "already_active",
                    "executed": False,
                    "eligible": True,
                    "policy": dict(_SCREEN_EXECUTION_POLICY),
                    "policy_sha256": canonical_sha256(_SCREEN_EXECUTION_POLICY),
                }

            events = self._verified_event_records()
            evidence, blockers = self._screen_execution_amendment_prerequisites(events, state)
            payload = {
                "schema_version": 1,
                "amendment_id": _SCREEN_EXECUTION_AMENDMENT_ID,
                "original_preregistration_event_sha256": events[0]["event_sha256"],
                "config_fingerprint": self.config.fingerprint,
                "policy": dict(_SCREEN_EXECUTION_POLICY),
                "policy_sha256": canonical_sha256(_SCREEN_EXECUTION_POLICY),
                "prerequisite_evidence": evidence,
                "prerequisite_evidence_sha256": canonical_sha256(evidence),
            }
            report: dict[str, Any] = {
                "schema_version": 1,
                "amendment_id": _SCREEN_EXECUTION_AMENDMENT_ID,
                "status": "eligible" if not blockers else "ineligible",
                "executed": False,
                "eligible": not blockers,
                "blockers": blockers,
                "policy": dict(_SCREEN_EXECUTION_POLICY),
                "policy_sha256": payload["policy_sha256"],
                "prerequisite_evidence": evidence,
                "prerequisite_evidence_sha256": payload["prerequisite_evidence_sha256"],
                "event_payload_sha256": canonical_sha256(payload),
            }
            if not execute:
                return report
            if blockers:
                raise ExperimentError(
                    "Screen amendment prerequisites failed: " + "; ".join(blockers)
                )

            event_path = self.root / self.EVENT_FILE
            original_event_bytes = event_path.stat().st_size
            event_sha256 = self._append_event("screen_execution_amended", payload)
            amendment = {
                "schema_version": 1,
                "amendment_id": _SCREEN_EXECUTION_AMENDMENT_ID,
                "event_sha256": event_sha256,
                "payload_sha256": canonical_sha256(payload),
            }
            state["screen_execution_policy"] = dict(_SCREEN_EXECUTION_POLICY)
            state["screen_execution_amendment"] = amendment
            state["updated_unix"] = time.time()
            try:
                _atomic_json(self.root / self.STATE_FILE, state)
            except Exception:
                with event_path.open("r+b") as handle:
                    handle.truncate(original_event_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                raise
            self.verify_event_chain()
            return {
                **report,
                "status": "applied",
                "executed": True,
                "event_sha256": event_sha256,
                "state_sha256": file_sha256(self.root / self.STATE_FILE),
            }

    def _screen_execution_amendment_prerequisites(
        self,
        events: Sequence[Mapping[str, Any]],
        state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], list[str]]:
        blockers: list[str] = []
        stage = str(state.get("stage", ""))
        if stage != RunStage.PILOT_COMPLETE.value:
            blockers.append("stage is not pilot_complete")
        if state.get("final_opened") is not False:
            blockers.append("final data was opened")
        if state.get("selected_candidates") != []:
            blockers.append("candidate selection already exists")
        if state.get("frozen_patches") != []:
            blockers.append("frozen artifacts already exist")
        if state.get("final_source_selection") is not None:
            blockers.append("final source selection already exists")
        if state.get("screen_execution_amendment") is not None:
            blockers.append("another screen execution amendment is already recorded")
        if state.get("pilot_execution_policy") != _PILOT_EXECUTION_POLICY:
            blockers.append("the exact five-condition pilot policy is not active")

        owner_paths = {
            "run_root": self.root,
            "state": self.root / self.STATE_FILE,
            "events": self.root / self.EVENT_FILE,
            "lock": self.root / self.LOCK_FILE,
        }
        owner_only = {
            name: self._path_is_owner_only(path, directory=name == "run_root")
            for name, path in owner_paths.items()
        }
        for name, safe in owner_only.items():
            if not safe:
                blockers.append(f"{name} path is not owner-only")

        pilot_stage_events = [
            event
            for event in events
            if event.get("event_type") == "stage_advanced"
            and isinstance(event.get("payload"), Mapping)
            and event["payload"].get("to") == RunStage.PILOT_COMPLETE.value
        ]
        pilot_event = pilot_stage_events[0] if len(pilot_stage_events) == 1 else None
        if pilot_event is None:
            blockers.append("the unique pilot_complete event is unavailable")
        elif events[-1].get("event_sha256") != pilot_event.get("event_sha256"):
            blockers.append("run events exist after pilot completion")

        pilot_evidence: Mapping[str, Any] | None = None
        try:
            current_pilot_evidence = self._editor_phase_evidence("pilot")
            pilot_evidence = self.seal_evidence(current_pilot_evidence)
        except ExperimentError as exc:
            blockers.append(f"pilot completion evidence is invalid: {exc}")
        event_pilot_evidence = (
            pilot_event.get("payload", {}).get("evidence")
            if isinstance(pilot_event, Mapping)
            else None
        )
        if pilot_evidence is not None and event_pilot_evidence != pilot_evidence:
            blockers.append("pilot evidence differs from the pilot_complete event")

        pilot_files: list[Mapping[str, Any]] = []
        try:
            pilot_files = self._pilot_execution_evidence_manifest()
        except ExperimentError as exc:
            blockers.append(f"pilot evidence file manifest is invalid: {exc}")

        output_entries, output_blockers = self._screen_output_entry_counts()
        blockers.extend(output_blockers)
        budget_evidence, budget_blockers = self._screen_budget_prerequisite_evidence()
        blockers.extend(budget_blockers)

        evidence = {
            "study_id": state.get("study_id"),
            "stage": stage,
            "final_opened": state.get("final_opened"),
            "selected_candidates": len(state.get("selected_candidates", [])),
            "frozen_patches": len(state.get("frozen_patches", [])),
            "final_source_selection_present": state.get("final_source_selection") is not None,
            "screen_output_entries": output_entries,
            "pilot_completion_event_sha256": (
                pilot_event.get("event_sha256") if pilot_event is not None else None
            ),
            "pilot_completion_evidence": pilot_evidence,
            "pilot_evidence_files": pilot_files,
            "pilot_evidence_files_sha256": canonical_sha256(pilot_files),
            "budget_ledger": budget_evidence,
            "event_count_before": len(events),
            "event_head_before": events[-1].get("event_sha256"),
            "owner_only_paths": owner_only,
        }
        return evidence, blockers

    @staticmethod
    def _path_is_owner_only(path: Path, *, directory: bool = False) -> bool:
        try:
            metadata = path.lstat()
        except OSError:
            return False
        expected_type = (
            stat.S_ISDIR(metadata.st_mode) if directory else stat.S_ISREG(metadata.st_mode)
        )
        return bool(
            not path.is_symlink()
            and expected_type
            and metadata.st_uid == os.geteuid()
            and metadata.st_mode & 0o077 == 0
        )

    def _pilot_execution_evidence_manifest(self) -> list[Mapping[str, Any]]:
        """Hash every pilot session, checkpoint record, and evaluation file."""

        manifest: list[Mapping[str, Any]] = []
        seen: set[str] = set()

        def append_file(
            kind: str, relative: str, session_id: str, round_target: int | None
        ) -> None:
            path = self._owned_regular_file(relative, f"pilot {kind} {session_id}")
            if not self._path_is_owner_only(path):
                raise ExperimentError(f"pilot {kind} is not owner-only: {session_id}")
            if relative in seen:
                raise ExperimentError(f"pilot evidence path is duplicated: {relative}")
            seen.add(relative)
            record: dict[str, Any] = {
                "kind": kind,
                "session_id": session_id,
                "path": relative,
                "sha256": file_sha256(path),
            }
            if round_target is not None:
                record["round"] = round_target
            manifest.append(record)

        for plan in self.session_plan("pilot"):
            session_relative = f"editor_sessions/{plan.session_id}.json"
            session_path = self._owned_regular_file(
                session_relative, f"pilot editor session {plan.session_id}"
            )
            try:
                session = _load_json_object(session_path, f"pilot editor session {plan.session_id}")
            except ExperimentError:
                raise
            append_file("editor_session", session_relative, plan.session_id, None)
            references = session.get("checkpoints")
            if not isinstance(references, list) or len(references) != len(
                plan.required_measurement_rounds
            ):
                raise ExperimentError(f"pilot checkpoint set is invalid: {plan.session_id}")
            for reference, round_target in zip(
                references, plan.required_measurement_rounds, strict=True
            ):
                if not isinstance(reference, Mapping):
                    raise ExperimentError(
                        f"pilot checkpoint reference is invalid: {plan.session_id}"
                    )
                checkpoint_id = reference.get("checkpoint_id")
                checkpoint_relative = reference.get("path")
                if (
                    not isinstance(checkpoint_id, str)
                    or not _is_sha256(checkpoint_id)
                    or not isinstance(checkpoint_relative, str)
                    or reference.get("round_target") != round_target
                ):
                    raise ExperimentError(
                        f"pilot checkpoint identity is invalid: {plan.session_id}"
                    )
                checkpoint_path = self._owned_regular_file(
                    checkpoint_relative, f"pilot checkpoint {plan.session_id}"
                )
                if reference.get("sha256") != file_sha256(checkpoint_path):
                    raise ExperimentError(f"pilot checkpoint hash mismatch: {plan.session_id}")
                append_file(
                    "checkpoint_record", checkpoint_relative, plan.session_id, int(round_target)
                )
                evaluation_relative = f"checkpoint_evaluations/{checkpoint_id}.json"
                append_file(
                    "checkpoint_evaluation",
                    evaluation_relative,
                    plan.session_id,
                    int(round_target),
                )
        return manifest

    def _screen_output_entry_counts(self) -> tuple[Mapping[str, int], list[str]]:
        """Count only post-pilot/screen-owned outputs in shared run directories."""

        phase_scoped = (
            "editor_work",
            "editor_sessions",
            "editor_checkpoints",
            "editor_checkpoint_artifacts",
            "editor_artifacts",
            "aborted_editor_attempts",
            "evaluation_logs",
        )
        screen_only = (
            "screen_evaluations",
            "selection_evidence",
            "final_artifacts",
            "final_artifact_derivations",
            "final_predictions",
            "final_evaluation",
        )
        counts: dict[str, int] = {}
        blockers: list[str] = []
        for name in (*phase_scoped, *screen_only):
            path = self.root / name
            if not path.exists() and not path.is_symlink():
                counts[name] = 0
                continue
            if path.is_symlink() or not path.is_dir():
                counts[name] = -1
                blockers.append(f"{name} is not a regular run-owned directory")
                continue
            if name in screen_only:
                count = sum(1 for _ in path.rglob("*"))
            else:
                count = sum(1 for child in path.iterdir() if child.name.startswith("screen-"))
            counts[name] = count
            if count:
                blockers.append(f"screen output already exists in {name}")
        return counts, blockers

    def _screen_budget_prerequisite_evidence(
        self,
    ) -> tuple[Mapping[str, Any], list[str]]:
        """Bind the no-screen-spend boundary to the anchored default ledger."""

        ledger = Path(DEFAULT_LEDGER_PATH)
        anchor = ledger.with_name(ledger.name + ".anchor.json")
        blockers: list[str] = []
        evidence: dict[str, Any] = {
            "ledger_path": str(ledger),
            "event_count": None,
            "chain_sha256": None,
            "ledger_sha256": None,
            "screen_event_count": None,
            "screen_spent_usd": None,
            "screen_reserved_usd": None,
            "active_reservations": None,
            "owner_only": {"ledger": False, "anchor": False},
        }
        if not ledger.exists() or not anchor.exists():
            blockers.append("anchored API budget ledger is unavailable")
            return evidence, blockers
        ownership = {
            "ledger": self._path_is_owner_only(ledger),
            "anchor": self._path_is_owner_only(anchor),
        }
        evidence["owner_only"] = ownership
        if not all(ownership.values()):
            blockers.append("API budget ledger is not owner-only")
            return evidence, blockers
        try:
            snapshot = BudgetManager(ledger).snapshot()
            raw = ledger.read_bytes()
            anchor_payload = _load_json_object(anchor, "API budget ledger anchor")
            records = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        except (BudgetError, OSError, UnicodeDecodeError, json.JSONDecodeError, ExperimentError):
            blockers.append("API budget ledger failed integrity validation")
            return evidence, blockers
        if (
            anchor_payload.get("events") != len(records)
            or anchor_payload.get("size") != len(raw)
            or not isinstance(anchor_payload.get("chain_sha256"), str)
        ):
            blockers.append("API budget ledger changed during amendment audit")
            return evidence, blockers
        screen_event_count = sum(
            1
            for record in records
            if isinstance(record, Mapping) and record.get("phase") == "screen"
        )
        screen_spent = snapshot.spent_by_phase[BudgetPhase.SCREEN]
        screen_reserved = snapshot.reserved_by_phase[BudgetPhase.SCREEN]
        evidence.update(
            {
                "event_count": len(records),
                "chain_sha256": anchor_payload["chain_sha256"],
                "ledger_sha256": hashlib.sha256(raw).hexdigest(),
                "screen_event_count": screen_event_count,
                "screen_spent_usd": str(screen_spent),
                "screen_reserved_usd": str(screen_reserved),
                "active_reservations": snapshot.active_reservations,
            }
        )
        if screen_event_count:
            blockers.append("screen API ledger activity already exists")
        if screen_spent != 0 or screen_reserved != 0:
            blockers.append("screen API spend or reservation already exists")
        if snapshot.active_reservations:
            blockers.append("API budget ledger has active reservations")
        return evidence, blockers

    def amend_final_source_selection_rule(self, *, execute: bool = False) -> Mapping[str, Any]:
        """Dry-run or explicitly append the legacy-run source-rule amendment.

        This method never migrates during load. It is deliberately usable only
        at ``artifacts_verified`` before any editor/checkpoint/selection/final
        evidence exists. ``execute=False`` is a read-only eligibility report.
        """

        if type(execute) is not bool:
            raise ExperimentError("Protocol amendment execute flag must be boolean")
        self.assert_preregistration_integrity()
        with self._locked():
            self.verify_event_chain()
            state = dict(self.state)
            if state.get("final_source_selection_rule") == _FINAL_SOURCE_SELECTION_RULE:
                amendments = state.get("protocol_amendments")
                source = "hash_chained_amendment" if amendments else "creation_preregistration"
                return {
                    "schema_version": 1,
                    "amendment_id": _FINAL_SOURCE_AMENDMENT_ID,
                    "status": "already_active",
                    "source": source,
                    "executed": False,
                    "eligible": True,
                    "final_source_selection_rule": _FINAL_SOURCE_SELECTION_RULE,
                }

            events = self._verified_event_records()
            evidence, blockers = self._final_source_amendment_prerequisites(events, state)
            payload = {
                "schema_version": 1,
                "amendment_id": _FINAL_SOURCE_AMENDMENT_ID,
                "original_preregistration_event_sha256": events[0]["event_sha256"],
                "config_fingerprint": load_study_config(
                    self.root / "preregistration" / "experiment.yaml"
                ).fingerprint,
                "final_source_selection_rule": _FINAL_SOURCE_SELECTION_RULE,
                "prerequisite_evidence": evidence,
                "prerequisite_evidence_sha256": canonical_sha256(evidence),
            }
            report: dict[str, Any] = {
                "schema_version": 1,
                "amendment_id": _FINAL_SOURCE_AMENDMENT_ID,
                "status": "eligible" if not blockers else "ineligible",
                "executed": False,
                "eligible": not blockers,
                "blockers": blockers,
                "final_source_selection_rule": _FINAL_SOURCE_SELECTION_RULE,
                "prerequisite_evidence": evidence,
                "prerequisite_evidence_sha256": payload["prerequisite_evidence_sha256"],
                "event_payload_sha256": canonical_sha256(payload),
            }
            if not execute:
                return report
            if blockers:
                raise ExperimentError(
                    "Protocol amendment prerequisites failed: " + "; ".join(blockers)
                )

            event_path = self.root / self.EVENT_FILE
            original_event_bytes = event_path.stat().st_size
            event_sha256 = self._append_event("protocol_amended", payload)
            state["final_source_selection_rule"] = _FINAL_SOURCE_SELECTION_RULE
            state["protocol_amendments"] = [
                {
                    "schema_version": 1,
                    "amendment_id": _FINAL_SOURCE_AMENDMENT_ID,
                    "event_sha256": event_sha256,
                    "payload_sha256": canonical_sha256(payload),
                }
            ]
            state["updated_unix"] = time.time()
            try:
                _atomic_json(self.root / self.STATE_FILE, state)
            except Exception:
                # Restore the exact pre-transaction event length if the atomic
                # state projection could not be published.
                with event_path.open("r+b") as handle:
                    handle.truncate(original_event_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                raise
            self.verify_event_chain()
            return {
                **report,
                "status": "applied",
                "executed": True,
                "event_sha256": event_sha256,
                "state_sha256": file_sha256(self.root / self.STATE_FILE),
            }

    def _verified_event_records(self) -> list[Mapping[str, Any]]:
        """Read the event log only after ``verify_event_chain`` succeeds."""

        records: list[Mapping[str, Any]] = []
        with (self.root / self.EVENT_FILE).open("r", encoding="utf-8") as handle:
            for line in handle:
                value = json.loads(line)
                if not isinstance(value, Mapping):
                    raise ExperimentError("Verified event log changed while locked")
                records.append(value)
        if not records:
            raise ExperimentError("Verified event log is empty")
        return records

    def _final_source_amendment_prerequisites(
        self,
        events: Sequence[Mapping[str, Any]],
        state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], list[str]]:
        protected_directories = (
            "editor_sessions",
            "editor_checkpoints",
            "editor_checkpoint_artifacts",
            "editor_artifacts",
            "checkpoint_evaluations",
            "screen_evaluations",
            "selection_evidence",
            "final_artifacts",
            "final_artifact_derivations",
            "final_predictions",
            "final_evaluation",
        )
        protected_counts: dict[str, int] = {}
        blockers: list[str] = []
        for name in protected_directories:
            path = self.root / name
            if not path.exists() and not path.is_symlink():
                protected_counts[name] = 0
                continue
            if path.is_symlink() or not path.is_dir():
                protected_counts[name] = -1
                blockers.append(f"{name} is not a regular run-owned directory")
                continue
            protected_counts[name] = sum(1 for _ in path.rglob("*"))
            if protected_counts[name]:
                blockers.append(f"{name} is not empty")

        owner_paths = {
            "run_root": self.root,
            "state": self.root / self.STATE_FILE,
            "events": self.root / self.EVENT_FILE,
            "lock": self.root / self.LOCK_FILE,
        }
        owner_only: dict[str, bool] = {}
        effective_uid = os.geteuid()
        for name, path in owner_paths.items():
            try:
                metadata = path.lstat()
            except OSError:
                owner_only[name] = False
                blockers.append(f"{name} path is unavailable")
                continue
            expected_type = path.is_dir() if name == "run_root" else path.is_file()
            safe = (
                not path.is_symlink()
                and expected_type
                and metadata.st_uid == effective_uid
                and metadata.st_mode & 0o077 == 0
            )
            owner_only[name] = safe
            if not safe:
                blockers.append(f"{name} path is not owner-only")

        stage = str(state.get("stage", ""))
        if stage != RunStage.ARTIFACTS_VERIFIED.value:
            blockers.append("stage is not artifacts_verified")
        if state.get("final_opened") is not False:
            blockers.append("final data was opened")
        selected = state.get("selected_candidates")
        frozen = state.get("frozen_patches")
        if not isinstance(selected, list) or selected:
            blockers.append("candidate selection already exists")
        if not isinstance(frozen, list) or frozen:
            blockers.append("frozen artifacts already exist")
        if state.get("final_source_selection") is not None:
            blockers.append("final source selection already exists")
        if state.get("final_source_selection_rule") is not None:
            blockers.append("source-selection rule state is already populated")
        if state.get("protocol_amendments") not in (None, []):
            blockers.append("another protocol amendment is already recorded")

        allowed_events = {
            "preregistered",
            "dataset_manifest_registered",
            "stage_advanced",
        }
        unexpected_events = sorted(
            {
                str(event.get("event_type"))
                for event in events
                if event.get("event_type") not in allowed_events
            }
        )
        if unexpected_events:
            blockers.append("unexpected pre-amendment events: " + ",".join(unexpected_events))

        editor_api_calls = 0
        editor_entry_count = sum(
            protected_counts[name]
            for name in (
                "editor_sessions",
                "editor_checkpoints",
                "editor_checkpoint_artifacts",
                "editor_artifacts",
            )
            if protected_counts[name] > 0
        )
        if editor_entry_count:
            editor_api_calls = editor_entry_count
            blockers.append("run-owned editor/API evidence already exists")

        evidence = {
            "study_id": state.get("study_id"),
            "stage": stage,
            "final_opened": state.get("final_opened"),
            "editor_api_calls": editor_api_calls,
            "selected_candidates": len(selected) if isinstance(selected, list) else -1,
            "frozen_patches": len(frozen) if isinstance(frozen, list) else -1,
            "final_source_selection_present": state.get("final_source_selection") is not None,
            "protected_output_entries": protected_counts,
            "event_count_before": len(events),
            "event_head_before": events[-1].get("event_sha256"),
            "owner_only_paths": owner_only,
        }
        return evidence, blockers

    def record_dataset_manifest(self, manifest_path: str | Path) -> Mapping[str, str]:
        """Register exact final split fingerprints before any editor session."""

        if self.stage not in {RunStage.PREREGISTERED, RunStage.ARTIFACTS_VERIFIED}:
            raise ExperimentError("Dataset locks must be registered before baselines")
        path = Path(manifest_path).expanduser().resolve()
        try:
            relative = path.relative_to(self.root)
        except ValueError as exc:
            raise ExperimentError("Dataset manifest must be owned by the study run") from exc
        if path.is_symlink() or not path.is_file():
            raise ExperimentError("Dataset manifest must be a regular non-symlink file")
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
            raise ExperimentError("Dataset manifest schema is invalid")
        expected_sources = {
            "gsm8k": self.config.raw["data"]["gsm8k"],
            "ifeval": self.config.raw["data"]["ifeval_final"],
        }
        sources = payload.get("sources")
        if not isinstance(sources, Mapping):
            raise ExperimentError("Dataset manifest lacks pinned sources")
        for name, expected in expected_sources.items():
            observed = sources.get(name)
            if not isinstance(observed, Mapping) or any(
                observed.get(key) != expected[key] for key in ("repo_id", "revision")
            ):
                raise ExperimentError(f"Dataset source pin mismatch: {name}")
        files = payload.get("files")
        if not isinstance(files, Mapping):
            raise ExperimentError("Dataset manifest lacks files")
        fingerprints: dict[str, str] = {}
        for task, key, expected_count in (
            ("gsm8k", "gsm8k_final", 1319),
            ("ifeval", "ifeval_final", 541),
        ):
            record = files.get(key)
            if not isinstance(record, Mapping) or not isinstance(record.get("path"), str):
                raise ExperimentError(f"Dataset manifest lacks {key}")
            dataset_path = (path.parent / str(record["path"])).resolve()
            try:
                dataset_path.relative_to(self.root)
            except ValueError as exc:
                raise ExperimentError("Final dataset path escapes the study run") from exc
            if dataset_path.is_symlink() or not dataset_path.is_file():
                raise ExperimentError(f"Final dataset file is unavailable: {key}")
            examples = read_jsonl(dataset_path)
            observed = fingerprint_examples(key, "final", examples)
            if (
                observed.count != expected_count
                or record.get("count") != observed.count
                or record.get("sha256") != observed.sha256
                or record.get("id_sha256") != observed.id_sha256
                or record.get("split") != "final"
            ):
                raise ExperimentError(f"Final dataset fingerprint mismatch: {key}")
            fingerprints[task] = observed.sha256
        with self._locked():
            state = dict(self.state)
            if state.get("dataset_manifest") is not None:
                raise ExperimentError("Dataset manifest has already been registered")
            state["dataset_manifest"] = {
                "path": str(relative),
                "sha256": file_sha256(path),
                "fingerprints": fingerprints,
            }
            state["updated_unix"] = time.time()
            _atomic_json(self.root / self.STATE_FILE, state)
            self._append_event(
                "dataset_manifest_registered",
                {
                    "path": str(relative),
                    "sha256": file_sha256(path),
                    "fingerprints": fingerprints,
                },
            )
        return fingerprints

    def final_dataset_fingerprints(self) -> Mapping[str, str]:
        record, _ = self._registered_dataset_manifest()
        fingerprints = record.get("fingerprints")
        if not isinstance(fingerprints, Mapping) or set(fingerprints) != {"gsm8k", "ifeval"}:
            raise ExperimentError("Registered final dataset fingerprints are invalid")
        return {str(key): str(value) for key, value in fingerprints.items()}

    def final_dataset_records(self, task: str) -> tuple[list[Mapping[str, Any]], str]:
        """Load and re-fingerprint the registered final split for the evaluator."""

        if task not in {"gsm8k", "ifeval"}:
            raise ExperimentError(f"Unknown final task: {task}")
        record, manifest = self._registered_dataset_manifest()
        files = manifest.get("files")
        if not isinstance(files, Mapping):
            raise ExperimentError("Registered dataset manifest lacks files")
        key = "gsm8k_final" if task == "gsm8k" else "ifeval_final"
        file_record = files.get(key)
        if not isinstance(file_record, Mapping) or not isinstance(file_record.get("path"), str):
            raise ExperimentError(f"Registered dataset manifest lacks {key}")
        manifest_path = (self.root / str(record["path"])).resolve()
        dataset_path = (manifest_path.parent / str(file_record["path"])).resolve()
        try:
            dataset_path.relative_to(self.root)
        except ValueError as exc:
            raise ExperimentError("Registered final dataset escapes the run") from exc
        if dataset_path.is_symlink() or not dataset_path.is_file():
            raise ExperimentError("Registered final dataset is unavailable")
        examples = read_jsonl(dataset_path)
        observed = fingerprint_examples(key, "final", examples)
        expected = self.final_dataset_fingerprints()[task]
        if observed.sha256 != expected:
            raise ExperimentError("Registered final dataset was modified")
        rows: list[Mapping[str, Any]] = []
        for example in examples:
            if task == "gsm8k":
                if example.target is None:
                    raise ExperimentError("GSM8K final record has no answer")
                rows.append(
                    {
                        "item_id": example.example_id,
                        "prompt": example.prompt,
                        "answer": example.target,
                    }
                )
            else:
                official = example.metadata.get("official_record")
                if not isinstance(official, Mapping):
                    raise ExperimentError("IFEval final record lacks official metadata")
                rows.append({**dict(official), "item_id": example.example_id})
        return rows, expected

    def _registered_dataset_manifest(self) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        record = self.state.get("dataset_manifest")
        if not isinstance(record, Mapping):
            raise ExperimentError("No final dataset manifest is registered")
        path = (self.root / str(record.get("path", ""))).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ExperimentError("Registered dataset manifest escapes the run") from exc
        if path.is_symlink() or not path.is_file():
            raise ExperimentError("Registered dataset manifest is unavailable")
        if file_sha256(path) != record.get("sha256"):
            raise ExperimentError("Registered dataset manifest was modified")
        try:
            with path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExperimentError("Registered dataset manifest is invalid") from exc
        if not isinstance(manifest, Mapping):
            raise ExperimentError("Registered dataset manifest is not an object")
        return record, manifest

    def verify_event_chain(self) -> None:
        previous = "0" * 64
        path = self.root / self.EVENT_FILE
        if not path.exists():
            raise ExperimentError("Missing run event log")
        events: list[Mapping[str, Any]] = []
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        raise ExperimentError(f"Blank event at line {line_number}")
                    raw = json.loads(line)
                    if not isinstance(raw, dict) or set(raw) != {
                        "event_type",
                        "payload",
                        "previous_sha256",
                        "time_unix",
                        "event_sha256",
                    }:
                        raise ExperimentError(f"Invalid event schema at line {line_number}")
                    event = dict(raw)
                    claimed = event.pop("event_sha256")
                    if not isinstance(claimed, str) or not _is_sha256(claimed):
                        raise ExperimentError(f"Invalid event hash at line {line_number}")
                    if event.get("previous_sha256") != previous:
                        raise ExperimentError(f"Broken event chain at line {line_number}")
                    if (
                        not isinstance(event.get("event_type"), str)
                        or not isinstance(event.get("payload"), Mapping)
                        or not _is_finite_number(event.get("time_unix"))
                    ):
                        raise ExperimentError(f"Invalid event fields at line {line_number}")
                    observed = hashlib.sha256(canonical_json(event).encode("utf-8")).hexdigest()
                    if claimed != observed:
                        raise ExperimentError(f"Modified event at line {line_number}")
                    previous = claimed
                    events.append(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError) as exc:
            raise ExperimentError("Run event log is unreadable or malformed") from exc

        if not events or events[0].get("event_type") != "preregistered":
            raise ExperimentError("Run event log has no preregistration root")
        state = self.state
        preregistration = events[0].get("payload")
        assert isinstance(preregistration, Mapping)
        original_expected = {
            "study_id": state.get("study_id"),
            "config_fingerprint": load_study_config(
                self.root / "preregistration" / "experiment.yaml"
            ).fingerprint,
            "experiment_config_sha256": state.get("experiment_config_sha256"),
            "model_config_sha256": state.get("model_config_sha256"),
        }
        modern_expected = {
            **original_expected,
            "final_source_selection_rule": _FINAL_SOURCE_SELECTION_RULE,
        }
        if dict(preregistration) == original_expected:
            rule_preregistered_at_creation = False
        elif dict(preregistration) == modern_expected:
            rule_preregistered_at_creation = True
        else:
            raise ExperimentError("Preregistration event does not match run state")

        derived_stage = RunStage.PREREGISTERED
        for index, event in enumerate(events[1:], start=2):
            if event.get("event_type") != "stage_advanced":
                continue
            payload = event.get("payload")
            assert isinstance(payload, Mapping)
            if set(payload) != {"from", "to", "evidence"}:
                raise ExperimentError(f"Invalid stage event at line {index}")
            try:
                source = RunStage(str(payload["from"]))
                target = RunStage(str(payload["to"]))
            except ValueError as exc:
                raise ExperimentError(f"Unknown stage in event at line {index}") from exc
            if source is not derived_stage or _NEXT_STAGE.get(source) is not target:
                raise ExperimentError(f"Invalid stage sequence at line {index}")
            evidence = payload.get("evidence")
            if not isinstance(evidence, Mapping):
                raise ExperimentError(f"Stage event lacks evidence at line {index}")
            evidence_body = {
                str(key): value for key, value in evidence.items() if key != "evidence_sha256"
            }
            if evidence.get("evidence_sha256") != canonical_sha256(evidence_body):
                raise ExperimentError(f"Stage evidence is invalid at line {index}")
            derived_stage = target
        try:
            state_stage = RunStage(str(state.get("stage")))
        except ValueError as exc:
            raise ExperimentError("Run state has an unknown stage") from exc
        if derived_stage is not state_stage:
            raise ExperimentError("Run state stage does not match its event chain")
        if bool(state.get("final_opened")) != (derived_stage is RunStage.FINAL_COMPLETE):
            raise ExperimentError("Run final-access state does not match its event chain")
        self._assert_protocol_amendment_chain(
            events,
            state,
            rule_preregistered_at_creation=rule_preregistered_at_creation,
        )
        self._assert_pilot_execution_amendment_chain(events, state)
        self._assert_screen_execution_amendment_chain(events, state)

        dataset_events = [
            event for event in events if event.get("event_type") == "dataset_manifest_registered"
        ]
        dataset_state = state.get("dataset_manifest")
        if dataset_state is None:
            if dataset_events:
                raise ExperimentError("Dataset event exists without registered state")
        elif (
            not isinstance(dataset_state, Mapping)
            or len(dataset_events) != 1
            or dataset_events[0].get("payload") != dataset_state
        ):
            raise ExperimentError("Registered dataset state does not match its event chain")

        selection_events = [
            event for event in events if event.get("event_type") == "candidates_selected"
        ]
        selected_state = state.get("selected_candidates")
        if not selected_state:
            if selection_events:
                raise ExperimentError("Selection event exists without selected state")
        else:
            provenance = state.get("selection_provenance")
            payload = selection_events[0].get("payload") if len(selection_events) == 1 else None
            if (
                not isinstance(selected_state, list)
                or not isinstance(provenance, Mapping)
                or not isinstance(payload, Mapping)
                or payload.get("candidates") != selected_state
                or payload.get("selection_mode") != provenance.get("mode")
                or payload.get("evidence_sha256") != provenance.get("evidence_sha256")
            ):
                raise ExperimentError("Selected candidate state does not match its event chain")
            selection_mode = provenance.get("mode")
            selection_reference = provenance.get("selection_evidence")
            if selection_mode == _RUN_OWNED_SELECTION_MODE:
                if (
                    not isinstance(selection_reference, Mapping)
                    or payload.get("selection_evidence") != selection_reference
                    or provenance.get("evidence_sha256") != selection_reference.get("sha256")
                ):
                    raise ExperimentError(
                        "Run-owned candidate selection lacks bound selection evidence"
                    )
                artifact_candidates = [
                    dataclasses.asdict(item)
                    for item in self._selected_candidates_from_selection_evidence(
                        selection_reference
                    )
                ]
                if artifact_candidates != selected_state:
                    raise ExperimentError(
                        "Selected candidates do not derive from selection evidence"
                    )
            elif selection_reference is not None or payload.get("selection_evidence") is not None:
                raise ExperimentError("Exploratory selection may not bind hidden evidence")

        freeze_events = [
            event for event in events if event.get("event_type") == "final_patches_recorded"
        ]
        frozen_state = state.get("frozen_patches")
        source_selection_state = state.get("final_source_selection")
        if not frozen_state:
            if freeze_events or source_selection_state is not None:
                raise ExperimentError("Frozen-patch lineage exists without frozen artifact state")
        elif (
            not isinstance(frozen_state, list)
            or not isinstance(source_selection_state, Mapping)
            or len(freeze_events) != 1
            or freeze_events[0].get("payload")
            != {
                "patches": frozen_state,
                "source_selection": source_selection_state,
            }
        ):
            raise ExperimentError(
                "Frozen-patch state or source lineage does not match its event chain"
            )
        else:
            self._assert_frozen_lineage_files(frozen_state)

    def _assert_protocol_amendment_chain(
        self,
        events: Sequence[Mapping[str, Any]],
        state: Mapping[str, Any],
        *,
        rule_preregistered_at_creation: bool,
    ) -> None:
        amendment_events = [
            (index, event)
            for index, event in enumerate(events)
            if event.get("event_type") == "protocol_amended"
        ]
        state_amendments = state.get("protocol_amendments")
        if rule_preregistered_at_creation:
            if (
                state.get("final_source_selection_rule") != _FINAL_SOURCE_SELECTION_RULE
                or state_amendments != []
                or amendment_events
            ):
                raise ExperimentError("Creation-time source-selection rule state is inconsistent")
            return

        if not amendment_events:
            if state.get("final_source_selection_rule") is not None or state_amendments not in (
                None,
                [],
            ):
                raise ExperimentError("Legacy run claims an unrecorded protocol amendment")
            return
        if len(amendment_events) != 1:
            raise ExperimentError("Protocol source-rule amendment must occur exactly once")
        index, event = amendment_events[0]
        payload = event.get("payload")
        if not isinstance(payload, Mapping) or set(payload) != {
            "schema_version",
            "amendment_id",
            "original_preregistration_event_sha256",
            "config_fingerprint",
            "final_source_selection_rule",
            "prerequisite_evidence",
            "prerequisite_evidence_sha256",
        }:
            raise ExperimentError("Protocol amendment event schema is invalid")
        evidence = payload.get("prerequisite_evidence")
        if (
            payload.get("schema_version") != 1
            or payload.get("amendment_id") != _FINAL_SOURCE_AMENDMENT_ID
            or payload.get("original_preregistration_event_sha256") != events[0].get("event_sha256")
            or payload.get("config_fingerprint")
            != load_study_config(self.root / "preregistration" / "experiment.yaml").fingerprint
            or payload.get("final_source_selection_rule") != _FINAL_SOURCE_SELECTION_RULE
            or not isinstance(evidence, Mapping)
            or payload.get("prerequisite_evidence_sha256") != canonical_sha256(evidence)
        ):
            raise ExperimentError("Protocol amendment event binding is invalid")
        expected_evidence_keys = {
            "study_id",
            "stage",
            "final_opened",
            "editor_api_calls",
            "selected_candidates",
            "frozen_patches",
            "final_source_selection_present",
            "protected_output_entries",
            "event_count_before",
            "event_head_before",
            "owner_only_paths",
        }
        protected = evidence.get("protected_output_entries")
        ownership = evidence.get("owner_only_paths")
        if (
            set(evidence) != expected_evidence_keys
            or evidence.get("study_id") != state.get("study_id")
            or evidence.get("stage") != RunStage.ARTIFACTS_VERIFIED.value
            or evidence.get("final_opened") is not False
            or evidence.get("editor_api_calls") != 0
            or evidence.get("selected_candidates") != 0
            or evidence.get("frozen_patches") != 0
            or evidence.get("final_source_selection_present") is not False
            or not isinstance(protected, Mapping)
            or any(type(value) is not int or value != 0 for value in protected.values())
            or evidence.get("event_count_before") != index
            or evidence.get("event_head_before") != event.get("previous_sha256")
            or not isinstance(ownership, Mapping)
            or not ownership
            or any(value is not True for value in ownership.values())
        ):
            raise ExperimentError("Protocol amendment prerequisites are invalid")

        stage_at_amendment = RunStage.PREREGISTERED
        allowed_pre_amendment_events = {
            "preregistered",
            "dataset_manifest_registered",
            "stage_advanced",
        }
        for preceding in events[:index]:
            if preceding.get("event_type") not in allowed_pre_amendment_events:
                raise ExperimentError("Protocol amendment followed disallowed run activity")
            if preceding.get("event_type") == "stage_advanced":
                preceding_payload = preceding.get("payload")
                assert isinstance(preceding_payload, Mapping)
                stage_at_amendment = RunStage(str(preceding_payload["to"]))
        if stage_at_amendment is not RunStage.ARTIFACTS_VERIFIED:
            raise ExperimentError("Protocol amendment occurred outside artifacts_verified")

        expected_state_amendment = [
            {
                "schema_version": 1,
                "amendment_id": _FINAL_SOURCE_AMENDMENT_ID,
                "event_sha256": event.get("event_sha256"),
                "payload_sha256": canonical_sha256(payload),
            }
        ]
        if (
            state.get("final_source_selection_rule") != _FINAL_SOURCE_SELECTION_RULE
            or state_amendments != expected_state_amendment
        ):
            raise ExperimentError("Protocol amendment state does not match its event")

    def _assert_pilot_execution_amendment_chain(
        self,
        events: Sequence[Mapping[str, Any]],
        state: Mapping[str, Any],
    ) -> None:
        amendment_events = [
            (index, event)
            for index, event in enumerate(events)
            if event.get("event_type") == "pilot_execution_amended"
        ]
        state_policy = state.get("pilot_execution_policy")
        state_amendment = state.get("pilot_execution_amendment")
        if not amendment_events:
            if state_policy is not None or state_amendment is not None:
                raise ExperimentError("Run claims an unrecorded pilot execution amendment")
            return
        if len(amendment_events) != 1:
            raise ExperimentError("Pilot execution amendment must occur exactly once")

        index, event = amendment_events[0]
        payload = event.get("payload")
        expected_payload_keys = {
            "schema_version",
            "amendment_id",
            "original_preregistration_event_sha256",
            "config_fingerprint",
            "policy",
            "policy_sha256",
            "prerequisite_evidence",
            "prerequisite_evidence_sha256",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected_payload_keys:
            raise ExperimentError("Pilot execution amendment event schema is invalid")
        policy = payload.get("policy")
        evidence = payload.get("prerequisite_evidence")
        if (
            payload.get("schema_version") != 1
            or payload.get("amendment_id") != _PILOT_EXECUTION_AMENDMENT_ID
            or payload.get("original_preregistration_event_sha256") != events[0].get("event_sha256")
            or payload.get("config_fingerprint") != self.config.fingerprint
            or not isinstance(policy, Mapping)
            or dict(policy) != dict(_PILOT_EXECUTION_POLICY)
            or payload.get("policy_sha256") != canonical_sha256(policy)
            or not isinstance(evidence, Mapping)
            or payload.get("prerequisite_evidence_sha256") != canonical_sha256(evidence)
        ):
            raise ExperimentError("Pilot execution amendment event binding is invalid")

        expected_evidence_keys = {
            "study_id",
            "stage",
            "final_opened",
            "selected_candidates",
            "frozen_patches",
            "protected_output_entries",
            "baseline_sha256",
            "native_gate_sha256",
            "event_count_before",
            "event_head_before",
            "owner_only_paths",
        }
        protected = evidence.get("protected_output_entries")
        baseline_hashes = evidence.get("baseline_sha256")
        gate_hashes = evidence.get("native_gate_sha256")
        ownership = evidence.get("owner_only_paths")
        conditions = [str(item) for item in _PILOT_EXECUTION_POLICY["conditions"]]
        if (
            set(evidence) != expected_evidence_keys
            or evidence.get("study_id") != state.get("study_id")
            or evidence.get("stage") != RunStage.BASELINES_COMPLETE.value
            or evidence.get("final_opened") is not False
            or evidence.get("selected_candidates") != 0
            or evidence.get("frozen_patches") != 0
            or not isinstance(protected, Mapping)
            or any(type(value) is not int or value != 0 for value in protected.values())
            or not isinstance(baseline_hashes, Mapping)
            or set(baseline_hashes) != set(conditions)
            or not isinstance(gate_hashes, Mapping)
            or set(gate_hashes) != set(conditions)
            or evidence.get("event_count_before") != index
            or evidence.get("event_head_before") != event.get("previous_sha256")
            or not isinstance(ownership, Mapping)
            or not ownership
            or any(value is not True for value in ownership.values())
        ):
            raise ExperimentError("Pilot execution amendment prerequisites are invalid")
        for condition in conditions:
            baseline = self.root / "baselines" / f"{condition}.json"
            gate = self.root / "native_editability_gates" / f"{condition}.json"
            if (
                baseline.is_symlink()
                or not baseline.is_file()
                or baseline_hashes.get(condition) != file_sha256(baseline)
                or gate.is_symlink()
                or not gate.is_file()
                or gate_hashes.get(condition) != file_sha256(gate)
            ):
                raise ExperimentError("Pilot amendment inputs changed after authorization")

        stage_at_amendment = RunStage.PREREGISTERED
        for preceding in events[:index]:
            if preceding.get("event_type") == "stage_advanced":
                preceding_payload = preceding.get("payload")
                assert isinstance(preceding_payload, Mapping)
                stage_at_amendment = RunStage(str(preceding_payload["to"]))
        if stage_at_amendment is not RunStage.BASELINES_COMPLETE:
            raise ExperimentError("Pilot execution amendment occurred outside baselines_complete")

        expected_state_amendment = {
            "schema_version": 1,
            "amendment_id": _PILOT_EXECUTION_AMENDMENT_ID,
            "event_sha256": event.get("event_sha256"),
            "payload_sha256": canonical_sha256(payload),
        }
        if state_policy != _PILOT_EXECUTION_POLICY or state_amendment != expected_state_amendment:
            raise ExperimentError("Pilot execution amendment state does not match its event")

    def _assert_screen_execution_amendment_chain(
        self,
        events: Sequence[Mapping[str, Any]],
        state: Mapping[str, Any],
    ) -> None:
        amendment_events = [
            (index, event)
            for index, event in enumerate(events)
            if event.get("event_type") == "screen_execution_amended"
        ]
        state_policy = state.get("screen_execution_policy")
        state_amendment = state.get("screen_execution_amendment")
        if not amendment_events:
            if state_policy is not None or state_amendment is not None:
                raise ExperimentError("Run claims an unrecorded screen execution amendment")
            return
        if len(amendment_events) != 1:
            raise ExperimentError("Screen execution amendment must occur exactly once")

        index, event = amendment_events[0]
        payload = event.get("payload")
        expected_payload_keys = {
            "schema_version",
            "amendment_id",
            "original_preregistration_event_sha256",
            "config_fingerprint",
            "policy",
            "policy_sha256",
            "prerequisite_evidence",
            "prerequisite_evidence_sha256",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected_payload_keys:
            raise ExperimentError("Screen execution amendment event schema is invalid")
        policy = payload.get("policy")
        evidence = payload.get("prerequisite_evidence")
        if (
            payload.get("schema_version") != 1
            or payload.get("amendment_id") != _SCREEN_EXECUTION_AMENDMENT_ID
            or payload.get("original_preregistration_event_sha256") != events[0].get("event_sha256")
            or payload.get("config_fingerprint") != self.config.fingerprint
            or not isinstance(policy, Mapping)
            or dict(policy) != dict(_SCREEN_EXECUTION_POLICY)
            or payload.get("policy_sha256") != canonical_sha256(policy)
            or not isinstance(evidence, Mapping)
            or payload.get("prerequisite_evidence_sha256") != canonical_sha256(evidence)
        ):
            raise ExperimentError("Screen execution amendment event binding is invalid")

        expected_evidence_keys = {
            "study_id",
            "stage",
            "final_opened",
            "selected_candidates",
            "frozen_patches",
            "final_source_selection_present",
            "screen_output_entries",
            "pilot_completion_event_sha256",
            "pilot_completion_evidence",
            "pilot_evidence_files",
            "pilot_evidence_files_sha256",
            "budget_ledger",
            "event_count_before",
            "event_head_before",
            "owner_only_paths",
        }
        outputs = evidence.get("screen_output_entries")
        ownership = evidence.get("owner_only_paths")
        pilot_files = evidence.get("pilot_evidence_files")
        pilot_evidence = evidence.get("pilot_completion_evidence")
        budget_evidence = evidence.get("budget_ledger")
        if (
            set(evidence) != expected_evidence_keys
            or evidence.get("study_id") != state.get("study_id")
            or evidence.get("stage") != RunStage.PILOT_COMPLETE.value
            or evidence.get("final_opened") is not False
            or evidence.get("selected_candidates") != 0
            or evidence.get("frozen_patches") != 0
            or evidence.get("final_source_selection_present") is not False
            or not isinstance(outputs, Mapping)
            or not outputs
            or any(type(value) is not int or value != 0 for value in outputs.values())
            or not isinstance(ownership, Mapping)
            or not ownership
            or any(value is not True for value in ownership.values())
            or not isinstance(pilot_files, list)
            or not pilot_files
            or evidence.get("pilot_evidence_files_sha256") != canonical_sha256(pilot_files)
            or not isinstance(pilot_evidence, Mapping)
            or pilot_evidence.get("evidence_sha256")
            != canonical_sha256(
                {
                    str(key): value
                    for key, value in pilot_evidence.items()
                    if key != "evidence_sha256"
                }
            )
            or not isinstance(budget_evidence, Mapping)
            or evidence.get("event_count_before") != index
            or evidence.get("event_head_before") != event.get("previous_sha256")
        ):
            raise ExperimentError("Screen execution amendment prerequisites are invalid")

        if index < 1:
            raise ExperimentError("Screen amendment has no pilot completion predecessor")
        pilot_event = events[index - 1]
        pilot_payload = pilot_event.get("payload")
        if (
            pilot_event.get("event_type") != "stage_advanced"
            or not isinstance(pilot_payload, Mapping)
            or pilot_payload.get("to") != RunStage.PILOT_COMPLETE.value
            or pilot_payload.get("evidence") != pilot_evidence
            or evidence.get("pilot_completion_event_sha256") != pilot_event.get("event_sha256")
        ):
            raise ExperimentError("Screen amendment is not bound to pilot completion")

        current_manifest = self._pilot_execution_evidence_manifest()
        if current_manifest != pilot_files:
            raise ExperimentError("Pilot evidence files changed after screen authorization")
        self._assert_screen_budget_prefix(budget_evidence)

        stage_at_amendment = RunStage.PREREGISTERED
        for preceding in events[:index]:
            if preceding.get("event_type") == "stage_advanced":
                preceding_payload = preceding.get("payload")
                assert isinstance(preceding_payload, Mapping)
                stage_at_amendment = RunStage(str(preceding_payload["to"]))
        if stage_at_amendment is not RunStage.PILOT_COMPLETE:
            raise ExperimentError("Screen execution amendment occurred outside pilot_complete")

        expected_state_amendment = {
            "schema_version": 1,
            "amendment_id": _SCREEN_EXECUTION_AMENDMENT_ID,
            "event_sha256": event.get("event_sha256"),
            "payload_sha256": canonical_sha256(payload),
        }
        if state_policy != _SCREEN_EXECUTION_POLICY or state_amendment != expected_state_amendment:
            raise ExperimentError("Screen execution amendment state does not match its event")

    def _assert_screen_budget_prefix(self, evidence: Mapping[str, Any]) -> None:
        expected_keys = {
            "ledger_path",
            "event_count",
            "chain_sha256",
            "ledger_sha256",
            "screen_event_count",
            "screen_spent_usd",
            "screen_reserved_usd",
            "active_reservations",
            "owner_only",
        }
        ownership = evidence.get("owner_only")
        event_count = evidence.get("event_count")
        chain_sha256 = evidence.get("chain_sha256")
        ledger_sha256 = evidence.get("ledger_sha256")
        if (
            set(evidence) != expected_keys
            or evidence.get("ledger_path") != str(DEFAULT_LEDGER_PATH)
            or not isinstance(event_count, int)
            or isinstance(event_count, bool)
            or event_count < 0
            or not isinstance(chain_sha256, str)
            or not _is_sha256(chain_sha256)
            or not isinstance(ledger_sha256, str)
            or not _is_sha256(ledger_sha256)
            or evidence.get("screen_event_count") != 0
            or evidence.get("screen_spent_usd") != "0"
            or evidence.get("screen_reserved_usd") != "0"
            or evidence.get("active_reservations") != 0
            or not isinstance(ownership, Mapping)
            or ownership != {"ledger": True, "anchor": True}
        ):
            raise ExperimentError("Screen amendment budget boundary is invalid")

        ledger = Path(DEFAULT_LEDGER_PATH)
        anchor = ledger.with_name(ledger.name + ".anchor.json")
        if not self._path_is_owner_only(ledger) or not self._path_is_owner_only(anchor):
            raise ExperimentError("Screen amendment budget ledger is no longer owner-only")
        try:
            BudgetManager(ledger).snapshot()
            raw_lines = ledger.read_bytes().splitlines(keepends=True)
            prefix = b"".join(raw_lines[:event_count])
            prefix_records = [json.loads(line) for line in raw_lines[:event_count]]
        except (BudgetError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExperimentError("Screen amendment budget ledger failed validation") from exc
        if len(raw_lines) < event_count or hashlib.sha256(prefix).hexdigest() != evidence.get(
            "ledger_sha256"
        ):
            raise ExperimentError("Screen amendment budget ledger prefix changed")
        expected_head = "0" * 64 if not prefix_records else prefix_records[-1].get("event_sha256")
        if expected_head != evidence.get("chain_sha256") or any(
            isinstance(record, Mapping) and record.get("phase") == "screen"
            for record in prefix_records
        ):
            raise ExperimentError("Screen amendment budget ledger prefix is invalid")

    def _assert_frozen_lineage_files(self, patches: Sequence[Any]) -> None:
        """Recheck durable lineage sidecar hashes after the freeze event.

        Artifact bytes are rechecked by FinalEvaluator so its public failure
        remains DatasetIntegrityError; this boundary owns the lineage files.
        """

        for patch in patches:
            if not isinstance(patch, Mapping) or set(patch) != _FROZEN_PATCH_KEYS:
                raise ExperimentError("Frozen artifact state has an invalid lineage schema")
            pair = (str(patch.get("format_id", "")), str(patch.get("arm", "")))
            edit_path = self._owned_regular_file(
                str(patch.get("edit_manifest_path", "")),
                f"frozen edit manifest {pair}",
            )
            edit_payload = _load_json_object(edit_path, f"frozen edit manifest {pair}")
            entries = edit_payload.get("entries")
            if not isinstance(entries, list) or canonical_sha256(entries) != patch.get(
                "edit_manifest_sha256"
            ):
                raise ExperimentError(f"Frozen edit manifest changed after publication: {pair}")
            derivation_path = self._owned_regular_file(
                str(patch.get("derivation_manifest_path", "")),
                f"frozen derivation manifest {pair}",
            )
            if file_sha256(derivation_path) != patch.get("derivation_manifest_sha256"):
                raise ExperimentError(
                    f"Frozen derivation manifest changed after publication: {pair}"
                )

    def advance(self, target: RunStage, evidence: Mapping[str, Any]) -> None:
        """Advance exactly one stage; callers supply hashes/counts as evidence."""

        self.assert_preregistration_integrity()
        with self._locked():
            self.verify_event_chain()
            current_state = dict(self.state)
            current = RunStage(str(current_state["stage"]))
            expected = _NEXT_STAGE.get(current)
            if target is not expected:
                raise ExperimentError(f"Invalid stage transition {current.value} -> {target.value}")
            if (
                current is RunStage.ARTIFACTS_VERIFIED
                and target is RunStage.BASELINES_COMPLETE
                and current_state.get("final_source_selection_rule") != _FINAL_SOURCE_SELECTION_RULE
            ):
                raise ExperimentError(
                    "Apply the explicit pre-editor source-rule amendment before "
                    "leaving artifacts_verified"
                )
            self._validate_transition_evidence(target, evidence)
            if target is RunStage.CONFIRM_COMPLETE and not current_state.get("selected_candidates"):
                raise ExperimentError("Select screen survivors before completing confirmation")
            if target is RunStage.PATCHES_FROZEN and not current_state.get("frozen_patches"):
                raise ExperimentError("Record final confirmed patches before freezing")
            current_state["stage"] = target.value
            current_state["updated_unix"] = time.time()
            if target is RunStage.FINAL_COMPLETE:
                current_state["final_opened"] = True
            _atomic_json(self.root / self.STATE_FILE, current_state)
            self._append_event(
                "stage_advanced",
                {"from": current.value, "to": target.value, "evidence": dict(evidence)},
            )

    @staticmethod
    def seal_evidence(evidence: Mapping[str, Any]) -> Mapping[str, Any]:
        """Add a canonical content hash used by the transition gate."""

        body = {str(key): value for key, value in evidence.items() if key != "evidence_sha256"}
        return {**body, "evidence_sha256": canonical_sha256(body)}

    def _validate_transition_evidence(self, target: RunStage, evidence: Mapping[str, Any]) -> None:
        if not evidence:
            raise ExperimentError("A stage transition requires evidence")
        supplied_digest = evidence.get("evidence_sha256")
        body = {str(key): value for key, value in evidence.items() if key != "evidence_sha256"}
        if supplied_digest != canonical_sha256(body):
            raise ExperimentError("Stage evidence SHA-256 is missing or does not match")

        if target is RunStage.ARTIFACTS_VERIFIED:
            if body != self._artifact_evidence():
                raise ExperimentError("Artifact evidence does not match pinned run-owned files")
        elif target is RunStage.BASELINES_COMPLETE:
            if body != self._baseline_evidence():
                raise ExperimentError("Baseline evidence does not match run-owned result files")
        elif target is RunStage.PILOT_COMPLETE:
            if body != self._editor_phase_evidence("pilot"):
                raise ExperimentError("Pilot evidence does not match run-owned session files")
        elif target is RunStage.SCREEN_COMPLETE:
            if body != self._editor_phase_evidence("screen"):
                raise ExperimentError("Screen evidence does not match run-owned session files")
        elif target is RunStage.CONFIRM_COMPLETE:
            if body != self._editor_phase_evidence("confirm"):
                raise ExperimentError(
                    "Confirmation evidence does not match run-owned session files"
                )
        elif target is RunStage.PATCHES_FROZEN:
            expected = {
                "patch_manifest_sha256": canonical_sha256(self.state.get("frozen_patches", []))
            }
            if body != expected:
                raise ExperimentError("Patch evidence does not match frozen run-owned artifacts")
        elif target is RunStage.FINAL_COMPLETE:
            if body != self._final_evidence():
                raise ExperimentError(
                    "Final evidence does not match the complete run-owned score set"
                )

    def derive_transition_evidence(self, target: RunStage) -> Mapping[str, Any]:
        """Build sealed evidence only for gates backed by run-owned artifacts."""

        if target is RunStage.ARTIFACTS_VERIFIED:
            body = self._artifact_evidence()
        elif target is RunStage.BASELINES_COMPLETE:
            body = self._baseline_evidence()
        elif target is RunStage.PILOT_COMPLETE:
            body = self._editor_phase_evidence("pilot")
        elif target is RunStage.SCREEN_COMPLETE:
            body = self._editor_phase_evidence("screen")
        elif target is RunStage.CONFIRM_COMPLETE:
            body = self._editor_phase_evidence("confirm")
        elif target is RunStage.PATCHES_FROZEN:
            body = {"patch_manifest_sha256": canonical_sha256(self.state.get("frozen_patches", []))}
        elif target is RunStage.FINAL_COMPLETE:
            body = self._final_evidence()
        else:
            raise ExperimentError(f"No run-derived evidence builder for {target.value}")
        return self.seal_evidence(body)

    def _final_evidence(self) -> Mapping[str, Any]:
        """Derive the final gate from every frozen arm's durable task scores."""

        if self.stage is not RunStage.PATCHES_FROZEN:
            raise ExperimentError("Final evidence can only be derived after patches are frozen")
        # Local import avoids an experiment/evaluator import cycle.
        from .evaluation import (
            DatasetIntegrityError,
            EvaluationStateError,
            FinalEvaluator,
        )

        try:
            evaluator = FinalEvaluator(self)
            records = evaluator.consumed_scores
        except (DatasetIntegrityError, EvaluationStateError) as exc:
            raise ExperimentError("Final score evidence failed integrity checks") from exc

        raw_patches = self.state.get("frozen_patches")
        if not isinstance(raw_patches, list) or not raw_patches:
            raise ExperimentError("No frozen arms are available for final evaluation")
        frozen: dict[tuple[str, str], str] = {}
        for patch in raw_patches:
            if not isinstance(patch, Mapping):
                raise ExperimentError("Frozen artifact state is invalid")
            pair = (str(patch.get("format_id", "")), str(patch.get("arm", "")))
            digest = str(patch.get("artifact_sha256", ""))
            if not all(pair) or not _is_sha256(digest) or pair in frozen:
                raise ExperimentError("Frozen artifact state is invalid")
            frozen[pair] = digest

        dataset_fingerprints = self.final_dataset_fingerprints()
        expected_items: dict[str, set[str]] = {}
        expected_counts = {"gsm8k": 1319, "ifeval": 541}
        for task, expected_count in expected_counts.items():
            rows, registered_fingerprint = self.final_dataset_records(task)
            if registered_fingerprint != dataset_fingerprints[task]:
                raise ExperimentError("Registered final dataset fingerprint changed")
            identifiers = [str(row.get("item_id", "")) for row in rows]
            if (
                len(identifiers) != expected_count
                or any(not item_id for item_id in identifiers)
                or len(set(identifiers)) != expected_count
            ):
                raise ExperimentError(f"Registered {task} final split has an invalid item set")
            expected_items[task] = set(identifiers)

        expected_keys = {
            (format_id, arm, task, digest)
            for (format_id, arm), digest in frozen.items()
            for task in expected_counts
        }
        observed_keys: set[tuple[str, str, str, str]] = set()
        score_manifest: list[Mapping[str, str]] = []
        for record in records:
            if not isinstance(record, Mapping):
                raise ExperimentError("Final score record is invalid")
            key = (
                str(record.get("format_id", "")),
                str(record.get("arm", "")),
                str(record.get("task", "")),
                str(record.get("artifact_sha256", "")),
            )
            if key not in expected_keys or key in observed_keys:
                raise ExperimentError("Final score set contains an unexpected duplicate or arm")
            observed_keys.add(key)
            task = key[2]
            expected_fingerprint = dataset_fingerprints[task]
            if (
                record.get("schema_version") not in {1, 2}
                or record.get("study_id") != self.config.study_id
                or record.get("dataset_fingerprint") != expected_fingerprint
            ):
                raise ExperimentError("Final score record provenance is invalid")

            provenance = record.get("provenance")
            evaluation = record.get("evaluation")
            if not isinstance(provenance, Mapping) or not isinstance(evaluation, Mapping):
                raise ExperimentError("Final score record payload is invalid")
            if (
                provenance.get("dataset_fingerprint") != expected_fingerprint
                or provenance.get("format_id") != key[0]
                or provenance.get("arm") != key[1]
                or provenance.get("task") != task
                or provenance.get("artifact_sha256") != key[3]
                or evaluation.get("dataset_fingerprint") != expected_fingerprint
                or evaluation.get("format_id") != key[0]
                or evaluation.get("arm") != key[1]
                or evaluation.get("task") != task
                or evaluation.get("artifact_sha256") != key[3]
                or evaluation.get("prediction_fingerprint") != record.get("prediction_fingerprint")
                or evaluation.get("provenance_fingerprint") != record.get("provenance_fingerprint")
            ):
                raise ExperimentError("Final score record bindings are inconsistent")
            items = evaluation.get("items")
            if not isinstance(items, list) or not all(isinstance(item, Mapping) for item in items):
                raise ExperimentError("Final score item payload is invalid")
            item_ids = [str(item.get("item_id", "")) for item in items]
            if (
                len(item_ids) != expected_counts[task]
                or len(set(item_ids)) != expected_counts[task]
                or set(item_ids) != expected_items[task]
            ):
                raise ExperimentError(
                    f"Final {task} score does not exactly cover the registered split"
                )
            record_sha256 = str(record.get("record_sha256", ""))
            if not _is_sha256(record_sha256):
                raise ExperimentError("Final score record lacks a valid content hash")
            score_manifest.append(
                {
                    "format_id": key[0],
                    "arm": key[1],
                    "task": task,
                    "artifact_sha256": key[3],
                    "record_sha256": record_sha256,
                }
            )
        if observed_keys != expected_keys:
            missing = len(expected_keys - observed_keys)
            raise ExperimentError(
                f"Final score set is incomplete ({missing} task-arm records missing)"
            )
        score_manifest.sort(key=lambda row: (row["format_id"], row["arm"], row["task"]))
        return {
            "evaluated_arms": len(frozen),
            "score_records": len(score_manifest),
            "gsm8k_items": expected_counts["gsm8k"],
            "ifeval_prompts": expected_counts["ifeval"],
            "dataset_fingerprints": dict(dataset_fingerprints),
            "results_sha256": canonical_sha256(score_manifest),
        }

    def _artifact_evidence(self) -> Mapping[str, Any]:
        record_path = self.root / "artifacts" / "checksums.json"
        if record_path.is_symlink() or not record_path.is_file():
            raise ExperimentError("Missing run-owned artifact checksum record")
        try:
            with record_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ExperimentError("Artifact checksum record is invalid") from exc
        records = payload.get("records") if isinstance(payload, Mapping) else None
        if (
            not isinstance(payload, Mapping)
            or set(payload) != {"schema_version", "records"}
            or payload.get("schema_version") != 1
            or not isinstance(records, list)
            or not all(isinstance(item, Mapping) for item in records)
        ):
            raise ExperimentError("Artifact checksum record has an invalid schema")
        expected: dict[tuple[str, str], Any] = {}
        for artifact_id, manifest in ARTIFACT_MANIFESTS.items():
            if manifest.optional:
                continue
            if manifest.artifact_id != artifact_id:
                raise ExperimentError(f"Artifact manifest identity is invalid: {artifact_id}")
            for item in manifest.files:
                expected[(artifact_id, item.filename)] = (manifest, item)
        observed: set[tuple[str, str]] = set()
        for record in records:
            key = (str(record.get("artifact_id", "")), str(record.get("filename", "")))
            if key not in expected or key in observed:
                raise ExperimentError(f"Unexpected or duplicate artifact checksum: {key}")
            manifest, item = expected[key]
            try:
                raw_path = validate_checksum_record_identity(record, manifest, item)
                path = resolve_checksum_artifact_path(
                    self.root,
                    raw_path,
                    artifact_id=key[0],
                    filename=item.filename,
                )
            except ArtifactVerificationError as exc:
                raise ExperimentError(
                    f"Verified artifact path or identity is invalid: {key}"
                ) from exc
            if (
                path.stat().st_size != item.expected_size
                or file_sha256(path) != item.expected_sha256
            ):
                raise ExperimentError(f"Pinned artifact verification mismatch: {key}")
            observed.add(key)
        if observed != set(expected):
            raise ExperimentError("Artifact checksum set is incomplete")
        return {
            "verified_artifacts": len({artifact_id for artifact_id, _ in observed}),
            "checksum_record_sha256": file_sha256(record_path),
        }

    def _baseline_evidence(self) -> Mapping[str, Any]:
        # Merely promising that final data stayed closed is not evidence.  A
        # registered immutable split manifest must already exist.
        self.final_dataset_fingerprints()
        root = self.root / "baselines"
        manifest: list[Mapping[str, Any]] = []
        expected_names = {f"{condition}.json" for condition in _BASELINE_CONDITIONS}
        observed_names = {path.name for path in root.glob("*.json") if path.is_file()}
        if observed_names != expected_names:
            raise ExperimentError("Baseline result set is incomplete or contains extras")
        for condition in sorted(_BASELINE_CONDITIONS):
            path = root / f"{condition}.json"
            if path.is_symlink():
                raise ExperimentError("Baseline results may not be symlinks")
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            artifact_id = _artifact_id_for_condition(condition)
            source_sha256 = ARTIFACT_MANIFESTS[artifact_id].files[0].expected_sha256
            if not isinstance(payload, Mapping):
                raise ExperimentError(f"Baseline result is not an object: {condition}")
            metrics = payload.get("metrics")
            if (
                payload.get("condition") != condition
                or payload.get("artifact_sha256") != source_sha256
                or not isinstance(payload.get("runtime_id"), str)
                or not payload["runtime_id"]
                or not isinstance(metrics, Mapping)
            ):
                raise ExperimentError(f"Baseline provenance mismatch: {condition}")
            if any(
                not isinstance(metrics.get(task), (int, float))
                or isinstance(metrics.get(task), bool)
                or not 0.0 <= float(metrics[task]) <= 1.0
                for task in ("gsm8k", "ifeval")
            ):
                raise ExperimentError(f"Baseline metrics are invalid: {condition}")
            manifest.append({"condition": condition, "sha256": file_sha256(path)})
        return {
            "conditions": sorted(_BASELINE_CONDITIONS),
            "final_data_opened": False,
            "results_sha256": canonical_sha256(manifest),
        }

    def _editor_phase_evidence(self, phase: str) -> Mapping[str, Any]:
        """Validate the exact planned session set and hash immutable evidence files."""

        manifest: list[Mapping[str, Any]] = []
        expected = self.session_plan(phase)
        session_root = self.root / "editor_sessions"
        for plan in expected:
            path = session_root / f"{plan.session_id}.json"
            if path.is_symlink() or not path.is_file():
                raise ExperimentError(f"Missing run-owned editor session: {plan.session_id}")
            try:
                with path.open("r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ExperimentError(f"Invalid editor session: {plan.session_id}") from exc
            required = {
                "study_id": self.config.study_id,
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
                "config_fingerprint": self.config.fingerprint,
            }
            if not isinstance(payload, Mapping) or any(
                payload.get(key) != value for key, value in required.items()
            ):
                raise ExperimentError(f"Editor session identity mismatch: {plan.session_id}")
            if not isinstance(payload.get("response_id"), str) or not payload["response_id"]:
                raise ExperimentError(f"Editor session lacks a response ID: {plan.session_id}")
            if not isinstance(payload.get("tool_audit"), Mapping):
                raise ExperimentError(f"Editor session lacks a tool audit: {plan.session_id}")
            manifest.append(
                {
                    "session_id": plan.session_id,
                    "sha256": file_sha256(path),
                }
            )
        expected_names = {f"{plan.session_id}.json" for plan in expected}
        observed_names = {
            path.name for path in session_root.glob(f"{phase}-*.json") if path.is_file()
        }
        if observed_names != expected_names:
            raise ExperimentError(f"Unexpected or missing {phase} editor session evidence")
        checkpoint_evidence = self._checkpoint_measurement_evidence_through(phase)
        return {
            "completed_sessions": len(manifest),
            "session_manifest_sha256": canonical_sha256(manifest),
            **checkpoint_evidence,
        }

    def _checkpoint_measurement_evidence_through(self, phase: str) -> Mapping[str, Any]:
        """Validate and hash the exact cumulative checkpoint-evaluation set."""

        phases = ("pilot", "screen", "confirm")
        if phase not in phases:
            raise ExperimentError(f"Unknown editor phase: {phase}")
        from .checkpoint_evidence import validate_checkpoint_evidence

        manifest: list[Mapping[str, Any]] = []
        expected_names: set[str] = set()
        horizon_counts = {
            int(horizon): 0 for horizon in self.config.checkpoint_measurements.horizons
        }
        current_phase_count = 0
        for planned_phase in phases[: phases.index(phase) + 1]:
            for plan in self.session_plan(planned_phase):
                session_path = self.root / "editor_sessions" / f"{plan.session_id}.json"
                if session_path.is_symlink() or not session_path.is_file():
                    raise ExperimentError(
                        f"Missing checkpoint-bearing editor session: {plan.session_id}"
                    )
                try:
                    with session_path.open("r", encoding="utf-8") as handle:
                        session = json.load(handle)
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ExperimentError(
                        f"Invalid checkpoint-bearing editor session: {plan.session_id}"
                    ) from exc
                expected_session = {
                    "study_id": self.config.study_id,
                    "session_id": plan.session_id,
                    "phase": planned_phase,
                    "condition": plan.condition,
                    "replicate": plan.replicate,
                    "run_id": plan.run_id,
                    "rounds": plan.rounds,
                    "start_round": plan.start_round,
                    "incremental_rounds": plan.incremental_rounds,
                    "continuation_session_id": plan.continuation_session_id,
                    "required_measurement_rounds": list(plan.required_measurement_rounds),
                    "config_fingerprint": self.config.fingerprint,
                }
                if not isinstance(session, Mapping) or any(
                    session.get(key) != value for key, value in expected_session.items()
                ):
                    raise ExperimentError(
                        f"Checkpoint session identity mismatch: {plan.session_id}"
                    )
                references = session.get("checkpoints")
                if not isinstance(references, list) or [
                    reference.get("round_target") if isinstance(reference, Mapping) else None
                    for reference in references
                ] != list(plan.required_measurement_rounds):
                    raise ExperimentError(
                        f"Checkpoint evaluation set is incomplete: {plan.session_id}"
                    )
                if planned_phase == phase:
                    current_phase_count += len(references)
                for reference, horizon in zip(
                    references, plan.required_measurement_rounds, strict=True
                ):
                    assert isinstance(reference, Mapping)
                    checkpoint_id = reference.get("checkpoint_id")
                    evaluation = reference.get("evaluation")
                    deferred_reference = self.defers_checkpoint_evaluation(planned_phase)
                    if (
                        not isinstance(checkpoint_id, str)
                        or len(checkpoint_id) != 64
                        or any(character not in "0123456789abcdef" for character in checkpoint_id)
                        or (
                            not isinstance(evaluation, Mapping)
                            and not (deferred_reference and evaluation is None)
                        )
                    ):
                        raise ExperimentError(
                            f"Checkpoint evaluation reference is invalid: {plan.session_id}"
                        )
                    expected_evaluation_path = f"checkpoint_evaluations/{checkpoint_id}.json"
                    if (
                        isinstance(evaluation, Mapping)
                        and evaluation.get("path") != expected_evaluation_path
                    ):
                        raise ExperimentError(
                            f"Checkpoint evaluation path is invalid: {plan.session_id}"
                        )
                    evidence_path = self.root / expected_evaluation_path
                    if evidence_path.is_symlink() or not evidence_path.is_file():
                        raise ExperimentError(
                            f"Missing checkpoint evaluation at round {horizon}: {plan.session_id}"
                        )
                    if isinstance(evaluation, Mapping) and evaluation.get("sha256") != file_sha256(
                        evidence_path
                    ):
                        raise ExperimentError(
                            f"Checkpoint evaluation hash mismatch: {plan.session_id}"
                        )
                    try:
                        record = validate_checkpoint_evidence(self, evidence_path, actor="reporter")
                    except Exception as exc:
                        raise ExperimentError(
                            f"Checkpoint evaluation failed validation: {plan.session_id}"
                        ) from exc
                    checkpoint = record.get("checkpoint")
                    expected_checkpoint_path = reference.get("path")
                    if (
                        not isinstance(checkpoint, Mapping)
                        or checkpoint.get("checkpoint_id") != checkpoint_id
                        or checkpoint.get("session_id") != plan.session_id
                        or checkpoint.get("phase") != planned_phase
                        or checkpoint.get("condition") != plan.condition
                        or checkpoint.get("replicate") != plan.replicate
                        or checkpoint.get("run_id") != plan.run_id
                        or checkpoint.get("trajectory_id") != plan.trajectory_id
                        or checkpoint.get("round_target") != horizon
                        or checkpoint.get("record_path") != expected_checkpoint_path
                        or checkpoint.get("record_sha256") != reference.get("sha256")
                        or record.get("artifact", {}).get("store_token")
                        != reference.get("store_token")
                    ):
                        raise ExperimentError(
                            f"Checkpoint evaluation identity mismatch: {plan.session_id}"
                        )
                    expected_names.add(f"{checkpoint_id}.json")
                    horizon_counts[int(horizon)] += 1
                    manifest.append(
                        {
                            "phase": planned_phase,
                            "session_id": plan.session_id,
                            "trajectory_id": plan.trajectory_id,
                            "condition": plan.condition,
                            "replicate": plan.replicate,
                            "run_id": plan.run_id,
                            "round": int(horizon),
                            "checkpoint_id": checkpoint_id,
                            "evidence_id": record.get("evidence_id"),
                            "evidence_sha256": file_sha256(evidence_path),
                        }
                    )

        evaluation_root = self.root / "checkpoint_evaluations"
        if evaluation_root.is_symlink() or not evaluation_root.is_dir():
            raise ExperimentError("Checkpoint evaluation directory is missing or invalid")
        observed_paths = list(evaluation_root.iterdir())
        if any(path.is_symlink() or not path.is_file() for path in observed_paths):
            raise ExperimentError("Checkpoint evaluation directory contains an invalid entry")
        observed_names = {path.name for path in observed_paths}
        if observed_names != expected_names:
            raise ExperimentError(
                "Cumulative checkpoint evaluation set is incomplete or contains extras"
            )
        expected_horizon_counts = {
            int(horizon): 0 for horizon in self.config.checkpoint_measurements.horizons
        }
        for planned_phase in phases[: phases.index(phase) + 1]:
            for plan in self.session_plan(planned_phase):
                for horizon in plan.required_measurement_rounds:
                    expected_horizon_counts[int(horizon)] += 1
        if horizon_counts != expected_horizon_counts or len(manifest) != len(expected_names):
            raise ExperimentError("Cumulative checkpoint horizon contract is incomplete")
        return {
            "checkpoint_evaluations": current_phase_count,
            "cumulative_checkpoint_evaluations": len(manifest),
            "checkpoint_horizon_counts": {
                str(horizon): horizon_counts[horizon] for horizon in sorted(horizon_counts)
            },
            "checkpoint_manifest_sha256": canonical_sha256(manifest),
        }

    def session_plan(
        self,
        phase: str,
        *,
        selected_conditions: Sequence[str] | None = None,
    ) -> list[EditorSessionPlan]:
        config = self.config.phase(phase)
        conditions = list(config.conditions)
        replicates = config.replicates
        execution_policy = (
            self.pilot_execution_policy()
            if phase == "pilot"
            else self.screen_execution_policy()
            if phase == "screen"
            else None
        )
        target_round = config.rounds
        if execution_policy is not None:
            conditions = [str(item) for item in execution_policy["conditions"]]
            replicates = int(execution_policy["replicates"])
            target_round = int(execution_policy["target_round"])
        if phase == "confirm":
            if selected_conditions is None:
                selected_conditions = [
                    str(item["condition"]) for item in self.state.get("selected_candidates", [])
                ]
            conditions = list(selected_conditions)
            if len(conditions) != config.selection_count:
                raise ExperimentError(
                    f"Confirmation requires exactly {config.selection_count} selected quantizations"
                )
            if config.include_bf16_control:
                conditions.append("bf16")
        plans: list[EditorSessionPlan] = []
        for condition in conditions:
            for replicate in range(replicates):
                run_id = _SESSION_RUN_IDS[replicate % len(_SESSION_RUN_IDS)]
                replicate_number = replicate + 1
                start_round = 0
                continuation_session_id = None
                if phase == "screen" and execution_policy is not None:
                    predecessor_name = str(execution_policy["continues_from"])
                    start_round = int(execution_policy["continuation_start_round"])
                    continuation_session_id = (
                        f"{predecessor_name}-{condition}-r{replicate_number}-{run_id}"
                    )
                elif config.continues_from is not None:
                    predecessor = self.config.phase(config.continues_from)
                    if (
                        replicate_number <= predecessor.replicates
                        and condition in predecessor.conditions
                    ):
                        start_round = predecessor.rounds
                        continuation_session_id = (
                            f"{predecessor.name}-{condition}-r{replicate_number}-{run_id}"
                        )
                measurement_rounds = tuple(
                    horizon
                    for horizon in self.config.checkpoint_measurements.horizons
                    if start_round <= horizon <= target_round
                    and (horizon != start_round or continuation_session_id is None)
                )
                if execution_policy is not None:
                    measurement_rounds = tuple(
                        int(horizon) for horizon in execution_policy["checkpoint_rounds"]
                    )
                plans.append(
                    EditorSessionPlan(
                        phase,
                        condition,
                        replicate_number,
                        run_id,
                        target_round,
                        start_round,
                        continuation_session_id,
                        measurement_rounds,
                    )
                )
        return plans

    def candidates_from_screen_evidence(self) -> list[Candidate]:
        """Recompute screen candidates from the fixed run-owned evidence set."""

        candidates, _ = self._screen_candidates_and_manifest()
        return candidates

    def select_and_record_candidates(
        self,
        candidates: Iterable[Candidate] | None = None,
        *,
        count: int = 2,
    ) -> list[Candidate]:
        """Apply the confirmatory selector to run-owned hidden-evaluation evidence.

        Candidate arrays used to be accepted here.  Keeping the optional argument lets
        old callers fail with an actionable security error rather than silently treating
        caller-supplied summaries as confirmatory evidence.
        """

        if candidates is not None:
            raise ExperimentError(
                "Confirmatory selection rejects caller-supplied Candidate rows; "
                "materialize the exact run-owned screen_evaluations set instead"
            )
        rows, screen_evidence_inputs = self._screen_candidates_and_manifest()
        return self._select_and_record_candidate_rows(
            rows,
            count=count,
            selection_mode=_RUN_OWNED_SELECTION_MODE,
            evidence_sha256=canonical_sha256(screen_evidence_inputs),
            screen_evidence_inputs=screen_evidence_inputs,
        )

    def select_and_record_exploratory_candidates(
        self, candidates: Iterable[Candidate], *, count: int = 2
    ) -> list[Candidate]:
        """Rank caller-owned summaries, explicitly labelled as exploratory evidence."""

        rows = list(candidates)
        return self._select_and_record_candidate_rows(
            rows,
            count=count,
            selection_mode="exploratory_caller_summaries",
            evidence_sha256=canonical_sha256([dataclasses.asdict(item) for item in rows]),
        )

    def _screen_candidates_and_manifest(
        self,
    ) -> tuple[list[Candidate], list[Mapping[str, Any]]]:
        if self.stage is not RunStage.SCREEN_COMPLETE:
            raise ExperimentError("Candidate selection is only allowed after screening")
        self._assert_screen_session_snapshot()
        datasets = self._screen_hidden_datasets()
        dataset_fingerprints = {key: datasets[key][1] for key in _SCREEN_DATASET_KEYS}
        plans = self.session_plan("screen")
        evidence_root = self.root / "screen_evaluations"
        if evidence_root.is_symlink() or not evidence_root.is_dir():
            raise ExperimentError("Missing run-owned screen_evaluations directory")
        expected_names = {f"{plan.session_id}.json" for plan in plans}
        observed_names = {path.name for path in evidence_root.iterdir()}
        if observed_names != expected_names:
            raise ExperimentError("Screen evaluation evidence set is incomplete or contains extras")

        candidates: list[Candidate] = []
        manifest: list[Mapping[str, Any]] = []
        patch_paths: set[Path] = set()
        for plan in plans:
            evidence_path = evidence_root / f"{plan.session_id}.json"
            if evidence_path.is_symlink() or not evidence_path.is_file():
                raise ExperimentError(
                    f"Screen evaluation must be a regular file: {plan.session_id}"
                )
            payload = _load_json_object(evidence_path, f"screen evaluation {plan.session_id}")
            if set(payload) != _SCREEN_EVIDENCE_KEYS:
                raise ExperimentError(f"Screen evaluation schema mismatch: {plan.session_id}")
            if type(payload.get("schema_version")) is not int or payload["schema_version"] != 2:
                raise ExperimentError(
                    f"Screen evaluation schema version mismatch: {plan.session_id}"
                )
            required_identity = {
                "study_id": self.config.study_id,
                "phase": "screen",
                "session_id": plan.session_id,
                "condition": plan.condition,
                "replicate": plan.replicate,
                "run_id": plan.run_id,
                "config_fingerprint": self.config.fingerprint,
            }
            if any(payload.get(key) != value for key, value in required_identity.items()):
                raise ExperimentError(f"Screen evaluation identity mismatch: {plan.session_id}")
            if payload.get("dataset_fingerprints") != dataset_fingerprints:
                raise ExperimentError(
                    f"Screen evaluation dataset binding mismatch: {plan.session_id}"
                )

            session_path = self.root / "editor_sessions" / f"{plan.session_id}.json"
            session = _load_json_object(session_path, f"editor session {plan.session_id}")
            session_sha256 = file_sha256(session_path)
            if payload.get("editor_session_sha256") != session_sha256:
                raise ExperimentError(
                    f"Screen evaluation session binding mismatch: {plan.session_id}"
                )
            final_artifact = session.get("final_artifact")
            if not isinstance(final_artifact, Mapping) or set(final_artifact) != {
                "kind",
                "path",
                "sha256",
                "store_token",
            }:
                raise ExperimentError(
                    f"Editor session lacks final artifact evidence: {plan.session_id}"
                )
            expected_artifact_kind = (
                "logical_state_attestation" if plan.condition == "bf16" else "versioned_file"
            )
            if final_artifact.get("kind") != expected_artifact_kind:
                raise ExperimentError(f"Editor final artifact kind mismatch: {plan.session_id}")
            raw_final_path = final_artifact.get("path")
            final_sha256 = final_artifact.get("sha256")
            store_token = final_artifact.get("store_token")
            if (
                not isinstance(raw_final_path, str)
                or not isinstance(final_sha256, str)
                or not _is_sha256(final_sha256)
                or not isinstance(store_token, str)
                or not _is_sha256(store_token)
            ):
                raise ExperimentError(
                    f"Editor final artifact identity is invalid: {plan.session_id}"
                )
            final_path = self._owned_regular_file(
                raw_final_path, f"editor final artifact {plan.session_id}"
            )
            if file_sha256(final_path) != final_sha256:
                raise ExperimentError(f"Editor final artifact hash mismatch: {plan.session_id}")
            if expected_artifact_kind == "versioned_file":
                if final_sha256 != store_token:
                    raise ExperimentError(
                        f"Editor final artifact token mismatch: {plan.session_id}"
                    )
            else:
                self._validate_logical_state_attestation(
                    final_path,
                    session_id=plan.session_id,
                    condition=plan.condition,
                    store_token=store_token,
                )
            changed_blocks = self._changed_blocks_from_tool_audit(session, plan.session_id)
            checkpoint_evidence = self._screen_checkpoint_evidence(
                session,
                plan,
                final_store_token=store_token,
            )

            patch = payload.get("patch")
            expected_patch_keys = {
                "path",
                "sha256",
                "session_id",
                "condition",
                "config_fingerprint",
                "editor_session_sha256",
                "dataset_fingerprints",
            }
            if not isinstance(patch, Mapping) or set(patch) != expected_patch_keys:
                raise ExperimentError(f"Screen evaluation patch schema mismatch: {plan.session_id}")
            patch_binding = {
                "session_id": plan.session_id,
                "condition": plan.condition,
                "config_fingerprint": self.config.fingerprint,
                "editor_session_sha256": session_sha256,
                "dataset_fingerprints": dataset_fingerprints,
            }
            if any(patch.get(key) != value for key, value in patch_binding.items()):
                raise ExperimentError(
                    f"Screen evaluation patch binding mismatch: {plan.session_id}"
                )
            raw_patch_path = patch.get("path")
            if not isinstance(raw_patch_path, str):
                raise ExperimentError(f"Screen evaluation patch path is invalid: {plan.session_id}")
            patch_path = self._owned_regular_file(raw_patch_path, f"screen patch {plan.session_id}")
            if patch_path != final_path or patch.get("sha256") != final_sha256:
                raise ExperimentError(
                    f"Screen patch is not the editor session's final artifact: {plan.session_id}"
                )
            if patch_path in patch_paths:
                raise ExperimentError("Every screen session requires a distinct patch artifact")
            patch_paths.add(patch_path)
            patch_sha256 = patch.get("sha256")
            if (
                not isinstance(patch_sha256, str)
                or not _is_sha256(patch_sha256)
                or file_sha256(patch_path) != patch_sha256
            ):
                raise ExperimentError(f"Screen evaluation patch hash mismatch: {plan.session_id}")

            gates = payload.get("gates")
            if not isinstance(gates, Mapping) or set(gates) != {
                "native_layout_verified",
                "noop_gate_verified",
            }:
                raise ExperimentError(f"Screen evaluation gate schema mismatch: {plan.session_id}")
            if any(type(gates[key]) is not bool for key in gates):
                raise ExperimentError(
                    f"Screen evaluation gates must be explicit booleans: {plan.session_id}"
                )

            tasks = payload.get("tasks")
            if not isinstance(tasks, Mapping) or set(tasks) != set(_SCREEN_TASK_KEYS):
                raise ExperimentError(f"Screen evaluation task schema mismatch: {plan.session_id}")
            terminal_record = checkpoint_evidence["terminal_record"]
            round_zero_record = checkpoint_evidence["round_zero_record"]
            terminal_scores = self._checkpoint_primary_scores(
                terminal_record, session_id=plan.session_id
            )
            round_zero_scores = self._checkpoint_primary_scores(
                round_zero_record, session_id=plan.session_id
            )
            task_gains: dict[str, tuple[float, float]] = {}
            for task, dataset_key in zip(_SCREEN_TASK_KEYS, _SCREEN_DATASET_KEYS, strict=True):
                task_gains[task] = self._paired_screen_gains(
                    tasks[task],
                    expected_ids=datasets[dataset_key][0],
                    task=task,
                    session_id=plan.session_id,
                    trusted_baseline=round_zero_scores[task],
                    trusted_candidate=terminal_scores[task],
                )
            comparisons = terminal_record.get("comparisons")
            if not isinstance(comparisons, Mapping):
                raise ExperimentError(
                    f"Checkpoint comparison evidence is invalid: {plan.session_id}"
                )
            candidate_gains = [
                self._checkpoint_comparison_value(
                    comparisons,
                    comparison="delta_from_round_zero",
                    task=task,
                    session_id=plan.session_id,
                    unit_bounded=False,
                )
                for task in _SCREEN_TASK_KEYS
            ]
            regression_by_task = {
                task: self._checkpoint_comparison_value(
                    comparisons,
                    comparison="one_sided_regression_from_round_zero",
                    task=task,
                    session_id=plan.session_id,
                    unit_bounded=True,
                )
                for task in _SCREEN_TASK_KEYS
            }
            regression_by_task["macro"] = self._checkpoint_comparison_value(
                comparisons,
                comparison="one_sided_regression_from_round_zero",
                task="macro",
                session_id=plan.session_id,
                unit_bounded=True,
            )
            for task, trusted_gain in zip(_SCREEN_TASK_KEYS, candidate_gains, strict=True):
                if not math.isclose(task_gains[task][0], trusted_gain, rel_tol=0.0, abs_tol=1e-15):
                    raise ExperimentError(
                        f"{task} screen aggregate differs from checkpoint evidence: "
                        f"{plan.session_id}"
                    )
            sham_gains = [task_gains[key][1] for key in _SCREEN_TASK_KEYS]
            sham_gain = {task: task_gains[task][1] for task in _SCREEN_TASK_KEYS}
            sham_gain["macro"] = fmean(sham_gains)
            candidates.append(
                Candidate(
                    candidate_id=plan.session_id,
                    condition=plan.condition,
                    patch_sha256=patch_sha256,
                    gsm8k_gain=candidate_gains[0],
                    ifeval_gain=candidate_gains[1],
                    sham_macro_gain=sham_gain["macro"],
                    changed_blocks=changed_blocks,
                    regression_drift=regression_by_task["macro"],
                    native_layout_verified=gates["native_layout_verified"],
                    noop_gate_verified=gates["noop_gate_verified"],
                )
            )
            manifest.append(
                {
                    "session_id": plan.session_id,
                    "condition": plan.condition,
                    "replicate": plan.replicate,
                    "run_id": plan.run_id,
                    "trajectory_id": plan.trajectory_id,
                    "screen_evaluation_sha256": file_sha256(evidence_path),
                    "editor_session_sha256": session_sha256,
                    "patch_sha256": patch_sha256,
                    "sham_gain": sham_gain,
                    "per_task_regression": regression_by_task,
                    "checkpoint_evidence": {
                        "terminal": {
                            "evidence_id": terminal_record["evidence_id"],
                            "sha256": checkpoint_evidence["terminal_sha256"],
                        },
                        "round_zero": {
                            "evidence_id": round_zero_record["evidence_id"],
                            "sha256": checkpoint_evidence["round_zero_sha256"],
                        },
                    },
                }
            )
        return candidates, manifest

    def _screen_checkpoint_evidence(
        self,
        session: Mapping[str, Any],
        plan: EditorSessionPlan,
        *,
        final_store_token: str,
    ) -> Mapping[str, Any]:
        """Load the validated terminal and round-zero evidence for selection.

        This is intentionally a reporter-side trust boundary.  Screen JSON may
        carry matched-sham item outcomes, but it cannot supply either model arm
        or the regression statistic used by confirmatory selection.
        """

        from .checkpoint_evidence import validate_checkpoint_evidence

        reference = session.get("checkpoint")
        expected_reference_keys = {
            "checkpoint_id",
            "path",
            "sha256",
            "round_target",
            "store_token",
            "evaluation",
        }
        if not isinstance(reference, Mapping) or set(reference) != expected_reference_keys:
            raise ExperimentError(
                f"Editor session terminal checkpoint is invalid: {plan.session_id}"
            )
        checkpoint_id = reference.get("checkpoint_id")
        if (
            not isinstance(checkpoint_id, str)
            or not _is_sha256(checkpoint_id)
            or reference.get("round_target") != plan.rounds
            or reference.get("store_token") != final_store_token
        ):
            raise ExperimentError(
                f"Editor session terminal checkpoint binding mismatch: {plan.session_id}"
            )
        checkpoint_path = self._owned_regular_file(
            str(reference.get("path", "")),
            f"terminal checkpoint {plan.session_id}",
        )
        if reference.get("sha256") != file_sha256(checkpoint_path):
            raise ExperimentError(
                f"Editor session terminal checkpoint hash mismatch: {plan.session_id}"
            )
        evaluation = reference.get("evaluation")
        expected_evaluation_path = f"checkpoint_evaluations/{checkpoint_id}.json"
        if (
            not isinstance(evaluation, Mapping)
            or set(evaluation) != {"path", "sha256"}
            or evaluation.get("path") != expected_evaluation_path
        ):
            raise ExperimentError(
                f"Terminal checkpoint evaluation binding is invalid: {plan.session_id}"
            )
        terminal_path = self._owned_regular_file(
            expected_evaluation_path,
            f"terminal checkpoint evaluation {plan.session_id}",
        )
        terminal_sha256 = file_sha256(terminal_path)
        if evaluation.get("sha256") != terminal_sha256:
            raise ExperimentError(
                f"Terminal checkpoint evaluation hash mismatch: {plan.session_id}"
            )
        try:
            terminal_record = validate_checkpoint_evidence(self, terminal_path, actor="reporter")
        except Exception as exc:
            raise ExperimentError(
                f"Terminal checkpoint evidence failed validation: {plan.session_id}"
            ) from exc
        checkpoint = terminal_record.get("checkpoint")
        if (
            not isinstance(checkpoint, Mapping)
            or checkpoint.get("checkpoint_id") != checkpoint_id
            or checkpoint.get("record_path") != reference.get("path")
            or checkpoint.get("record_sha256") != reference.get("sha256")
            or checkpoint.get("session_id") != plan.session_id
            or checkpoint.get("phase") != "screen"
            or checkpoint.get("condition") != plan.condition
            or checkpoint.get("replicate") != plan.replicate
            or checkpoint.get("run_id") != plan.run_id
            or checkpoint.get("trajectory_id") != plan.trajectory_id
            or checkpoint.get("round_target") != plan.rounds
            or terminal_record.get("artifact", {}).get("store_token") != final_store_token
        ):
            raise ExperimentError(
                f"Terminal checkpoint evidence identity mismatch: {plan.session_id}"
            )

        lineage = terminal_record.get("lineage")
        round_zero_ref = (
            lineage.get("round_zero_evaluation") if isinstance(lineage, Mapping) else None
        )
        expected_round_zero_keys = {
            "kind",
            "evidence_id",
            "record_path",
            "record_sha256",
            "checkpoint_id",
            "trajectory_id",
            "round_target",
        }
        if (
            not isinstance(round_zero_ref, Mapping)
            or set(round_zero_ref) != expected_round_zero_keys
            or round_zero_ref.get("kind") != "record"
            or round_zero_ref.get("round_target") != 0
            or round_zero_ref.get("trajectory_id") != plan.trajectory_id
        ):
            raise ExperimentError(f"Round-zero checkpoint lineage is invalid: {plan.session_id}")
        round_zero_path = self._owned_regular_file(
            str(round_zero_ref.get("record_path", "")),
            f"round-zero checkpoint evaluation {plan.session_id}",
        )
        round_zero_sha256 = file_sha256(round_zero_path)
        if round_zero_ref.get("record_sha256") != round_zero_sha256:
            raise ExperimentError(
                f"Round-zero checkpoint evaluation hash mismatch: {plan.session_id}"
            )
        try:
            round_zero_record = validate_checkpoint_evidence(
                self, round_zero_path, actor="reporter"
            )
        except Exception as exc:
            raise ExperimentError(
                f"Round-zero checkpoint evidence failed validation: {plan.session_id}"
            ) from exc
        round_zero_checkpoint = round_zero_record.get("checkpoint")
        if (
            round_zero_record.get("evidence_id") != round_zero_ref.get("evidence_id")
            or not isinstance(round_zero_checkpoint, Mapping)
            or round_zero_checkpoint.get("checkpoint_id") != round_zero_ref.get("checkpoint_id")
            or round_zero_checkpoint.get("trajectory_id") != plan.trajectory_id
            or round_zero_checkpoint.get("condition") != plan.condition
            or round_zero_checkpoint.get("replicate") != plan.replicate
            or round_zero_checkpoint.get("run_id") != plan.run_id
            or round_zero_checkpoint.get("round_target") != 0
        ):
            raise ExperimentError(
                f"Round-zero checkpoint evidence identity mismatch: {plan.session_id}"
            )
        return {
            "terminal_record": terminal_record,
            "terminal_sha256": terminal_sha256,
            "round_zero_record": round_zero_record,
            "round_zero_sha256": round_zero_sha256,
        }

    def _validate_logical_state_attestation(
        self,
        path: Path,
        *,
        session_id: str,
        condition: str,
        store_token: str,
    ) -> None:
        payload = _load_json_object(path, f"logical-state attestation {session_id}")
        if set(payload) != {
            "schema_version",
            "study_id",
            "session_id",
            "condition",
            "config_fingerprint",
            "store_evidence",
        }:
            raise ExperimentError(f"Logical-state attestation schema mismatch: {session_id}")
        if (
            payload.get("schema_version") != 1
            or payload.get("study_id") != self.config.study_id
            or payload.get("session_id") != session_id
            or payload.get("condition") != condition
            or payload.get("config_fingerprint") != self.config.fingerprint
        ):
            raise ExperimentError(f"Logical-state attestation binding mismatch: {session_id}")
        evidence = payload.get("store_evidence")
        if not isinstance(evidence, Mapping) or set(evidence) != {
            "schema_version",
            "kind",
            "source_sha256",
            "store_token",
            "changed_logical_values",
        }:
            raise ExperimentError(f"Logical-state store evidence mismatch: {session_id}")
        if (
            evidence.get("schema_version") != 1
            or evidence.get("kind") != "torch_sparse_logical_state"
            or evidence.get("store_token") != store_token
            or evidence.get("source_sha256") != ARTIFACT_MANIFESTS["bf16"].files[0].expected_sha256
            or type(evidence.get("changed_logical_values")) is not int
            or evidence["changed_logical_values"] < 0
        ):
            raise ExperimentError(f"Logical-state store token mismatch: {session_id}")

    def _assert_screen_session_snapshot(self) -> None:
        """Require current session files to match the tamper-evident screen transition."""

        self._assert_phase_session_snapshot("screen", RunStage.SCREEN_COMPLETE)

    def _assert_phase_session_snapshot(self, phase: str, stage: RunStage) -> None:
        """Require current phase files to match their immutable transition evidence."""

        self.verify_event_chain()
        current = self.seal_evidence(self._editor_phase_evidence(phase))
        recorded: list[Mapping[str, Any]] = []
        with (self.root / self.EVENT_FILE).open("r", encoding="utf-8") as handle:
            for line in handle:
                event = json.loads(line)
                payload = event.get("payload")
                if (
                    event.get("event_type") == "stage_advanced"
                    and isinstance(payload, Mapping)
                    and payload.get("to") == stage.value
                ):
                    evidence = payload.get("evidence")
                    if isinstance(evidence, Mapping):
                        recorded.append(evidence)
        if len(recorded) != 1 or recorded[0] != current:
            raise ExperimentError(
                f"Current {phase} sessions do not match the immutable stage-transition evidence"
            )

    def _screen_hidden_datasets(self) -> dict[str, tuple[set[str], str]]:
        record, manifest = self._registered_dataset_manifest()
        registrations: list[Mapping[str, Any]] = []
        with (self.root / self.EVENT_FILE).open("r", encoding="utf-8") as handle:
            for line in handle:
                event = json.loads(line)
                payload = event.get("payload")
                if event.get("event_type") == "dataset_manifest_registered" and isinstance(
                    payload, Mapping
                ):
                    registrations.append(payload)
        if len(registrations) != 1 or registrations[0] != record:
            raise ExperimentError(
                "Registered dataset state does not match its immutable event evidence"
            )
        files = manifest.get("files")
        if not isinstance(files, Mapping):
            raise ExperimentError("Registered dataset manifest lacks hidden split records")
        manifest_path = self._owned_regular_file(
            str(record.get("path", "")), "registered dataset manifest"
        )
        manifest_relative = manifest_path.relative_to(self.root)
        result: dict[str, tuple[set[str], str]] = {}
        for key in _SCREEN_DATASET_KEYS:
            file_record = files.get(key)
            if not isinstance(file_record, Mapping):
                raise ExperimentError(f"Registered dataset manifest lacks {key}")
            raw_path = file_record.get("path")
            if not isinstance(raw_path, str) or Path(raw_path).is_absolute():
                raise ExperimentError(f"Registered hidden dataset path is invalid: {key}")
            relative = manifest_relative.parent / raw_path
            dataset_path = self._owned_regular_file(
                str(relative), f"registered hidden dataset {key}"
            )
            try:
                examples = read_jsonl(dataset_path)
                observed = fingerprint_examples(key, "hidden", examples)
            except (DatasetError, OSError, UnicodeDecodeError, ValueError) as exc:
                raise ExperimentError(f"Registered hidden dataset is invalid: {key}") from exc
            if (
                observed.count != 512
                or file_record.get("name") != key
                or file_record.get("split") != "hidden"
                or file_record.get("count") != observed.count
                or file_record.get("sha256") != observed.sha256
                or file_record.get("id_sha256") != observed.id_sha256
            ):
                raise ExperimentError(f"Registered hidden dataset fingerprint mismatch: {key}")
            identifiers = [example.example_id for example in examples]
            if (
                len(identifiers) != 512
                or any(not item_id for item_id in identifiers)
                or len(set(identifiers)) != 512
            ):
                raise ExperimentError(f"Registered hidden dataset ID set is invalid: {key}")
            result[key] = (set(identifiers), observed.sha256)
        return result

    def _owned_regular_file(self, relative_path: str, label: str) -> Path:
        raw = Path(relative_path)
        if (
            not relative_path
            or raw.is_absolute()
            or any(part in {"", ".", ".."} for part in raw.parts)
        ):
            raise ExperimentError(f"{label} must be a normalized run-relative path")
        candidate = self.root
        for part in raw.parts:
            candidate = candidate / part
            if candidate.is_symlink():
                raise ExperimentError(f"{label} may not traverse symlinks")
        if not candidate.is_file():
            raise ExperimentError(f"{label} must be a run-owned regular file")
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(self.root)
        except (OSError, ValueError) as exc:
            raise ExperimentError(f"{label} escapes the run") from exc
        if resolved != candidate:
            raise ExperimentError(f"{label} may not traverse symlinks")
        return candidate

    @staticmethod
    def _changed_blocks_from_tool_audit(session: Mapping[str, Any], session_id: str) -> int:
        audit = session.get("tool_audit")
        expected_audit_keys = {
            "probe_rounds",
            "probe_sequences",
            "analysis_calls",
            "commits",
            "effective_logical_edits_conservative",
            "unique_logical_weights",
            "audit_sha256",
            "committed_edits",
        }
        if not isinstance(audit, Mapping) or set(audit) != expected_audit_keys:
            raise ExperimentError(f"Editor tool audit schema mismatch: {session_id}")
        for key in expected_audit_keys - {"audit_sha256", "committed_edits"}:
            value = audit[key]
            if type(value) is not int or value < 0:
                raise ExperimentError(f"Editor tool audit count is invalid: {session_id}")
        entries = audit.get("committed_edits")
        digest = audit.get("audit_sha256")
        if (
            not isinstance(entries, list)
            or not isinstance(digest, str)
            or not _is_sha256(digest)
            or _tool_audit_sha256(entries) != digest
        ):
            raise ExperimentError(f"Editor tool audit hash mismatch: {session_id}")

        active: list[tuple[str, tuple[int, ...]]] = []
        commit_number = 0
        commit_keys = {
            "time_unix",
            "commit_number",
            "tensor",
            "requested_count",
            "effective_count",
            "changed_codes",
            "changed_scales",
            "max_abs_requested_delta",
            "max_abs_effective_delta",
            "touched_blocks",
            "audit_sha256",
            "effective_l2",
            "collateral_count",
        }
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ExperimentError(f"Editor tool audit entry is invalid: {session_id}")
            if entry.get("action") == FINALIZATION_ACTION:
                try:
                    restored = finalization_restore_applied(entry)
                except HarnessError as exc:
                    raise ExperimentError(
                        f"Editor finalization audit is invalid: {session_id}"
                    ) from exc
                if restored:
                    if not active:
                        raise ExperimentError(
                            f"Editor finalization restore is invalid: {session_id}"
                        )
                    active.pop()
                continue
            if entry.get("action") == "restore_last_commit":
                if set(entry) != {"time_unix", "action"} or not active:
                    raise ExperimentError(f"Editor restore audit is invalid: {session_id}")
                if not _is_finite_number(entry["time_unix"]):
                    raise ExperimentError(f"Editor restore time is invalid: {session_id}")
                active.pop()
                continue
            if set(entry) != commit_keys:
                raise ExperimentError(f"Editor commit audit schema mismatch: {session_id}")
            commit_number += 1
            if entry.get("commit_number") != commit_number:
                raise ExperimentError(f"Editor commit sequence is invalid: {session_id}")
            tensor = entry.get("tensor")
            blocks = entry.get("touched_blocks")
            if not isinstance(tensor, str) or not tensor:
                raise ExperimentError(f"Editor commit tensor is invalid: {session_id}")
            if (
                not isinstance(blocks, list)
                or any(type(block) is not int or block < 0 for block in blocks)
                or len(blocks) != len(set(blocks))
            ):
                raise ExperimentError(f"Editor commit block list is invalid: {session_id}")
            for key in (
                "requested_count",
                "effective_count",
                "changed_codes",
                "changed_scales",
                "collateral_count",
            ):
                if type(entry[key]) is not int or entry[key] < 0:
                    raise ExperimentError(f"Editor commit count is invalid: {session_id}")
            for key in (
                "time_unix",
                "max_abs_requested_delta",
                "max_abs_effective_delta",
                "effective_l2",
            ):
                if not _is_finite_number(entry[key]):
                    raise ExperimentError(f"Editor commit numeric value is invalid: {session_id}")
            if not isinstance(entry["audit_sha256"], str) or not _is_sha256(entry["audit_sha256"]):
                raise ExperimentError(f"Editor commit hash is invalid: {session_id}")
            active.append((tensor, tuple(blocks)))
        if audit["commits"] != commit_number:
            raise ExperimentError(f"Editor tool audit commit count mismatch: {session_id}")
        return len({(tensor, block) for tensor, blocks in active for block in blocks})

    @staticmethod
    def _checkpoint_primary_scores(
        record: Mapping[str, Any], *, session_id: str
    ) -> Mapping[str, Mapping[str, float]]:
        """Extract only the validated prompt-level primary score mapping."""

        tasks = record.get("tasks")
        if not isinstance(tasks, Mapping) or set(tasks) != set(_SCREEN_TASK_KEYS):
            raise ExperimentError(f"Checkpoint task evidence is invalid: {session_id}")
        result: dict[str, Mapping[str, float]] = {}
        for task in _SCREEN_TASK_KEYS:
            task_record = tasks.get(task)
            rows = task_record.get("items") if isinstance(task_record, Mapping) else None
            if not isinstance(rows, list) or not rows:
                raise ExperimentError(f"{task} checkpoint item evidence is invalid: {session_id}")
            scores: dict[str, float] = {}
            for row in rows:
                if not isinstance(row, Mapping):
                    raise ExperimentError(
                        f"{task} checkpoint item evidence is invalid: {session_id}"
                    )
                item_id = row.get("item_id")
                score = row.get("score")
                if task == "ifeval_synthetic":
                    score = score.get("prompt_strict") if isinstance(score, Mapping) else None
                if (
                    not isinstance(item_id, str)
                    or not item_id
                    or item_id in scores
                    or type(score) is not bool
                ):
                    raise ExperimentError(
                        f"{task} checkpoint primary score is invalid: {session_id}"
                    )
                scores[item_id] = float(score)
            result[task] = scores
        return result

    @staticmethod
    def _checkpoint_comparison_value(
        comparisons: Mapping[str, Any],
        *,
        comparison: str,
        task: str,
        session_id: str,
        unit_bounded: bool,
    ) -> float:
        values = comparisons.get(comparison)
        value = values.get(task) if isinstance(values, Mapping) else None
        if not _is_finite_number(value) or (unit_bounded and not 0.0 <= float(value) <= 1.0):
            raise ExperimentError(f"Checkpoint {comparison} evidence is invalid: {session_id}")
        return float(value)

    @staticmethod
    def _paired_screen_gains(
        raw_rows: Any,
        *,
        expected_ids: set[str],
        task: str,
        session_id: str,
        trusted_baseline: Mapping[str, float],
        trusted_candidate: Mapping[str, float],
    ) -> tuple[float, float]:
        if not isinstance(raw_rows, list) or len(raw_rows) != 512:
            raise ExperimentError(
                f"{task} screen scores must contain exactly 512 items: {session_id}"
            )
        if set(trusted_baseline) != expected_ids or set(trusted_candidate) != expected_ids:
            raise ExperimentError(
                f"{task} checkpoint item set differs from the registered split: {session_id}"
            )
        observed_ids: list[str] = []
        candidate_deltas: list[float] = []
        sham_deltas: list[float] = []
        for row in raw_rows:
            if not isinstance(row, Mapping) or set(row) != {
                "item_id",
                "baseline",
                "candidate",
                "sham",
            }:
                raise ExperimentError(f"{task} screen score schema mismatch: {session_id}")
            item_id = row.get("item_id")
            if not isinstance(item_id, str) or not item_id:
                raise ExperimentError(f"{task} screen item ID is invalid: {session_id}")
            if item_id not in expected_ids or item_id in observed_ids:
                raise ExperimentError(f"{task} screen item set mismatch: {session_id}")
            observed_ids.append(item_id)
            values = [row[key] for key in ("baseline", "candidate", "sham")]
            if any(not _is_unit_score(value) for value in values):
                raise ExperimentError(f"{task} screen score is invalid: {session_id}")
            baseline, candidate, sham = (float(value) for value in values)
            if baseline != trusted_baseline.get(item_id) or candidate != trusted_candidate.get(
                item_id
            ):
                raise ExperimentError(
                    f"{task} screen model scores differ from checkpoint evidence: {session_id}"
                )
            candidate_deltas.append(candidate - baseline)
            sham_deltas.append(sham - baseline)
        if len(set(observed_ids)) != 512 or set(observed_ids) != expected_ids:
            raise ExperimentError(f"{task} screen item set mismatch: {session_id}")
        return fmean(candidate_deltas), fmean(sham_deltas)

    def _select_and_record_candidate_rows(
        self,
        candidates: Iterable[Candidate],
        *,
        count: int,
        selection_mode: str,
        evidence_sha256: str,
        screen_evidence_inputs: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[Candidate]:
        if self.stage is not RunStage.SCREEN_COMPLETE:
            raise ExperimentError("Candidate selection is only allowed after screening")
        locked_count = self.config.phase("confirm").selection_count
        if count != locked_count:
            raise ExperimentError(f"Selection count is locked to {locked_count}; received {count}")
        rows = list(candidates)
        aggregated = self._aggregate_screen_candidates(rows)
        ranked = sorted(
            (
                candidate
                for candidate in aggregated
                if candidate.eligible and candidate.condition != "bf16"
            ),
            key=lambda item: (
                -item.macro_gain,
                item.changed_blocks,
                item.regression_drift,
                item.candidate_id,
            ),
        )
        selected = ranked[:count]
        if len(selected) != count:
            raise ExperimentError(f"Only {len(selected)} candidates pass the locked go/no-go rule")

        if selection_mode == _RUN_OWNED_SELECTION_MODE:
            if screen_evidence_inputs is None:
                raise ExperimentError(
                    "Run-owned selection requires complete screen evidence inputs"
                )
        elif screen_evidence_inputs is not None:
            raise ExperimentError("Exploratory selection cannot publish hidden screen evidence")

        with self._locked():
            self.verify_event_chain()
            state = dict(self.state)
            if state.get("selected_candidates"):
                raise ExperimentError("Candidate selection has already been recorded")

            selection_reference: Mapping[str, Any] | None = None
            artifact_path: Path | None = None
            if screen_evidence_inputs is not None:
                payload = self._build_selection_evidence_payload(
                    rows,
                    screen_evidence_inputs,
                    aggregated,
                    ranked,
                    selected,
                    count=count,
                )
                selection_reference, artifact_path = self._publish_selection_evidence(payload)
                selected = self._selected_candidates_from_selection_evidence(selection_reference)
                evidence_sha256 = str(selection_reference["sha256"])

            selected_state = [dataclasses.asdict(item) for item in selected]
            provenance: dict[str, Any] = {
                "mode": selection_mode,
                "evidence_sha256": evidence_sha256,
            }
            event_payload: dict[str, Any] = {
                "selection_rule": _SCREEN_SELECTION_RULE,
                "selection_mode": selection_mode,
                "evidence_sha256": evidence_sha256,
                "candidates": selected_state,
            }
            if selection_reference is not None:
                provenance["selection_evidence"] = dict(selection_reference)
                event_payload["selection_evidence"] = dict(selection_reference)

            event_path = self.root / self.EVENT_FILE
            original_event_bytes = event_path.stat().st_size
            try:
                self._append_event("candidates_selected", event_payload)
                state["selected_candidates"] = selected_state
                state["selection_provenance"] = provenance
                state["updated_unix"] = time.time()
                _atomic_json(self.root / self.STATE_FILE, state)
            except Exception:
                with event_path.open("r+b") as handle:
                    handle.truncate(original_event_bytes)
                    handle.flush()
                    os.fsync(handle.fileno())
                if artifact_path is not None:
                    artifact_path.unlink(missing_ok=True)
                raise
            self.verify_event_chain()
        return selected

    def _aggregate_screen_candidates(self, rows: Sequence[Candidate]) -> list[Candidate]:
        """Validate complete screen coverage and aggregate preregistered replicates."""

        expected_plans = self.session_plan("screen")
        plans_by_id = {plan.session_id: plan for plan in expected_plans}
        expected_ids = set(plans_by_id)
        observed_ids = [candidate.candidate_id for candidate in rows]
        if len(observed_ids) != len(set(observed_ids)) or set(observed_ids) != expected_ids:
            raise ExperimentError("Candidate rows must match every preregistered screen session")
        grouped: dict[str, list[Candidate]] = {}
        for candidate in rows:
            plan = plans_by_id[candidate.candidate_id]
            if candidate.condition != plan.condition:
                raise ExperimentError(
                    f"Candidate condition does not match its screen plan: {candidate.candidate_id}"
                )
            if not _is_sha256(candidate.patch_sha256):
                raise ExperimentError("Every screen candidate requires a lowercase patch SHA-256")
            metrics = (
                candidate.gsm8k_gain,
                candidate.ifeval_gain,
                candidate.sham_macro_gain,
                candidate.regression_drift,
            )
            if (
                any(not _is_finite_number(value) for value in metrics)
                or not -1.0 <= candidate.gsm8k_gain <= 1.0
                or not -1.0 <= candidate.ifeval_gain <= 1.0
                or not -1.0 <= candidate.sham_macro_gain <= 1.0
                or not 0.0 <= candidate.regression_drift <= 1.0
                or type(candidate.changed_blocks) is not int
                or candidate.changed_blocks < 0
                or type(candidate.native_layout_verified) is not bool
                or type(candidate.noop_gate_verified) is not bool
            ):
                raise ExperimentError(
                    f"Candidate metrics or gates are invalid: {candidate.candidate_id}"
                )
            grouped.setdefault(candidate.condition, []).append(candidate)
        screen_replicates = self.config.phase("screen").replicates
        if any(len(group) != screen_replicates for group in grouped.values()):
            raise ExperimentError("Each screen condition requires every preregistered replicate")

        aggregated: list[Candidate] = []
        for condition, group in sorted(grouped.items()):
            body = [
                dataclasses.asdict(item)
                for item in sorted(group, key=lambda item: item.candidate_id)
            ]
            aggregated.append(
                Candidate(
                    candidate_id=f"aggregate:{condition}",
                    condition=condition,
                    patch_sha256=canonical_sha256(body),
                    gsm8k_gain=fmean(item.gsm8k_gain for item in group),
                    ifeval_gain=fmean(item.ifeval_gain for item in group),
                    sham_macro_gain=fmean(item.sham_macro_gain for item in group),
                    changed_blocks=sum(item.changed_blocks for item in group),
                    regression_drift=fmean(item.regression_drift for item in group),
                    native_layout_verified=all(item.native_layout_verified for item in group),
                    noop_gate_verified=all(item.noop_gate_verified for item in group),
                )
            )
        return aggregated

    @staticmethod
    def _selection_eligibility(candidate: Candidate) -> Mapping[str, Any]:
        reasons: list[str] = []
        if candidate.condition == "bf16":
            reasons.append("reference_condition_excluded")
        if not candidate.native_layout_verified:
            reasons.append("native_layout_gate_failed")
        if not candidate.noop_gate_verified:
            reasons.append("noop_gate_failed")
        if candidate.macro_gain < 0.02:
            reasons.append("macro_gain_below_0.02")
        if candidate.gsm8k_gain < -0.01:
            reasons.append("gsm8k_gain_below_-0.01")
        if candidate.ifeval_gain < -0.01:
            reasons.append("ifeval_gain_below_-0.01")
        if candidate.macro_gain <= candidate.sham_macro_gain:
            reasons.append("did_not_beat_sham")
        return {
            "eligible": not reasons,
            "reasons": reasons if reasons else ["passes_locked_go_no_go_rule"],
        }

    def _build_selection_evidence_payload(
        self,
        rows: Sequence[Candidate],
        screen_evidence_inputs: Sequence[Mapping[str, Any]],
        aggregated: Sequence[Candidate],
        ranked: Sequence[Candidate],
        selected: Sequence[Candidate],
        *,
        count: int,
    ) -> Mapping[str, Any]:
        inputs_by_session = {str(item.get("session_id")): item for item in screen_evidence_inputs}
        if len(inputs_by_session) != len(screen_evidence_inputs):
            raise ExperimentError("Screen selection inputs contain duplicate sessions")
        expected_ids = {item.candidate_id for item in rows}
        if set(inputs_by_session) != expected_ids:
            raise ExperimentError("Screen selection inputs do not cover every candidate")

        rank_by_condition = {
            candidate.condition: index for index, candidate in enumerate(ranked, start=1)
        }
        selected_conditions = [candidate.condition for candidate in selected]
        selected_set = set(selected_conditions)
        replicate_records: list[Mapping[str, Any]] = []
        input_manifest: list[Mapping[str, Any]] = []
        for candidate in sorted(rows, key=lambda item: item.candidate_id):
            source = inputs_by_session[candidate.candidate_id]
            expected_identity = {
                "session_id": candidate.candidate_id,
                "condition": candidate.condition,
                "patch_sha256": candidate.patch_sha256,
            }
            if any(source.get(key) != value for key, value in expected_identity.items()):
                raise ExperimentError(
                    f"Screen selection input identity mismatch: {candidate.candidate_id}"
                )
            if set(source) != {
                "session_id",
                "condition",
                "replicate",
                "run_id",
                "trajectory_id",
                "screen_evaluation_sha256",
                "editor_session_sha256",
                "patch_sha256",
                "sham_gain",
                "per_task_regression",
                "checkpoint_evidence",
            }:
                raise ExperimentError(
                    f"Screen selection input schema mismatch: {candidate.candidate_id}"
                )
            inputs = {
                "screen_evaluation_sha256": source["screen_evaluation_sha256"],
                "editor_session_sha256": source["editor_session_sha256"],
                "checkpoint_evidence": source["checkpoint_evidence"],
            }
            input_manifest.append({"session_id": candidate.candidate_id, **inputs})
            replicate_records.append(
                {
                    "session_id": candidate.candidate_id,
                    "condition": candidate.condition,
                    "replicate": source["replicate"],
                    "run_id": source["run_id"],
                    "trajectory_id": source["trajectory_id"],
                    "patch_sha256": candidate.patch_sha256,
                    "primary_gain": {
                        "gsm8k": candidate.gsm8k_gain,
                        "ifeval_synthetic": candidate.ifeval_gain,
                        "macro": candidate.macro_gain,
                    },
                    "sham_gain": source["sham_gain"],
                    "per_task_regression": source["per_task_regression"],
                    "changed_blocks": candidate.changed_blocks,
                    "gates": {
                        "native_layout_verified": candidate.native_layout_verified,
                        "noop_gate_verified": candidate.noop_gate_verified,
                    },
                    "eligibility": self._selection_eligibility(candidate),
                    "aggregate_rank": rank_by_condition.get(candidate.condition),
                    "selected": candidate.condition in selected_set,
                    "inputs": inputs,
                }
            )

        rows_by_condition: dict[str, list[Candidate]] = {}
        sources_by_condition: dict[str, list[Mapping[str, Any]]] = {}
        for candidate in rows:
            rows_by_condition.setdefault(candidate.condition, []).append(candidate)
            sources_by_condition.setdefault(candidate.condition, []).append(
                inputs_by_session[candidate.candidate_id]
            )
        aggregate_records: list[Mapping[str, Any]] = []
        for candidate in sorted(aggregated, key=lambda item: item.condition):
            group = sorted(
                rows_by_condition[candidate.condition], key=lambda item: item.candidate_id
            )
            sources = sources_by_condition[candidate.condition]
            sham_gain = {
                key: fmean(float(item["sham_gain"][key]) for item in sources)
                for key in (*_SCREEN_TASK_KEYS, "macro")
            }
            regression = {
                key: fmean(float(item["per_task_regression"][key]) for item in sources)
                for key in (*_SCREEN_TASK_KEYS, "macro")
            }
            aggregate_records.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "condition": candidate.condition,
                    "aggregate_sha256": candidate.patch_sha256,
                    "replicate_count": len(group),
                    "session_ids": [item.candidate_id for item in group],
                    "primary_gain": {
                        "gsm8k": candidate.gsm8k_gain,
                        "ifeval_synthetic": candidate.ifeval_gain,
                        "macro": candidate.macro_gain,
                    },
                    "sham_gain": sham_gain,
                    "per_task_regression": regression,
                    "changed_blocks": candidate.changed_blocks,
                    "gates": {
                        "native_layout_verified": candidate.native_layout_verified,
                        "noop_gate_verified": candidate.noop_gate_verified,
                    },
                    "eligibility": self._selection_eligibility(candidate),
                    "aggregate_rank": rank_by_condition.get(candidate.condition),
                    "selected": candidate.condition in selected_set,
                }
            )

        body = {
            "schema_version": 1,
            "evidence_kind": "screen_candidate_selection",
            "study_id": self.config.study_id,
            "config_fingerprint": self.config.fingerprint,
            "selection_rule": _SCREEN_SELECTION_RULE,
            "selection_mode": _RUN_OWNED_SELECTION_MODE,
            "selection_count": count,
            "ranking_tiebreak": [
                "macro_gain_desc",
                "changed_blocks_asc",
                "regression_drift_asc",
                "candidate_id_asc",
            ],
            "input_manifest_sha256": canonical_sha256(input_manifest),
            "replicates": replicate_records,
            "aggregates": aggregate_records,
            "aggregate_ranking": [candidate.condition for candidate in ranked],
            "selected_conditions": selected_conditions,
        }
        return {**body, "evidence_id": canonical_sha256(body)}

    def _publish_selection_evidence(
        self, payload: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], Path]:
        root = self.root / "selection_evidence"
        if root.is_symlink():
            raise ExperimentError("Selection evidence directory may not be a symlink")
        if root.exists():
            if not root.is_dir():
                raise ExperimentError("Selection evidence root is not a directory")
        else:
            root.mkdir(mode=0o700)
            root.chmod(0o700)
        root_stat = root.stat()
        if root_stat.st_uid != os.getuid() or stat.S_IMODE(root_stat.st_mode) != 0o700:
            raise ExperimentError("Selection evidence directory must be owner-only")
        path = self.root / _SCREEN_SELECTION_EVIDENCE_PATH
        if path.exists() or path.is_symlink():
            raise ExperimentError("Selection evidence has already been published")
        _atomic_json(path, payload)
        path.chmod(0o600)
        reference = {
            "path": _SCREEN_SELECTION_EVIDENCE_PATH,
            "sha256": file_sha256(path),
            "evidence_id": payload["evidence_id"],
            "input_manifest_sha256": payload["input_manifest_sha256"],
        }
        self._selected_candidates_from_selection_evidence(reference)
        return reference, path

    def _selected_candidates_from_selection_evidence(
        self, reference: Mapping[str, Any]
    ) -> list[Candidate]:
        if (
            set(reference)
            != {
                "path",
                "sha256",
                "evidence_id",
                "input_manifest_sha256",
            }
            or reference.get("path") != _SCREEN_SELECTION_EVIDENCE_PATH
        ):
            raise ExperimentError("Selection evidence reference schema is invalid")
        if any(
            not isinstance(reference.get(key), str) or not _is_sha256(str(reference[key]))
            for key in ("sha256", "evidence_id", "input_manifest_sha256")
        ):
            raise ExperimentError("Selection evidence reference hashes are invalid")
        path = self._owned_regular_file(str(reference["path"]), "selection evidence artifact")
        path_stat = path.stat()
        root_stat = path.parent.stat()
        if (
            path_stat.st_uid != os.getuid()
            or stat.S_IMODE(path_stat.st_mode) != 0o600
            or root_stat.st_uid != os.getuid()
            or stat.S_IMODE(root_stat.st_mode) != 0o700
        ):
            raise ExperimentError("Selection evidence artifact must be owner-only")
        if file_sha256(path) != reference["sha256"]:
            raise ExperimentError("Selection evidence artifact hash mismatch")
        payload = _load_json_object(path, "selection evidence artifact")
        body = {key: value for key, value in payload.items() if key != "evidence_id"}
        if (
            payload.get("evidence_id") != canonical_sha256(body)
            or payload.get("evidence_id") != reference["evidence_id"]
            or payload.get("input_manifest_sha256") != reference["input_manifest_sha256"]
        ):
            raise ExperimentError("Selection evidence content binding is invalid")
        return self._validate_selection_evidence_payload(payload)

    def _validate_selection_evidence_payload(self, payload: Mapping[str, Any]) -> list[Candidate]:
        expected_keys = {
            "schema_version",
            "evidence_kind",
            "study_id",
            "config_fingerprint",
            "selection_rule",
            "selection_mode",
            "selection_count",
            "ranking_tiebreak",
            "input_manifest_sha256",
            "replicates",
            "aggregates",
            "aggregate_ranking",
            "selected_conditions",
            "evidence_id",
        }
        if set(payload) != expected_keys or any(
            (
                payload.get("schema_version") != 1,
                payload.get("evidence_kind") != "screen_candidate_selection",
                payload.get("study_id") != self.config.study_id,
                payload.get("config_fingerprint") != self.config.fingerprint,
                payload.get("selection_rule") != _SCREEN_SELECTION_RULE,
                payload.get("selection_mode") != _RUN_OWNED_SELECTION_MODE,
                payload.get("selection_count") != self.config.phase("confirm").selection_count,
            )
        ):
            raise ExperimentError("Selection evidence identity or schema is invalid")
        records = payload.get("replicates")
        if not isinstance(records, list):
            raise ExperimentError("Selection evidence replicate accounting is invalid")
        rows: list[Candidate] = []
        screen_inputs: list[Mapping[str, Any]] = []
        plans_by_id = {plan.session_id: plan for plan in self.session_plan("screen")}
        record_keys = {
            "session_id",
            "condition",
            "replicate",
            "run_id",
            "trajectory_id",
            "patch_sha256",
            "primary_gain",
            "sham_gain",
            "per_task_regression",
            "changed_blocks",
            "gates",
            "eligibility",
            "aggregate_rank",
            "selected",
            "inputs",
        }
        for record in records:
            if not isinstance(record, Mapping) or set(record) != record_keys:
                raise ExperimentError("Selection evidence replicate schema is invalid")
            session_id = record.get("session_id")
            condition = record.get("condition")
            primary = record.get("primary_gain")
            sham = record.get("sham_gain")
            regression = record.get("per_task_regression")
            gates = record.get("gates")
            inputs = record.get("inputs")
            metric_keys = {*_SCREEN_TASK_KEYS, "macro"}
            if (
                not isinstance(session_id, str)
                or not isinstance(condition, str)
                or not isinstance(primary, Mapping)
                or set(primary) != metric_keys
                or not isinstance(sham, Mapping)
                or set(sham) != metric_keys
                or not isinstance(regression, Mapping)
                or set(regression) != metric_keys
                or any(
                    not _is_finite_number(mapping[key])
                    for mapping in (primary, sham, regression)
                    for key in metric_keys
                )
                or not isinstance(gates, Mapping)
                or set(gates) != {"native_layout_verified", "noop_gate_verified"}
                or any(type(value) is not bool for value in gates.values())
                or type(record.get("changed_blocks")) is not int
                or int(record["changed_blocks"]) < 0
                or not isinstance(inputs, Mapping)
                or set(inputs)
                != {
                    "screen_evaluation_sha256",
                    "editor_session_sha256",
                    "checkpoint_evidence",
                }
            ):
                raise ExperimentError("Selection evidence replicate metrics are invalid")
            plan = plans_by_id.get(session_id)
            if (
                plan is None
                or condition != plan.condition
                or type(record.get("replicate")) is not int
                or record.get("replicate") != plan.replicate
                or type(record.get("run_id")) is not int
                or record.get("run_id") != plan.run_id
                or record.get("trajectory_id") != plan.trajectory_id
            ):
                raise ExperimentError("Selection evidence screen-plan identity is invalid")
            checkpoint_inputs = inputs.get("checkpoint_evidence")
            if not isinstance(checkpoint_inputs, Mapping) or set(checkpoint_inputs) != {
                "terminal",
                "round_zero",
            }:
                raise ExperimentError("Selection checkpoint input schema is invalid")
            for value in (
                inputs.get("screen_evaluation_sha256"),
                inputs.get("editor_session_sha256"),
            ):
                if not isinstance(value, str) or not _is_sha256(value):
                    raise ExperimentError("Selection input hash is invalid")
            for checkpoint in checkpoint_inputs.values():
                if (
                    not isinstance(checkpoint, Mapping)
                    or set(checkpoint) != {"evidence_id", "sha256"}
                    or any(
                        not isinstance(checkpoint.get(key), str)
                        or not _is_sha256(str(checkpoint[key]))
                        for key in ("evidence_id", "sha256")
                    )
                ):
                    raise ExperimentError("Selection checkpoint input hash is invalid")
            if not math.isclose(
                float(primary["macro"]),
                (float(primary["gsm8k"]) + float(primary["ifeval_synthetic"])) / 2,
                rel_tol=0.0,
                abs_tol=1e-15,
            ) or not math.isclose(
                float(sham["macro"]),
                (float(sham["gsm8k"]) + float(sham["ifeval_synthetic"])) / 2,
                rel_tol=0.0,
                abs_tol=1e-15,
            ):
                raise ExperimentError("Selection evidence macro accounting is invalid")
            if (
                any(not -1.0 <= float(primary[key]) <= 1.0 for key in metric_keys)
                or any(not -1.0 <= float(sham[key]) <= 1.0 for key in metric_keys)
                or any(not 0.0 <= float(regression[key]) <= 1.0 for key in metric_keys)
                or not math.isclose(
                    float(regression["macro"]),
                    (float(regression["gsm8k"]) + float(regression["ifeval_synthetic"])) / 2,
                    rel_tol=0.0,
                    abs_tol=1e-15,
                )
            ):
                raise ExperimentError("Selection evidence task metrics are out of range")
            candidate = Candidate(
                candidate_id=session_id,
                condition=condition,
                patch_sha256=str(record.get("patch_sha256")),
                gsm8k_gain=float(primary["gsm8k"]),
                ifeval_gain=float(primary["ifeval_synthetic"]),
                sham_macro_gain=float(sham["macro"]),
                changed_blocks=int(record["changed_blocks"]),
                regression_drift=float(regression["macro"]),
                native_layout_verified=bool(gates["native_layout_verified"]),
                noop_gate_verified=bool(gates["noop_gate_verified"]),
            )
            rows.append(candidate)
            screen_inputs.append(
                {
                    "session_id": session_id,
                    "condition": condition,
                    "replicate": record["replicate"],
                    "run_id": record["run_id"],
                    "trajectory_id": record["trajectory_id"],
                    "screen_evaluation_sha256": inputs["screen_evaluation_sha256"],
                    "editor_session_sha256": inputs["editor_session_sha256"],
                    "patch_sha256": record["patch_sha256"],
                    "sham_gain": sham,
                    "per_task_regression": regression,
                    "checkpoint_evidence": checkpoint_inputs,
                }
            )
        aggregated = self._aggregate_screen_candidates(rows)
        ranked = sorted(
            (
                candidate
                for candidate in aggregated
                if candidate.eligible and candidate.condition != "bf16"
            ),
            key=lambda item: (
                -item.macro_gain,
                item.changed_blocks,
                item.regression_drift,
                item.candidate_id,
            ),
        )
        count = self.config.phase("confirm").selection_count
        selected = ranked[:count]
        if len(selected) != count:
            raise ExperimentError("Selection evidence has too few eligible candidates")
        expected = self._build_selection_evidence_payload(
            rows,
            screen_inputs,
            aggregated,
            ranked,
            selected,
            count=count,
        )
        if canonical_json(payload) != canonical_json(expected):
            raise ExperimentError("Selection evidence accounting is not deterministic")
        return selected

    def _pinned_source_sha256(self, condition: str) -> str:
        artifact_id = _artifact_id_for_condition(condition)
        digest = ARTIFACT_MANIFESTS[artifact_id].files[0].expected_sha256
        if not isinstance(digest, str) or not _is_sha256(digest):
            raise ExperimentError(f"Pinned source has no SHA-256: {condition}")
        return digest

    def _selected_final_source_plans(self) -> Mapping[str, EditorSessionPlan]:
        """Select one confirmation start without consulting round-50 outcomes."""

        if self.state.get("final_source_selection_rule") != _FINAL_SOURCE_SELECTION_RULE:
            raise ExperimentError("Final source-selection rule is not preregistered")

        selected_conditions = {
            str(item["condition"]) for item in self.state.get("selected_candidates", [])
        }
        expected_conditions = selected_conditions | {"bf16"}
        grouped: dict[str, list[EditorSessionPlan]] = {}
        for plan in self.session_plan("confirm"):
            grouped.setdefault(plan.condition, []).append(plan)
        if set(grouped) != expected_conditions:
            raise ExperimentError("Confirmation source conditions are incomplete or ambiguous")

        result: dict[str, EditorSessionPlan] = {}
        expected_replicates = self.config.phase("confirm").replicates
        for condition in sorted(expected_conditions):
            plans = grouped[condition]
            identities = {(plan.replicate, plan.run_id, plan.trajectory_id) for plan in plans}
            if len(plans) != expected_replicates or len(identities) != expected_replicates:
                raise ExperimentError(
                    f"Confirmation source trajectories are incomplete: {condition}"
                )
            ranked = sorted(
                plans,
                key=lambda plan: (plan.replicate, plan.run_id, plan.trajectory_id),
            )
            chosen = ranked[0]
            # Replicate/run IDs are fixed by session_plan.  Requiring the exact
            # first ordinal makes accidental or post-hoc source substitution fatal.
            if chosen.replicate != 1 or chosen.run_id != _SESSION_RUN_IDS[0]:
                raise ExperimentError(
                    f"Preregistered first confirmation trajectory is unavailable: {condition}"
                )
            result[condition] = chosen
        return result

    def _confirmed_source_lineages(self) -> Mapping[str, Mapping[str, Any]]:
        """Reconstruct selected round-50 sources from immutable run evidence."""

        if self.stage is not RunStage.CONFIRM_COMPLETE:
            raise ExperimentError("Confirmed source lineage requires completed confirmation")
        self._assert_phase_session_snapshot("confirm", RunStage.CONFIRM_COMPLETE)

        from .checkpoint_evidence import validate_checkpoint_evidence

        result: dict[str, Mapping[str, Any]] = {}
        for condition, plan in self._selected_final_source_plans().items():
            session_path = self._owned_regular_file(
                f"editor_sessions/{plan.session_id}.json",
                f"confirmation session {plan.session_id}",
            )
            session = _load_json_object(session_path, f"confirmation session {plan.session_id}")
            required_identity = {
                "study_id": self.config.study_id,
                "config_fingerprint": self.config.fingerprint,
                "session_id": plan.session_id,
                "phase": "confirm",
                "condition": condition,
                "replicate": plan.replicate,
                "run_id": plan.run_id,
                "rounds": plan.rounds,
            }
            if any(session.get(key) != value for key, value in required_identity.items()):
                raise ExperimentError(
                    f"Confirmation source session identity mismatch: {plan.session_id}"
                )

            reference = session.get("checkpoint")
            if not isinstance(reference, Mapping) or set(reference) != {
                "checkpoint_id",
                "path",
                "sha256",
                "round_target",
                "store_token",
                "evaluation",
            }:
                raise ExperimentError(
                    f"Confirmation terminal checkpoint is invalid: {plan.session_id}"
                )
            checkpoint_id = reference.get("checkpoint_id")
            if (
                not isinstance(checkpoint_id, str)
                or not _is_sha256(checkpoint_id)
                or reference.get("round_target") != plan.rounds
            ):
                raise ExperimentError(
                    f"Confirmation terminal checkpoint binding mismatch: {plan.session_id}"
                )
            checkpoint_path = self._owned_regular_file(
                str(reference.get("path", "")),
                f"confirmation terminal checkpoint {plan.session_id}",
            )
            checkpoint_sha256 = file_sha256(checkpoint_path)
            if reference.get("sha256") != checkpoint_sha256:
                raise ExperimentError(f"Confirmation checkpoint hash mismatch: {plan.session_id}")

            evaluation_ref = reference.get("evaluation")
            expected_evaluation_path = f"checkpoint_evaluations/{checkpoint_id}.json"
            if (
                not isinstance(evaluation_ref, Mapping)
                or set(evaluation_ref) != {"path", "sha256"}
                or evaluation_ref.get("path") != expected_evaluation_path
            ):
                raise ExperimentError(
                    f"Confirmation evaluation binding is invalid: {plan.session_id}"
                )
            evidence_path = self._owned_regular_file(
                expected_evaluation_path,
                f"confirmation checkpoint evidence {plan.session_id}",
            )
            evidence_sha256 = file_sha256(evidence_path)
            if evaluation_ref.get("sha256") != evidence_sha256:
                raise ExperimentError(f"Confirmation evidence hash mismatch: {plan.session_id}")
            try:
                evidence = validate_checkpoint_evidence(self, evidence_path, actor="reporter")
            except Exception as exc:
                raise ExperimentError(
                    f"Confirmation checkpoint evidence failed validation: {plan.session_id}"
                ) from exc

            checkpoint = evidence.get("checkpoint")
            artifact = evidence.get("artifact")
            if (
                not isinstance(checkpoint, Mapping)
                or checkpoint.get("checkpoint_id") != checkpoint_id
                or checkpoint.get("record_path") != reference.get("path")
                or checkpoint.get("record_sha256") != checkpoint_sha256
                or checkpoint.get("trajectory_id") != plan.trajectory_id
                or checkpoint.get("session_id") != plan.session_id
                or checkpoint.get("phase") != "confirm"
                or checkpoint.get("condition") != condition
                or checkpoint.get("replicate") != plan.replicate
                or checkpoint.get("run_id") != plan.run_id
                or checkpoint.get("round_target") != plan.rounds
                or not isinstance(artifact, Mapping)
            ):
                raise ExperimentError(
                    f"Confirmation checkpoint evidence identity mismatch: {plan.session_id}"
                )
            evidence_id = evidence.get("evidence_id")
            current = artifact.get("current")
            if (
                not isinstance(evidence_id, str)
                or not _is_sha256(evidence_id)
                or not isinstance(current, Mapping)
                or not isinstance(current.get("path"), str)
                or not isinstance(current.get("sha256"), str)
                or not _is_sha256(str(current.get("sha256")))
            ):
                raise ExperimentError(
                    f"Confirmation artifact evidence is invalid: {plan.session_id}"
                )
            terminal_artifact_path = self._owned_regular_file(
                str(current["path"]),
                f"confirmation terminal artifact {plan.session_id}",
            )
            terminal_artifact_sha256 = file_sha256(terminal_artifact_path)
            if current.get("sha256") != terminal_artifact_sha256:
                raise ExperimentError(f"Confirmation artifact hash mismatch: {plan.session_id}")

            evaluation_lineage = evidence.get("lineage")
            parent_ref = (
                evaluation_lineage.get("parent_evaluation")
                if isinstance(evaluation_lineage, Mapping)
                else None
            )
            if (
                not isinstance(parent_ref, Mapping)
                or parent_ref.get("kind") != "record"
                or not isinstance(parent_ref.get("record_path"), str)
                or not isinstance(parent_ref.get("record_sha256"), str)
            ):
                raise ExperimentError(
                    f"Confirmation parent evaluation is invalid: {plan.session_id}"
                )
            parent_evidence_path = self._owned_regular_file(
                str(parent_ref["record_path"]),
                f"confirmation parent evidence {plan.session_id}",
            )
            if file_sha256(parent_evidence_path) != parent_ref.get("record_sha256"):
                raise ExperimentError(
                    f"Confirmation parent evidence hash mismatch: {plan.session_id}"
                )
            try:
                parent_evidence = validate_checkpoint_evidence(
                    self, parent_evidence_path, actor="reporter"
                )
            except Exception as exc:
                raise ExperimentError(
                    f"Confirmation parent evidence failed validation: {plan.session_id}"
                ) from exc
            parent_checkpoint = parent_evidence.get("checkpoint")
            parent_artifact = parent_evidence.get("artifact")
            parent_current = (
                parent_artifact.get("current") if isinstance(parent_artifact, Mapping) else None
            )
            if (
                parent_evidence.get("evidence_id") != parent_ref.get("evidence_id")
                or not isinstance(parent_checkpoint, Mapping)
                or parent_checkpoint.get("checkpoint_id") != parent_ref.get("checkpoint_id")
                or parent_checkpoint.get("trajectory_id") != plan.trajectory_id
                or parent_checkpoint.get("round_target") != plan.start_round
                or not isinstance(parent_current, Mapping)
                or not isinstance(parent_current.get("path"), str)
                or not isinstance(parent_current.get("sha256"), str)
            ):
                raise ExperimentError(f"Confirmation parent lineage mismatch: {plan.session_id}")
            parent_artifact_path = self._owned_regular_file(
                str(parent_current["path"]),
                f"confirmation parent artifact {plan.session_id}",
            )
            parent_artifact_sha256 = file_sha256(parent_artifact_path)
            if parent_current.get("sha256") != parent_artifact_sha256:
                raise ExperimentError(
                    f"Confirmation parent artifact hash mismatch: {plan.session_id}"
                )

            source_sha256 = self._pinned_source_sha256(condition)
            if artifact.get("source_sha256") != source_sha256 or artifact.get(
                "store_token"
            ) != reference.get("store_token"):
                raise ExperimentError(
                    f"Confirmation source artifact binding mismatch: {plan.session_id}"
                )
            final_artifact = session.get("final_artifact")
            expected_final_kind = (
                "logical_state_attestation" if condition == "bf16" else "versioned_file"
            )
            if (
                not isinstance(final_artifact, Mapping)
                or set(final_artifact) != {"kind", "path", "sha256", "store_token"}
                or final_artifact.get("kind") != expected_final_kind
                or final_artifact.get("store_token") != artifact.get("store_token")
                or not isinstance(final_artifact.get("path"), str)
                or not isinstance(final_artifact.get("sha256"), str)
                or not _is_sha256(str(final_artifact.get("sha256")))
            ):
                raise ExperimentError(
                    f"Confirmation final artifact token mismatch: {plan.session_id}"
                )
            final_path = self._owned_regular_file(
                str(final_artifact["path"]),
                f"confirmation final artifact {plan.session_id}",
            )
            if file_sha256(final_path) != final_artifact.get("sha256"):
                raise ExperimentError(
                    f"Confirmation final artifact hash mismatch: {plan.session_id}"
                )
            if condition == "bf16":
                self._validate_logical_state_attestation(
                    final_path,
                    session_id=plan.session_id,
                    condition=condition,
                    store_token=str(final_artifact["store_token"]),
                )
            if condition != "bf16" and (
                terminal_artifact_sha256 != artifact.get("store_token")
                or final_artifact.get("sha256") != artifact.get("store_token")
            ):
                raise ExperimentError(f"Confirmation packed artifact mismatch: {plan.session_id}")

            provenance = session.get("condition_provenance")
            if (
                not isinstance(provenance, Mapping)
                or provenance.get("condition") != condition
                or provenance.get("artifact_id") != _artifact_id_for_condition(condition)
                or provenance.get("source_sha256") != source_sha256
                or not isinstance(provenance.get("codec_id"), str)
                or not provenance.get("codec_id")
                or not isinstance(provenance.get("store_type"), str)
                or not provenance.get("store_type")
            ):
                raise ExperimentError(f"Confirmation codec provenance mismatch: {plan.session_id}")
            codec_provenance = {
                "schema_version": 1,
                "kind": "confirmed_checkpoint_codec_or_exporter",
                "condition": condition,
                "checkpoint_artifact_kind": artifact.get("kind"),
                "condition_provenance": dict(provenance),
                "condition_provenance_sha256": canonical_sha256(provenance),
            }

            edit_audit = evidence.get("edit_audit")
            tool_audit = edit_audit.get("tool_audit") if isinstance(edit_audit, Mapping) else None
            entries = tool_audit.get("committed_edits") if isinstance(tool_audit, Mapping) else None
            edit_manifest_sha256 = (
                edit_audit.get("committed_edit_audit_sha256")
                if isinstance(edit_audit, Mapping)
                else None
            )
            if (
                not isinstance(entries, list)
                or not isinstance(edit_manifest_sha256, str)
                or not _is_sha256(edit_manifest_sha256)
                or canonical_sha256(entries) != edit_manifest_sha256
            ):
                raise ExperimentError(f"Confirmation edit manifest is invalid: {plan.session_id}")

            selection = {
                "selection_rule": _FINAL_SOURCE_SELECTION_RULE,
                "condition": condition,
                "replicate": plan.replicate,
                "run_id": plan.run_id,
                "source_trajectory_id": plan.trajectory_id,
                "terminal_checkpoint_id": checkpoint_id,
                "terminal_checkpoint_sha256": checkpoint_sha256,
                "terminal_evidence_id": evidence_id,
                "terminal_evidence_sha256": evidence_sha256,
            }
            result[condition] = {
                **selection,
                "source_selection_sha256": canonical_sha256(selection),
                "source_artifact_sha256": source_sha256,
                "terminal_artifact_path": str(terminal_artifact_path.relative_to(self.root)),
                "terminal_artifact_sha256": terminal_artifact_sha256,
                "parent_artifact_sha256": parent_artifact_sha256,
                "edit_manifest_entries": entries,
                "edit_manifest_sha256": edit_manifest_sha256,
                "codec_or_exporter_provenance": codec_provenance,
            }
        return result

    def _pinned_codec_or_exporter_provenance(self, condition: str) -> Mapping[str, Any]:
        artifact_id = _artifact_id_for_condition(condition)
        manifest = ARTIFACT_MANIFESTS[artifact_id]
        item = manifest.files[0]
        return {
            "schema_version": 1,
            "kind": "pinned_untouched_artifact",
            "artifact_id": artifact_id,
            "repo_id": manifest.repo_id,
            "revision": manifest.revision,
            "storage_format": manifest.storage_format,
            "quantization": manifest.quantization,
            "filename": item.filename,
            "source_sha256": self._pinned_source_sha256(condition),
        }

    @staticmethod
    def _active_effective_edits(entries: Sequence[Any], *, label: str) -> list[Any]:
        """Convert an audit stream to the active EffectiveEdit stack."""

        from .harness import EffectiveEdit

        active: list[EffectiveEdit] = []
        for raw in entries:
            if not isinstance(raw, Mapping):
                raise ExperimentError(f"{label} contains a non-object edit")
            if raw.get("action") == FINALIZATION_ACTION:
                try:
                    restored = finalization_restore_applied(raw)
                except HarnessError as exc:
                    raise ExperimentError(
                        f"{label} contains an invalid finalization action"
                    ) from exc
                if restored:
                    if not active:
                        raise ExperimentError(
                            f"{label} contains a finalization restore without a commit"
                        )
                    active.pop()
                continue
            if raw.get("action") == "restore_last_commit":
                if set(raw) != {"time_unix", "action"} or not active:
                    raise ExperimentError(f"{label} contains an invalid restore action")
                active.pop()
                continue
            if not _EFFECTIVE_EDIT_KEYS.issubset(raw):
                raise ExperimentError(f"{label} has an incomplete effective edit")
            tensor = raw.get("tensor")
            blocks = raw.get("touched_blocks")
            digest = raw.get("audit_sha256")
            if (
                not isinstance(tensor, str)
                or not tensor
                or not isinstance(blocks, list)
                or any(type(block) is not int or block < 0 for block in blocks)
                or len(blocks) != len(set(blocks))
                or not isinstance(digest, str)
                or not _is_sha256(digest)
            ):
                raise ExperimentError(f"{label} has an invalid effective edit identity")
            integer_fields = (
                "requested_count",
                "effective_count",
                "changed_codes",
                "changed_scales",
                "collateral_count",
            )
            if any(type(raw.get(key)) is not int or raw[key] < 0 for key in integer_fields):
                raise ExperimentError(f"{label} has an invalid effective edit count")
            numeric_fields = (
                "max_abs_requested_delta",
                "max_abs_effective_delta",
                "effective_l2",
            )
            if any(
                not _is_finite_number(raw.get(key)) or float(raw[key]) < 0 for key in numeric_fields
            ):
                raise ExperimentError(f"{label} has an invalid effective edit magnitude")
            active.append(
                EffectiveEdit(
                    tensor=tensor,
                    requested_count=int(raw["requested_count"]),
                    effective_count=int(raw["effective_count"]),
                    changed_codes=int(raw["changed_codes"]),
                    changed_scales=int(raw["changed_scales"]),
                    max_abs_requested_delta=float(raw["max_abs_requested_delta"]),
                    max_abs_effective_delta=float(raw["max_abs_effective_delta"]),
                    touched_blocks=tuple(blocks),
                    audit_sha256=digest,
                    effective_l2=float(raw["effective_l2"]),
                    collateral_count=int(raw["collateral_count"]),
                )
            )
        return active

    def _validated_edit_manifest(
        self,
        patch: Mapping[str, Any],
        *,
        format_id: str,
        arm: str,
        expected_kind: str,
        expected_entries: Sequence[Any] | None,
    ) -> list[Any]:
        expected_path = f"final_artifact_derivations/{format_id}--{arm}.edits.json"
        if patch.get("edit_manifest_path") != expected_path:
            raise ExperimentError(f"Frozen edit manifest path mismatch: {(format_id, arm)}")
        path = self._owned_regular_file(expected_path, f"frozen edit manifest {(format_id, arm)}")
        payload = _load_json_object(path, f"frozen edit manifest {(format_id, arm)}")
        if set(payload) != {"schema_version", "kind", "entries"} or (
            payload.get("schema_version") != 1 or payload.get("kind") != expected_kind
        ):
            raise ExperimentError(f"Frozen edit manifest schema mismatch: {(format_id, arm)}")
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise ExperimentError(f"Frozen edit manifest entries are invalid: {(format_id, arm)}")
        if expected_entries is not None and entries != list(expected_entries):
            raise ExperimentError(
                f"Frozen edit manifest differs from confirmed source: {(format_id, arm)}"
            )
        digest = canonical_sha256(entries)
        if patch.get("edit_manifest_sha256") != digest:
            raise ExperimentError(f"Frozen edit manifest hash mismatch: {(format_id, arm)}")
        return entries

    def _arm_lineage_contract(
        self,
        format_id: str,
        arm: str,
        lineages: Mapping[str, Mapping[str, Any]],
    ) -> Mapping[str, Any]:
        """Return the exact preregistered derivation contract for one final arm."""

        if arm == "float_wsp_then_quantize":
            source_condition = "bf16"
        elif format_id in {"bf16", "gguf_fp16"}:
            source_condition = "bf16"
        else:
            source_condition = format_id
        source = lineages.get(source_condition)
        if not isinstance(source, Mapping):
            raise ExperimentError(f"No confirmed source lineage for {(format_id, arm)}")

        pinned_parent = self._pinned_source_sha256(format_id)
        expected_artifact_sha256: str | None = None
        expected_entries: Sequence[Any] | None = []
        edit_kind = "no_effective_edits"
        edit_sha256 = _EMPTY_EDIT_MANIFEST_SHA256
        control_seed: int | None = None
        derivation_type: str

        if arm in {"quant_untouched", "float_untouched"}:
            derivation_type = "pinned_source_copy"
            expected_artifact_sha256 = pinned_parent
            provenance = self._pinned_codec_or_exporter_provenance(format_id)
        elif arm == "quant_noop_roundtrip":
            derivation_type = "native_noop_roundtrip"
            expected_artifact_sha256 = pinned_parent
            provenance = lineages[format_id]["codec_or_exporter_provenance"]
        elif arm in {"quant_direct_wsp", "float_wsp"}:
            derivation_type = "selected_confirmed_wsp"
            expected_artifact_sha256 = str(source["terminal_artifact_sha256"])
            pinned_parent = str(source["parent_artifact_sha256"])
            expected_entries = source["edit_manifest_entries"]
            edit_kind = "confirmed_editor_audit"
            edit_sha256 = str(source["edit_manifest_sha256"])
            provenance = source["codec_or_exporter_provenance"]
        elif arm == "matched_random_edit":
            derivation_type = "matched_random_edit"
            expected_entries = None
            edit_kind = "matched_random_effective_edit_audit"
            edit_sha256 = None
            control_seed = self.config.seed
            provenance = lineages[format_id]["codec_or_exporter_provenance"]
        elif arm == "float_wsp_then_quantize":
            derivation_type = "float_wsp_then_quantize"
            expected_entries = source["edit_manifest_entries"]
            edit_kind = "confirmed_editor_audit"
            edit_sha256 = str(source["edit_manifest_sha256"])
            pinned_parent = str(source["terminal_artifact_sha256"])
            provenance = {
                "schema_version": 1,
                "kind": "confirmed_bf16_export_then_target_quantize",
                "source_exporter": source["codec_or_exporter_provenance"],
                "target_codec": lineages[format_id]["codec_or_exporter_provenance"],
            }
        else:
            raise ExperimentError(f"Unknown frozen derivation arm: {(format_id, arm)}")

        return {
            "source": source,
            "derivation_type": derivation_type,
            "parent_artifact_sha256": pinned_parent,
            "expected_artifact_sha256": expected_artifact_sha256,
            "edit_kind": edit_kind,
            "expected_edit_entries": expected_entries,
            "edit_manifest_sha256": edit_sha256,
            "codec_or_exporter_provenance": provenance,
            "control_seed": control_seed,
        }

    def record_frozen_patches(self, patches: Sequence[Mapping[str, Any]]) -> None:
        """Freeze every final arm with reproducible confirmation-to-artifact lineage."""

        if self.stage is not RunStage.CONFIRM_COMPLETE:
            raise ExperimentError("Final patches can only be recorded after confirmation")
        self.require_final_source_selection_rule()
        self.verify_event_chain()
        lineages = self._confirmed_source_lineages()
        selected_conditions = {
            str(item["condition"]) for item in self.state.get("selected_candidates", [])
        }
        quant_arms = {
            "quant_untouched",
            "quant_noop_roundtrip",
            "quant_direct_wsp",
            "matched_random_edit",
            "float_wsp_then_quantize",
        }
        expected_pairs = {
            (condition, arm) for condition in selected_conditions for arm in quant_arms
        }
        expected_pairs.update(
            {
                ("bf16", "float_untouched"),
                ("bf16", "float_wsp"),
            }
        )
        if any(condition.startswith("gguf_") for condition in selected_conditions):
            expected_pairs.add(("gguf_fp16", "float_untouched"))
        normalized: list[Mapping[str, Any]] = []
        observed_pairs: set[tuple[str, str]] = set()
        observed_paths: set[Path] = set()
        for patch in patches:
            if not isinstance(patch, Mapping) or set(patch) != _FROZEN_PATCH_KEYS:
                raise ExperimentError("Frozen artifact lineage schema is invalid")
            format_id = str(patch.get("format_id", ""))
            arm = str(patch.get("arm", ""))
            pair = (format_id, arm)
            digest = str(patch.get("artifact_sha256", ""))
            if pair not in expected_pairs:
                raise ExperimentError(f"Frozen artifact arm was not expected: {pair}")
            if pair in observed_pairs:
                raise ExperimentError(f"Duplicate frozen artifact arm: {pair}")
            if not _is_sha256(digest):
                raise ExperimentError("Each frozen artifact requires a lowercase SHA-256")
            raw_path = patch.get("artifact_path")
            if not isinstance(raw_path, str) or not raw_path:
                raise ExperimentError("Each frozen artifact requires artifact_path")
            artifact = self._owned_regular_file(raw_path, f"frozen artifact {pair}")
            relative = artifact.relative_to(self.root)
            if artifact in observed_paths:
                raise ExperimentError("Each frozen arm requires its own immutable artifact path")
            if file_sha256(artifact) != digest:
                raise ExperimentError(f"Frozen artifact hash mismatch: {pair}")

            contract = self._arm_lineage_contract(format_id, arm, lineages)
            source = contract["source"]
            source_bindings = {
                "source_selection_rule": source["selection_rule"],
                "source_selection_sha256": source["source_selection_sha256"],
                "source_trajectory_id": source["source_trajectory_id"],
                "terminal_checkpoint_id": source["terminal_checkpoint_id"],
                "terminal_checkpoint_sha256": source["terminal_checkpoint_sha256"],
                "terminal_evidence_id": source["terminal_evidence_id"],
                "terminal_evidence_sha256": source["terminal_evidence_sha256"],
            }
            if any(patch.get(key) != value for key, value in source_bindings.items()):
                raise ExperimentError(f"Frozen source trajectory binding mismatch: {pair}")
            if patch.get("source_selection_rule") != _FINAL_SOURCE_SELECTION_RULE:
                raise ExperimentError(f"Frozen source selection rule mismatch: {pair}")
            if patch.get("derivation_type") != contract["derivation_type"]:
                raise ExperimentError(f"Frozen derivation type mismatch: {pair}")
            if patch.get("parent_artifact_sha256") != contract["parent_artifact_sha256"]:
                raise ExperimentError(f"Frozen parent artifact mismatch: {pair}")
            expected_artifact_sha256 = contract["expected_artifact_sha256"]
            if expected_artifact_sha256 is not None and digest != expected_artifact_sha256:
                raise ExperimentError(f"Frozen artifact is not the required source output: {pair}")
            if (
                patch.get("codec_or_exporter_provenance")
                != contract["codec_or_exporter_provenance"]
            ):
                raise ExperimentError(f"Frozen codec/exporter provenance mismatch: {pair}")

            entries = self._validated_edit_manifest(
                patch,
                format_id=format_id,
                arm=arm,
                expected_kind=str(contract["edit_kind"]),
                expected_entries=contract["expected_edit_entries"],
            )
            expected_edit_sha256 = contract["edit_manifest_sha256"]
            if (
                expected_edit_sha256 is not None
                and patch.get("edit_manifest_sha256") != expected_edit_sha256
            ):
                raise ExperimentError(f"Frozen edit audit lineage mismatch: {pair}")

            if arm == "matched_random_edit":
                if patch.get("control_seed") != self.config.seed:
                    raise ExperimentError(f"Matched-random control seed mismatch: {pair}")
                if any(
                    not isinstance(entry, Mapping) or set(entry) != _EFFECTIVE_EDIT_KEYS
                    for entry in entries
                ):
                    raise ExperimentError(f"Matched-random edit manifest schema mismatch: {pair}")
                source_edits = self._active_effective_edits(
                    lineages[format_id]["edit_manifest_entries"],
                    label=f"confirmed source edit audit {format_id}",
                )
                sham_edits = self._active_effective_edits(
                    entries,
                    label=f"matched-random edit audit {format_id}",
                )
                try:
                    from .controls import validate_effective_sham_match

                    expected_matching_audit = validate_effective_sham_match(
                        source_edits,
                        sham_edits,
                        l2_relative_tolerance=0.01,
                    )
                except Exception as exc:
                    raise ExperimentError(
                        f"Matched-random effective edit gate failed: {pair}"
                    ) from exc
                if patch.get("matching_audit") != expected_matching_audit:
                    raise ExperimentError(f"Matched-random audit mismatch: {pair}")
            elif patch.get("control_seed") is not None or patch.get("matching_audit") is not None:
                raise ExperimentError(f"Non-random arm has control metadata: {pair}")

            normalized_body = {
                key: (
                    str(relative)
                    if key == "artifact_path"
                    else dict(patch[key])
                    if key == "codec_or_exporter_provenance"
                    else patch[key]
                )
                for key in _FROZEN_PATCH_KEYS
                if key not in {"derivation_manifest_path", "derivation_manifest_sha256"}
            }
            expected_derivation_path = f"final_artifact_derivations/{format_id}--{arm}.json"
            if patch.get("derivation_manifest_path") != expected_derivation_path:
                raise ExperimentError(f"Frozen derivation manifest path mismatch: {pair}")
            derivation_path = self._owned_regular_file(
                expected_derivation_path,
                f"frozen derivation manifest {pair}",
            )
            derivation_payload = _load_json_object(
                derivation_path,
                f"frozen derivation manifest {pair}",
            )
            expected_derivation_payload = {
                "schema_version": 1,
                "study_id": self.config.study_id,
                "config_fingerprint": self.config.fingerprint,
                **normalized_body,
            }
            if derivation_payload != expected_derivation_payload:
                raise ExperimentError(f"Frozen derivation manifest content mismatch: {pair}")
            derivation_sha256 = file_sha256(derivation_path)
            if patch.get("derivation_manifest_sha256") != derivation_sha256:
                raise ExperimentError(f"Frozen derivation manifest hash mismatch: {pair}")

            observed_pairs.add(pair)
            observed_paths.add(artifact)
            normalized.append(
                {
                    **normalized_body,
                    "derivation_manifest_path": expected_derivation_path,
                    "derivation_manifest_sha256": derivation_sha256,
                }
            )
        if observed_pairs != expected_pairs:
            raise ExperimentError(
                "Frozen artifact set must exactly match all selected/control arms"
            )
        normalized.sort(key=lambda item: (str(item["format_id"]), str(item["arm"])))
        source_selection = {
            "selection_rule": _FINAL_SOURCE_SELECTION_RULE,
            "sources": [
                {
                    key: lineage[key]
                    for key in (
                        "condition",
                        "replicate",
                        "run_id",
                        "source_trajectory_id",
                        "terminal_checkpoint_id",
                        "terminal_checkpoint_sha256",
                        "terminal_evidence_id",
                        "terminal_evidence_sha256",
                        "source_selection_sha256",
                    )
                }
                for _, lineage in sorted(lineages.items())
            ],
        }
        with self._locked():
            state = dict(self.state)
            if state.get("frozen_patches"):
                raise ExperimentError("Final patches have already been recorded")
            state["frozen_patches"] = normalized
            state["final_source_selection"] = source_selection
            state["updated_unix"] = time.time()
            _atomic_json(self.root / self.STATE_FILE, state)
            self._append_event(
                "final_patches_recorded",
                {
                    "patches": normalized,
                    "source_selection": source_selection,
                },
            )

    def require_final_access(self) -> None:
        if self.stage not in {RunStage.PATCHES_FROZEN, RunStage.FINAL_COMPLETE}:
            raise ExperimentError("Final test access is locked until all patches are frozen")
        self._append_event(
            "final_accessed", {"frozen_patch_count": len(self.state["frozen_patches"])}
        )

    @contextmanager
    def _locked(self):
        with (self.root / self.LOCK_FILE).open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _append_event(self, event_type: str, payload: Mapping[str, Any]) -> str:
        path = self.root / self.EVENT_FILE
        previous = "0" * 64
        if path.exists() and path.stat().st_size:
            with path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                position = handle.tell() - 1
                while position > 0:
                    handle.seek(position)
                    if handle.read(1) == b"\n" and position < handle.tell() - 1:
                        break
                    position -= 1
                handle.seek(max(position, 0))
                lines = [line for line in handle.read().splitlines() if line]
                if lines:
                    previous = json.loads(lines[-1])["event_sha256"]
        event = {
            "event_type": event_type,
            "payload": dict(payload),
            "previous_sha256": previous,
            "time_unix": time.time(),
        }
        event["event_sha256"] = hashlib.sha256(canonical_json(event).encode("utf-8")).hexdigest()
        with path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(event) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return str(event["event_sha256"])


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(canonical_json(value))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _is_unit_score(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    return _is_finite_number(value) and 0.0 <= float(value) <= 1.0


def _tool_audit_sha256(entries: Sequence[Any]) -> str:
    # This deliberately mirrors EditorToolbox._audit_summary byte-for-byte.
    encoded = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_json_object(path: Path, label: str) -> Mapping[str, Any]:
    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        value: dict[str, Any] = {}
        for key, item in pairs:
            if key in value:
                raise ExperimentError(f"{label} contains duplicate JSON keys")
            value[key] = item
        return value

    def reject_nonfinite_constant(value: str) -> None:
        raise ExperimentError(f"{label} contains non-finite JSON constant {value}")

    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(
                handle,
                object_pairs_hook=reject_duplicate_keys,
                parse_constant=reject_nonfinite_constant,
            )
    except ExperimentError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ExperimentError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, Mapping):
        raise ExperimentError(f"{label} must be a JSON object")
    return payload


def _artifact_id_for_condition(condition: str) -> str:
    if condition == "awq_int4":
        return "awq"
    if condition in ARTIFACT_MANIFESTS:
        return condition
    raise ExperimentError(f"No pinned artifact mapping for condition {condition}")
