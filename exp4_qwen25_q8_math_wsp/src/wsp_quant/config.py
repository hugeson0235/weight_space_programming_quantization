"""Strict configuration loading and preregistration fingerprints."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when a study configuration violates a preregistered invariant."""


@dataclasses.dataclass(frozen=True, slots=True)
class PhaseBudget:
    name: str
    cap_usd: float


@dataclasses.dataclass(frozen=True, slots=True)
class BudgetConfig:
    planned_total_usd: float
    application_stop_usd: float
    absolute_limit_usd: float
    checkpoint_costs_usd: tuple[tuple[int, float], ...]
    phases: tuple[PhaseBudget, ...]

    def phase_cap(self, phase: str) -> float:
        for item in self.phases:
            if item.name == phase:
                return item.cap_usd
        raise ConfigError(f"Unknown budget phase: {phase}")

    def checkpoint_cost(self, rounds: int) -> float:
        for checkpoint_rounds, cost in self.checkpoint_costs_usd:
            if checkpoint_rounds == rounds:
                return cost
        raise ConfigError(f"No budget estimate is registered for round {rounds}")


@dataclasses.dataclass(frozen=True, slots=True)
class EditorConfig:
    model: str
    reasoning_effort: str
    protocol_version: str
    max_request_input_tokens: int
    max_output_tokens: int
    secret_file: Path
    tool_interaction_call_cap: int
    max_sequences_per_round: int
    total_sequence_multiplier: int
    tensor_analysis_call_cap: int
    edit_commit_cap: int
    sparse_entries_per_call_cap: int
    logical_edit_fraction_cap: float
    strict_analysis_fraction: float


@dataclasses.dataclass(frozen=True, slots=True)
class PhaseConfig:
    name: str
    rounds: int
    replicates: int
    conditions: tuple[str, ...]
    continues_from: str | None = None
    selection_count: int | None = None
    include_bf16_control: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class CheckpointMeasurementConfig:
    horizons: tuple[int, ...]
    measure_every_trajectory_on_crossing: bool
    gsm8k_hidden_items: int
    ifeval_synthetic_hidden_items: int
    required_records: tuple[str, ...]
    recovery_loss_threshold: float
    final_data_sealed_until: str


@dataclasses.dataclass(frozen=True, slots=True)
class StudyConfig:
    schema_version: int
    study_id: str
    seed: int
    editor: EditorConfig
    budget: BudgetConfig
    phases: tuple[PhaseConfig, ...]
    checkpoint_measurements: CheckpointMeasurementConfig
    raw: Mapping[str, Any]
    source: Path

    def phase(self, name: str) -> PhaseConfig:
        for phase in self.phases:
            if phase.name == name:
                return phase
        raise ConfigError(f"Unknown experiment phase: {name}")

    def phase_condition_count(self, name: str) -> int:
        phase = self.phase(name)
        if phase.selection_count is not None:
            return phase.selection_count + int(phase.include_bf16_control)
        return len(phase.conditions)

    def phase_planned_cost_usd(self, name: str) -> float:
        """Return paid cost for this phase, counting only new trajectory work."""

        phase = self.phase(name)
        condition_count = self.phase_condition_count(name)
        target_cost = self.budget.checkpoint_cost(phase.rounds)
        if phase.continues_from is None:
            return condition_count * phase.replicates * target_cost
        predecessor = self.phase(phase.continues_from)
        continued_replicates = min(phase.replicates, predecessor.replicates)
        fresh_replicates = phase.replicates - continued_replicates
        extension_cost = target_cost - self.budget.checkpoint_cost(predecessor.rounds)
        return condition_count * (
            continued_replicates * extension_cost + fresh_replicates * target_cost
        )

    @property
    def fingerprint(self) -> str:
        return canonical_sha256(self.raw)


def canonical_json(value: Any) -> str:
    """Serialize JSON-like values deterministically."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: Any, key: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{key} must be a mapping")
    return value


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{key} must be a positive integer")
    return value


def _nonnegative_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{key} must be a non-negative integer")
    return value


def _positive_float(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigError(f"{key} must be positive")
    return float(value)


def load_study_config(path: str | Path) -> StudyConfig:
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    raw = _mapping(loaded, "root")

    if raw.get("schema_version") != 1:
        raise ConfigError("Only experiment schema_version 1 is supported")

    editor_raw = _mapping(raw.get("editor"), "editor")
    editor = EditorConfig(
        model=str(editor_raw.get("model", "")),
        reasoning_effort=str(editor_raw.get("reasoning_effort", "")),
        # Runs preregistered before the probe-pass correction remain readable,
        # but session.py refuses to extend them with the corrected runner.
        protocol_version=str(editor_raw.get("protocol_version", "wsp-sol-v1")),
        max_request_input_tokens=_positive_int(
            editor_raw.get("max_request_input_tokens"), "editor.max_request_input_tokens"
        ),
        max_output_tokens=_positive_int(
            editor_raw.get("max_output_tokens"), "editor.max_output_tokens"
        ),
        secret_file=Path(str(editor_raw.get("secret_file", ""))).expanduser(),
        tool_interaction_call_cap=_positive_int(
            editor_raw.get("tool_interaction_call_cap", 10),
            "editor.tool_interaction_call_cap",
        ),
        max_sequences_per_round=_positive_int(
            editor_raw.get("tool_round_sequence_cap"),
            "editor.tool_round_sequence_cap",
        ),
        total_sequence_multiplier=_positive_int(
            editor_raw.get("total_sequences_per_round_multiplier"),
            "editor.total_sequences_per_round_multiplier",
        ),
        tensor_analysis_call_cap=_positive_int(
            editor_raw.get("tensor_analysis_call_cap"), "editor.tensor_analysis_call_cap"
        ),
        edit_commit_cap=_positive_int(editor_raw.get("edit_commit_cap"), "editor.edit_commit_cap"),
        sparse_entries_per_call_cap=_positive_int(
            editor_raw.get("sparse_entries_per_call_cap"),
            "editor.sparse_entries_per_call_cap",
        ),
        logical_edit_fraction_cap=_positive_float(
            editor_raw.get("logical_edit_fraction_cap"), "editor.logical_edit_fraction_cap"
        ),
        strict_analysis_fraction=_positive_float(
            editor_raw.get("strict_analysis_fraction"), "editor.strict_analysis_fraction"
        ),
    )
    if editor.model != "gpt-6.2-sol":
        raise ConfigError("This preregistration requires editor.model=gpt-6.2-sol")
    if editor.reasoning_effort != "max":
        raise ConfigError("Primary editor sessions require reasoning_effort=max")
    if editor.protocol_version not in {"wsp-sol-v1", "wsp-sol-v2", "wsp-sol-v3"}:
        raise ConfigError("Unsupported editor.protocol_version")
    if editor.protocol_version == "wsp-sol-v2" and editor.tool_interaction_call_cap < 10:
        raise ConfigError("Corrected editor protocol requires at least 10 tool interactions")
    if editor.protocol_version == "wsp-sol-v3" and editor.tool_interaction_call_cap < 11:
        raise ConfigError(
            "Finalizing editor protocol requires ten probe calls plus one finalizer"
        )
    if editor.max_request_input_tokens > 250_000:
        raise ConfigError("Requests must remain at or below the 250k short-context safety limit")
    if editor.strict_analysis_fraction > editor.logical_edit_fraction_cap:
        raise ConfigError("strict analysis fraction cannot exceed the primary edit cap")

    budget_raw = _mapping(raw.get("budget"), "budget")
    if budget_raw.get("currency") != "USD":
        raise ConfigError("The preregistered budget currency must be USD")
    phase_caps_raw = _mapping(budget_raw.get("phases"), "budget.phases")
    checkpoint_costs_raw = _mapping(
        budget_raw.get("checkpoint_cost_usd"), "budget.checkpoint_cost_usd"
    )
    checkpoint_costs: list[tuple[int, float]] = []
    for raw_rounds, raw_cost in checkpoint_costs_raw.items():
        rounds = _positive_int(raw_rounds, f"budget.checkpoint_cost_usd.{raw_rounds}")
        checkpoint_costs.append(
            (
                rounds,
                _positive_float(raw_cost, f"budget.checkpoint_cost_usd.{raw_rounds}"),
            )
        )
    checkpoint_costs.sort()
    if len({rounds for rounds, _ in checkpoint_costs}) != len(checkpoint_costs):
        raise ConfigError("budget checkpoint rounds must be unique")
    if any(
        later_cost <= earlier_cost
        for (_, earlier_cost), (_, later_cost) in zip(
            checkpoint_costs, checkpoint_costs[1:], strict=False
        )
    ):
        raise ConfigError("budget checkpoint costs must increase with rounds")
    if checkpoint_costs != [(10, 0.75), (25, 2.25), (50, 4.5)]:
        raise ConfigError("Checkpoint costs must match the registered 10/25/50-round estimates")
    budget = BudgetConfig(
        planned_total_usd=_positive_float(budget_raw.get("planned_total"), "budget.planned_total"),
        application_stop_usd=_positive_float(
            budget_raw.get("application_stop"), "budget.application_stop"
        ),
        absolute_limit_usd=_positive_float(
            budget_raw.get("absolute_limit"), "budget.absolute_limit"
        ),
        checkpoint_costs_usd=tuple(checkpoint_costs),
        phases=tuple(
            PhaseBudget(str(name), _positive_float(cap, f"budget.phases.{name}"))
            for name, cap in phase_caps_raw.items()
        ),
    )
    if not (
        budget.planned_total_usd < budget.application_stop_usd < budget.absolute_limit_usd <= 150.0
    ):
        raise ConfigError("Budget must satisfy planned < application stop < absolute <= $150")
    if budget.application_stop_usd != 135.0 or budget.absolute_limit_usd != 150.0:
        raise ConfigError("The application and absolute stops must remain $135 and $150")
    expected_phase_caps = {"pilot": 9.0, "screen": 66.75, "confirm": 22.5}
    if {item.name: item.cap_usd for item in budget.phases} != expected_phase_caps:
        raise ConfigError("Phase caps must remain $9.00/$66.75/$22.50")

    phases_raw = _mapping(raw.get("phases"), "phases")
    phases: list[PhaseConfig] = []
    for name, body_value in phases_raw.items():
        body = _mapping(body_value, f"phases.{name}")
        conditions_value = body.get("conditions", ())
        if conditions_value is None:
            conditions_value = ()
        if not isinstance(conditions_value, list) or not all(
            isinstance(item, str) and item for item in conditions_value
        ):
            raise ConfigError(f"phases.{name}.conditions must be a list of names")
        if len(set(conditions_value)) != len(conditions_value):
            raise ConfigError(f"phases.{name}.conditions may not contain duplicates")
        continues_from = body.get("continues_from")
        if continues_from is not None and (
            not isinstance(continues_from, str) or not continues_from.strip()
        ):
            raise ConfigError(f"phases.{name}.continues_from must be a phase name")
        phases.append(
            PhaseConfig(
                name=str(name),
                rounds=_positive_int(body.get("rounds"), f"phases.{name}.rounds"),
                replicates=_positive_int(body.get("replicates"), f"phases.{name}.replicates"),
                conditions=tuple(conditions_value),
                continues_from=continues_from,
                selection_count=(
                    _positive_int(body["selection_count"], f"phases.{name}.selection_count")
                    if "selection_count" in body
                    else None
                ),
                include_bf16_control=bool(body.get("include_bf16_control", False)),
            )
        )

    configured_phase_names = {phase.name for phase in phases}
    budget_phase_names = {phase.name for phase in budget.phases}
    if configured_phase_names != budget_phase_names:
        raise ConfigError("Experiment phases and budget phases must match exactly")

    phase_by_name = {phase.name: phase for phase in phases}
    for index, phase in enumerate(phases):
        predecessor_name = phase.continues_from
        if predecessor_name is None:
            if index != 0:
                raise ConfigError("Only the first phase may begin with fresh trajectories")
            continue
        if predecessor_name not in phase_by_name:
            raise ConfigError(f"Unknown continuation phase: {predecessor_name}")
        predecessor_index = next(
            item_index for item_index, item in enumerate(phases) if item.name == predecessor_name
        )
        if predecessor_index >= index:
            raise ConfigError("A phase may continue only an earlier phase")
        predecessor = phase_by_name[predecessor_name]
        if phase.rounds <= predecessor.rounds:
            raise ConfigError("Continuation round targets must strictly increase")
        if phase.conditions and not set(phase.conditions).issubset(predecessor.conditions):
            raise ConfigError(
                "Continuation conditions must exist in the predecessor phase; "
                "pilot and screen must retain all ten conditions"
            )

    expected_conditions = {
        "bf16",
        "gguf_q2_k",
        "gguf_q3_k_m",
        "gguf_q4_k_m",
        "gguf_q5_k_m",
        "gguf_q6_k",
        "gguf_q8_0",
        "awq_int4",
        "gptq_int4",
        "gptq_int8",
    }
    if set(phase_by_name) != {"pilot", "screen", "confirm"}:
        raise ConfigError("The preregistration requires pilot, screen, and confirm phases")
    pilot = phase_by_name["pilot"]
    screen = phase_by_name["screen"]
    confirm = phase_by_name["confirm"]
    if pilot.rounds != 10 or pilot.replicates != 1 or set(pilot.conditions) != expected_conditions:
        raise ConfigError("Pilot must cover all ten conditions once through round 10")
    if (
        screen.rounds != 25
        or screen.replicates != 3
        or screen.continues_from != "pilot"
        or set(screen.conditions) != expected_conditions
    ):
        raise ConfigError("Screen must carry three trajectories per condition through round 25")
    if (
        confirm.rounds != 50
        or confirm.replicates != 3
        or confirm.continues_from != "screen"
        or confirm.conditions
        or confirm.selection_count != 2
        or not confirm.include_bf16_control
    ):
        raise ConfigError(
            "Confirmation must extend two selected formats plus BF16 through round 50"
        )

    measurements_raw = _mapping(raw.get("checkpoint_measurements"), "checkpoint_measurements")
    horizons_raw = measurements_raw.get("horizons")
    if not isinstance(horizons_raw, list):
        raise ConfigError("checkpoint_measurements.horizons must be a list")
    horizons = tuple(
        _nonnegative_int(value, f"checkpoint_measurements.horizons[{index}]")
        for index, value in enumerate(horizons_raw)
    )
    if horizons != (0, 10, 25, 50):
        raise ConfigError("Checkpoint measurement horizons must be exactly 0, 10, 25, and 50")
    crossing = measurements_raw.get("measure_every_trajectory_on_crossing")
    if crossing is not True:
        raise ConfigError("Every trajectory must be measured whenever it crosses a horizon")
    development_sets = _mapping(
        measurements_raw.get("development_sets"), "checkpoint_measurements.development_sets"
    )
    required_records_raw = measurements_raw.get("required_records")
    if not isinstance(required_records_raw, list) or not all(
        isinstance(value, str) and value for value in required_records_raw
    ):
        raise ConfigError("checkpoint_measurements.required_records must be a list of names")
    required_records = tuple(required_records_raw)
    expected_records = {
        "per_item_scores",
        "raw_outputs",
        "task_metrics",
        "macro_metrics",
        "deltas",
        "recovery_where_defined",
        "edit_audit",
        "output_quality_telemetry",
        "api_tokens_and_cost",
    }
    if set(required_records) != expected_records or len(required_records) != len(expected_records):
        raise ConfigError("Checkpoint measurement records are incomplete or duplicated")
    checkpoint_measurements = CheckpointMeasurementConfig(
        horizons=horizons,
        measure_every_trajectory_on_crossing=crossing,
        gsm8k_hidden_items=_positive_int(
            development_sets.get("gsm8k_hidden"),
            "checkpoint_measurements.development_sets.gsm8k_hidden",
        ),
        ifeval_synthetic_hidden_items=_positive_int(
            development_sets.get("ifeval_synthetic_hidden"),
            "checkpoint_measurements.development_sets.ifeval_synthetic_hidden",
        ),
        required_records=required_records,
        recovery_loss_threshold=_positive_float(
            measurements_raw.get("recovery_loss_threshold"),
            "checkpoint_measurements.recovery_loss_threshold",
        ),
        final_data_sealed_until=str(measurements_raw.get("final_data_sealed_until", "")),
    )
    if (
        checkpoint_measurements.gsm8k_hidden_items != 512
        or checkpoint_measurements.ifeval_synthetic_hidden_items != 512
    ):
        raise ConfigError("Checkpoint development measurements require exactly 512 items per task")
    if not math.isclose(checkpoint_measurements.recovery_loss_threshold, 0.02):
        raise ConfigError("Checkpoint recovery is defined only above the registered 0.02 loss")
    if checkpoint_measurements.final_data_sealed_until != "patches_frozen":
        raise ConfigError("Final datasets must remain sealed until patches_frozen")

    study_id = raw.get("study_id")
    if not isinstance(study_id, str) or not study_id.strip():
        raise ConfigError("study_id must be a non-empty string")

    seed = raw.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError("seed must be an integer")

    provisional = StudyConfig(
        schema_version=1,
        study_id=study_id,
        seed=seed,
        editor=editor,
        budget=budget,
        phases=tuple(phases),
        checkpoint_measurements=checkpoint_measurements,
        raw=raw,
        source=source,
    )
    planned_by_phase = {
        phase.name: provisional.phase_planned_cost_usd(phase.name) for phase in phases
    }
    if any(
        budget.phase_cap(name) < planned_cost for name, planned_cost in planned_by_phase.items()
    ):
        raise ConfigError("Every phase cap must cover its incremental planned cost")
    if not math.isclose(sum(planned_by_phase.values()), budget.planned_total_usd):
        raise ConfigError("budget.planned_total must equal the nested incremental phase plan")
    if sum(item.cap_usd for item in budget.phases) > budget.application_stop_usd:
        raise ConfigError("Combined phase caps must not exceed the application stop")
    return provisional


def load_model_config(path: str | Path) -> Mapping[str, Mapping[str, Any]]:
    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    root = _mapping(loaded, "root")
    if root.get("schema_version") != 1:
        raise ConfigError("Only model schema_version 1 is supported")
    models = _mapping(root.get("models"), "models")
    required = {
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
    missing = sorted(required - set(models))
    if missing:
        raise ConfigError(f"Missing model definitions: {', '.join(missing)}")
    for name, value in models.items():
        item = _mapping(value, f"models.{name}")
        revision = item.get("revision")
        if not isinstance(revision, str) or len(revision) != 40:
            raise ConfigError(f"models.{name}.revision must be a pinned 40-character commit")
        _positive_int(item.get("expected_primary_bytes"), f"models.{name}.expected_primary_bytes")
    return models
