"""Immutable schema-v2 preregistration for the independent Astra math study.

The historical schema-v1 study remains readable through :mod:`wsp_quant.config`.
This module deliberately does not coerce a v1 document into the new protocol: the
new experiment has different conditions, data-isolation rules, editor, and budget.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

from .config import canonical_sha256


class MathConfigError(ValueError):
    """The v2 math preregistration violates a non-negotiable invariant."""


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
CONDITIONS = ("gguf_q8_0",)
FORMATS = ("GGUF_Q8_0",)
STUDY_ID = "qwen25-05b-q8-wsp-math-astra-20261129-v1"


def _mapping(value: Any, key: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise MathConfigError(f"{key} must be an object")
    return value


def _integer(value: Any, key: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise MathConfigError(f"{key} must be an integer >= {minimum}")
    return value


def _finite(value: Any, key: str, *, positive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathConfigError(f"{key} must be numeric")
    parsed = float(value)
    if not math.isfinite(parsed) or (positive and parsed <= 0):
        raise MathConfigError(f"{key} must be finite{' and positive' if positive else ''}")
    return parsed


@dataclasses.dataclass(frozen=True, slots=True)
class MathArtifact:
    name: str
    artifact_id: str
    format: str
    primary_file: str
    source_revision: str
    source_sha256: str
    source_size: int


@dataclasses.dataclass(frozen=True, slots=True)
class MathEditorConfig:
    model: str
    reasoning_effort: str
    max_request_input_tokens: int
    provider_limit_input_tokens: int
    max_output_tokens: int
    max_tool_interactions: int
    secret_file: Path
    prompt_cache_retention: str


@dataclasses.dataclass(frozen=True, slots=True)
class MathBudgetConfig:
    ledger: Path
    cumulative_limit_usd: float
    subexperiment_cap_usd: float
    expected_usd_low: float
    expected_usd_high: float
    conservative_usd: float
    absolute_worst_case_usd: float


@dataclasses.dataclass(frozen=True, slots=True)
class MathEvaluationConfig:
    prompt: str
    temperature: float
    top_p: float
    top_k: int
    presence_penalty: float
    max_new_tokens: int
    gsm8k_samples: int
    math500_samples: int
    seed: int


@dataclasses.dataclass(frozen=True, slots=True)
class MathStudyConfig:
    source: Path
    raw: Mapping[str, Any]
    study_id: str
    run_root: Path
    seed: int
    editor: MathEditorConfig
    budget: MathBudgetConfig
    artifacts: tuple[MathArtifact, ...]
    evaluation: MathEvaluationConfig
    rounds: int
    probe_max_answered_problems: int

    @property
    def fingerprint(self) -> str:
        return canonical_sha256(self.raw)

    def artifact(self, condition: str) -> MathArtifact:
        for artifact in self.artifacts:
            if artifact.name == condition:
                return artifact
        raise MathConfigError(f"unknown condition: {condition}")


def load_math_study_config(path: str | Path) -> MathStudyConfig:
    """Load and strictly validate the one allowed schema-v2 experiment."""

    source = Path(path).expanduser().resolve()
    with source.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    raw = _mapping(loaded, "root")
    if raw.get("schema_version") != 2:
        raise MathConfigError("the independent math study requires schema_version 2")
    if raw.get("study_id") != STUDY_ID:
        raise MathConfigError(f"study_id must be exactly {STUDY_ID}")
    serialized = json.dumps(raw, sort_keys=True).lower()
    if "ifeval" in serialized or "aime" in serialized:
        raise MathConfigError("IFEval and AIME are forbidden from this experiment")
    if raw.get("independent_from") != "all_prior_experiments":
        raise MathConfigError("fresh independence declaration is required")
    run_root = Path(str(raw.get("run_root", ""))).expanduser().resolve()
    if run_root.name != STUDY_ID or "qwen25-05b-q8-wsp-math-astra" not in str(run_root):
        raise MathConfigError("run_root must be the isolated Astra math experiment root")
    seed = _integer(raw.get("seed"), "seed", minimum=0)

    editor_raw = _mapping(raw.get("editor"), "editor")
    editor = MathEditorConfig(
        model=str(editor_raw.get("model", "")),
        reasoning_effort=str(editor_raw.get("reasoning_effort", "")),
        max_request_input_tokens=_integer(
            editor_raw.get("max_request_input_tokens"), "editor.max_request_input_tokens"
        ),
        provider_limit_input_tokens=_integer(
            editor_raw.get("provider_limit_input_tokens"),
            "editor.provider_limit_input_tokens",
        ),
        max_output_tokens=_integer(editor_raw.get("max_output_tokens"), "editor.max_output_tokens"),
        max_tool_interactions=_integer(
            editor_raw.get("max_tool_interactions"), "editor.max_tool_interactions"
        ),
        secret_file=Path(str(editor_raw.get("secret_file", ""))).expanduser(),
        prompt_cache_retention=str(editor_raw.get("prompt_cache_retention", "")),
    )
    if editor.model != "gpt-6.2-astra" or editor.reasoning_effort != "max":
        raise MathConfigError("editor must be exactly gpt-6.2-astra at max reasoning")
    if editor_raw.get("api") != "responses" or editor_raw.get("stable_prompt_prefix") is not True:
        raise MathConfigError("Responses API and a stable prompt prefix are required")
    if not (
        editor.max_request_input_tokens <= 250_000 < editor.provider_limit_input_tokens <= 272_000
    ):
        raise MathConfigError("the request guard must stay at 250k below the 272k limit")
    if editor.prompt_cache_retention != "24h":
        raise MathConfigError("prompt cache retention must be the preregistered 24h")

    budget_raw = _mapping(raw.get("budget"), "budget")
    if budget_raw.get("currency") != "USD":
        raise MathConfigError("budget currency must be USD")
    budget = MathBudgetConfig(
        ledger=Path(str(budget_raw.get("ledger", ""))).expanduser(),
        cumulative_limit_usd=_finite(
            budget_raw.get("cumulative_limit_usd"), "budget.cumulative_limit_usd"
        ),
        subexperiment_cap_usd=_finite(
            budget_raw.get("subexperiment_cap_usd"), "budget.subexperiment_cap_usd"
        ),
        expected_usd_low=_finite(budget_raw.get("expected_usd_low"), "budget.expected_usd_low"),
        expected_usd_high=_finite(budget_raw.get("expected_usd_high"), "budget.expected_usd_high"),
        conservative_usd=_finite(budget_raw.get("conservative_usd"), "budget.conservative_usd"),
        absolute_worst_case_usd=_finite(
            budget_raw.get("absolute_worst_case_usd"),
            "budget.absolute_worst_case_usd",
        ),
    )
    if budget.cumulative_limit_usd != 150 or budget.subexperiment_cap_usd != 30:
        raise MathConfigError("the cumulative and subexperiment caps must be $150 and $30")
    if not (
        0
        < budget.expected_usd_low
        <= budget.expected_usd_high
        <= budget.conservative_usd
        < budget.absolute_worst_case_usd
        == budget.subexperiment_cap_usd
    ):
        raise MathConfigError("budget estimates are not ordered below the hard cap")

    trajectory_raw = _mapping(raw.get("trajectories"), "trajectories")
    if trajectory_raw.get("replicates") != 1 or trajectory_raw.get("rounds") != 10:
        raise MathConfigError("exactly one trajectory and ten successful rounds are required")
    if trajectory_raw.get("failed_probe_consumes_round") is not False:
        raise MathConfigError("failed probes must not consume rounds")
    probe_max = _integer(
        trajectory_raw.get("probe_max_answered_problems"),
        "trajectories.probe_max_answered_problems",
    )
    if probe_max != 512 or trajectory_raw.get("total_answered_problem_cap") != 5120:
        raise MathConfigError("probe and trajectory answer caps must be 512 and 5120")
    artifact_values = trajectory_raw.get("conditions")
    if not isinstance(artifact_values, list) or len(artifact_values) != 1:
        raise MathConfigError("exactly one GGUF Q8_0 WSP condition is required")
    artifacts: list[MathArtifact] = []
    for index, value in enumerate(artifact_values):
        item = _mapping(value, f"trajectories.conditions[{index}]")
        artifact = MathArtifact(
            name=str(item.get("name", "")),
            artifact_id=str(item.get("artifact_id", "")),
            format=str(item.get("format", "")),
            primary_file=str(item.get("primary_file", "")),
            source_revision=str(item.get("source_revision", "")),
            source_sha256=str(item.get("source_sha256", "")),
            source_size=_integer(item.get("source_size"), f"conditions[{index}].source_size"),
        )
        if not _REVISION.fullmatch(artifact.source_revision):
            raise MathConfigError(f"invalid source revision for {artifact.name}")
        if not _SHA256.fullmatch(artifact.source_sha256):
            raise MathConfigError(f"invalid source SHA-256 for {artifact.name}")
        if Path(artifact.primary_file).name != artifact.primary_file:
            raise MathConfigError(f"primary file for {artifact.name} must be a basename")
        artifacts.append(artifact)
    if tuple(item.name for item in artifacts) != CONDITIONS:
        raise MathConfigError("the sole GGUF Q8_0 WSP condition is frozen")
    if tuple(item.format for item in artifacts) != FORMATS:
        raise MathConfigError("condition quantized formats do not match the frozen protocol")

    data_raw = _mapping(raw.get("data"), "data")
    visible = _mapping(data_raw.get("visible_only"), "data.visible_only")
    heldout = _mapping(data_raw.get("held_out"), "data.held_out")
    if set(visible) != {"gsm8k_train", "math_train"}:
        raise MathConfigError("visible practice must contain only GSM8K and MATH training")
    if set(heldout) != {"gsm8k_test", "math_500"}:
        raise MathConfigError("formal held-out data must be GSM8K test and MATH-500")
    if heldout["gsm8k_test"].get("expected_items") != 1319:
        raise MathConfigError("full GSM8K test must contain 1319 items")
    if heldout["math_500"].get("expected_items") != 500:
        raise MathConfigError("MATH-500 must contain 500 items")

    evaluation_raw = _mapping(raw.get("evaluation"), "evaluation")
    if evaluation_raw.get("horizons") != [0, 10]:
        raise MathConfigError("formal outcomes are permitted only at rounds 0 and 10")
    if evaluation_raw.get("freeze_all_trajectories_before_open") is not True:
        raise MathConfigError("all trajectories must freeze before held-out data opens")
    if evaluation_raw.get("chat_protocol") != "qwen2.5_instruct_user_only_zero_shot":
        raise MathConfigError("unexpected chat protocol")
    evaluation = MathEvaluationConfig(
        prompt=str(evaluation_raw.get("prompt", "")),
        temperature=_finite(evaluation_raw.get("temperature"), "evaluation.temperature"),
        top_p=_finite(evaluation_raw.get("top_p"), "evaluation.top_p"),
        top_k=_integer(evaluation_raw.get("top_k"), "evaluation.top_k"),
        presence_penalty=_finite(
            evaluation_raw.get("presence_penalty"), "evaluation.presence_penalty"
        ),
        max_new_tokens=_integer(evaluation_raw.get("max_new_tokens"), "evaluation.max_new_tokens"),
        gsm8k_samples=_integer(
            heldout["gsm8k_test"].get("samples_per_item"),
            "data.held_out.gsm8k_test.samples_per_item",
        ),
        math500_samples=_integer(
            heldout["math_500"].get("samples_per_item"),
            "data.held_out.math_500.samples_per_item",
        ),
        seed=seed,
    )
    if (
        evaluation.prompt
        != "Please reason step by step, and put your final answer within \\boxed{}."
        or evaluation.temperature != 0.6
        or evaluation.top_p != 0.95
        or evaluation.top_k != 20
        or evaluation.presence_penalty != 1.5
        or evaluation.max_new_tokens != 2048
        or evaluation.gsm8k_samples != 2
        or evaluation.math500_samples != 4
    ):
        raise MathConfigError("formal decoding settings differ from the preregistration")

    practice_raw = _mapping(raw.get("practice_probe"), "practice_probe")
    if (
        practice_raw.get("prompt") != evaluation.prompt
        or practice_raw.get("chat_protocol") != "qwen2.5_instruct_user_only_zero_shot"
        or practice_raw.get("temperature") != 0.6
        or practice_raw.get("top_p") != 0.95
        or practice_raw.get("top_k") != 20
        or practice_raw.get("presence_penalty") != 1.5
        or practice_raw.get("max_new_tokens") != 2048
        or practice_raw.get("samples_per_selected_problem") != 1
        or practice_raw.get("allowed_comparisons") != ["current", "original", "both"]
        or practice_raw.get("paired_original_current_seed") is not True
        or practice_raw.get("seed_derivation")
        != "sha256(study_seed,run_identity,task,item_id,sample_index)"
    ):
        raise MathConfigError("visible-practice probe settings differ from the preregistration")

    outcome = _mapping(raw.get("formal_outcome_policy"), "formal_outcome_policy")
    required_true = (
        "round_0_required",
        "round_10_required",
        "rounds_1_through_9_forbidden",
        "no_edits_after_heldout_open",
        "recovery_defined_only_for_positive_bf16_gap",
    )
    if any(outcome.get(key) is not True for key in required_true):
        raise MathConfigError("formal outcome isolation policy is incomplete")
    if outcome.get("label") != "one-replicate exploratory experiment":
        raise MathConfigError("the exploratory one-replicate label is required")

    return MathStudyConfig(
        source=source,
        raw=raw,
        study_id=STUDY_ID,
        run_root=run_root,
        seed=seed,
        editor=editor,
        budget=budget,
        artifacts=tuple(artifacts),
        evaluation=evaluation,
        rounds=10,
        probe_max_answered_problems=probe_max,
    )


__all__ = [
    "CONDITIONS",
    "FORMATS",
    "STUDY_ID",
    "MathArtifact",
    "MathBudgetConfig",
    "MathConfigError",
    "MathEditorConfig",
    "MathEvaluationConfig",
    "MathStudyConfig",
    "load_math_study_config",
]
