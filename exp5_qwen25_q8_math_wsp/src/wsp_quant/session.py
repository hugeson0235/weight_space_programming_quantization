"""High-level integration of a study run, constrained toolbox, and Sol editor."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .budget import BudgetManager, BudgetPhase, TokenUsage, UsageError
from .config import canonical_json, canonical_sha256, file_sha256
from .experiment import ExperimentError, RunStage, StudyRun
from .harness import FINALIZER_TOOL_NAME, EditorToolbox, HarnessError, primary_tensor_eligible
from .openai_editor import (
    EditorContinuation,
    EditorResult,
    OpenAIEditor,
    OpenAIEditorError,
)
from .prompts import (
    EDITOR_PROTOCOL_VERSION,
    continuation_prompt,
    editor_instructions,
    protocol_sha256,
    session_prompt,
)
from .secrets import load_openai_credentials


class SessionError(RuntimeError):
    """Raised when an editor session violates the staged protocol."""


@dataclasses.dataclass(frozen=True, slots=True)
class EditorFactoryResult:
    toolbox: EditorToolbox
    quantization: Mapping[str, Any]
    baseline_metrics: Mapping[str, float]
    cleanup: Callable[[], None] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )


_ALLOWED_STAGE = {
    "pilot": RunStage.BASELINES_COMPLETE,
    "screen": RunStage.PILOT_COMPLETE,
    "confirm": RunStage.SCREEN_COMPLETE,
}


def run_editor_session(
    run: StudyRun,
    factory_result: EditorFactoryResult,
    *,
    phase: str,
    condition: str,
    replicate: int,
    output_directory: str | Path | None = None,
    budget_manager: BudgetManager | None = None,
    resume_checkpoint: str | Path | None = None,
    target_rounds: int | None = None,
    probe_sequence_cap: int | None = None,
) -> tuple[EditorResult, Path]:
    """Execute one paid session and always release its local inference backend."""

    try:
        # One GPU is used for this study, so serialize the entire paid session.
        # The same lock is held by incomplete-attempt archival.  Recovery can
        # therefore never rename a live editor's checkpoint/work trees.
        with run._locked():
            return _run_editor_session(
                run,
                factory_result,
                phase=phase,
                condition=condition,
                replicate=replicate,
                output_directory=output_directory,
                budget_manager=budget_manager,
                resume_checkpoint=resume_checkpoint,
                target_rounds=target_rounds,
                probe_sequence_cap=probe_sequence_cap,
            )
    finally:
        probes = getattr(getattr(factory_result, "toolbox", None), "probes", None)
        close = getattr(probes, "close", None)
        try:
            if callable(close):
                close()
        finally:
            if factory_result.cleanup is not None:
                factory_result.cleanup()


def evaluate_published_checkpoint(
    run: StudyRun,
    factory_result: EditorFactoryResult,
    *,
    phase: str,
    condition: str,
    replicate: int,
    checkpoint_record: str | Path,
    restore: bool = True,
) -> Path:
    """Evaluate one checkpoint and always release evaluator-owned resources."""

    try:
        return _evaluate_published_checkpoint(
            run,
            factory_result,
            phase=phase,
            condition=condition,
            replicate=replicate,
            checkpoint_record=checkpoint_record,
            restore=restore,
        )
    finally:
        probes = getattr(getattr(factory_result, "toolbox", None), "probes", None)
        close = getattr(probes, "close", None)
        try:
            if callable(close):
                close()
        finally:
            if factory_result.cleanup is not None:
                factory_result.cleanup()


def _evaluate_published_checkpoint(
    run: StudyRun,
    factory_result: EditorFactoryResult,
    *,
    phase: str,
    condition: str,
    replicate: int,
    checkpoint_record: str | Path,
    restore: bool = True,
) -> Path:
    """Evaluate one published session checkpoint without making a paid API call.

    The evaluator restores both the exact model artifact and mutable toolbox
    state when requested, generates the two hidden-development sets locally,
    and publishes only evaluator-owned evidence. Aggregate scores and hidden
    rows are never returned to the editor session.
    """

    plans = [
        item
        for item in run.session_plan(phase)
        if item.condition == condition and item.replicate == replicate
    ]
    if len(plans) != 1:
        raise SessionError("Checkpoint evaluation is not in the preregistered phase plan")
    plan = plans[0]
    raw_path = Path(checkpoint_record).expanduser()
    if not raw_path.is_absolute():
        raw_path = run.root / raw_path
    checkpoint = _load_checkpoint_record(run, raw_path)
    if (
        checkpoint.get("phase") != phase
        or checkpoint.get("condition") != condition
        or checkpoint.get("replicate") != replicate
        or checkpoint.get("run_id") != plan.run_id
        or checkpoint.get("session_id") != plan.session_id
        or checkpoint.get("trajectory_id") != plan.trajectory_id
        or checkpoint.get("round_target") not in plan.required_measurement_rounds
    ):
        raise SessionError("Checkpoint evaluation identity is not preregistered for this session")

    if _defers_checkpoint_evaluation(run, phase):
        _assert_deferred_evaluation_ready(run, phase)

    binding = checkpoint.get("evaluation_binding")
    if not isinstance(binding, Mapping):
        raise SessionError("Checkpoint evaluation binding is unavailable")
    destination = run.root / str(binding.get("record_path", ""))
    if destination.exists() or destination.is_symlink():
        from .checkpoint_evidence import validate_checkpoint_evidence

        validate_checkpoint_evidence(run, destination, actor="evaluator")
        return destination

    toolbox = factory_result.toolbox
    if restore:
        _restore_checkpoint_artifact(run, toolbox.store, checkpoint["artifact"])
        try:
            toolbox.restore_checkpoint_state(
                checkpoint["toolbox_state"], allow_probe_policy_adoption=True
            )
        except Exception as exc:
            raise SessionError("Unable to restore checkpoint toolbox state for evaluation") from exc

    probes = getattr(toolbox, "probes", None)
    backend = getattr(probes, "backend", None)
    if backend is None:
        raise SessionError("Checkpoint evaluator requires the toolbox local inference backend")
    from .checkpoint_evidence import (
        generate_checkpoint_bundle,
        publish_checkpoint_evidence,
        registered_checkpoint_generation_plans,
    )

    try:
        producer_version = importlib.metadata.version("wsp-quant")
    except importlib.metadata.PackageNotFoundError:
        producer_version = "source"
    generations = generate_checkpoint_bundle(
        run,
        Path(checkpoint["_record_path"]),
        backend,
        toolbox.store,
        registered_checkpoint_generation_plans(run),
        producer="wsp_quant.session.checkpoint_evaluator",
        producer_version=producer_version,
        actor="evaluator",
    )
    return publish_checkpoint_evidence(
        run,
        Path(checkpoint["_record_path"]),
        generations,
        actor="evaluator",
    )


def _run_editor_session(
    run: StudyRun,
    factory_result: EditorFactoryResult,
    *,
    phase: str,
    condition: str,
    replicate: int,
    output_directory: str | Path | None = None,
    budget_manager: BudgetManager | None = None,
    resume_checkpoint: str | Path | None = None,
    target_rounds: int | None = None,
    probe_sequence_cap: int | None = None,
) -> tuple[EditorResult, Path]:
    """Execute one preregistered paid session and persist sanitized evidence."""

    try:
        run.require_final_source_selection_rule()
    except ExperimentError as exc:
        raise SessionError("Editor execution requires the active source-rule protocol") from exc

    expected_stage = _ALLOWED_STAGE.get(phase)
    if expected_stage is None:
        raise SessionError(f"Unknown editor phase: {phase}")
    if run.stage is not expected_stage:
        raise SessionError(
            f"{phase} sessions require stage {expected_stage.value}; current={run.stage.value}"
        )
    matching = [
        item
        for item in run.session_plan(phase)
        if item.condition == condition and item.replicate == replicate
    ]
    if len(matching) != 1:
        raise SessionError("Session is not present in the preregistered phase plan")
    plan = matching[0]
    start_round = int(getattr(plan, "start_round", 0))
    planned_target = int(plan.rounds)
    if target_rounds is not None and target_rounds != planned_target:
        raise SessionError("Target rounds must match the preregistered phase horizon")
    target_round = planned_target if target_rounds is None else target_rounds
    if start_round < 0 or target_round <= start_round:
        raise SessionError("Editor session round horizon must be strictly additive")
    incremental_rounds = int(getattr(plan, "incremental_rounds", target_round - start_round))
    if incremental_rounds != target_round - start_round:
        raise SessionError("Editor plan incremental rounds are inconsistent")
    continuation_session_id = getattr(plan, "continuation_session_id", None)
    required_measurement_rounds = tuple(
        int(item) for item in getattr(plan, "required_measurement_rounds", (target_round,))
    )
    defer_evaluation = _defers_checkpoint_evaluation(run, phase)

    config = run.config
    if config.editor.protocol_version != EDITOR_PROTOCOL_VERSION:
        raise SessionError("Legacy editor protocols are read-only; start a fresh corrected v3 run")
    toolbox = factory_result.toolbox
    _validate_toolbox_contract(toolbox, config.editor, rounds=target_round)
    effective_probe_sequence_cap = (
        config.editor.max_sequences_per_round if probe_sequence_cap is None else probe_sequence_cap
    )
    try:
        toolbox.set_probe_sequence_cap(effective_probe_sequence_cap)
    except HarnessError as exc:
        raise SessionError("Invalid probe-sequence execution cap") from exc
    provenance = _validate_condition_provenance(toolbox, condition)
    baseline_metrics = _load_baseline_metrics(run, condition, provenance["source_sha256"])
    if dict(factory_result.baseline_metrics) != baseline_metrics:
        raise SessionError("Factory baseline metrics differ from run-owned baseline evidence")

    parent_checkpoint: Mapping[str, Any] | None = None
    editor_continuation: EditorContinuation | None = None
    if start_round:
        if not isinstance(continuation_session_id, str) or not continuation_session_id:
            raise SessionError("Continuation session lacks its preregistered parent session")
        parent_path = (
            Path(resume_checkpoint).expanduser().resolve()
            if resume_checkpoint is not None
            else _checkpoint_path(run, continuation_session_id, start_round)
        )
        parent_checkpoint = _load_checkpoint_record(run, parent_path)
        _validate_parent_checkpoint(
            parent_checkpoint,
            continuation_session_id=continuation_session_id,
            condition=condition,
            replicate=replicate,
            run_id=plan.run_id,
            start_round=start_round,
        )
        _restore_checkpoint_artifact(run, toolbox.store, parent_checkpoint["artifact"])
        try:
            toolbox.restore_checkpoint_state(parent_checkpoint["toolbox_state"])
        except Exception as exc:
            raise SessionError("Parent checkpoint mutable state is invalid") from exc
        editor_continuation = _continuation_for_parent_resume(parent_checkpoint)
    elif resume_checkpoint is not None or continuation_session_id is not None:
        raise SessionError("A fresh trajectory cannot name a resume checkpoint")
    trajectory_id = str(getattr(plan, "trajectory_id", plan.session_id))
    if parent_checkpoint is not None and parent_checkpoint.get("trajectory_id") != trajectory_id:
        raise SessionError("Parent checkpoint belongs to a different editor trajectory")

    measurement_horizons = tuple(sorted(set(required_measurement_rounds)))
    if (
        not measurement_horizons
        or any(item < 0 or item > target_round for item in measurement_horizons)
        or target_round not in measurement_horizons
    ):
        raise SessionError("Required checkpoint measurement horizons are invalid")

    checkpoint_references: list[Mapping[str, Any]] = []
    if start_round == 0 and 0 in measurement_horizons:
        parent_checkpoint, reference = _publish_checkpoint(
            run,
            session_id=plan.session_id,
            phase=phase,
            condition=condition,
            replicate=replicate,
            run_id=plan.run_id,
            trajectory_id=trajectory_id,
            round_start=0,
            round_target=0,
            parent=None,
            toolbox=toolbox,
            result=None,
            transcript=(),
        )
        if not defer_evaluation:
            reference = _attach_checkpoint_evaluation(
                run,
                factory_result,
                phase=phase,
                condition=condition,
                replicate=replicate,
                checkpoint=parent_checkpoint,
                reference=reference,
            )
        checkpoint_references.append(reference)

    credentials = load_openai_credentials(config.editor.secret_file)
    budget = budget_manager or BudgetManager(
        phase_caps={item.name: item.cap_usd for item in config.budget.phases},
        app_stop_usd=config.budget.application_stop_usd,
        absolute_stop_usd=config.budget.absolute_limit_usd,
    )
    editor = OpenAIEditor(
        credentials,
        budget,
        phase=BudgetPhase(phase),
        model=config.editor.model,
        reasoning_effort=config.editor.reasoning_effort,
        max_request_input_tokens=config.editor.max_request_input_tokens,
    )
    handlers = {
        str(tool["name"]): (
            lambda arguments, tool_name=str(tool["name"]): toolbox.dispatch(tool_name, arguments)
        )
        for tool in toolbox.tool_definitions
    }
    segment_targets = [item for item in measurement_horizons if item > start_round]
    current_round = start_round
    transcript: list[Mapping[str, Any]] = []
    segment_results: list[EditorResult] = []
    for segment_target in segment_targets:
        if editor_continuation is None:
            prompt = session_prompt(
                condition=condition,
                quantization=factory_result.quantization,
                rounds=segment_target,
                run_id=plan.run_id,
                baseline_metrics=baseline_metrics,
                protocol_version=config.editor.protocol_version,
            )
        else:
            if parent_checkpoint is None:
                raise SessionError("Editor continuation has no parent checkpoint")
            prompt = continuation_prompt(
                condition=condition,
                start_round=current_round,
                target_round=segment_target,
                parent_checkpoint_id=str(parent_checkpoint["checkpoint_id"]),
                protocol_version=config.editor.protocol_version,
            )
        toolbox.set_active_probe_horizon(segment_target)
        cumulative_tool_rounds = (
            0 if editor_continuation is None else editor_continuation.cumulative_tool_rounds
        )
        remaining_tool_interactions = (
            config.editor.tool_interaction_call_cap - cumulative_tool_rounds
        )
        if remaining_tool_interactions <= 0:
            raise SessionError(
                "Independent tool-interaction cap was exhausted before the probe horizon"
            )

        def completion_guard(target: int = segment_target) -> str | None:
            completed = toolbox.quota.probe_rounds
            if completed == target:
                return None
            if completed > target:
                raise SessionError("Editor crossed the active successful-probe horizon")
            return (
                f"This checkpoint requires {target} cumulative successful "
                f"probe_visible_dev calls; {completed} are complete and "
                f"{target - completed} remain. Continue working through the supplied "
                "tools. Diagnostic and edit calls do not consume probe passes."
            )

        segment_transcript: list[Mapping[str, Any]] = []
        segment_result = editor.run(
            prompt,
            tools=toolbox.tool_definitions,
            tool_handlers=handlers,
            instructions=editor_instructions(config.editor.protocol_version),
            max_output_tokens=config.editor.max_output_tokens,
            max_tool_rounds=remaining_tool_interactions,
            event_sink=segment_transcript.append,
            continuation=editor_continuation,
            completion_guard=completion_guard,
            max_incomplete_terminals=10,
            finalizer_tool=toolbox.finalizer_tool_definition,
            finalizer_handler=lambda arguments: toolbox.dispatch(FINALIZER_TOOL_NAME, arguments),
        )
        if toolbox.quota.probe_rounds != segment_target:
            raise SessionError("Editor segment ended without reaching its successful-probe horizon")
        if not toolbox.finalized:
            raise SessionError("Editor segment ended without mandatory state finalization")
        transcript.extend(segment_transcript)
        segment_results.append(segment_result)
        editor_continuation = segment_result.continuation
        parent_checkpoint, reference = _publish_checkpoint(
            run,
            session_id=plan.session_id,
            phase=phase,
            condition=condition,
            replicate=replicate,
            run_id=plan.run_id,
            trajectory_id=trajectory_id,
            round_start=current_round,
            round_target=segment_target,
            parent=parent_checkpoint,
            toolbox=toolbox,
            result=segment_result,
            transcript=segment_transcript,
        )
        if not defer_evaluation:
            reference = _attach_checkpoint_evaluation(
                run,
                factory_result,
                phase=phase,
                condition=condition,
                replicate=replicate,
                checkpoint=parent_checkpoint,
                reference=reference,
            )
        checkpoint_references.append(reference)
        current_round = segment_target

    if current_round != target_round or not segment_results:
        raise SessionError("Editor session did not reach its preregistered target horizon")
    final_segment = segment_results[-1]
    session_usage = TokenUsage(0, 0, 0, 0)
    session_cost = Decimal(0)
    for segment_result in segment_results:
        session_usage = session_usage + segment_result.usage
        session_cost += segment_result.cost_usd
    result = EditorResult(
        output_text=final_segment.output_text,
        response_id=final_segment.response_id,
        usage=session_usage,
        cost_usd=session_cost,
        credential_source=final_segment.credential_source,
        requests=sum(item.requests for item in segment_results),
        tool_rounds=sum(item.tool_rounds for item in segment_results),
        continuation=final_segment.continuation,
    )
    audit = toolbox.dispatch("audit_summary", {})
    final_artifact = _capture_final_artifact(
        run,
        plan.session_id,
        condition,
        toolbox.store,
        provenance,
    )
    checkpoint_reference = checkpoint_references[-1]
    payload = {
        "schema_version": 1,
        "study_id": config.study_id,
        "session_id": plan.session_id,
        "trajectory_id": trajectory_id,
        "phase": phase,
        "condition": condition,
        "replicate": replicate,
        "run_id": plan.run_id,
        "rounds": target_round,
        "start_round": start_round,
        "continuation_session_id": continuation_session_id,
        "incremental_rounds": incremental_rounds,
        "required_measurement_rounds": list(required_measurement_rounds),
        "checkpoint_evaluation_timing": (
            "deferred_until_all_terminal_checkpoints"
            if defer_evaluation
            else "immediate_at_registered_horizon"
        ),
        "protocol_sha256": protocol_sha256(config.editor.protocol_version),
        "config_fingerprint": config.fingerprint,
        "response_id": result.response_id,
        "credential_source": result.credential_source.value,
        "requests": result.requests,
        "tool_rounds": result.tool_rounds,
        "usage": result.usage.as_dict(),
        "cost_usd": str(result.cost_usd),
        "output_text": result.output_text,
        "transcript": transcript,
        "tool_audit": audit,
        "probe_execution_policy": toolbox.probe_execution_policy,
        "condition_provenance": provenance,
        "final_artifact": final_artifact,
        "checkpoint": checkpoint_reference,
        "checkpoints": checkpoint_references,
    }
    destination_root = (
        Path(output_directory).expanduser().resolve()
        if output_directory is not None
        else run.root / "editor_sessions"
    )
    destination = destination_root / f"{plan.session_id}.json"
    _write_once_atomic(destination, payload)
    return result, destination


def _assert_deferred_evaluation_ready(run: StudyRun, phase: str) -> None:
    """Prevent hidden scoring until every amended phase path is durable."""

    missing: list[str] = []
    for plan in run.session_plan(phase):
        checkpoint = _checkpoint_path(run, plan.session_id, plan.rounds)
        session = run.root / "editor_sessions" / f"{plan.session_id}.json"
        if checkpoint.is_symlink() or not checkpoint.is_file():
            missing.append(f"checkpoint:{plan.session_id}")
        if session.is_symlink() or not session.is_file():
            missing.append(f"session:{plan.session_id}")
    if missing:
        raise SessionError(
            f"Deferred checkpoint evaluation requires all terminal {phase} outputs; missing="
            + ",".join(missing)
        )


def _defers_checkpoint_evaluation(run: StudyRun, phase: str) -> bool:
    policy = getattr(run, "defers_checkpoint_evaluation", None)
    return bool(callable(policy) and policy(phase))


def _attach_checkpoint_evaluation(
    run: StudyRun,
    factory_result: EditorFactoryResult,
    *,
    phase: str,
    condition: str,
    replicate: int,
    checkpoint: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Publish a local hidden evaluation before control can reach another segment."""

    # This path borrows the paid session's live toolbox between segments.  Its
    # outer ``run_editor_session`` owner closes the backend after the full
    # trajectory; a standalone evaluator instead uses the public releasing
    # wrapper above.
    evidence_path = _evaluate_published_checkpoint(
        run,
        factory_result,
        phase=phase,
        condition=condition,
        replicate=replicate,
        checkpoint_record=Path(str(checkpoint["_record_path"])),
        restore=False,
    )
    return {
        **dict(reference),
        "evaluation": {
            "path": str(evidence_path.relative_to(run.root)),
            "sha256": file_sha256(evidence_path),
        },
    }


def _capture_final_artifact(
    run: StudyRun,
    session_id: str,
    condition: str,
    store: Any,
    provenance: Mapping[str, str],
) -> Mapping[str, Any]:
    """Bind session evidence to the store's actual final state.

    Packed stores expose a SHA-addressed immutable file.  The live BF16 store
    instead emits a compact run-owned attestation over its pinned source plus
    active sparse logical changes, avoiding another full checkpoint copy.
    """

    current_path = getattr(store, "current_path", None)
    current_token = getattr(store, "current_version_token", None)
    if (current_path is None) != (current_token is None):
        raise SessionError("Final store artifact path/token contract is incomplete")
    if current_path is not None:
        if not isinstance(current_token, str) or not _is_sha256(current_token):
            raise SessionError("Final store version token is not a lowercase SHA-256")
        raw_path = Path(current_path).expanduser()
        absolute = raw_path if raw_path.is_absolute() else (Path.cwd() / raw_path)
        if absolute.is_symlink():
            raise SessionError("Final store artifact may not be a symlink")
        try:
            artifact = absolute.resolve(strict=True)
            artifact.relative_to(run.root)
        except (OSError, ValueError) as exc:
            raise SessionError("Final store artifact must be owned by the study run") from exc
        if artifact != absolute or not artifact.is_file():
            raise SessionError("Final store artifact must be a regular non-symlink file")
        if file_sha256(artifact) != current_token:
            raise SessionError("Final store artifact does not match its version token")
        snapshot = run.root / "editor_artifacts" / f"{session_id}{artifact.suffix or '.artifact'}"
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if snapshot.exists() or snapshot.is_symlink():
            raise SessionError(f"Refusing to overwrite final artifact snapshot: {snapshot}")
        try:
            os.link(artifact, snapshot)
        except OSError as exc:
            raise SessionError(
                "Unable to hard-link the immutable final store artifact into the run"
            ) from exc
        if not snapshot.is_file() or file_sha256(snapshot) != current_token:
            try:
                snapshot.unlink()
            except OSError:
                pass
            raise SessionError("Final store artifact snapshot failed hash verification")
        return {
            "kind": "versioned_file",
            "path": str(snapshot.relative_to(run.root)),
            "sha256": current_token,
            "store_token": current_token,
        }

    if condition != "bf16":
        raise SessionError("Packed final stores must expose a versioned artifact")
    exporter = getattr(store, "current_state_evidence", None)
    if not callable(exporter):
        raise SessionError("BF16 store cannot attest its final logical state")
    store_evidence = exporter()
    if (
        not isinstance(store_evidence, Mapping)
        or store_evidence.get("schema_version") != 1
        or store_evidence.get("kind") != "torch_sparse_logical_state"
        or store_evidence.get("source_sha256") != provenance["source_sha256"]
        or not isinstance(store_evidence.get("store_token"), str)
        or not _is_sha256(str(store_evidence["store_token"]))
    ):
        raise SessionError("BF16 store returned invalid final-state evidence")
    attestation = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "session_id": session_id,
        "condition": condition,
        "config_fingerprint": run.config.fingerprint,
        "store_evidence": dict(store_evidence),
    }
    path = run.root / "editor_artifacts" / f"{session_id}.json"
    _write_once_atomic(path, attestation)
    return {
        "kind": "logical_state_attestation",
        "path": str(path.relative_to(run.root)),
        "sha256": file_sha256(path),
        "store_token": str(store_evidence["store_token"]),
    }


def _probe_execution_policy_record(
    preregistered_cap: int,
    effective_cap: int,
) -> Mapping[str, Any]:
    return {
        "schema_version": 1,
        "policy": "runtime-probe-sequence-cap/v1",
        "preregistered_max_sequences_per_call": preregistered_cap,
        "effective_max_sequences_per_call": effective_cap,
    }


def _checkpoint_probe_execution_policy(
    checkpoint: Mapping[str, Any],
    *,
    preregistered_cap: int,
) -> Mapping[str, Any]:
    """Normalize legacy defaults and bind new top-level/toolbox cap evidence."""

    toolbox_state = checkpoint.get("toolbox_state")
    if not isinstance(toolbox_state, Mapping):
        raise SessionError("Checkpoint toolbox state is invalid")
    top_level = checkpoint.get("probe_execution_policy")
    nested = toolbox_state.get("probe_execution_policy")
    if top_level is None and nested is None:
        return _probe_execution_policy_record(preregistered_cap, preregistered_cap)
    if not isinstance(top_level, Mapping) or not isinstance(nested, Mapping):
        raise SessionError("Checkpoint probe execution policy is incomplete")
    effective_cap = nested.get("effective_max_sequences_per_call")
    if (
        not isinstance(effective_cap, int)
        or isinstance(effective_cap, bool)
        or effective_cap < 2
        or effective_cap > preregistered_cap
    ):
        raise SessionError("Checkpoint probe execution cap is invalid")
    expected = _probe_execution_policy_record(preregistered_cap, effective_cap)
    if dict(top_level) != expected or dict(nested) != expected:
        raise SessionError("Checkpoint probe execution policy is inconsistent")
    return expected


def _publish_checkpoint(
    run: StudyRun,
    *,
    session_id: str,
    phase: str,
    condition: str,
    replicate: int,
    run_id: int,
    trajectory_id: str,
    round_start: int,
    round_target: int,
    parent: Mapping[str, Any] | None,
    toolbox: EditorToolbox,
    result: EditorResult | None,
    transcript: tuple[Mapping[str, Any], ...] | list[Mapping[str, Any]],
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    try:
        toolbox_state = toolbox.checkpoint_state()
    except Exception as exc:
        raise SessionError("Unable to snapshot editor toolbox state") from exc
    counters = toolbox_state.get("quota_counters")
    probe_execution_policy = dict(toolbox.probe_execution_policy)
    if toolbox_state.get("probe_execution_policy") != probe_execution_policy:
        raise SessionError("Checkpoint probe execution policy is not bound to toolbox state")
    if (
        parent is not None
        and _checkpoint_probe_execution_policy(
            parent,
            preregistered_cap=run.config.editor.max_sequences_per_round,
        )
        != probe_execution_policy
    ):
        raise SessionError("Checkpoint continuation changed its probe execution policy")
    if run.config.editor.protocol_version == EDITOR_PROTOCOL_VERSION and (
        not isinstance(counters, Mapping) or counters.get("probe_rounds") != round_target
    ):
        raise SessionError("Checkpoint round target must equal completed successful probe passes")
    receipt = toolbox_state.get("finalization_receipt")
    audit_state = toolbox_state.get("audit")
    if (
        run.config.editor.protocol_version == EDITOR_PROTOCOL_VERSION
        and round_target > 0
        and (
            not isinstance(receipt, Mapping)
            or receipt.get("schema_version") != 1
            or receipt.get("horizon") != round_target
            or receipt.get("active_store_token") != toolbox_state.get("store_token")
            or not isinstance(audit_state, Mapping)
            or receipt.get("audit_sha256") != audit_state.get("sha256")
        )
    ):
        raise SessionError("Checkpoint finalization receipt is absent or mismatched")
    artifact = _capture_checkpoint_artifact(
        run,
        session_id,
        round_target,
        condition,
        toolbox.store,
    )
    if toolbox_state.get("store_token") != artifact.get("store_token"):
        raise SessionError("Checkpoint artifact and toolbox state tokens differ")
    audit = toolbox.dispatch("audit_summary", {})

    parent_reference = None
    if parent is not None:
        parent_path = Path(str(parent.get("_record_path", "")))
        if not parent_path.is_file():
            raise SessionError("Checkpoint parent record path is missing")
        parent_reference = {
            "checkpoint_id": parent["checkpoint_id"],
            "record_path": str(parent_path.relative_to(run.root)),
            "record_sha256": file_sha256(parent_path),
            "session_id": parent["session_id"],
            "round_target": parent["round_target"],
        }

    if result is None:
        if round_start != 0 or round_target != 0 or parent is not None:
            raise SessionError("Only a fresh round-zero checkpoint may omit API state")
        api_segment: Mapping[str, Any] = {
            "usage": {
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
            },
            "cost_usd": "0",
            "requests": 0,
            "tool_rounds": 0,
            "credential_source": None,
            "output_text": "",
            "transcript": [],
            "started_from_response_id": None,
        }
        continuation = None
        cumulative_api: Mapping[str, Any] = {
            "usage": dict(api_segment["usage"]),
            "cost_usd": "0",
            "requests": 0,
            "tool_rounds": 0,
        }
        response_id = None
        resumable_editor = False
    else:
        api_segment = {
            "usage": result.usage.as_dict(),
            "cost_usd": str(result.cost_usd),
            "requests": result.requests,
            "tool_rounds": result.tool_rounds,
            "credential_source": result.credential_source.value,
            "output_text": result.output_text,
            "transcript": list(transcript),
            "started_from_response_id": (
                None
                if parent is None or parent.get("api", {}).get("continuation") is None
                else parent["api"]["continuation"]["previous_response_id"]
            ),
        }
        continuation = result.continuation.as_dict()
        cumulative_api = {
            "usage": result.continuation.cumulative_usage.as_dict(),
            "cost_usd": str(result.continuation.cumulative_cost_usd),
            "requests": result.continuation.cumulative_requests,
            "tool_rounds": result.continuation.cumulative_tool_rounds,
        }
        response_id = result.response_id
        resumable_editor = True

    checkpoint_core: dict[str, Any] = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "trajectory_id": trajectory_id,
        "session_id": session_id,
        "phase": phase,
        "condition": condition,
        "replicate": replicate,
        "run_id": run_id,
        "round_start": round_start,
        "round_target": round_target,
        "incremental_rounds": round_target - round_start,
        "parent": parent_reference,
        "protocol_sha256": protocol_sha256(run.config.editor.protocol_version),
        "config_fingerprint": run.config.fingerprint,
        "response_id": response_id,
        "resumable_editor": resumable_editor,
        "api": {
            "segment": api_segment,
            "continuation": continuation,
            "cumulative": cumulative_api,
        },
        "probe_execution_policy": probe_execution_policy,
        "toolbox_state": toolbox_state,
        "tool_audit": audit,
        "artifact": artifact,
    }
    checkpoint_id = canonical_sha256(checkpoint_core)
    payload = {
        **checkpoint_core,
        "checkpoint_id": checkpoint_id,
        "evaluation_binding": {
            "schema_version": 1,
            "checkpoint_id": checkpoint_id,
            "trajectory_id": trajectory_id,
            "round_target": round_target,
            "artifact_store_token": artifact["store_token"],
            "record_path": f"checkpoint_evaluations/{checkpoint_id}.json",
            "final_data_opened": False,
        },
    }
    destination = _checkpoint_path(run, session_id, round_target)
    _write_once_atomic(destination, payload)
    reference = {
        "checkpoint_id": checkpoint_id,
        "path": str(destination.relative_to(run.root)),
        "sha256": file_sha256(destination),
        "round_target": round_target,
        "store_token": artifact["store_token"],
    }
    detached = dict(payload)
    detached["_record_path"] = str(destination)
    return detached, reference


def _checkpoint_path(run: StudyRun, session_id: str, round_target: int) -> Path:
    if not isinstance(session_id, str) or re.fullmatch(r"[A-Za-z0-9_.-]+", session_id) is None:
        raise SessionError("Checkpoint session identity is unsafe")
    if not isinstance(round_target, int) or isinstance(round_target, bool) or round_target < 0:
        raise SessionError("Checkpoint round target must be non-negative")
    return run.root / "editor_checkpoints" / session_id / f"round-{round_target:04d}.json"


def _owned_checkpoint_file(run: StudyRun, raw_path: Any, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path:
        raise SessionError(f"{label} path is invalid")
    candidate = run.root / raw_path
    if candidate.is_symlink():
        raise SessionError(f"{label} may not be a symlink")
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(run.root)
    except (OSError, ValueError) as exc:
        raise SessionError(f"{label} must be an existing run-owned file") from exc
    if resolved != candidate.absolute() or not resolved.is_file():
        raise SessionError(f"{label} must be a regular run-owned file")
    return resolved


def _hardlink_checkpoint_artifact(
    run: StudyRun,
    source: Path,
    destination: Path,
    *,
    expected_sha256: str,
) -> Mapping[str, str]:
    if source.is_symlink() or not source.is_file() or file_sha256(source) != expected_sha256:
        raise SessionError("Checkpoint source artifact failed hash verification")
    try:
        source.resolve(strict=True).relative_to(run.root)
    except (OSError, ValueError) as exc:
        raise SessionError("Checkpoint source artifact must be owned by the study run") from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise SessionError(f"Refusing to overwrite checkpoint artifact: {destination}")
    try:
        os.link(source, destination)
    except OSError as exc:
        raise SessionError("Unable to hard-link immutable checkpoint artifact") from exc
    if not destination.is_file() or file_sha256(destination) != expected_sha256:
        destination.unlink(missing_ok=True)
        raise SessionError("Checkpoint artifact hard-link failed hash verification")
    return {
        "path": str(destination.relative_to(run.root)),
        "sha256": expected_sha256,
    }


def _capture_checkpoint_artifact(
    run: StudyRun,
    session_id: str,
    round_target: int,
    condition: str,
    store: Any,
) -> Mapping[str, Any]:
    """Capture a reloadable active state plus the single supported undo edge."""

    root = run.root / "editor_checkpoint_artifacts" / session_id
    if condition == "bf16":
        exporter = getattr(store, "export_checkpoint", None)
        if not callable(exporter):
            raise SessionError("BF16 store cannot export a reloadable checkpoint")
        destination = root / f"round-{round_target:04d}.npz"
        try:
            raw = exporter(destination)
        except Exception as exc:
            raise SessionError("Unable to export the BF16 checkpoint") from exc
        if (
            not isinstance(raw, Mapping)
            or raw.get("schema_version") != 1
            or raw.get("kind") != "torch_sparse_checkpoint"
            or raw.get("path") != str(destination.resolve())
            or raw.get("sha256") != file_sha256(destination)
            or not isinstance(raw.get("history_depth"), int)
        ):
            raise SessionError("BF16 checkpoint exporter returned invalid evidence")
        return {
            "schema_version": 1,
            "kind": "reloadable_bf16",
            "source_sha256": getattr(store, "source_sha256", None),
            "store_token": raw["store_token"],
            "current": {
                "path": str(destination.relative_to(run.root)),
                "sha256": raw["sha256"],
            },
            "history_depth": raw["history_depth"],
            "changed_logical_values": raw.get("changed_logical_values"),
        }

    exporter = getattr(store, "checkpoint_resume_state", None)
    if not callable(exporter):
        raise SessionError("Packed store cannot export checkpoint resume state")
    try:
        raw = exporter()
    except Exception as exc:
        raise SessionError("Unable to export packed checkpoint resume state") from exc
    if (
        not isinstance(raw, Mapping)
        or raw.get("schema_version") != 1
        or raw.get("kind") != "packed_copy_on_write"
        or raw.get("condition_id") != condition
        or not isinstance(raw.get("version_number"), int)
        or not isinstance(raw.get("codec_lineage"), list)
    ):
        raise SessionError("Packed checkpoint exporter returned invalid evidence")
    current_source = raw.get("current_path")
    if not isinstance(current_source, Path):
        current_source = Path(str(current_source))
    current_source = current_source.expanduser().resolve()
    current_token = raw.get("current_token")
    if not isinstance(current_token, str) or not _is_sha256(current_token):
        raise SessionError("Packed checkpoint current token is invalid")
    current = _hardlink_checkpoint_artifact(
        run,
        current_source,
        root / f"round-{round_target:04d}.current{current_source.suffix or '.artifact'}",
        expected_sha256=current_token,
    )
    undo_record = None
    raw_undo = raw.get("undo")
    if raw_undo is not None:
        if not isinstance(raw_undo, Mapping):
            raise SessionError("Packed checkpoint undo state is invalid")
        previous_token = raw_undo.get("previous_token")
        previous_path = raw_undo.get("previous_path")
        if not isinstance(previous_token, str) or not _is_sha256(previous_token):
            raise SessionError("Packed checkpoint previous token is invalid")
        revoke_lineage_on_undo = raw_undo.get("revoke_lineage_on_undo", True)
        if not isinstance(revoke_lineage_on_undo, bool):
            raise SessionError("Packed checkpoint undo lineage state is invalid")
        source = (
            Path(previous_path) if isinstance(previous_path, Path) else Path(str(previous_path))
        )
        source = source.expanduser().resolve()
        suffix = source.suffix or ".artifact"
        captured = _hardlink_checkpoint_artifact(
            run,
            source,
            root / f"round-{round_target:04d}.undo{suffix}",
            expected_sha256=previous_token,
        )
        undo_record = {
            "previous": captured,
            "previous_token": previous_token,
            "revoke_lineage_on_undo": revoke_lineage_on_undo,
            "effective_edit": raw_undo.get("effective_edit"),
        }
    return {
        "schema_version": 1,
        "kind": "reloadable_packed",
        "format": raw.get("format"),
        "source_sha256": raw.get("source_sha256"),
        "codec_id": raw.get("codec_id"),
        "condition_id": condition,
        "store_token": raw["current_token"],
        "version_number": raw["version_number"],
        "current": current,
        "undo": undo_record,
        "codec_lineage": raw["codec_lineage"],
    }


def _validate_checkpoint_artifact(run: StudyRun, artifact: Any) -> None:
    if not isinstance(artifact, Mapping) or artifact.get("schema_version") != 1:
        raise SessionError("Checkpoint artifact schema is invalid")
    token = artifact.get("store_token")
    current = artifact.get("current")
    if not isinstance(token, str) or not _is_sha256(token) or not isinstance(current, Mapping):
        raise SessionError("Checkpoint artifact identity is invalid")
    current_path = _owned_checkpoint_file(run, current.get("path"), "checkpoint artifact")
    if current.get("sha256") != file_sha256(current_path):
        raise SessionError("Checkpoint artifact hash mismatch")
    kind = artifact.get("kind")
    if kind == "reloadable_bf16":
        if current.get("sha256") == token:
            # The NPZ hash and logical state token intentionally identify
            # different objects; equality is possible but has no special meaning.
            pass
        return
    if kind != "reloadable_packed" or current.get("sha256") != token:
        raise SessionError("Packed checkpoint current file must match its store token")
    undo = artifact.get("undo")
    if undo is not None:
        if not isinstance(undo, Mapping) or not isinstance(undo.get("previous"), Mapping):
            raise SessionError("Checkpoint undo artifact is invalid")
        previous = _owned_checkpoint_file(
            run, undo["previous"].get("path"), "checkpoint undo artifact"
        )
        previous_token = undo.get("previous_token")
        revoke_lineage_on_undo = undo.get("revoke_lineage_on_undo", True)
        if (
            not isinstance(previous_token, str)
            or not _is_sha256(previous_token)
            or not isinstance(revoke_lineage_on_undo, bool)
            or undo["previous"].get("sha256") != previous_token
            or file_sha256(previous) != previous_token
        ):
            raise SessionError("Checkpoint undo artifact hash mismatch")
    if not isinstance(artifact.get("codec_lineage"), list):
        raise SessionError("Packed checkpoint codec lineage is invalid")


def _restore_checkpoint_artifact(run: StudyRun, store: Any, artifact: Any) -> None:
    _validate_checkpoint_artifact(run, artifact)
    assert isinstance(artifact, Mapping)
    current = artifact["current"]
    current_path = _owned_checkpoint_file(run, current["path"], "checkpoint artifact")
    if artifact["kind"] == "reloadable_bf16":
        restorer = getattr(store, "restore_checkpoint", None)
        if not callable(restorer):
            raise SessionError("BF16 store cannot restore a checkpoint")
        try:
            restorer(
                current_path,
                expected_sha256=current["sha256"],
                expected_store_token=artifact["store_token"],
            )
        except Exception as exc:
            raise SessionError("Unable to restore the exact BF16 checkpoint") from exc
        return

    restorer = getattr(store, "restore_checkpoint_resume_state", None)
    if not callable(restorer):
        raise SessionError("Packed store cannot restore a checkpoint")
    undo_value = artifact.get("undo")
    restored_undo = None
    if undo_value is not None:
        previous_path = _owned_checkpoint_file(
            run, undo_value["previous"]["path"], "checkpoint undo artifact"
        )
        restored_undo = {
            "previous_path": previous_path,
            "previous_token": undo_value["previous_token"],
            "revoke_lineage_on_undo": undo_value.get("revoke_lineage_on_undo", True),
            "effective_edit": undo_value["effective_edit"],
        }
    value = {
        "schema_version": 1,
        "kind": "packed_copy_on_write",
        "format": artifact.get("format"),
        "source_sha256": artifact.get("source_sha256"),
        "codec_id": artifact.get("codec_id"),
        "condition_id": artifact.get("condition_id"),
        "current_path": current_path,
        "current_token": artifact.get("store_token"),
        "version_number": artifact.get("version_number"),
        "undo": restored_undo,
        "codec_lineage": artifact.get("codec_lineage"),
    }
    try:
        restorer(value)
    except Exception as exc:
        raise SessionError("Unable to restore the exact packed checkpoint") from exc


def _checkpoint_core(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in payload.items()
        if key not in {"checkpoint_id", "evaluation_binding", "_record_path"}
    }


def _parse_checkpoint_api(
    payload: Mapping[str, Any],
) -> tuple[EditorContinuation | None, TokenUsage, Decimal, int, int]:
    api = payload.get("api")
    if not isinstance(api, Mapping) or set(api) != {"segment", "continuation", "cumulative"}:
        raise SessionError("Checkpoint API evidence is invalid")
    segment = api.get("segment")
    cumulative = api.get("cumulative")
    if (
        not isinstance(segment, Mapping)
        or set(segment)
        != {
            "usage",
            "cost_usd",
            "requests",
            "tool_rounds",
            "credential_source",
            "output_text",
            "transcript",
            "started_from_response_id",
        }
        or not isinstance(cumulative, Mapping)
        or set(cumulative) != {"usage", "cost_usd", "requests", "tool_rounds"}
    ):
        raise SessionError("Checkpoint API counters are invalid")
    usage_keys = {
        "input_tokens",
        "cached_input_tokens",
        "cache_write_tokens",
        "output_tokens",
    }
    if (
        not isinstance(segment.get("usage"), Mapping)
        or set(segment["usage"]) != usage_keys
        or not isinstance(cumulative.get("usage"), Mapping)
        or set(cumulative["usage"]) != usage_keys
    ):
        raise SessionError("Checkpoint API usage schema is invalid")
    try:
        segment_usage = TokenUsage(**segment["usage"])
        cumulative_usage = TokenUsage(**cumulative["usage"])
        segment_cost = Decimal(str(segment["cost_usd"]))
        cumulative_cost = Decimal(str(cumulative["cost_usd"]))
    except (KeyError, TypeError, ValueError, InvalidOperation, UsageError) as exc:
        raise SessionError("Checkpoint API usage is invalid") from exc
    for value, label in (
        (segment_cost, "segment cost"),
        (cumulative_cost, "cumulative cost"),
    ):
        if not value.is_finite() or value < 0:
            raise SessionError(f"Checkpoint API {label} is invalid")
    segment_requests = segment.get("requests")
    segment_rounds = segment.get("tool_rounds")
    cumulative_requests = cumulative.get("requests")
    cumulative_rounds = cumulative.get("tool_rounds")
    for value in (
        segment_requests,
        segment_rounds,
        cumulative_requests,
        cumulative_rounds,
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise SessionError("Checkpoint API count is invalid")
    output_text = segment.get("output_text")
    transcript = segment.get("transcript")
    credential_source = segment.get("credential_source")
    started_from_response_id = segment.get("started_from_response_id")
    if not isinstance(output_text, str) or not isinstance(transcript, list):
        raise SessionError("Checkpoint API output evidence is invalid")
    if credential_source not in {None, "primary", "course"}:
        raise SessionError("Checkpoint API credential source is invalid")
    if started_from_response_id is not None and (
        not isinstance(started_from_response_id, str)
        or re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", started_from_response_id) is None
    ):
        raise SessionError("Checkpoint API dependency response is invalid")

    raw_continuation = api.get("continuation")
    if raw_continuation is None:
        if (
            payload.get("resumable_editor") is not False
            or payload.get("response_id") is not None
            or segment_usage != TokenUsage(0, 0, 0, 0)
            or cumulative_usage != TokenUsage(0, 0, 0, 0)
            or segment_cost != 0
            or cumulative_cost != 0
            or any(
                value != 0
                for value in (
                    segment_requests,
                    segment_rounds,
                    cumulative_requests,
                    cumulative_rounds,
                )
            )
            or credential_source is not None
            or output_text
            or transcript
            or started_from_response_id is not None
        ):
            raise SessionError("Non-resumable checkpoint has nonzero API evidence")
        return None, segment_usage, segment_cost, segment_requests, segment_rounds
    try:
        continuation = EditorContinuation.from_mapping(raw_continuation)
    except (TypeError, OpenAIEditorError) as exc:
        raise SessionError("Checkpoint API continuation state is invalid") from exc
    if (
        payload.get("resumable_editor") is not True
        or segment_requests < 1
        or credential_source not in {"primary", "course"}
        or payload.get("response_id") != continuation.previous_response_id
        or cumulative_usage != continuation.cumulative_usage
        or cumulative_cost != continuation.cumulative_cost_usd
        or cumulative_requests != continuation.cumulative_requests
        or cumulative_rounds != continuation.cumulative_tool_rounds
    ):
        raise SessionError("Checkpoint API continuation counters are inconsistent")
    return continuation, segment_usage, segment_cost, segment_requests, segment_rounds


def _continuation_for_parent_resume(
    checkpoint: Mapping[str, Any],
) -> EditorContinuation:
    """Return a continuation anchored to immutable terminal response usage.

    Early corrected-v2 checkpoints retained a conservative pre-request estimate in
    ``history_estimate``.  The segment transcript already contains authoritative API
    usage for the terminal response, so normalize only the in-memory continuation at
    resume time.  The write-once checkpoint and its identity hash remain unchanged.
    """

    api = checkpoint.get("api")
    if not isinstance(api, Mapping):
        raise SessionError("Parent checkpoint API evidence is invalid")
    try:
        continuation = EditorContinuation.from_mapping(api.get("continuation"))
    except (TypeError, OpenAIEditorError) as exc:
        raise SessionError("Parent checkpoint API continuation state is invalid") from exc
    segment = api.get("segment")
    transcript = segment.get("transcript") if isinstance(segment, Mapping) else None
    if not isinstance(transcript, list):
        raise SessionError("Parent checkpoint API transcript is invalid")

    usage_events: list[Mapping[str, Any]] = []
    matching_events: list[Mapping[str, Any]] = []
    for event in transcript:
        if not isinstance(event, Mapping):
            raise SessionError("Parent checkpoint API transcript is invalid")
        if event.get("type") != "response_usage":
            continue
        usage_events.append(event)
        if event.get("response_id") == continuation.previous_response_id:
            matching_events.append(event)
    if len(matching_events) != 1:
        raise SessionError("Parent checkpoint terminal response usage is missing or ambiguous")
    terminal_event = matching_events[0]
    if not usage_events or usage_events[-1] is not terminal_event:
        raise SessionError(
            "Parent checkpoint terminal response does not match latest response usage"
        )

    raw_usage = terminal_event.get("usage")
    usage_keys = {
        "input_tokens",
        "cached_input_tokens",
        "cache_write_tokens",
        "output_tokens",
    }
    if not isinstance(raw_usage, Mapping) or set(raw_usage) != usage_keys:
        raise SessionError("Parent checkpoint terminal response usage schema is invalid")
    if any(
        not isinstance(raw_usage[key], int)
        or isinstance(raw_usage[key], bool)
        or raw_usage[key] < 0
        for key in usage_keys
    ):
        raise SessionError("Parent checkpoint terminal response usage values are invalid")
    try:
        authoritative_usage = TokenUsage(**raw_usage)
    except (TypeError, ValueError, UsageError) as exc:
        raise SessionError("Parent checkpoint terminal response usage is invalid") from exc
    return dataclasses.replace(
        continuation,
        history_estimate=(authoritative_usage.input_tokens + authoritative_usage.output_tokens),
    )


def _validate_checkpoint_round_identity(
    run: StudyRun, resolved: Path, payload: Mapping[str, Any]
) -> None:
    session_id = payload.get("session_id")
    phase = payload.get("phase")
    condition = payload.get("condition")
    trajectory_id = payload.get("trajectory_id")
    round_start = payload.get("round_start")
    round_target = payload.get("round_target")
    incremental_rounds = payload.get("incremental_rounds")
    replicate = payload.get("replicate")
    run_id = payload.get("run_id")
    if (
        not isinstance(session_id, str)
        or re.fullmatch(r"[A-Za-z0-9_.-]+", session_id) is None
        or phase not in _ALLOWED_STAGE
        or not isinstance(condition, str)
        or not condition
        or not isinstance(trajectory_id, str)
        or not trajectory_id
    ):
        raise SessionError("Checkpoint trajectory identity is invalid")
    for value in (round_start, round_target, incremental_rounds):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise SessionError("Checkpoint round identity is invalid")
    if round_target < round_start or incremental_rounds != round_target - round_start:
        raise SessionError("Checkpoint round arithmetic is invalid")
    for value in (replicate, run_id):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise SessionError("Checkpoint replicate identity is invalid")
    if resolved != _checkpoint_path(run, session_id, round_target).resolve():
        raise SessionError("Checkpoint record path does not match its identity")


def _validate_checkpoint_tool_evidence(
    payload: Mapping[str, Any], *, require_probe_horizon: bool
) -> None:
    toolbox_state = payload.get("toolbox_state")
    if not isinstance(toolbox_state, Mapping) or toolbox_state.get("schema_version") != 1:
        raise SessionError("Checkpoint toolbox state is invalid")
    counters = toolbox_state.get("quota_counters")
    audit = toolbox_state.get("audit")
    if not isinstance(counters, Mapping) or not isinstance(audit, Mapping):
        raise SessionError("Checkpoint toolbox counters are invalid")
    unique = counters.get("unique_edited")
    entries = audit.get("entries")
    if not isinstance(unique, list) or not isinstance(entries, list):
        raise SessionError("Checkpoint toolbox mutable state is invalid")
    if require_probe_horizon and counters.get("probe_rounds") != payload.get("round_target"):
        raise SessionError(
            "Checkpoint round target does not match completed successful probe passes"
        )
    receipt = toolbox_state.get("finalization_receipt")
    if require_probe_horizon and payload.get("round_target") != 0:
        artifact = payload.get("artifact")
        if (
            not isinstance(receipt, Mapping)
            or receipt.get("schema_version") not in {1, 2}
            or receipt.get("horizon") != payload.get("round_target")
            or not isinstance(artifact, Mapping)
            or receipt.get("active_store_token") != artifact.get("store_token")
            or receipt.get("active_store_token") != toolbox_state.get("store_token")
            or receipt.get("audit_sha256") != audit.get("sha256")
        ):
            raise SessionError("Checkpoint finalization receipt is absent or mismatched")
        if receipt.get("schema_version") == 2 and (
            receipt.get("decision") != "restore_named"
            or not isinstance(receipt.get("checkpoint_name"), str)
        ):
            raise SessionError("Named finalization receipt is invalid")
    compact_unique = toolbox_state.get("compact_unique_edited", [])
    if not isinstance(compact_unique, list) or any(
        not isinstance(item, Mapping)
        or not isinstance(item.get("unique_count"), int)
        or isinstance(item.get("unique_count"), bool)
        or item.get("unique_count") < 0
        for item in compact_unique
    ):
        raise SessionError("Checkpoint compact unique-edit evidence is invalid")
    total_unique = len(unique) + sum(int(item["unique_count"]) for item in compact_unique)
    tool_audit = payload.get("tool_audit")
    if not isinstance(tool_audit, Mapping):
        raise SessionError("Checkpoint tool audit is invalid")
    expected_core = {
        "probe_rounds": counters.get("probe_rounds"),
        "probe_sequences": counters.get("probe_sequences"),
        "analysis_calls": counters.get("analysis_calls"),
        "commits": counters.get("commits"),
        "effective_logical_edits_conservative": counters.get("effective_edits"),
        "audit_sha256": audit.get("sha256"),
        "committed_edits": entries,
    }
    if any(tool_audit.get(key) != expected for key, expected in expected_core.items()):
        raise SessionError("Checkpoint tool audit does not match its mutable state")
    reported_unique = tool_audit.get(
        "unique_requested_logical_weights_across_trajectory",
        tool_audit.get("unique_logical_weights"),
    )
    if reported_unique != total_unique:
        raise SessionError("Checkpoint tool audit unique count is mismatched")
    exact_final = toolbox_state.get("exact_final_retained_delta")
    if exact_final is not None:
        final_summary = tool_audit.get("final_edit_summary")
        if (
            not isinstance(exact_final, Mapping)
            or not isinstance(final_summary, Mapping)
            or final_summary.get("exact_retained_delta") != exact_final
        ):
            raise SessionError("Checkpoint exact final retained audit is mismatched")


def _load_checkpoint_record(
    run: StudyRun,
    path: Path,
    *,
    _seen: set[Path] | None = None,
) -> dict[str, Any]:
    root = (run.root / "editor_checkpoints").resolve()
    if path.is_symlink():
        raise SessionError("Checkpoint record may not be a symlink")
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise SessionError("Checkpoint record must be run-owned") from exc
    if not resolved.is_file():
        raise SessionError("Checkpoint record must be a regular file")
    seen = set() if _seen is None else _seen
    if resolved in seen:
        raise SessionError("Checkpoint parent chain contains a cycle")
    seen.add(resolved)
    try:
        with resolved.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SessionError("Checkpoint record is invalid JSON") from exc
    if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
        raise SessionError("Checkpoint record schema is invalid")
    checkpoint_id = payload.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or checkpoint_id != canonical_sha256(
        _checkpoint_core(payload)
    ):
        raise SessionError("Checkpoint identity hash mismatch")
    if (
        payload.get("study_id") != run.config.study_id
        or payload.get("config_fingerprint") != run.config.fingerprint
        or payload.get("protocol_sha256") != protocol_sha256(run.config.editor.protocol_version)
        or not isinstance(payload.get("trajectory_id"), str)
        or not payload.get("trajectory_id")
    ):
        raise SessionError("Checkpoint protocol identity mismatch")
    _checkpoint_probe_execution_policy(
        payload,
        preregistered_cap=run.config.editor.max_sequences_per_round,
    )
    _validate_checkpoint_round_identity(run, resolved, payload)
    _validate_checkpoint_artifact(run, payload.get("artifact"))
    toolbox_state = payload.get("toolbox_state")
    if not isinstance(toolbox_state, Mapping) or toolbox_state.get("store_token") != payload[
        "artifact"
    ].get("store_token"):
        raise SessionError("Checkpoint toolbox/artifact binding mismatch")
    _validate_checkpoint_tool_evidence(
        payload,
        require_probe_horizon=(run.config.editor.protocol_version == EDITOR_PROTOCOL_VERSION),
    )
    binding = payload.get("evaluation_binding")
    expected_binding = {
        "schema_version": 1,
        "checkpoint_id": checkpoint_id,
        "trajectory_id": payload.get("trajectory_id"),
        "round_target": payload.get("round_target"),
        "artifact_store_token": payload["artifact"].get("store_token"),
        "record_path": f"checkpoint_evaluations/{checkpoint_id}.json",
        "final_data_opened": False,
    }
    if binding != expected_binding:
        raise SessionError("Checkpoint evaluation binding is invalid")
    (
        current_continuation,
        segment_usage,
        segment_cost,
        segment_requests,
        segment_rounds,
    ) = _parse_checkpoint_api(payload)

    parent = payload.get("parent")
    if parent is None:
        if payload.get("round_start") != 0:
            raise SessionError("Root checkpoint trajectory identity is invalid")
        if current_continuation is None:
            if payload.get("round_target") != 0:
                raise SessionError("Only the round-zero root may omit API continuation state")
        elif (
            current_continuation.cumulative_usage != segment_usage
            or current_continuation.cumulative_cost_usd != segment_cost
            or current_continuation.cumulative_requests != segment_requests
            or current_continuation.cumulative_tool_rounds != segment_rounds
            or payload["api"]["segment"].get("started_from_response_id") is not None
        ):
            raise SessionError("Root checkpoint cumulative API evidence is invalid")
    else:
        if not isinstance(parent, Mapping):
            raise SessionError("Checkpoint parent identity is invalid")
        parent_path = _owned_checkpoint_file(run, parent.get("record_path"), "parent checkpoint")
        if file_sha256(parent_path) != parent.get("record_sha256"):
            raise SessionError("Checkpoint parent record hash mismatch")
        parent_payload = _load_checkpoint_record(run, parent_path, _seen=seen)
        if (
            parent.get("checkpoint_id") != parent_payload.get("checkpoint_id")
            or parent.get("session_id") != parent_payload.get("session_id")
            or parent.get("round_target") != parent_payload.get("round_target")
            or payload.get("round_start") != parent_payload.get("round_target")
            or payload.get("trajectory_id") != parent_payload.get("trajectory_id")
            or payload.get("condition") != parent_payload.get("condition")
            or payload.get("replicate") != parent_payload.get("replicate")
            or payload.get("run_id") != parent_payload.get("run_id")
        ):
            raise SessionError("Checkpoint parent lineage is inconsistent")
        prior, *_ = _parse_checkpoint_api(parent_payload)
        expected_started_from = None if prior is None else prior.previous_response_id
        if payload["api"]["segment"].get("started_from_response_id") != expected_started_from:
            raise SessionError("Checkpoint response dependency is invalid")
        prior_usage = TokenUsage(0, 0, 0, 0) if prior is None else prior.cumulative_usage
        prior_cost = Decimal(0) if prior is None else prior.cumulative_cost_usd
        prior_requests = 0 if prior is None else prior.cumulative_requests
        prior_rounds = 0 if prior is None else prior.cumulative_tool_rounds
        if current_continuation is None:
            raise SessionError("A non-root checkpoint must contain API continuation state")
        if (
            (prior is not None and current_continuation.root_response_id != prior.root_response_id)
            or current_continuation.cumulative_usage != prior_usage + segment_usage
            or current_continuation.cumulative_cost_usd != prior_cost + segment_cost
            or current_continuation.cumulative_requests != prior_requests + segment_requests
            or current_continuation.cumulative_tool_rounds != prior_rounds + segment_rounds
        ):
            raise SessionError("Checkpoint cumulative API lineage is invalid")
    detached = dict(payload)
    detached["_record_path"] = str(resolved)
    return detached


def _validate_parent_checkpoint(
    payload: Mapping[str, Any],
    *,
    continuation_session_id: str,
    condition: str,
    replicate: int,
    run_id: int,
    start_round: int,
) -> None:
    if (
        payload.get("session_id") != continuation_session_id
        or payload.get("condition") != condition
        or payload.get("replicate") != replicate
        or payload.get("run_id") != run_id
        or payload.get("round_target") != start_round
    ):
        raise SessionError("Resume checkpoint does not match the preregistered continuation")


def _validate_toolbox_contract(toolbox: EditorToolbox, editor_config: Any, *, rounds: int) -> None:
    """Reject a factory that weakens or silently changes preregistered quotas."""

    if not isinstance(toolbox, EditorToolbox):
        raise SessionError("Toolbox factory must supply an EditorToolbox")
    expected = {
        "max_probe_rounds": rounds,
        "max_sequences_per_round": editor_config.max_sequences_per_round,
        "total_sequence_multiplier": editor_config.total_sequence_multiplier,
        "max_analysis_calls": editor_config.tensor_analysis_call_cap,
        "max_commits": editor_config.edit_commit_cap,
        "max_logical_edit_fraction": editor_config.logical_edit_fraction_cap,
        "max_sparse_entries_per_call": editor_config.sparse_entries_per_call_cap,
        "strict_analysis_fraction": editor_config.strict_analysis_fraction,
        "require_balanced_probe_pairs": True,
    }
    observed = {name: getattr(toolbox.quota, name) for name in expected}
    if observed != expected:
        raise SessionError(
            f"Toolbox quota contract differs from preregistration: "
            f"expected={expected}, observed={observed}"
        )
    mutable = {
        "probe_rounds": toolbox.quota.probe_rounds,
        "probe_sequences": toolbox.quota.probe_sequences,
        "analysis_calls": toolbox.quota.analysis_calls,
        "commits": toolbox.quota.commits,
        "effective_edits": toolbox.quota.effective_edits,
    }
    if any(value != 0 for value in mutable.values()) or toolbox.quota.unique_edited:
        raise SessionError("Toolbox quota state must be fresh and empty")
    descriptors = tuple(toolbox.store.descriptors())
    official_source_verified = getattr(toolbox.store, "official_source_verified", True)
    if official_source_verified is not True:
        raise SessionError("Paid sessions reject test-fixture or unpinned tensor stores")
    eligible_weights = sum(
        descriptor.size
        for descriptor in descriptors
        if descriptor.editable and primary_tensor_eligible(descriptor.name)
    )
    if eligible_weights <= 0:
        raise SessionError("Toolbox exposes no editable preregistered projection weights")
    if toolbox.total_non_embedding_weights != eligible_weights:
        raise SessionError(
            "Toolbox edit-cap denominator must equal the exposed editable projection count"
        )


def _validate_condition_provenance(toolbox: EditorToolbox, condition: str) -> Mapping[str, str]:
    """Bind the labeled condition to one trusted store and its exact source."""

    from .formats.ggml_native import GGUFNativeTensorStore
    from .formats.safetensors_native_store import (
        AWQNativeTensorStore,
        GPTQNativeTensorStore,
    )
    from .torch_store import TorchModelTensorStore

    store = toolbox.store
    expected_type: type[Any]
    if condition == "bf16":
        expected_type = TorchModelTensorStore
    elif condition.startswith("gguf_") and condition != "gguf_fp16":
        expected_type = GGUFNativeTensorStore
    elif condition == "awq_int4":
        expected_type = AWQNativeTensorStore
    elif condition in {"gptq_int4", "gptq_int8"}:
        expected_type = GPTQNativeTensorStore
    else:
        raise SessionError(f"No paid-editor store mapping for condition {condition!r}")
    if type(store) is not expected_type:
        raise SessionError(f"Condition {condition} requires trusted store {expected_type.__name__}")
    if getattr(store, "official_source_verified", None) is not True:
        raise SessionError("Paid sessions require an exact pinned official source")
    if getattr(store, "condition_id", None) != condition:
        raise SessionError("Tensor store condition identity does not match the session")
    source_sha256 = getattr(store, "source_sha256", None)
    codec_id = getattr(store, "codec_id", None)
    artifact_id = getattr(store, "artifact_id", None)
    if not isinstance(source_sha256, str) or len(source_sha256) != 64:
        raise SessionError("Tensor store has no verified source SHA-256")
    if not isinstance(codec_id, str) or not codec_id:
        raise SessionError("Tensor store has no pinned codec identity")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise SessionError("Tensor store has no pinned artifact identity")
    current_token = getattr(store, "current_version_token", source_sha256)
    if current_token != source_sha256:
        raise SessionError("Editor sessions must begin from the untouched pinned source")
    if condition == "bf16":
        backend = getattr(toolbox.probes, "backend", None)
        if getattr(backend, "model", None) is not store.model:
            raise SessionError("BF16 probes must use the exact live model owned by the store")
        loader_provenance = {
            "probe_binding": "same-live-torch-model",
            "artifact_loader": "not-applicable",
        }
    else:
        from .versioned_probes import (
            TRUSTED_ARTIFACT_LOADER_PROTOCOL,
            VersionAwareLocalBackend,
            is_trusted_canonical_loader,
        )

        backend = getattr(toolbox.probes, "backend", None)
        if not isinstance(backend, VersionAwareLocalBackend):
            raise SessionError("Packed paid sessions require a version-aware inference backend")
        if backend.artifact_store is not store:
            raise SessionError("Packed probes must follow the exact TensorStore being edited")
        loader = backend.artifact_loader
        if not is_trusted_canonical_loader(loader):
            raise SessionError(
                "Packed paid sessions require the canonical production artifact loader"
            )
        loader_provenance = {
            "probe_binding": "sha256-path-version-aware",
            "artifact_loader": type(loader).__name__,
            "artifact_loader_protocol": TRUSTED_ARTIFACT_LOADER_PROTOCOL,
        }
    return {
        "condition": condition,
        "artifact_id": artifact_id,
        "source_sha256": source_sha256,
        "codec_id": codec_id,
        "store_type": type(store).__name__,
        **loader_provenance,
    }


def _load_baseline_metrics(run: StudyRun, condition: str, source_sha256: str) -> dict[str, float]:
    path = run.root / "baselines" / f"{condition}.json"
    if path.is_symlink() or not path.is_file():
        raise SessionError(f"Missing run-owned baseline evidence for {condition}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise SessionError(f"Invalid baseline evidence for {condition}") from exc
    if (
        not isinstance(payload, Mapping)
        or payload.get("condition") != condition
        or payload.get("artifact_sha256") != source_sha256
        or not isinstance(payload.get("metrics"), Mapping)
    ):
        raise SessionError(f"Baseline provenance mismatch for {condition}")
    metrics: dict[str, float] = {}
    for key in ("gsm8k", "ifeval"):
        value = payload["metrics"].get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise SessionError(f"Baseline {key} metric is invalid for {condition}")
        numeric = float(value)
        if not 0.0 <= numeric <= 1.0:
            raise SessionError(f"Baseline {key} metric is outside [0, 1]")
        metrics[key] = numeric
    return metrics


def _write_once_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SessionError(f"Refusing to overwrite editor evidence: {path}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(canonical_json(payload) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)
