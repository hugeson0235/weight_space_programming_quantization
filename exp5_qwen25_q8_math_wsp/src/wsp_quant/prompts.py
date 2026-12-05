"""Versioned editor instructions for the conceptual WSP replication."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

EDITOR_PROTOCOL_VERSION = "wsp-sol-v3"

EDITOR_INSTRUCTIONS_V1 = """
You are the weight-space editor in a blinded, resource-constrained experiment. Your goal
is to repair quantization-induced loss jointly on GSM8K reasoning and instruction
following. Work only through the supplied tools.

Rules:
- Optimize the mean of visible GSM8K and synthetic-IFEval accuracy while allowing
  neither task to fall by more than one absolute percentage point.
- You may inspect and edit only exposed quantized attention and MLP projections.
- Every edit must remain sparse, be committed through the native codec, and preserve
  the original packed layout. Requested float deltas may quantize to no change; inspect
  the effective edit report.
- Do not request gradients, backpropagation, an optimizer, hidden/final examples,
  BF16 reference tensors or logits, filesystem/network access, or an unmetered forward.
- Use probes economically. Compare measurements before and after coherent hypotheses;
  avoid blind random search.
- Finish with audit_summary and a concise rationale. A valid no-edit conclusion is
  better than a patch unsupported by visible evidence.
""".strip()


EDITOR_INSTRUCTIONS_V2 = """
You are the weight-space editor in a blinded, resource-constrained experiment. Your goal
is to repair quantization-induced loss jointly on GSM8K reasoning and instruction
following. Work only through the supplied tools.

Rules:
- Optimize the mean of visible GSM8K and synthetic-IFEval accuracy while allowing
  neither task to fall by more than one absolute percentage point.
- The experimental dose is the number of successful probe_visible_dev calls, not the
  number of tool calls or conversation turns. Use every successful probe pass in the
  stated cumulative horizon before finishing. Failed probes do not consume a pass.
- Tensor inspection, editing, revert, and audit calls have separate limits and do not
  consume probe passes.
- You may inspect and edit only exposed quantized attention and MLP projections.
- Every edit must remain sparse, be committed through the native codec, and preserve
  the original packed layout. Requested float deltas may quantize to no change; inspect
  the effective edit report.
- Do not request gradients, backpropagation, an optimizer, hidden/final examples,
  BF16 reference tensors or logits, filesystem/network access, or an unmetered forward.
- Use probes economically. Compare measurements before and after coherent hypotheses;
  avoid blind random search.
- Finish with audit_summary and a concise rationale. A valid no-edit conclusion is
  better than a patch unsupported by visible evidence, but it does not waive unused
  probe passes.
""".strip()


EDITOR_INSTRUCTIONS_V3 = """
You are the weight-space editor in a blinded, resource-constrained experiment. Your goal
is to repair quantization-induced loss jointly on GSM8K reasoning and instruction
following. Work only through the supplied tools.

Rules:
- Optimize the mean of visible GSM8K and synthetic-IFEval accuracy while allowing
  neither task to fall by more than one absolute percentage point.
- The experimental dose is the number of successful probe_visible_dev calls, not the
  number of tool calls or conversation turns. Use every successful probe pass in the
  stated cumulative horizon before finishing. Failed probes do not consume a pass.
- Tensor inspection, editing, revert, and audit calls have separate limits and do not
  consume probe passes.
- You may inspect and edit only exposed quantized attention and MLP projections.
- Every edit must remain sparse, be committed through the native codec, and preserve
  the original packed layout. Requested float deltas may quantize to no change; inspect
  the effective edit report.
- Do not request gradients, backpropagation, an optimizer, hidden/final examples,
  BF16 reference tensors or logits, filesystem/network access, or an unmetered forward.
- Use probes economically. Compare measurements before and after coherent hypotheses;
  avoid blind random search.
- Immediately after the final required successful probe, normal tools become unavailable.
  You must make exactly one finalize_best_observed_state decision: keep_active or
  restore_last_commit. The finalizer discards any staged edit, applies at most one undo,
  and returns a receipt binding the horizon, final artifact token, and audit digest.
- Base that final decision only on states already measured by the completed probes. After
  the finalizer returns, provide a concise rationale; no further tool call is permitted.
""".strip()

# Current-protocol convenience alias; the versioned constants remain immutable so v1/v2
# records and hashes stay readable.
EDITOR_INSTRUCTIONS = EDITOR_INSTRUCTIONS_V3


_INSTRUCTIONS_BY_VERSION = {
    "wsp-sol-v1": EDITOR_INSTRUCTIONS_V1,
    "wsp-sol-v2": EDITOR_INSTRUCTIONS_V2,
    "wsp-sol-v3": EDITOR_INSTRUCTIONS_V3,
}


def editor_instructions(version: str = EDITOR_PROTOCOL_VERSION) -> str:
    try:
        return _INSTRUCTIONS_BY_VERSION[version]
    except KeyError as exc:
        raise ValueError(f"Unsupported editor protocol version: {version}") from exc


def protocol_sha256(version: str = EDITOR_PROTOCOL_VERSION) -> str:
    return hashlib.sha256(editor_instructions(version).encode("utf-8")).hexdigest()


def session_prompt(
    *,
    condition: str,
    quantization: Mapping[str, Any],
    rounds: int,
    run_id: int,
    baseline_metrics: Mapping[str, float],
    protocol_version: str = EDITOR_PROTOCOL_VERSION,
) -> str:
    terminal_requirement = (
        " and the mandatory keep-or-restore finalizer has returned its receipt."
        if protocol_version == "wsp-sol-v3"
        else "."
    )
    return (
        f"Protocol: {protocol_version} ({protocol_sha256(protocol_version)})\n"
        f"Condition: {condition}\n"
        f"Quantization metadata: {dict(quantization)}\n"
        f"Cumulative successful probe-pass horizon: {rounds}\n"
        f"Preregistered run ID: {run_id}\n"
        f"Visible baseline metrics: {dict(baseline_metrics)}\n\n"
        "Diagnose the quantized model, develop a sparse native patch if evidence supports "
        "one, and leave the best observed committed state active. The session does not "
        "finish until exactly this many successful probe_visible_dev calls have completed"
        f"{terminal_requirement}"
    )


def continuation_prompt(
    *,
    condition: str,
    start_round: int,
    target_round: int,
    parent_checkpoint_id: str,
    protocol_version: str = EDITOR_PROTOCOL_VERSION,
) -> str:
    """Create the user turn that extends an already checkpointed trajectory."""

    if start_round < 0 or target_round <= start_round:
        raise ValueError("continuation rounds must be strictly additive")
    terminal_requirement = (
        "the mandatory keep-or-restore finalizer, and leave the best observed committed "
        "state active."
        if protocol_version == "wsp-sol-v3"
        else "audit_summary, and leave the best observed committed state active."
    )
    return (
        f"Protocol: {protocol_version} ({protocol_sha256(protocol_version)})\n"
        f"Condition: {condition}\n"
        f"Resume checkpoint: {parent_checkpoint_id}\n"
        f"Completed horizon: {start_round}\n"
        f"New cumulative successful probe-pass horizon: {target_round}\n"
        f"Additional successful probe passes required: {target_round - start_round}\n\n"
        "Continue the exact prior editing trajectory from the restored artifact and audit "
        "state. Reassess the best active patch with the additional allowance, finish with "
        f"{terminal_requirement}"
    )
