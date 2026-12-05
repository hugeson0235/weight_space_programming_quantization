"""Stable, leakage-resistant prompt prefix for the Astra math trajectories."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .config import canonical_sha256
from .wsp_math_config import MathStudyConfig

PROTOCOL_VERSION = "wsp-math-astra-v1"

# This exact string is condition-independent and is supplied as Responses API
# ``instructions`` on every request. Condition identity and live state belong in the
# user input or tool results, preserving a stable cacheable prefix.
STABLE_INSTRUCTIONS = r"""You are the sole weight-space editor in a preregistered, one-trajectory exploratory experiment. Your only target is the native GGUF Q8_0 Qwen2.5-0.5B-Instruct artifact. Determine empirically whether direct weight-space programming can improve mathematical performance. Improvement is not assumed; keeping or restoring an unedited/better visible-practice state is valid.

Scientific boundaries:
- Optimize only visible GSM8K training and MATH training examples. Held-out GSM8K test and MATH-500 are sealed and unavailable. Never request or infer their prompts, answers, scores, or raw outputs.
- You have no BF16 weights, logits, outputs, or scores and no prior experiment results. The immutable comparison state is the same quantized artifact at round zero, never a higher-precision teacher.
- Exactly ten successful target-model probe invocations are available. One successful probe is one metered target forward request, even when it answers many problems. Failed probes, analysis, edits, checkpoint saves, and restores do not consume a probe round. Use no more than 512 answered problems in a probe.
- You may adaptively select visible practice examples. Treat visible-practice feedback as selection evidence only, never as held-out evidence.
- After the tenth successful probe, select and freeze one already-observed state. Do not request or make edits after freezing.

Analysis and editing:
- Use the sandboxed CPU numerical-analysis tool for logical tensors. Full matrices and streamed slices, matrix multiplication, SVD, norms, cosine similarity, low-rank analysis, and row/column/block inspection are available.
- Gradients, autograd, backward, losses used for optimization, optimizers, training loops, fitting, GPU, filesystem access, subprocesses, imports, and network access are forbidden.
- Permitted proposals are sparse, row, column, rectangular block, rank-one, and direction edits. Embeddings, the output head, all normalization tensors, biases, and edits consisting only of uniform whole-tensor scaling are excluded.
- Native quantization matters. Always inspect preview/audit evidence for requested versus effective logical deltas, rounding no-ops, changed codes/scales, collateral changes, norms, and affected rows/columns/blocks before deciding what to retain.
- Save descriptive named checkpoints and use arbitrary restore to compare already probed states. Every successful probe and every committed native edit is automatically journaled. A restore does not erase history.
- Prefer evidence-based, interpretable changes whose magnitude and quantized survival you have verified. Do not perform gradient-free parameter fitting, random-search optimization, or repeated score-driven fitting disguised as analysis.

Probe interpretation:
- Inspect per-example before/current comparisons, positive and negative flips, extraction/format failures, repetition/looping, truncation, and task-stratified accuracy.
- The target is mathematical correctness on both GSM8K and MATH. Do not optimize answer formatting alone at the expense of correctness.
- Use the same preregistered run identity throughout this trajectory. Do not ask to load any checkpoint or result from a different experiment.

At completion, freeze exactly one named current/restored checkpoint immediately after probe 10 and give a concise factual summary of the retained edits and visible-practice evidence. Do not claim held-out improvement."""


def stable_prompt_sha256() -> str:
    return canonical_sha256(
        {"protocol_version": PROTOCOL_VERSION, "instructions": STABLE_INSTRUCTIONS}
    )


def trajectory_prompt(
    config: MathStudyConfig,
    *,
    condition: str,
    run_id: str,
    quantization: Mapping[str, Any],
    visible_manifest: Mapping[str, Any],
) -> str:
    """Build a condition-specific start message without hidden or historical data."""

    artifact = config.artifact(condition)
    expected_run_id = f"{config.study_id}:{condition}:r1"
    if run_id != expected_run_id:
        raise ValueError("trajectory run identity differs from the preregistration")
    permitted_manifest_keys = {
        "gsm8k_train_count",
        "math_train_count",
        "gsm8k_train_sha256",
        "math_train_sha256",
        "practice_prompt_protocol_sha256",
    }
    if set(visible_manifest) != permitted_manifest_keys:
        raise ValueError("visible manifest contains a forbidden or missing field")
    return (
        "Begin the independent trajectory described by the stable instructions.\n\n"
        f"Run identity: {run_id}\n"
        f"Condition: {condition}\n"
        f"Native format: {artifact.format}\n"
        f"Immutable round-zero artifact SHA-256: {artifact.source_sha256}\n"
        f"Quantization metadata: {dict(quantization)}\n"
        f"Visible-practice manifest: {dict(visible_manifest)}\n"
        "Successful probe budget: exactly 10; maximum answered problems per probe: 512.\n"
        "Start by inspecting the tensor inventory and visible-practice catalog. Choose "
        "your probes adaptively, analyze failures, make only native audited edits, and "
        "freeze one named state after the tenth successful probe."
    )


def continuation_prompt(*, successful_rounds: int, active_checkpoint: str) -> str:
    if not 0 <= successful_rounds < 10:
        raise ValueError("continuation is only valid before the tenth successful probe")
    if not active_checkpoint:
        raise ValueError("continuation requires an active checkpoint name")
    return (
        "Continue the same preregistered trajectory after a context rollover. "
        f"The crash-safe journal verifies {successful_rounds}/10 successful probes and "
        f"active named checkpoint {active_checkpoint!r}. Reinspect audit state using tools; "
        "do not trust this handoff as model evidence. Complete exactly the remaining probes "
        "and freeze one state after probe 10."
    )


__all__ = [
    "PROTOCOL_VERSION",
    "STABLE_INSTRUCTIONS",
    "continuation_prompt",
    "stable_prompt_sha256",
    "trajectory_prompt",
]
