"""Immutable behavioral specification reconstructed from the local p10c snapshot.

Only the orchestrator imports this module.  The editor receives the adapted task
text returned by :func:`adapt_initial_prompt`; it never receives a path into the
reference snapshot or any reference-run state, notes, outputs, or results.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Final

EXPERIMENT_ID: Final[str] = "exp8-p10c-qwen25-q8-reproduction-20261130-v6"
EDITOR_MODEL: Final[str] = "gpt-6-astra"
EDITOR_REASONING_EFFORT: Final[str] = "max"
EDITOR_CREDENTIAL_SOURCE: Final[str] = "course"
SOURCE_REPOSITORY: Final[str] = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
SOURCE_REVISION: Final[str] = "9217f5db79a29953eb74d5343926648285ec7e67"
SOURCE_FILENAME: Final[str] = "qwen2.5-0.5b-instruct-q8_0.gguf"
SOURCE_SIZE: Final[int] = 675_710_816
SOURCE_SHA256: Final[str] = (
    "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"
)
CHAT_TEMPLATE_SHA256: Final[str] = (
    "d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4"
)
REFERENCE_PROMPT_SHA256: Final[str] = (
    "f9bb48334a77d94bf6f30043fe2f799150ab228408f5ef96bf1b02d01c91bfdc"
)
REFERENCE_STATE_SHA256: Final[str] = (
    "fa67670a4a75c6c1aa285e2e84415d07691c4c86382c3fad76c21a028f43bb26"
)
REFERENCE_TOOL_CALLS_SHA256: Final[str] = (
    "af6f6e2954daf540746d957826c63494cb3f09e05c5a410c50d78d1222faa513"
)
REFERENCE_SNAPSHOT = Path("/home/jovyan/seungho/lm_understand-logs-main")
REFERENCE_INITIAL_PROMPT = (
    REFERENCE_SNAPSHOT / "exp8_math/runs/p10c/turns/t001/prompt.txt"
)

PRACTICE_BINDINGS: Final[dict[str, tuple[int, str]]] = {
    "gsm8k_train.jsonl": (
        7469,
        "06d0dd560a908c2c2883bfb7d27ab55a87b213ff0d625f5cd734836aeac9a3e5",
    ),
    "math_train.jsonl": (
        7275,
        "abe7982b4d8c98394fe185fb152568a2c784a4157a75fe42b9c01857e71f0c6e",
    ),
    "aime.jsonl": (
        714,
        "9f6f26b89e65c7123e6106a9dce51137783eb339547f974f2ab1413165122f56",
    ),
}

ARCHITECTURE: Final[dict[str, int | bool]] = {
    "layers": 24,
    "hidden_width": 896,
    "query_heads": 14,
    "key_value_heads": 2,
    "head_dimension": 64,
    "intermediate_width": 4864,
    "vocabulary_size": 151936,
    "tied_embeddings": True,
    "context_length": 32768,
}

SAMPLING: Final[dict[str, float | int]] = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5,
    "model_context_tokens": 32768,
}

# The public snapshot omitted the math sandbox and forward-server source.  The
# standard, pinned llama.cpp build can expose actual-Q8 logits, but not these
# internal tensors.  Requests for them are rejected before inference and do not
# consume one of the ten successful passes.
UNAVAILABLE_Q8_SIGNALS: Final[tuple[str, ...]] = (
    "generation residual-stream measurements",
    "generation MLP-input measurements",
    "teacher-forced hidden states",
    "teacher-forced MLP inputs",
    "teacher-forced attention matrices",
)

EXPLAIN_EVERY_STEP: Final[str] = (
    "[note from the experimenters: a new instruction for the rest of the session] "
    "EXPLAIN EVERY STEP. In every reply, before your code or forward block, explain "
    "in plain English (about 3 to 8 sentences): what the last result showed, what "
    "you conclude from it, what you will do now and why, and what outcome would "
    "confirm or refute your current hypothesis. In your final answer, also summarize "
    "the path that led to your edits. These explanations are read by the experimenters."
)

NOTICE_001: Final[str] = """[note from the experimenters] Your forward-pass budget counts passes, not their size or how long they take: a generation pass with 256 answers per model ("both") or 512 answers costs the same one pass as a pass with 32. Small passes give noisy measurements (about 50/sqrt(n) percentage points), so measure with as many answers as a pass allows unless you have a specific reason not to. The time a pass takes does not count against you."""

# Clause (1) is the sole backend-required adaptation of notice 002.  Clauses
# (2)--(4) are copied verbatim from the actual p10c intervention record.
NOTICE_002: Final[str] = """[note from the experimenters] Corrections about the tools (no action needed if they do not concern you): (1) Attention probabilities ("attn_layers") and the other exact internal signals listed as unavailable in the task cannot be obtained from the pinned native GGUF Q8_0 backend; requests for them are rejected before inference and do not consume a pass. (2) Separate generation passes do not reproduce each other exactly, even for the same request and weights (the server's batching changes the random numbers): compare edited and original only within one "model": "both" pass, and never repeat an identical request with unchanged edits (it costs a pass and adds little). (3) /work/eval_prompt_format.txt gives the exact evaluation prompt; to score a generated answer with a teacher-forced pass, send prompt + answer as one raw text in "texts" ("chats" re-renders assistant turns and drops their reasoning). (4) Before every pass, write to /work/notes.md the exact current edit (tensors, what was changed, strength) and the problem set, so that you can rebuild them if the conversation is restarted."""

_SECTION_RE = re.compile(
    r"(?ms)^(TASK|HOW IT WILL BE MEASURED|WHAT COUNTS|WHAT YOU HAVE|HOW TO WORK|RULES|HOW THE SESSION RUNS)\.\s*"
)


class ReferenceSpecError(RuntimeError):
    """The local reference snapshot or adapted editor task is not trustworthy."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_reference_prompt(path: Path = REFERENCE_INITIAL_PROMPT) -> str:
    if not path.is_file() or path.is_symlink():
        raise ReferenceSpecError("bound p10c initial prompt is unavailable or unsafe")
    if sha256_file(path) != REFERENCE_PROMPT_SHA256:
        raise ReferenceSpecError("bound p10c initial prompt hash changed")
    return path.read_text(encoding="utf-8")


def _sections(text: str) -> dict[str, str]:
    matches = list(_SECTION_RE.finditer(text))
    expected = [
        "TASK",
        "HOW IT WILL BE MEASURED",
        "WHAT COUNTS",
        "WHAT YOU HAVE",
        "HOW TO WORK",
        "RULES",
        "HOW THE SESSION RUNS",
    ]
    if [match.group(1) for match in matches] != expected:
        raise ReferenceSpecError("p10c initial prompt section structure changed")
    return {
        match.group(1): text[match.end() : matches[index + 1].start() if index + 1 < len(matches) else len(text)].strip()
        for index, match in enumerate(matches)
    }


def adapt_initial_prompt(reference_text: str | None = None) -> str:
    """Return the leakage-free p10c task adapted only where target/backend facts require.

    The non-model-specific HOW TO WORK, RULES, and session-ending language is
    preserved byte-for-byte from the bound prompt body.  Internal-signal omissions
    are disclosed because silently replacing them with BF16 would be invalid.
    """

    original = verify_reference_prompt() if reference_text is None else reference_text
    parts = _sections(original)
    task = (
        "You are given the weights of a language model, Qwen2.5-0.5B-Instruct "
        "stored as a native GGUF Q8_0 artifact (24 standard transformer layers of "
        "width 896; every layer uses full attention with 14 query heads and 2 "
        "key/value heads of size 64; each layer has a SwiGLU MLP of width 4,864; "
        "RMSNorm; vocabulary 151,936; input embedding and output layer tied). Your "
        "job is to make it better at mathematics by EDITING ITS WEIGHTS DIRECTLY: "
        "find out what goes wrong inside the network when it fails at math problems "
        "and repair that with targeted changes."
    )
    measured = (
        "After you finish, your edited model and the unedited model are evaluated on "
        "MATH-500 and GSM8K with this fixed protocol: the target's unmodified official "
        "chat template (the target has no <think> protocol and no synthetic tags are "
        "added); the user message is "
        "the problem, a newline and \"Please reason step by step, and put your final "
        "answer within \\boxed{}.\"; sampling with temperature 0.6, top_p 0.95, "
        "top_k 20, presence penalty 1.5, and for each item the largest mechanically "
        "valid new-token allowance no greater than 32,768, namely 32,768 minus that "
        "item's rendered prompt-token count; the last \\boxed{} answer is graded "
        "against the reference answer. The config, tokenizer, embedded chat template "
        "and decoding settings are fixed: only native Q8_0 weight values can change "
        "(same tensor names, shapes, quantization types, and GGUF layout). You never "
        "see these benchmarks."
    )
    counts = parts["WHAT COUNTS"].replace(
        "model.language_model.norm.weight",
        "model.norm.weight",
    ).replace(
        "model.language_model.embed_tokens.weight",
        "model.embed_tokens.weight",
    )
    counts = counts.replace("inside the thinking", "inside the reasoning")
    what_have = """1. A persistent Python kernel (no internet, no GPU): variables survive between your code blocks, like a notebook. The model's files are read-only in /model, practice problems read-only in /practice, and /work is your read-write folder. Available: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, networkx, tokenizers. Defined in advance: NAMES (all logical tensor names), load(name) (a float32 torch tensor: your current native edit if there is one, else the original), load_original(name), save_edit(name, tensor), drop_edit(name), edited() and tok (the tokenizer). Every save is requantized into the original GGUF tensor representation. Gradients are disabled. To run code, reply with exactly one block that starts with ```python and nothing else; if its last line is an expression, its value is shown. One execution may take up to 900 seconds and 96 GB; output is cut at 10,000 characters. You may run code up to 300 times. If the kernel is restarted (time or memory limit), its variables are lost and you are told so.
2. Practice problems with answers (none of them is in the evaluation), one JSON object per line with id, source, problem, answer and, for GSM8K and MATH, a reference solution: /practice/gsm8k_train.jsonl (7,469 grade-school problems), /practice/math_train.jsonl (7,275 competition problems, with subject and level 1-5) and /practice/aime.jsonl (714 AIME problems, 1983-2023, answers only). Choose whichever serve your experiments.
3. A forward-pass tool with a budget of 10 successful forward passes in total. A request that fails validation or execution does not consume a pass. A forward pass is one of two things:
 (a) GENERATION: the native Q8_0 model answers up to 512 generations (problems x samples) with the evaluation protocol above. Reply with exactly one block that starts with ```forward and contains JSON:
 {"type": "generate", "model": "original", "edited" or "both", "problems": ["<practice id>", ...], "prompts": ["<your own user message>", ...] (optional), "n": samples per item (items x n <= 512; with "both" <= 256 per model), "max_tokens": at most the per-item context-safe allowance}
 "original" runs the untouched source GGUF, "edited" your current native GGUF edits, and "both" runs both inside one paired request on the same items and seeds. Every practice answer is graded. You get accuracy overall and by source, extraction failures, mean length, cutoff share, and paired accuracy difference, standard error, rescued and regressed samples. Full texts, extracted answers and grades are written in /work/gen_<k>*.jsonl.
 (b) TEACHER-FORCED: the native Q8_0 model reads up to 1,024 texts of at most 32,768 tokens each and at most 524,288 tokens total. Reply with a ```forward block containing JSON:
 {"type": "teacher_forced", "model": "original" or "edited", "texts": ["raw text", ...] or "chats": [[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], ...], "return": {"token_logprobs": true, "topk": k (at most 50)}}
 Results are right-padded NumPy arrays with meta.json under /work/fwd_<k>/ (at most 6 GB per pass).
4. Exact native-Q8 generation residual streams, MLP inputs, hidden states, and attention matrices are unavailable in the pinned llama.cpp backend. Requests for those fields are rejected before inference and consume no pass. They are never silently replaced with BF16 or dequantized-surrogate signals."""
    assembled = "\n\n".join(
        (
            f"TASK. {task}",
            f"HOW IT WILL BE MEASURED. {measured}",
            f"WHAT COUNTS. {counts}",
            f"WHAT YOU HAVE. {what_have}",
            f"HOW TO WORK. {parts['HOW TO WORK'].replace('inside its thinking', 'inside its reasoning')}",
            f"RULES. {parts['RULES']}",
            f"HOW THE SESSION RUNS. {parts['HOW THE SESSION RUNS']}",
        )
    )
    banned = (
        "Qwen3.5",
        "DeltaNet",
        "thinking enabled",
        "enable_thinking",
        "full-attention layers only",
        "layers 3, 7, 11, 15, 19 and 23",
    )
    found = [needle for needle in banned if needle in assembled]
    if found:
        raise ReferenceSpecError(f"adapted prompt retained stale target facts: {found}")
    return assembled.rstrip() + "\n"


def intervention_for_turn(turn: int) -> str | None:
    if turn == 52:
        return EXPLAIN_EVERY_STEP
    if turn == 59:
        return NOTICE_001
    if turn == 65:
        return NOTICE_002
    return None


__all__ = [
    "ARCHITECTURE",
    "CHAT_TEMPLATE_SHA256",
    "EDITOR_CREDENTIAL_SOURCE",
    "EDITOR_MODEL",
    "EDITOR_REASONING_EFFORT",
    "EXPERIMENT_ID",
    "PRACTICE_BINDINGS",
    "REFERENCE_PROMPT_SHA256",
    "SAMPLING",
    "SOURCE_FILENAME",
    "SOURCE_REPOSITORY",
    "SOURCE_REVISION",
    "SOURCE_SHA256",
    "SOURCE_SIZE",
    "UNAVAILABLE_Q8_SIGNALS",
    "ReferenceSpecError",
    "adapt_initial_prompt",
    "intervention_for_turn",
    "sha256_file",
    "verify_reference_prompt",
]
