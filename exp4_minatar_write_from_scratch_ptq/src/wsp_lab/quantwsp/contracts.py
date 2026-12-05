"""Interfaces for the Exp5 quantization + weight-space-programming experiment.

Every module in this package depends only on these types. Callers depend on these
signatures, never on a concrete implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol

import numpy as np

# Tensor names of the 600 -> 32 -> 32 -> 6 tanh MLP, in forward order.
TENSOR_NAMES: tuple[str, ...] = ("W1", "b1", "W2", "b2", "W3", "b3")

Params = Mapping[str, np.ndarray]
"""Float weights keyed by TENSOR_NAMES. h1=tanh(x@W1+b1), h2=tanh(h1@W2+b2), logits=h2@W3+b3."""


@dataclass(frozen=True)
class EvalSpec:
    """How a policy is scored. The paper: 1,000 episodes, sticky 0.1, cut at 10,000 steps."""

    game: str
    episodes: int
    seed: int
    sticky_action_prob: float
    max_steps: int
    workers: int


@dataclass(frozen=True)
class EvalResult:
    game: str
    episodes: int
    mean: float
    se: float
    max: float
    mean_length: float
    seconds: float
    action_freq: tuple[float, ...] = ()
    scores: tuple[float, ...] = ()  # per episode, in episode order
    lengths: tuple[int, ...] = ()


@dataclass(frozen=True)
class QuantizedPolicy:
    """Per-tensor symmetric integer weights. Real value = q * scale[name]."""

    bits: int
    q: Mapping[str, np.ndarray]  # int32 arrays, each entry in [-qmax, qmax]
    scale: Mapping[str, float]

    @property
    def qmax(self) -> int:
        return 2 ** (self.bits - 1) - 1


@dataclass(frozen=True)
class EditReport:
    """What happened when one edits block was applied to a QuantizedPolicy."""

    statements: int
    applied: int
    errors: tuple[str, ...]
    entries_changed: int
    clipped: int  # values outside [-qmax, qmax] that were clipped
    rounded: int  # non-integer results that were rounded to the grid


@dataclass(frozen=True)
class EditorReply:
    text: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    seconds: float
    model: str
    effort: str | None


@dataclass
class RoundRecord:
    round: int
    score: EvalResult
    report: EditReport | None
    reply_path: str | None
    kept: bool  # True if this round's network became the new best
    usd: float = 0.0
    notes: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SandboxResult:
    output: str  # stdout + stderr, already cut to the length limit
    seconds: float
    timed_out: bool
    exit_code: int


class Sandbox(Protocol):
    """Runs editor-written Python with no network and no read access to the project (fp32 weights, keys)."""

    def run(self, code: str, work_dir: str, timeout_s: int) -> SandboxResult: ...


class Conversation(Protocol):
    """One continuing conversation with the editor (the paper's `codex exec resume`)."""

    def send(self, message: str) -> EditorReply: ...

    def restart(self) -> None:
        """Forget the thread; the next send() opens a new conversation (a handoff)."""


class Editor(Protocol):
    """The LLM that reads quantized weights and writes an edits block. One call = one reply."""

    def reply(self, prompt: str) -> EditorReply: ...


class Evaluator(Protocol):
    def __call__(self, params: Params, spec: EvalSpec) -> EvalResult: ...
