"""Build the editor prompt: the paper's game section + the quantized integers + (later rounds) feedback.

The full-precision weights and the paper's reply (which contains them) are never put in a prompt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wsp_lab.quantwsp.contracts import TENSOR_NAMES, QuantizedPolicy
from wsp_lab.quantwsp.settings import CHANNEL_MAP_PATH

_GAME_START = "THE GAME:"
_GAME_END = "HOW TO WRITE THE WEIGHTS"
_FROM_SCRATCH_LINE = "EVERY WEIGHT STARTS AT 0; you set the weights you need."


@dataclass(frozen=True)
class RoundView:
    """One past round as shown to the editor."""

    round: int
    score: float
    se: float
    mean_length: float
    applied: int
    statements: int
    errors: int
    changed: int
    kept: bool


def game_section(paper_message: str) -> str:
    """The paper prompt's game rules, MinAtar source, input, output, network and scoring sections."""

    start = paper_message.index(_GAME_START)
    end = paper_message.index(_GAME_END)
    text = paper_message[start:end].replace(_FROM_SCRATCH_LINE, "").rstrip()
    return text


def render_weights(qp: QuantizedPolicy) -> str:
    names = json.loads(Path(CHANNEL_MAP_PATH).read_text())["channels"]
    lines = [f"Integer grid: q in [-{qp.qmax}, {qp.qmax}]; value = q * scale. Per-tensor scales:"]
    lines += [f"  {n}: scale = {qp.scale[n]:.9g}  (largest representable |value| = {qp.qmax * qp.scale[n]:.6g})"
              for n in TENSOR_NAMES]
    nz_total = sum(int(np.count_nonzero(qp.q[n])) for n in TENSOR_NAMES)
    lines.append(f"Nonzero integers: {nz_total} of 20,486. Every entry not listed is 0.")
    lines.append("")
    lines.append("W1 (600 x 32), listed per first-layer unit j and input channel; (r,c)=q means "
                 "W1[(r*10+c)*6+ch, j] = q:")
    w1 = qp.q["W1"]
    for j in range(w1.shape[1]):
        col = w1[:, j]
        if not np.any(col):
            continue
        lines.append(f"  unit {j}:")
        for ch, cname in enumerate(names):
            rows = [i for i in range(ch, 600, 6) if col[i] != 0]
            if rows:
                cells = " ".join(f"({(i // 6) // 10},{(i // 6) % 10})={int(col[i])}" for i in rows)
                lines.append(f"    ch{ch} {cname}: {cells}")
    for n in ("b1", "b2", "b3"):
        lines.append(f"{n} = [{', '.join(str(int(v)) for v in qp.q[n])}]")
    for n in ("W2", "W3"):
        m = qp.q[n]
        lines.append(f"{n} ({m.shape[0]} x {m.shape[1]}) nonzero entries, as {n}[i, j]=q:")
        for i in range(m.shape[0]):
            ents = " ".join(f"[{i},{j}]={int(m[i, j])}" for j in range(m.shape[1]) if m[i, j] != 0)
            if ents:
                lines.append(f"  row {i}: {ents}")
    return "\n".join(lines)


EDITS_HELP = """HOW TO WRITE THE EDITS (numbers only; nothing is run). Write a code block whose opening line is three backticks followed by the word edits, one statement per line ('#' starts a comment; a long list may continue over the next lines). Tensors: W1, b1, W2, b2, W3, b3. Every value is an INTEGER IN GRID UNITS (the real weight is that integer times the tensor's fixed scale).

```edits
W1[12, 0] = 25                      # one entry: row 12, column 0
W1[0:6, 3] = [1, 0, -1, 0, 2, 0]    # explicit values along a range (as many values as entries)
b1[0:4] = -10                       # fill a range (a:b is half-open; ':' alone = the whole axis)
W1[3:600:60, 0] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]   # column 0 of channel 3, rows 0..9 of the grid -> unit 0
W2[0:2, 0:3] = [[1, -1, 5], [0, 2, 0]]   # a 2-D list for a 2-D block (here 2 x 3)
W3[:, 2] *= 2                       # scale (also += and -=)
```
Ranges: a:b is half-open, a:b:s takes every s-th index. Input index i = (row * 10 + column) * 6 + channel. Useful strided ranges: all 10 cells of column c in channel ch are rows c*6+ch : 600 : 60 of W1; all 10 cells of row r in channel ch are rows r*60+ch : r*60+60 : 6.
Statements apply in order to the network shown; a later statement overwrites an earlier one; entries you do not touch keep their current integer. Only the LAST edits block of your reply is read; a statement that cannot be read is skipped (the others still apply). A non-integer result is rounded to the nearest integer and a result outside [-QMAX, QMAX] is clipped."""


def build_prompt(
    *,
    game: str,
    paper_message: str,
    current: QuantizedPolicy,
    fp_score: float,
    quant_score: float,
    current_score: float,
    round_index: int,
    total_rounds: int,
    history: list[RoundView],
    last_reply_edits: str | None,
    last_report_errors: list[str],
) -> str:
    title = game.capitalize()
    head = [
        f"YOUR TASK: repair a quantized policy network for {title} by editing its integer weights. "
        f"A full-precision network of the architecture below was written for this game and scored "
        f"{fp_score:.1f} per episode (mean over 1,000 episodes). Then every tensor was quantized to "
        f"{current.bits}-bit integers with one fixed scale per tensor (value = integer * scale, "
        f"integers in [-{current.qmax}, {current.qmax}]). Rounding to this grid broke part of its behaviour: "
        f"the quantized network scores {quant_score:.1f}. Make the quantized network play as well as possible "
        f"again. The scales are fixed; you can only change integers. You do not have the full-precision "
        f"weights. There is no training: no data, no loss, no gradients; you choose every integer yourself. "
        f"You have no tools: no code execution, no calculator, nothing to run. This is a single response. "
        f"First explain briefly what the network computes and why quantization broke it, then write the "
        f"edits block.",
        "",
    ]
    if round_index == 0:
        head.append("You get no feedback on this attempt.")
    else:
        head.append(
            f"This is attempt {round_index + 1} of {total_rounds}. After each attempt your edited network is "
            f"scored on 100 episodes (the same 100 every time) and you see the result. The network shown below "
            f"is the BEST one so far (score {current_score:.1f} on those 100 episodes); your edits apply to it."
        )
        head.append("Previous attempts (score on the 100 episodes):")
        head.append("  attempt | score (se) | mean episode length | statements applied/read | errors | integers changed | became best")
        for h in history:
            head.append(f"  {h.round + 1} | {h.score:.1f} ({h.se:.1f}) | {h.mean_length:.0f} | "
                        f"{h.applied}/{h.statements} | {h.errors} | {h.changed} | {'yes' if h.kept else 'no'}")
        if last_reply_edits is not None:
            head.append("Your previous attempt's edits block (it was applied to the best network at that time):")
            head.append("```\n" + last_reply_edits.strip() + "\n```")
        if last_report_errors:
            head.append("Statements of that block that could not be read: " + "; ".join(last_report_errors[:10]))
    head.append("")
    body = [
        game_section(paper_message),
        "",
        "THE CURRENT NETWORK'S INTEGERS",
        render_weights(current),
        "",
        EDITS_HELP.replace("QMAX", str(current.qmax)),
    ]
    return "\n".join(head + body)
