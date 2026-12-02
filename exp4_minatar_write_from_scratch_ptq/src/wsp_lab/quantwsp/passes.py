"""Exp8-style forward passes over the MinAtar policy. One request = one pass (a failed request is not counted).

play: {"mode": "play", "which": "original"|"edited"|"both", "episodes": N}
      Practice episodes (seeds disjoint from the hidden scoring). "both" plays the original and the edited
      network on the SAME episodes (paired comparison). N <= MAX_PLAY_EPISODES (MAX_PLAY_EPISODES // 2 each for both).
read: {"mode": "read", "which": "original"|"edited"|"both", "inputs": [{"cells": {...}} | {"x": [600 0/1]}, ...]}
      Logits, probabilities and both hidden layers on up to MAX_READ_INPUTS inputs you choose.
Results: a short text summary; full data in <work>/pass_<k>/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from wsp_lab.quantwsp.contracts import EvalResult, EvalSpec, Params
from wsp_lab.quantwsp.evaluate import evaluate, run_episode

MAX_PLAY_EPISODES = 256
MAX_READ_INPUTS = 1024
TRACED_EPISODES = 4
TRACE_HEAD = 300
TRACE_TAIL = 100
PRACTICE_SEED_BASE = 1_000_000  # hidden scoring uses seed 0; practice pass k uses BASE + k
ACTION_NAMES = ("no-op", "left", "up", "right", "down", "fire")
CHANNEL_NAMES = ("player", "danger", "reward", "projectile", "trail", "gauge")
WHICH = ("original", "edited", "both")


class PassError(ValueError):
    """A malformed request. It is reported back and does not use a pass."""


def _grid_text(active: list[int]) -> list[str]:
    letters = "PDRJTG"  # player, danger, reward, projectile (J), trail, gauge
    cells = [["" for _ in range(10)] for _ in range(10)]
    for i in active:
        cell, ch = divmod(i, 6)
        r, c = divmod(cell, 10)
        cells[r][c] += letters[ch]
    return ["|".join(x or "." for x in row) for row in cells]


def _which(request: dict) -> list[str]:
    w = request.get("which", "edited")
    if w not in WHICH:
        raise PassError(f'"which" must be one of {", ".join(WHICH)}')
    return ["original", "edited"] if w == "both" else [w]


def _describe(name: str, res: EvalResult, max_steps: int) -> str:
    s = np.array(res.scores)
    freq = ", ".join(f"{a} {f:.1%}" for a, f in zip(ACTION_NAMES, res.action_freq))
    capped = int(np.sum(np.array(res.lengths) >= max_steps))
    return (f"  {name}: score mean {res.mean:.2f} (se {res.se:.2f}), median {np.median(s):.1f}, min {s.min():.0f}, "
            f"max {s.max():.0f}; length mean {res.mean_length:.0f} ({capped} at the {max_steps}-step limit); "
            f"actions {freq}")


def play_pass(nets: dict[str, Params], request: dict, game: str, k: int, work: Path, sticky: float,
              max_steps: int, workers: int) -> str:
    which = _which(request)
    n = request.get("episodes")
    cap = MAX_PLAY_EPISODES // len(which)
    if not isinstance(n, int) or not (1 <= n <= cap):
        raise PassError(f'play needs "episodes": N with 1 <= N <= {cap} for which={request.get("which", "edited")}')
    seed = PRACTICE_SEED_BASE + k
    out = Path(work) / f"pass_{k}"
    out.mkdir(parents=True, exist_ok=True)
    results = {w: evaluate(nets[w], EvalSpec(game, n, seed, sticky, max_steps, workers)) for w in which}
    lines = [f"play pass {k}: {n} practice episodes" + (" (the same episodes for both networks)" if len(which) == 2 else "")]
    lines += [_describe(w, results[w], max_steps) for w in which]
    if len(which) == 2:
        d = np.array(results["edited"].scores) - np.array(results["original"].scores)
        se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
        lines.append(f"  paired difference edited - original: {d.mean():+.2f} (se {se:.2f}); edited better in "
                     f"{int((d > 0).sum())}, worse in {int((d < 0).sum())}, equal in {int((d == 0).sum())} episodes")
    traced = which[-1]
    traces = []
    for i in range(min(TRACED_EPISODES, n)):
        steps: list = []
        run_episode(nets[traced], game, (seed, i), sticky, max_steps, trace=steps)
        kept = steps if len(steps) <= TRACE_HEAD + TRACE_TAIL else steps[:TRACE_HEAD] + steps[-TRACE_TAIL:]
        for s in kept:
            s["grid"] = _grid_text(s.pop("active"))
        traces.append({"episode": i, "score": results[traced].scores[i], "length": results[traced].lengths[i],
                       "steps_kept": kept})
    (out / "episodes.json").write_text(json.dumps({w: {"scores": r.scores, "lengths": r.lengths}
                                                  for w, r in results.items()}))
    (out / "traces.json").write_text(json.dumps({"network": traced, "episodes": traces}))
    (out / "README.txt").write_text(
        "episodes.json: per network, the score and length of every episode (episode i is the same game for both).\n"
        f"traces.json: the first {TRACED_EPISODES} episodes of the {traced} network; each step: t, grid (10 rows, "
        "cells '|'-separated; letters P player, D danger, R reward, J projectile, T trail, G gauge; '.' empty), "
        f"probs (6 actions), action, reward, terminal. Long episodes keep the first {TRACE_HEAD} and last {TRACE_TAIL} steps.\n")
    lines.append(f"Files in your working folder: pass_{k}/ (README.txt, episodes.json, traces.json).")
    return "\n".join(lines)


def _read_input(p: dict) -> np.ndarray:
    if not isinstance(p, dict):
        raise PassError('each input must be {"cells": {...}} or {"x": [...]}')
    if "x" in p:
        x = np.asarray(p["x"], dtype=np.float64)
        if x.shape != (600,) or not np.all((x == 0) | (x == 1)):
            raise PassError('"x" must be 600 numbers, each 0 or 1')
        return x
    cells = p.get("cells")
    if not isinstance(cells, dict):
        raise PassError('each input needs "cells" or "x"')
    x = np.zeros(600)
    for name, coords in cells.items():
        if name not in CHANNEL_NAMES:
            raise PassError(f"unknown channel {name!r}; channels: {', '.join(CHANNEL_NAMES)}")
        for rc in coords:
            r, c = int(rc[0]), int(rc[1])
            if not (0 <= r < 10 and 0 <= c < 10):
                raise PassError(f"cell {rc} outside the 10 x 10 grid")
            x[(r * 10 + c) * 6 + CHANNEL_NAMES.index(name)] = 1
    return x


def _forward(params: Params, X: np.ndarray) -> dict:
    W1, b1, W2, b2, W3, b3 = (np.asarray(params[n], dtype=np.float64) for n in ("W1", "b1", "W2", "b2", "W3", "b3"))
    h1 = np.tanh(X @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    z = h2 @ W3 + b3
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return {"logits": z, "probs": p, "h1": h1, "h2": h2}


def read_pass(nets: dict[str, Params], request: dict, k: int, work: Path) -> str:
    which = _which(request)
    items = request.get("inputs")
    if not isinstance(items, list) or not (1 <= len(items) <= MAX_READ_INPUTS):
        raise PassError(f'read needs "inputs": [...] with 1..{MAX_READ_INPUTS} entries')
    X = np.stack([_read_input(p) for p in items])
    out = Path(work) / f"pass_{k}"
    out.mkdir(parents=True, exist_ok=True)
    rec: dict = {"inputs": X.astype(int).tolist()}
    lines = [f"read pass {k}: {len(items)} inputs. Top 3 actions (probability):"]
    fw = {w: _forward(nets[w], X) for w in which}
    for w in which:
        rec[w] = {key: v.tolist() for key, v in fw[w].items()}
    for i in range(min(len(items), 40)):
        parts = []
        for w in which:
            p = fw[w]["probs"][i]
            parts.append(f"{w}: " + ", ".join(f"{ACTION_NAMES[a]} {p[a]:.3f}" for a in np.argsort(-p)[:3]))
        lines.append(f"  {i}: " + " | ".join(parts))
    if len(items) > 40:
        lines.append(f"  ... ({len(items) - 40} more in the file)")
    (out / "read.json").write_text(json.dumps(rec))
    lines.append(f"Inputs, logits, probabilities and hidden activations (h1, h2) per network in your working "
                 f"folder: pass_{k}/read.json.")
    return "\n".join(lines)
