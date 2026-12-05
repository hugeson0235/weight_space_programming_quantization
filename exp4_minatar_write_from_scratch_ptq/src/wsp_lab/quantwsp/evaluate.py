"""Score a policy on official MinAtar 1.0.15, the paper's way.

Actions are sampled from softmax(logits); sticky actions are MinAtar's own wrapper; an episode
stops at terminal or after max_steps. Episodes are split across processes; episode i is seeded
with (spec.seed, i) so a result does not depend on the worker count.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wsp_lab.quantwsp.contracts import TENSOR_NAMES, EvalResult, EvalSpec, Params
from wsp_lab.quantwsp.observation import build_observation, source_channel_lists


def run_episode(params: Params, game: str, episode_seed: tuple[int, int], sticky: float, max_steps: int,
                trace: list | None = None) -> tuple[float, int, list[int]]:
    """Play one episode. Returns (score, steps, chosen-action counts). If `trace` is a list, one dict per step is appended."""
    from minatar import Environment  # imported here so worker processes import it themselves

    env = Environment(game, sticky_action_prob=sticky)
    ss = np.random.SeedSequence(list(episode_seed))
    env_seed, wrap_seed, pol_seed = ss.generate_state(3)
    env.env.random = np.random.RandomState(int(env_seed))
    env.random = np.random.RandomState(int(wrap_seed))
    rng = np.random.default_rng(int(pol_seed))
    env.reset()
    sources = source_channel_lists(game, env.env.channels)

    W1, b1, W2, b2, W3, b3 = (np.asarray(params[n], dtype=np.float64) for n in TENSOR_NAMES)
    total, steps = 0.0, 0
    counts = [0] * W3.shape[1]
    terminal = False
    while not terminal and steps < max_steps:
        x = build_observation(env.state(), sources)
        active = np.flatnonzero(x)
        h1 = np.tanh(W1[active].sum(axis=0) + b1)  # x is binary: x @ W1 == sum of active rows
        h2 = np.tanh(h1 @ W2 + b2)
        z = h2 @ W3 + b3
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        a = int(np.searchsorted(np.cumsum(p), rng.random() * p.sum(), side="right"))
        a = min(a, len(p) - 1)
        counts[a] += 1
        r, terminal = env.act(a)
        if trace is not None:
            trace.append({"t": steps, "active": active.tolist(), "probs": [round(float(v), 4) for v in p],
                          "action": a, "reward": float(r), "terminal": bool(terminal)})
        total += r
        steps += 1
    return total, steps, counts


def _chunk(args: tuple) -> list[tuple[int, tuple[float, int, list[int]]]]:
    params, game, seed, ids, sticky, max_steps = args
    return [(i, run_episode(params, game, (seed, i), sticky, max_steps)) for i in ids]


def evaluate(params: Params, spec: EvalSpec) -> EvalResult:
    t0 = time.time()
    plain = {n: np.asarray(params[n], dtype=np.float32) for n in TENSOR_NAMES}
    ids = list(range(spec.episodes))
    n = max(1, min(spec.workers, spec.episodes))
    chunks = [ids[k::n] for k in range(n)]
    jobs = [(plain, spec.game, spec.seed, c, spec.sticky_action_prob, spec.max_steps) for c in chunks]
    if n == 1:
        indexed = _chunk(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=n) as pool:
            indexed = [r for part in pool.map(_chunk, jobs) for r in part]
    results = [r for _, r in sorted(indexed, key=lambda t: t[0])]
    scores = np.array([r[0] for r in results], dtype=np.float64)
    lengths = np.array([r[1] for r in results], dtype=np.float64)
    counts = np.sum([r[2] for r in results], axis=0)
    freq = tuple(float(c) / float(counts.sum()) for c in counts) if counts.sum() else ()
    se = float(scores.std(ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else 0.0
    return EvalResult(
        game=spec.game,
        episodes=len(scores),
        mean=float(scores.mean()),
        se=se,
        max=float(scores.max()),
        mean_length=float(lengths.mean()),
        seconds=time.time() - t0,
        action_freq=freq,
        scores=tuple(float(v) for v in scores),
        lengths=tuple(int(v) for v in lengths),
    )
