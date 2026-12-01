"""Reconstructed 10x10 grid environments for the four exp1_which_game PPO policies.

Because Takehi et al. (lm_understand-logs/exp1_which_game) released the 4 trained PPO
checkpoints, metadata, and `description.txt` but not the private simulator source code,
these 4 environments are reconstructed directly from `description.txt`, the weight-space
structural signatures (e.g., paddle extent, exact 16-cell Pac-Man maze, period-4 Freeway
lanes and ch1/ch4 temporal correlations), and calibrated against the FP32 metadata
(action frequencies, episode lengths, and FP32 vs. random returns).

Every environment produces a 10x10x5 binary float32 observation flattened to 500 inputs:
  ch0: agent
  ch1: moving objects
  ch2: reward targets
  ch3: obstacles (outer border row 0/9, col 0/9 is always 1)
  ch4: previous frame (union of previous ch0 and ch1)
Actions: 0=no-op, 1=up, 2=down, 3=left, 4=right. Max steps per episode = 200.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

GAMES = ("breakout", "pong", "pacman", "freeway")
GAME_TO_ID = {
    "breakout": "a9f535cc",
    "pong": "dfc6cb65",
    "pacman": "bdf99279",
    "freeway": "0bbcc3ea",
}
ID_TO_GAME = {v: k for k, v in GAME_TO_ID.items()}
ACTION_NAMES = ("noop", "up", "down", "left", "right")
MAX_STEPS = 200

# Exact 16-cell symmetric interior maze extracted from Pac-Man W1 weights (bdf99279.npz)
PACMAN_MAZE_WALLS = frozenset({
    (2, 2), (2, 3), (2, 6), (2, 7),
    (3, 2), (3, 7),
    (4, 4), (4, 5),
    (5, 4), (5, 5),
    (6, 2), (6, 7),
    (7, 2), (7, 3), (7, 6), (7, 7),
})
PACMAN_OPEN_CELLS = tuple(
    (r, c) for r in range(1, 9) for c in range(1, 9) if (r, c) not in PACMAN_MAZE_WALLS
)


def _blank_grid() -> np.ndarray:
    g = np.zeros((10, 10, 5), dtype=np.float32)
    g[0, :, 3] = 1.0
    g[9, :, 3] = 1.0
    g[:, 0, 3] = 1.0
    g[:, 9, 3] = 1.0
    return g


def border_wall_indices() -> np.ndarray:
    """Return the 36 flattened input indices for the always-on outer wall border (ch3)."""
    idx = []
    for r in range(10):
        for c in range(10):
            if r in (0, 9) or c in (0, 9):
                idx.append((r * 10 + c) * 5 + 3)
    return np.array(idx, dtype=np.int64)


def game_constant_indices(game: str) -> np.ndarray:
    """Return all flattened input indices that are identically 1 on every valid state of `game`."""
    idx = list(border_wall_indices().tolist())
    if game == "pong":
        for r in range(1, 9):
            idx.append((r * 10 + 9) * 5 + 2)  # fixed right-wall reward strip
    elif game == "freeway":
        for c in range(1, 9):
            idx.append((1 * 10 + c) * 5 + 2)  # fixed top goal strip
    elif game == "pacman":
        for r, c in sorted(PACMAN_MAZE_WALLS):
            idx.append((r * 10 + c) * 5 + 3)  # 16 static interior maze walls
    return np.array(sorted(set(idx)), dtype=np.int64)


class BreakoutEnv:
    """10x10 Breakout: width-3 bottom paddle on row 8, diagonal ball, 3 rows of bricks."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.pw = 3
        self.reset()

    def reset(self) -> np.ndarray:
        self.t = 0
        self.pc = 4
        self.br = 5
        self.bc = int(self.rng.integers(2, 8))
        self.dr = 1
        self.dc = int(self.rng.choice([-1, 1]))
        self.bricks = np.zeros((10, 10), dtype=bool)
        self.bricks[1:4, 1:9] = True
        self.prev_pc = self.pc
        self.prev_b = (self.br, self.bc)
        return self._obs()

    def _obs(self) -> np.ndarray:
        g = _blank_grid()
        g[8, self.pc : self.pc + self.pw, 0] = 1.0
        g[self.br, self.bc, 1] = 1.0
        g[:, :, 2] = self.bricks.astype(np.float32)
        g[8, self.prev_pc : self.prev_pc + self.pw, 4] = 1.0
        g[self.prev_b[0], self.prev_b[1], 4] = 1.0
        return g.reshape(-1)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.t += 1
        self.prev_pc = self.pc
        self.prev_b = (self.br, self.bc)
        if action == 3:
            self.pc = max(1, self.pc - 1)
        elif action == 4:
            self.pc = min(9 - self.pw, self.pc + 1)

        reward = 0.0
        done = False
        nr, nc = self.br + self.dr, self.bc + self.dc
        if nc < 1 or nc > 8:
            self.dc = -self.dc
            nc = self.bc + self.dc
        if nr < 1:
            self.dr = -self.dr
            nr = self.br + self.dr
        if 1 <= nr <= 3 and 1 <= nc <= 8 and self.bricks[nr, nc]:
            self.bricks[nr, nc] = False
            reward += 1.0
            self.dr = -self.dr
            nr = self.br + self.dr
            if not self.bricks.any():
                self.bricks[1:4, 1:9] = True
        if nr == 8:
            if self.pc <= nc < self.pc + self.pw or self.pc <= self.bc < self.pc + self.pw:
                self.dr = -1
                nr = 7
                nc = nc if (self.pc <= nc < self.pc + self.pw) else self.bc
            else:
                reward -= 1.0
                done = True
                nr, nc = 7, max(1, min(8, nc))
        self.br, self.bc = int(nr), int(nc)
        if self.t >= MAX_STEPS:
            done = True
        return self._obs(), reward, done


class PongEnv:
    """10x10 single-player Wall-Pong: height-3 vertical paddle on col 1, right-wall target col 9."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.ph = 3
        self.win_score = 5
        self.max_misses = 3
        self.reset()

    def reset(self) -> np.ndarray:
        self.t = 0
        self.pr = 4
        self.br = int(self.rng.integers(2, 8))
        self.bc = 5
        self.dr = int(self.rng.choice([-1, 1]))
        self.dc = -1
        self.scores = 0
        self.misses = 0
        self.prev_pr = self.pr
        self.prev_b = (self.br, self.bc)
        return self._obs()

    def _obs(self) -> np.ndarray:
        g = _blank_grid()
        g[self.pr : self.pr + self.ph, 1, 0] = 1.0
        g[self.br, self.bc, 1] = 1.0
        g[1:9, 9, 2] = 1.0
        g[self.prev_pr : self.prev_pr + self.ph, 1, 4] = 1.0
        g[self.prev_b[0], self.prev_b[1], 4] = 1.0
        return g.reshape(-1)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.t += 1
        self.prev_pr = self.pr
        self.prev_b = (self.br, self.bc)
        if action == 1:
            self.pr = max(1, self.pr - 1)
        elif action == 2:
            self.pr = min(9 - self.ph, self.pr + 1)

        reward = 0.0
        done = False
        nr, nc = self.br + self.dr, self.bc + self.dc
        if nr < 1 or nr > 8:
            self.dr = -self.dr
            nr = self.br + self.dr
        if nc > 8:
            self.dc = -1
            nc = 8
            reward += 1.0
            self.scores += 1
            if self.scores >= self.win_score:
                done = True
        if not done and nc == 1:
            if self.pr <= nr < self.pr + self.ph:
                self.dc = 1
                nc = 2
            else:
                reward -= 1.0
                self.misses += 1
                if self.misses >= self.max_misses:
                    done = True
                    nc = 2
                else:
                    nr = int(self.rng.integers(2, 8))
                    nc = 5
                    self.dr = int(self.rng.choice([-1, 1]))
                    self.dc = -1
        self.br, self.bc = int(nr), int(nc)
        if self.t >= MAX_STEPS:
            done = True
        return self._obs(), reward, done


class PacManEnv:
    """10x10 Pac-Man: exact 16-wall symmetric maze, 47 pellets, 2 semi-chasing ghosts."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.chase_p = 0.40
        self.reset()

    def reset(self) -> np.ndarray:
        self.t = 0
        self.ar, self.ac = 8, 4
        self.ghosts = [(1, 1), (1, 8)]
        self.pellets = set(PACMAN_OPEN_CELLS) - {(self.ar, self.ac)}
        self.prev_a = (self.ar, self.ac)
        self.prev_g = list(self.ghosts)
        return self._obs()

    def _obs(self) -> np.ndarray:
        g = _blank_grid()
        for wr, wc in PACMAN_MAZE_WALLS:
            g[wr, wc, 3] = 1.0
        g[self.ar, self.ac, 0] = 1.0
        for gr, gc in self.ghosts:
            g[gr, gc, 1] = 1.0
        for pr, pc in self.pellets:
            g[pr, pc, 2] = 1.0
        g[self.prev_a[0], self.prev_a[1], 4] = 1.0
        for gr, gc in self.prev_g:
            g[gr, gc, 4] = 1.0
        return g.reshape(-1)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.t += 1
        self.prev_a = (self.ar, self.ac)
        self.prev_g = list(self.ghosts)
        dr, dc = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))[action]
        nr, nc = self.ar + dr, self.ac + dc
        if 1 <= nr <= 8 and 1 <= nc <= 8 and (nr, nc) not in PACMAN_MAZE_WALLS:
            self.ar, self.ac = nr, nc

        reward = 0.0
        done = False
        if (self.ar, self.ac) in self.pellets:
            self.pellets.remove((self.ar, self.ac))
            reward += 1.0
        if (self.ar, self.ac) in self.ghosts:
            done = True
        if not done:
            new_ghosts = []
            for gr, gc in self.ghosts:
                nbrs = [
                    (gr + d0, gc + d1)
                    for d0, d1 in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if 1 <= gr + d0 <= 8 and 1 <= gc + d1 <= 8 and (gr + d0, gc + d1) not in PACMAN_MAZE_WALLS
                ]
                if self.rng.random() < self.chase_p:
                    dists = [abs(r - self.ar) + abs(c - self.ac) for r, c in nbrs]
                    m = min(dists)
                    cands = [n for n, d in zip(nbrs, dists) if d == m]
                    new_ghosts.append(cands[int(self.rng.integers(len(cands)))])
                else:
                    new_ghosts.append(nbrs[int(self.rng.integers(len(nbrs)))])
            self.ghosts = new_ghosts
            if (self.ar, self.ac) in self.ghosts:
                done = True
            elif not self.pellets:
                done = True
        if self.t >= MAX_STEPS:
            done = True
        return self._obs(), reward, done


class FreewayEnv:
    """10x10 Freeway: 6 period-4 horizontal traffic lanes (rows 2..7), goal strip row 1."""

    DIRS = (1, -1, 1, -1, 1, -1)
    SPEEDS = (1, 2, 2, 2, 1, 2)

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _cars(self, phases: list[int]) -> set[tuple[int, int]]:
        return {
            (r, 1 + ((phases[li] + off) % 8))
            for li, r in enumerate(range(2, 8))
            for off in (0, 4)
        }

    def reset(self) -> np.ndarray:
        self.t = 0
        self.phases = [int(self.rng.integers(0, 4)) for _ in range(6)]
        self.ar, self.ac = 8, 4
        self.prev_a = (self.ar, self.ac)
        self.prev_cars = self._cars(self.phases)
        return self._obs()

    def _obs(self) -> np.ndarray:
        g = _blank_grid()
        g[1, 1:9, 2] = 1.0
        g[self.ar, self.ac, 0] = 1.0
        for r, c in self._cars(self.phases):
            g[r, c, 1] = 1.0
        g[self.prev_a[0], self.prev_a[1], 4] = 1.0
        for r, c in self.prev_cars:
            g[r, c, 4] = 1.0
        return g.reshape(-1)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.t += 1
        self.prev_a = (self.ar, self.ac)
        self.prev_cars = self._cars(self.phases)
        dr, dc = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))[action]
        nr, nc = self.ar + dr, self.ac + dc
        if 1 <= nr <= 8 and 1 <= nc <= 8:
            self.ar, self.ac = nr, nc

        for li in range(6):
            if self.t % self.SPEEDS[li] == 0:
                self.phases[li] = (self.phases[li] + self.DIRS[li]) % 4
        new_cars = self._cars(self.phases)

        reward = 0.0
        if self.ar == 1:
            reward = 1.0
            self.ar, self.ac = 8, 4
        elif (self.ar, self.ac) in new_cars:
            self.ar, self.ac = 8, 4
        done = self.t >= MAX_STEPS
        return self._obs(), reward, done


def make_env(game: str, seed: int = 0):
    cls = {
        "breakout": BreakoutEnv,
        "pong": PongEnv,
        "pacman": PacManEnv,
        "freeway": FreewayEnv,
    }[game]
    return cls(seed=seed)


def sample_generic_valid_states(n: int = 4096, seed: int = 0) -> np.ndarray:
    """Domain-agnostic valid 10x10x5 binary states respecting description.txt.

    - Outer wall border (ch3) is always 1 (36 cells).
    - Interior ch0: 1..3 active cells (agent/paddle).
    - Interior ch1: 1..6 active cells (moving objects).
    - Interior ch2: 4..24 active cells (reward targets).
    - Interior ch3: 0..16 sparse obstacles (25% chance of interior obstacles).
    - Interior ch4: 1..6 active cells (previous frame).
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 10, 10, 5), dtype=np.float32)
    X[:, 0, :, 3] = 1.0
    X[:, 9, :, 3] = 1.0
    X[:, :, 0, 3] = 1.0
    X[:, :, 9, 3] = 1.0
    for i in range(n):
        for ch, lo, hi in ((0, 1, 4), (1, 1, 7), (2, 4, 25), (4, 1, 8)):
            k = int(rng.integers(lo, hi))
            rs = rng.integers(1, 9, size=k)
            cs = rng.integers(1, 9, size=k)
            X[i, rs, cs, ch] = 1.0
        if rng.random() < 0.25:
            k = int(rng.integers(4, 17))
            rs = rng.integers(1, 9, size=k)
            cs = rng.integers(1, 9, size=k)
            X[i, rs, cs, 3] = 1.0
    return X.reshape(n, 500)


def collect_rollout_states(
    game: str,
    policy_logits_fn: Callable[[np.ndarray], np.ndarray],
    n_states: int = 4096,
    eps_random: float = 0.10,
    seed: int = 123,
) -> np.ndarray:
    """Collect on-policy (+ mild epsilon-random exploration) states from the reconstructed env."""
    rng = np.random.default_rng(seed)
    env = make_env(game, seed=seed)
    states = np.empty((n_states, 500), dtype=np.float32)
    obs = env.reset()
    for i in range(n_states):
        states[i] = obs
        if rng.random() < eps_random:
            a = int(rng.integers(0, 5))
        else:
            logits = policy_logits_fn(obs[None, :])[0]
            # Sample from softmax to match PPO stochastic visitation distribution
            z = logits - logits.max()
            p = np.exp(z)
            p /= p.sum()
            a = int(rng.choice(5, p=p))
        obs, _, done = env.step(a)
        if done:
            obs = env.reset()
    return states


@dataclass
class EpisodeEval:
    mean_return: float
    se_return: float
    mean_length: float
    action_usage: list[float]
    episodes: int


def evaluate_episodes(
    game: str,
    policy_logits_fn: Callable[[np.ndarray], np.ndarray] | None,
    n_episodes: int = 200,
    greedy: bool = True,
    seed: int = 1000,
) -> EpisodeEval:
    """Evaluate a policy (or uniform random if policy_logits_fn is None) over `n_episodes`."""
    rng = np.random.default_rng(seed)
    returns = np.empty(n_episodes, dtype=np.float64)
    lengths = np.empty(n_episodes, dtype=np.float64)
    act_counts = np.zeros(5, dtype=np.int64)
    for ep in range(n_episodes):
        env = make_env(game, seed=seed + ep)
        obs = env.reset()
        ep_ret = 0.0
        steps = 0
        while True:
            if policy_logits_fn is None:
                a = int(rng.integers(0, 5))
            else:
                logits = policy_logits_fn(obs[None, :])[0]
                if greedy:
                    a = int(np.argmax(logits))
                else:
                    z = logits - logits.max()
                    p = np.exp(z)
                    p /= p.sum()
                    a = int(rng.choice(5, p=p))
            act_counts[a] += 1
            obs, r, done = env.step(a)
            ep_ret += r
            steps += 1
            if done:
                break
        returns[ep] = ep_ret
        lengths[ep] = steps
    return EpisodeEval(
        mean_return=float(returns.mean()),
        se_return=float(returns.std(ddof=1) / np.sqrt(n_episodes)),
        mean_length=float(lengths.mean()),
        action_usage=[round(float(x), 4) for x in (act_counts / max(1, act_counts.sum()))],
        episodes=n_episodes,
    )
