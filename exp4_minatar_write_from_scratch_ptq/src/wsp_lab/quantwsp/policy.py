"""Load, save and run the 600-32-32-6 tanh policy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wsp_lab.quantwsp.contracts import TENSOR_NAMES, Params

# Key names inside the released hand.npz files.
_NPZ_KEYS = {
    "W1": "actor/dense1/kernel",
    "b1": "actor/dense1/bias",
    "W2": "actor/dense2/kernel",
    "b2": "actor/dense2/bias",
    "W3": "actor/logits/kernel",
    "b3": "actor/logits/bias",
}


def load_policy(path: str | Path) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {name: z[_NPZ_KEYS[name]].astype(np.float32) for name in TENSOR_NAMES}


def save_policy(params: Params, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{_NPZ_KEYS[n]: np.asarray(params[n], dtype=np.float32) for n in TENSOR_NAMES})


def logits(params: Params, x: np.ndarray) -> np.ndarray:
    h1 = np.tanh(x @ params["W1"] + params["b1"])
    h2 = np.tanh(h1 @ params["W2"] + params["b2"])
    return h2 @ params["W3"] + params["b3"]


def sample_action(params: Params, x: np.ndarray, rng: np.random.Generator) -> int:
    z = logits(params, x).astype(np.float64)
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    return int(rng.choice(len(p), p=p))
