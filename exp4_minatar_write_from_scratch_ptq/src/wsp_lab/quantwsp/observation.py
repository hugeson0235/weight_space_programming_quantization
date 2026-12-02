"""MinAtar state (10x10xC bool) -> the paper's 600-number input (10x10x6, index (r*10+c)*6+ch)."""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from wsp_lab.quantwsp.settings import CHANNEL_MAP_PATH


@lru_cache(maxsize=None)
def _channel_map() -> dict:
    return json.loads(CHANNEL_MAP_PATH.read_text())


def source_channel_lists(game: str, env_channels: dict[str, int]) -> list[list[int]]:
    """For each of the 6 paper channels, the MinAtar channel indices that feed it."""

    cmap = _channel_map()
    spec = cmap["games"][game]
    out: list[list[int]] = []
    for name in cmap["channels"]:
        missing = [s for s in spec[name] if s not in env_channels]
        if missing:
            raise KeyError(f"{game}: MinAtar has no channel(s) {missing}")
        out.append([env_channels[s] for s in spec[name]])
    return out


def build_observation(state: np.ndarray, sources: list[list[int]]) -> np.ndarray:
    """Return a float32 vector of length 600."""

    obs = np.zeros((10, 10, len(sources)), dtype=np.float32)
    for ch, idx in enumerate(sources):
        if idx:
            obs[:, :, ch] = state[:, :, idx].any(axis=2)
    return obs.reshape(-1)
