"""The current network = integer tensors in <work>/state/<name>.npy plus <work>/state/grid.json.

This folder is the single source of truth: the editor's save() writes it, passes and checkpoints read it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wsp_lab.quantwsp.contracts import TENSOR_NAMES, QuantizedPolicy

SHAPES = {"W1": (600, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 6), "b3": (6,)}


def state_dir(work: Path) -> Path:
    return Path(work) / "state"


def original_dir(work: Path) -> Path:
    return Path(work) / "original"


def write_original(work: Path, qp: QuantizedPolicy) -> None:
    """The network as given. Re-written before every sandbox run so the editor cannot change it."""

    d = original_dir(work)
    d.mkdir(parents=True, exist_ok=True)
    for n in TENSOR_NAMES:
        np.save(d / f"{n}.npy", qp.q[n].astype(np.int32))


def write_state(work: Path, qp: QuantizedPolicy) -> None:
    d = state_dir(work)
    d.mkdir(parents=True, exist_ok=True)
    (d / "grid.json").write_text(json.dumps({"bits": qp.bits, "qmax": qp.qmax, "scale": dict(qp.scale)}))
    for n in TENSOR_NAMES:
        np.save(d / f"{n}.npy", qp.q[n].astype(np.int32))


def whole_tensor_multiples(original: QuantizedPolicy, edited: QuantizedPolicy) -> list[str]:
    """Names of tensors whose edit only multiplies the whole original tensor by a constant (refused, as in Exp8)."""

    bad = []
    for n in TENSOR_NAMES:
        o, a = original.q[n].astype(np.int64), edited.q[n].astype(np.int64)
        nz = o != 0
        if not nz.any() or np.array_equal(o, a) or np.any(a[~nz] != 0):
            continue
        r = a[nz] / o[nz]
        if np.allclose(r, r[0]):
            bad.append(n)
    return bad


def read_state(work: Path, grid: dict) -> QuantizedPolicy:
    """Read and validate. `grid` comes from the harness (never from the work folder) so it cannot be edited."""

    d = state_dir(work)
    q: dict[str, np.ndarray] = {}
    for n in TENSOR_NAMES:
        a = np.load(d / f"{n}.npy", allow_pickle=False)
        if a.shape != SHAPES[n]:
            raise ValueError(f"{n} has shape {a.shape}, expected {SHAPES[n]}")
        if not np.all(np.isfinite(a)) or not np.all(a == np.rint(a)):
            raise ValueError(f"{n} has non-integer entries")
        if np.abs(a).max(initial=0) > grid["qmax"]:
            raise ValueError(f"{n} has entries outside [-{grid['qmax']}, {grid['qmax']}]")
        q[n] = a.astype(np.int32)
    return QuantizedPolicy(bits=grid["bits"], q=q, scale=dict(grid["scale"]))
