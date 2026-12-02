"""Per-tensor symmetric post-training quantization of all six tensors (weights and biases).

scale = max|w| / qmax, q = clip(round(w / scale), -qmax, qmax). An all-zero tensor gets scale 1.
"""

from __future__ import annotations

import numpy as np

from wsp_lab.quantwsp.contracts import TENSOR_NAMES, Params, QuantizedPolicy


def quantize(params: Params, bits: int) -> QuantizedPolicy:
    if bits < 2:
        raise ValueError("bits must be >= 2 for symmetric quantization")
    qmax = 2 ** (bits - 1) - 1
    q: dict[str, np.ndarray] = {}
    scale: dict[str, float] = {}
    for n in TENSOR_NAMES:
        w = np.asarray(params[n], dtype=np.float64)
        m = float(np.abs(w).max())
        s = m / qmax if m > 0 else 1.0
        q[n] = np.clip(np.rint(w / s), -qmax, qmax).astype(np.int32)
        scale[n] = s
    return QuantizedPolicy(bits=bits, q=q, scale=scale)


def dequantize(qp: QuantizedPolicy) -> dict[str, np.ndarray]:
    return {n: (qp.q[n].astype(np.float64) * qp.scale[n]).astype(np.float32) for n in TENSOR_NAMES}


def on_grid(qp: QuantizedPolicy) -> bool:
    """True if every entry is an integer inside [-qmax, qmax] (the edit constraint)."""

    return all(
        np.issubdtype(qp.q[n].dtype, np.integer) and int(np.abs(qp.q[n]).max(initial=0)) <= qp.qmax
        for n in TENSOR_NAMES
    )


def save_quantized(qp: QuantizedPolicy, path) -> None:
    np.savez(path, bits=qp.bits, **{f"q_{n}": qp.q[n] for n in TENSOR_NAMES},
             **{f"scale_{n}": np.float64(qp.scale[n]) for n in TENSOR_NAMES})


def load_quantized(path) -> QuantizedPolicy:
    z = np.load(path)
    return QuantizedPolicy(
        bits=int(z["bits"]),
        q={n: z[f"q_{n}"].astype(np.int32) for n in TENSOR_NAMES},
        scale={n: float(z[f"scale_{n}"]) for n in TENSOR_NAMES},
    )
