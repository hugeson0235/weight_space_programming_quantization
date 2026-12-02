"""Exact exp2_diffusion 12x12 MLP DDPM (160 -> 64 -> 64 -> 144, ReLU, 23,824 params).

Matches `lm_understand-logs/exp2_diffusion/networks/description.txt` identically:
  - 12x12 grayscale pixels in [-1, 1] (144 dims) + 16 sinusoidal timestep features (t in 0..999)
  - f_k = 1 / 10000^(k / 8), k = 0..7; emb = [sin(t * f_0..7), cos(t * f_0..7)]
  - T = 1000, beta_t linear from 0.0001 to 0.02, abar_t = cumprod(1 - beta_t)
  - x0-prediction MLP: h1 = relu(x @ W1 + b1), h2 = relu(h1 @ W2 + b2), x0_hat = h2 @ W3 + b3
  - Generation: clip x0_hat to [-1, 1], standard DDPM posterior step from t = 999 down to t = 0.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

T_STEPS = 1000
BETA_START = 0.0001
BETA_END = 0.02
HIDDEN = 64
PIXELS = 144
TIME_DIM = 16
IN_DIM = PIXELS + TIME_DIM  # 160
TOTAL_PARAMS = IN_DIM * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN * PIXELS + PIXELS  # 23,824

BETAS = np.linspace(BETA_START, BETA_END, T_STEPS, dtype=np.float64)
ALPHAS = 1.0 - BETAS
ABAR = np.cumprod(ALPHAS)
SQRT_ABAR = np.sqrt(ABAR).astype(np.float32)
SQRT_ONE_MINUS_ABAR = np.sqrt(1.0 - ABAR).astype(np.float32)

# Precompute exact sinusoidal embeddings for all t in 0..999 (shape 1000 x 16)
FREQS = 1.0 / (10000.0 ** (np.arange(8, dtype=np.float64) / 8.0))
_ANGLES = np.arange(T_STEPS, dtype=np.float64)[:, None] * FREQS[None, :]
TIME_EMB_TABLE = np.concatenate([np.sin(_ANGLES), np.cos(_ANGLES)], axis=1).astype(np.float32)

# Precompute DDPM reverse posterior coefficients for t = 1..999
POST_COEF1 = np.zeros(T_STEPS, dtype=np.float32)
POST_COEF2 = np.zeros(T_STEPS, dtype=np.float32)
POST_STD = np.zeros(T_STEPS, dtype=np.float32)
for _t in range(1, T_STEPS):
    _ab_t = ABAR[_t]
    _ab_prev = ABAR[_t - 1]
    _b_t = BETAS[_t]
    _a_t = ALPHAS[_t]
    POST_COEF1[_t] = float((np.sqrt(_ab_prev) * _b_t) / (1.0 - _ab_t))
    POST_COEF2[_t] = float((np.sqrt(_a_t) * (1.0 - _ab_prev)) / (1.0 - _ab_t))
    POST_STD[_t] = float(np.sqrt(_b_t * (1.0 - _ab_prev) / (1.0 - _ab_t)))


def init_ddpm_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Kaiming uniform initialization matching PyTorch nn.Linear defaults."""
    rng = np.random.default_rng(seed)

    def linear(in_f: int, out_f: int) -> tuple[np.ndarray, np.ndarray]:
        bound = 1.0 / np.sqrt(in_f)
        W = rng.uniform(-bound, bound, size=(in_f, out_f)).astype(np.float32)
        b = rng.uniform(-bound, bound, size=(out_f,)).astype(np.float32)
        return W, b

    W1, b1 = linear(IN_DIM, HIDDEN)
    W2, b2 = linear(HIDDEN, HIDDEN)
    W3, b3 = linear(HIDDEN, PIXELS)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}


def forward_ddpm_with_hidden(
    weights: dict[str, np.ndarray], x_t: np.ndarray, t_idx: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward pass using exp2_diffusion weight layout W1:(160,64), W2:(64,64), W3:(64,144)."""
    emb = TIME_EMB_TABLE[t_idx]
    inp = np.concatenate([x_t.astype(np.float32, copy=False), emb], axis=1)
    z1 = inp @ weights["W1"] + weights["b1"]
    h1 = np.maximum(0.0, z1)
    z2 = h1 @ weights["W2"] + weights["b2"]
    h2 = np.maximum(0.0, z2)
    x0_hat = h2 @ weights["W3"] + weights["b3"]
    return z1, h1, z2, h2, x0_hat


def forward_ddpm(weights: dict[str, np.ndarray], x_t: np.ndarray, t_idx: np.ndarray) -> np.ndarray:
    return forward_ddpm_with_hidden(weights, x_t, t_idx)[4]


def train_ddpm(
    x_data: np.ndarray,
    steps: int = 40000,
    batch_size: int = 512,
    lr: float = 2e-3,
    lr_end: float = 2e-4,
    seed: int = 0,
    log_every: int = 5000,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Fast vectorized pure-NumPy Adam training for x0-prediction DDPM."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_data = x_data.shape[0]
    w = init_ddpm_weights(seed=seed)

    keys = ("W1", "b1", "W2", "b2", "W3", "b3")
    m = {k: np.zeros_like(w[k]) for k in keys}
    v = {k: np.zeros_like(w[k]) for k in keys}
    b1_adam, b2_adam, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)

    curve: list[dict[str, float]] = []
    inv_norm = np.float32(2.0 / (batch_size * PIXELS))
    inp = np.empty((batch_size, IN_DIM), dtype=np.float32)

    for step in range(1, steps + 1):
        idx = rng.integers(0, n_data, size=batch_size)
        x0 = x_data[idx]
        t_idx = rng.integers(0, T_STEPS, size=batch_size)
        noise = rng.standard_normal((batch_size, PIXELS)).astype(np.float32)
        x_t = SQRT_ABAR[t_idx, None] * x0 + SQRT_ONE_MINUS_ABAR[t_idx, None] * noise

        inp[:, :PIXELS] = x_t
        inp[:, PIXELS:] = TIME_EMB_TABLE[t_idx]

        # Forward
        z1 = inp @ w["W1"] + w["b1"]
        h1 = np.maximum(np.float32(0.0), z1)
        z2 = h1 @ w["W2"] + w["b2"]
        h2 = np.maximum(np.float32(0.0), z2)
        pred = h2 @ w["W3"] + w["b3"]

        diff = pred - x0
        dpred = diff * inv_norm

        # Backward
        gW3 = h2.T @ dpred
        gb3 = dpred.sum(axis=0)
        dh2 = dpred @ w["W3"].T
        dz2 = dh2 * (z2 > 0.0)
        gW2 = h1.T @ dz2
        gb2 = dz2.sum(axis=0)
        dh1 = dz2 @ w["W2"].T
        dz1 = dh1 * (z1 > 0.0)
        gW1 = inp.T @ dz1
        gb1 = dz1.sum(axis=0)

        # Cosine LR schedule
        frac = (step - 1) / max(1, steps - 1)
        cur_lr = np.float32(lr_end + 0.5 * (lr - lr_end) * (1.0 + np.cos(np.pi * frac)))
        bc1 = np.float32(1.0 - 0.9 ** step)
        bc2 = np.float32(1.0 - 0.999 ** step)
        step_size = cur_lr / bc1
        inv_sqrt_bc2 = np.float32(1.0 / np.sqrt(bc2))

        for k, g in zip(keys, (gW1, gb1, gW2, gb2, gW3, gb3)):
            mk = m[k]
            vk = v[k]
            mk *= b1_adam
            mk += (np.float32(1.0) - b1_adam) * g
            vk *= b2_adam
            vk += (np.float32(1.0) - b2_adam) * (g * g)
            w[k] -= step_size * mk / (np.sqrt(vk) * inv_sqrt_bc2 + eps)

        if step % 1000 == 0:
            loss = float(np.mean(diff * diff))
            curve.append({"step": step, "loss": round(loss, 6)})
            if log_every and step % log_every == 0:
                print(f"    step {step:5d}/{steps} | loss={loss:.5f} | lr={float(cur_lr):.5f} | {time.time() - t0:.1f}s", flush=True)

    meta = {
        "hidden": HIDDEN,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "lr_end": lr_end,
        "T": T_STEPS,
        "betas": [BETA_START, BETA_END],
        "params": TOTAL_PARAMS,
        "seed": seed,
        "train_s": round(time.time() - t0, 2),
        "final_loss": curve[-1]["loss"] if curve else None,
        "curve": curve,
    }
    return w, meta


def sample_ddpm_coupled(
    weights: dict[str, np.ndarray],
    n_samples: int = 500,
    seed: int = 42,
) -> np.ndarray:
    """Exact 1,000-step DDPM reverse sampling with deterministic coupled Gaussian noise stream.

    Calling this with the same `(n_samples, seed)` on FP32, RTN, and repaired checkpoints uses
    the EXACT same initial x_T and per-step noise z_t, enabling paired trajectory MSE/PSNR.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n_samples, PIXELS)).astype(np.float32)
    inp = np.empty((n_samples, IN_DIM), dtype=np.float32)
    W1, b1 = weights["W1"], weights["b1"]
    W2, b2 = weights["W2"], weights["b2"]
    W3, b3 = weights["W3"], weights["b3"]

    for t in range(T_STEPS - 1, -1, -1):
        inp[:, :PIXELS] = x
        inp[:, PIXELS:] = TIME_EMB_TABLE[t]
        h1 = np.maximum(np.float32(0.0), inp @ W1 + b1)
        h2 = np.maximum(np.float32(0.0), h1 @ W2 + b2)
        x0 = np.clip(h2 @ W3 + b3, np.float32(-1.0), np.float32(1.0))
        if t == 0:
            x = x0
        else:
            z = rng.standard_normal((n_samples, PIXELS)).astype(np.float32)
            x = POST_COEF1[t] * x0 + POST_COEF2[t] * x + POST_STD[t] * z
    return x
