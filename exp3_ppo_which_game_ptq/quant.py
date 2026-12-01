"""Actor MLP loader, symmetric per-output-channel int4 PTQ, fidelity metrics, and reference baselines.

Network architecture (identical across all 4 exp1_which_game PPO policies):
  h1 = tanh(x @ W1 + b1)      W1: (500, 32), b1: (32,)
  h2 = tanh(h1 @ W2 + b2)     W2: (32, 32),  b2: (32,)
  logits = h2 @ W3 + b3       W3: (32, 5),   b3: (5,)

Internally we store each layer in **output-unit-major** layout matching SmallCNN / standard Linear:
  W1: (32, 500), b1: (32,)
  W2: (32, 32),  b2: (32,)
  W3: (5, 32),   b3: (5,)
So row `u` of layer `L` holds all incoming weights to output unit `u`, with its own positive scale
`scale[u]`, float bias `bias[u]`, and integer codes `q[u]` in [-qmax, qmax] (for int4, qmax = 7).
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from envs import (
    GAME_TO_ID,
    GAMES,
    border_wall_indices,
    collect_rollout_states,
    evaluate_episodes,
    game_constant_indices,
    sample_generic_valid_states,
)

ROOT = Path(__file__).resolve().parent
NETWORKS_DIR = ROOT / "networks"
LAYERS = ("W1", "W2", "W3")
LAYER_SHAPES = {"W1": (32, 500), "W2": (32, 32), "W3": (5, 32)}
NPZ_KEY_MAP = {
    "W1": ("actor/dense1/kernel", "actor/dense1/bias"),
    "W2": ("actor/dense2/kernel", "actor/dense2/bias"),
    "W3": ("actor/logits/kernel", "actor/logits/bias"),
}


def qmax_for(bits: int) -> int:
    return (1 << (bits - 1)) - 1


def load_fp32(game_or_id: str) -> dict[str, dict[str, np.ndarray]]:
    """Load FP32 actor parameters in output-unit-major layout (out_dim, in_dim)."""
    nid = GAME_TO_ID.get(game_or_id, game_or_id)
    d = np.load(NETWORKS_DIR / f"{nid}.npz")
    layers: dict[str, dict[str, np.ndarray]] = {}
    for name, (k_key, b_key) in NPZ_KEY_MAP.items():
        # .npz stores (in_dim, out_dim); transpose to (out_dim, in_dim)
        W = d[k_key].T.astype(np.float32).copy()
        b = d[b_key].astype(np.float32).copy()
        assert W.shape == LAYER_SHAPES[name], f"{name}: {W.shape} != {LAYER_SHAPES[name]}"
        layers[name] = {"weight": W, "bias": b}
    return layers


def dequantize_layers(ql: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    """Convert quantized layer dict {q, scale, bias} to effective float32 {weight, bias}."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for name in LAYERS:
        q = ql[name]["q"].astype(np.float32)
        s = ql[name]["scale"].astype(np.float32)[:, None]
        out[name] = {"weight": q * s, "bias": ql[name]["bias"].astype(np.float32).copy()}
    return out


def forward_with_hidden(
    layers: dict[str, dict[str, np.ndarray]], x: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run MLP forward pass, returning (z1, h1, z2, h2, logits). Accepts float or quantized dicts."""
    fl = dequantize_layers(layers) if "q" in layers["W1"] else layers
    x32 = x.astype(np.float32, copy=False)
    z1 = x32 @ fl["W1"]["weight"].T + fl["W1"]["bias"]
    h1 = np.tanh(z1)
    z2 = h1 @ fl["W2"]["weight"].T + fl["W2"]["bias"]
    h2 = np.tanh(z2)
    logits = h2 @ fl["W3"]["weight"].T + fl["W3"]["bias"]
    return z1, h1, z2, h2, logits


def forward_logits(layers: dict[str, dict[str, np.ndarray]], x: np.ndarray) -> np.ndarray:
    return forward_with_hidden(layers, x)[4]


def rtn_quantize(fl: dict[str, dict[str, np.ndarray]], bits: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Standard per-output-channel symmetric round-to-nearest quantization."""
    qmax = qmax_for(bits)
    ql: dict[str, dict[str, np.ndarray]] = {}
    for name in LAYERS:
        W = fl[name]["weight"].astype(np.float64)
        b = fl[name]["bias"].astype(np.float32).copy()
        max_abs = np.max(np.abs(W), axis=1)
        scale = np.where(max_abs > 0.0, max_abs / qmax, 1.0)
        q = np.clip(np.rint(W / scale[:, None]), -qmax, qmax).astype(np.int8)
        ql[name] = {"q": q, "scale": scale.astype(np.float32), "bias": b}
    return ql


def fold_constant_inputs_into_b1(
    fl: dict[str, dict[str, np.ndarray]], const_indices: np.ndarray
) -> dict[str, dict[str, np.ndarray]]:
    """Exact algebraic folding: for inputs identically 1, add W1[:, idx].sum(1) to b1 and zero W1[:, idx]."""
    out = deepcopy(fl)
    W1 = out["W1"]["weight"].astype(np.float64)
    b1 = out["W1"]["bias"].astype(np.float64)
    b1 = b1 + W1[:, const_indices].sum(axis=1)
    W1[:, const_indices] = 0.0
    out["W1"]["weight"] = W1.astype(np.float32)
    out["W1"]["bias"] = b1.astype(np.float32)
    return out


def mse_scale_for_row(w: np.ndarray, qmax: int, weights: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Grid search optimal symmetric scale minimizing (weighted) L2 quantization error on one row."""
    w64 = w.astype(np.float64)
    max_abs = float(np.max(np.abs(w64)))
    if max_abs == 0.0:
        return 1.0, np.zeros_like(w64, dtype=np.int8)
    s_rtn = max_abs / qmax
    # Dense search over clipping ratios alpha in [0.25, 1.05]
    alphas = np.linspace(0.25, 1.05, 161)
    best_loss = float("inf")
    best_s = s_rtn
    best_q = np.clip(np.rint(w64 / s_rtn), -qmax, qmax).astype(np.int8)
    wt = None if weights is None else weights.astype(np.float64)
    for a in alphas:
        s = s_rtn * float(a)
        q = np.clip(np.rint(w64 / s), -qmax, qmax)
        diff2 = (q * s - w64) ** 2
        loss = float(diff2.sum()) if wt is None else float((diff2 * wt).sum())
        if loss < best_loss:
            best_loss = loss
            best_s = s
            best_q = q.astype(np.int8)
    return float(best_s), best_q


def baseline_wall_folded_rtn(fl: dict[str, dict[str, np.ndarray]], bits: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Data-free structural baseline: fold the 36 always-on outer wall border cells into b1, then RTN."""
    folded = fold_constant_inputs_into_b1(fl, border_wall_indices())
    return rtn_quantize(folded, bits=bits)


def baseline_all_const_folded_rtn(
    fl: dict[str, dict[str, np.ndarray]], game: str, bits: int = 4
) -> dict[str, dict[str, np.ndarray]]:
    """Game-aware constant folding (border + Pong col9 ch2 / Freeway row1 ch2 / Pac-Man 16 interior walls) + RTN."""
    folded = fold_constant_inputs_into_b1(fl, game_constant_indices(game))
    return rtn_quantize(folded, bits=bits)


def baseline_wall_folded_mse(fl: dict[str, dict[str, np.ndarray]], bits: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Data-free baseline: fold 36 border walls into b1 + per-row MSE-optimal clipped scale."""
    qmax = qmax_for(bits)
    folded = fold_constant_inputs_into_b1(fl, border_wall_indices())
    ql: dict[str, dict[str, np.ndarray]] = {}
    for name in LAYERS:
        W = folded[name]["weight"]
        b = folded[name]["bias"].copy()
        qs = np.zeros_like(W, dtype=np.int8)
        ss = np.zeros(W.shape[0], dtype=np.float32)
        for u in range(W.shape[0]):
            s, q = mse_scale_for_row(W[u], qmax)
            ss[u] = s
            qs[u] = q
        ql[name] = {"q": qs, "scale": ss, "bias": b}
    return ql


def _balance_row_rounding(w: np.ndarray, scale: float, qmax: int) -> np.ndarray:
    """SQuant-style exact row-sum rounding balancing: flip minimum-cost codes by +/-1 so sum(q*s - w) ~ 0."""
    w64 = w.astype(np.float64)
    u = w64 / scale
    q = np.clip(np.rint(u), -qmax, qmax).astype(np.int64)
    # Sum of errors in units of scale: err = sum(q - u)
    err = float(np.sum(q - u))
    k = int(np.rint(err))  # need to change sum(q) by -k
    if k == 0:
        return q.astype(np.int8)
    step = -1 if k > 0 else 1
    need = abs(k)
    # Cost of flipping q_i -> q_i + step is (q_i + step - u_i)^2 - (q_i - u_i)^2 = 1 + 2*step*(q_i - u_i)
    if step == -1:
        elig = np.where(q > -qmax)[0]
    else:
        elig = np.where(q < qmax)[0]
    costs = 1.0 + 2.0 * step * (q[elig] - u[elig])
    order = elig[np.argsort(costs)]
    for idx in order[:need]:
        q[idx] += step
    return q.astype(np.int8)


def baseline_wall_folded_squant(fl: dict[str, dict[str, np.ndarray]], bits: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Data-free strong baseline: wall-border fold + MSE clipped scales + SQuant row-sum balancing (W1/W2/W3)
    + per-channel residual error-sum check (keeps exact constant behavior on wall border)."""
    qmax = qmax_for(bits)
    folded = fold_constant_inputs_into_b1(fl, border_wall_indices())
    ql: dict[str, dict[str, np.ndarray]] = {}
    for name in LAYERS:
        W = folded[name]["weight"]
        b = folded[name]["bias"].copy()
        qs = np.zeros_like(W, dtype=np.int8)
        ss = np.zeros(W.shape[0], dtype=np.float32)
        for u in range(W.shape[0]):
            s, _ = mse_scale_for_row(W[u], qmax)
            ss[u] = s
            if name == "W1":
                # Keep border wall entries strictly 0; balance active interior entries per channel (ch0..ch4)
                w_row = W[u].copy()
                q_row = np.clip(np.rint(w_row / s), -qmax, qmax).astype(np.int8)
                border_set = set(border_wall_indices().tolist())
                for ch in range(5):
                    idxs = np.array([i for i in range(ch, 500, 5) if i not in border_set], dtype=np.int64)
                    q_row[idxs] = _balance_row_rounding(w_row[idxs], s, qmax)
                qs[u] = q_row
            else:
                qs[u] = _balance_row_rounding(W[u], s, qmax)
        ql[name] = {"q": qs, "scale": ss, "bias": b}
    return ql


def baseline_rollout_calibrated_oracle(
    fl: dict[str, dict[str, np.ndarray]],
    calib_states: np.ndarray,
    bits: int = 4,
    coord_passes: int = 3,
) -> dict[str, dict[str, np.ndarray]]:
    """Data-calibrated PTQ oracle using real rollout states (upper bound):

    1. Detects exact constant-1 and constant-0 inputs on `calib_states` (folds const-1 into b1, zeroes const-0).
    2. Layer-by-layer (W1 -> W2 -> W3), feeds the *quantized* previous-layer activations into the next layer
       (sequential error compensation like GPTQ/AdaRound!), finds optimal per-unit scale `s` minimizing
       pre-activation output MSE on `calib_states`, solves exact mean bias compensation, and runs
       coordinate-descent integer rounding (`q_j in [-7, 7]`) on the empirical Hessian `H = X^T X`.
    """
    qmax = qmax_for(bits)
    X0 = calib_states.astype(np.float64)
    # Detect constant inputs on calib_states
    col_min = X0.min(axis=0)
    col_max = X0.max(axis=0)
    const_one = np.where((col_min > 0.999) & (col_max > 0.999))[0]
    const_zero = np.where((col_min < 0.001) & (col_max < 0.001))[0]

    # Reference FP32 pre-activations
    z1_ref, h1_ref, z2_ref, h2_ref, z3_ref = forward_with_hidden(fl, calib_states)
    targets = {"W1": z1_ref.astype(np.float64), "W2": z2_ref.astype(np.float64), "W3": z3_ref.astype(np.float64)}

    ql: dict[str, dict[str, np.ndarray]] = {}
    X_in = X0

    for name in LAYERS:
        W_fp = fl[name]["weight"].astype(np.float64).copy()
        b_fp = fl[name]["bias"].astype(np.float64).copy()
        if name == "W1":
            # Exact algebraic fold of const-1 and pruning of const-0
            b_fp = b_fp + W_fp[:, const_one].sum(axis=1)
            W_fp[:, const_one] = 0.0
            W_fp[:, const_zero] = 0.0
            active_cols = np.where(col_max - col_min > 1e-6)[0]
        else:
            active_cols = np.arange(W_fp.shape[1])

        N = X_in.shape[0]
        X_mean = X_in.mean(axis=0)
        Xc = X_in - X_mean[None, :]
        # Empirical covariance / Hessian on centered inputs (bias handles the mean exactly!)
        H = (Xc.T @ Xc) / N
        diag_H = np.diag(H)
        Y_tgt = targets[name]  # (N, out_dim)
        Y_mean = Y_tgt.mean(axis=0)
        Yc = Y_tgt - Y_mean[None, :]
        # Cross-covariance C[u, j] = E[Yc[:, u] * Xc[:, j]]
        C = (Yc.T @ Xc) / N

        out_dim, in_dim = W_fp.shape
        qs = np.zeros((out_dim, in_dim), dtype=np.int8)
        ss = np.zeros(out_dim, dtype=np.float32)
        bs = np.zeros(out_dim, dtype=np.float32)

        for u in range(out_dim):
            # Target linear weights: start from W_fp[u] (exact for W1; close for W2/W3 under quantized inputs)
            # Also compute ridge-stabilized least squares target w_ls on quantized inputs for W2/W3
            if name == "W1":
                w_base = W_fp[u]
            else:
                w_base = np.linalg.solve(H + 1e-4 * np.eye(in_dim), C[u])
            max_abs = float(np.max(np.abs(w_base[active_cols]))) if len(active_cols) else 0.0
            if max_abs < 1e-9:
                ss[u] = 1.0
                bs[u] = float(Y_mean[u])
                continue
            s_rtn = max_abs / qmax
            # Search scale minimizing actual centered output MSE
            best_s = s_rtn
            best_loss = float("inf")
            best_q = np.zeros(in_dim, dtype=np.int64)
            # Vectorized grid over clipping ratios
            for alpha in np.linspace(0.30, 1.15, 35):
                s = s_rtn * float(alpha)
                q = np.zeros(in_dim, dtype=np.int64)
                q[active_cols] = np.clip(np.rint(w_base[active_cols] / s), -qmax, qmax).astype(np.int64)
                w_eff = q * s
                # Centered MSE = w_eff^T H w_eff - 2 C[u]^T w_eff + const
                loss = float(w_eff @ (H @ w_eff) - 2.0 * np.dot(C[u], w_eff))
                if loss < best_loss:
                    best_loss = loss
                    best_s = s
                    best_q = q

            # Coordinate descent on q[active_cols] + scale refit
            q = best_q.copy()
            s = best_s
            Hw = H @ (q * s)
            for _ in range(coord_passes):
                # Re-optimize scale closed-form given q: s* = (C[u]^T q) / (q^T H q)
                Hq = H @ q
                denom = float(np.dot(q, Hq))
                if denom > 1e-12:
                    s_opt = float(np.dot(C[u], q)) / denom
                    if s_opt > 1e-6:
                        s = s_opt
                        Hw = Hq * s
                # Coordinate updates on each active coordinate j (exact 1D quadratic minimization)
                for j in active_cols:
                    hjj = diag_H[j]
                    if hjj < 1e-12:
                        continue
                    old_q = q[j]
                    # Residual gradient w.r.t. w_j: g_j = Hw[j] - C[u, j]
                    # Optimal w_j = old_w - g_j / hjj
                    opt_w = old_q * s - (Hw[j] - C[u, j]) / hjj
                    new_q = int(np.clip(np.rint(opt_w / s), -qmax, qmax))
                    if new_q != old_q:
                        delta_w = (new_q - old_q) * s
                        q[j] = new_q
                        Hw += delta_w * H[:, j]
            # Final closed-form scale & exact mean bias compensation
            Hq = H @ q
            denom = float(np.dot(q, Hq))
            if denom > 1e-12:
                s_opt = float(np.dot(C[u], q)) / denom
                if s_opt > 1e-6:
                    s = s_opt
            w_eff = q * s
            b_opt = float(Y_mean[u] - np.dot(w_eff, X_mean))
            qs[u] = q.astype(np.int8)
            ss[u] = float(s)
            bs[u] = b_opt

        ql[name] = {"q": qs, "scale": ss, "bias": bs}
        # Propagate quantized activations to next layer
        z_q = X_in @ (qs.astype(np.float64) * ss.astype(np.float64)[:, None]).T + bs.astype(np.float64)[None, :]
        if name != "W3":
            X_in = np.tanh(z_q)

    return ql


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def snr_db(ref: np.ndarray, test: np.ndarray, center_last_axis: bool = False) -> float:
    r = ref.astype(np.float64)
    t = test.astype(np.float64)
    if center_last_axis:
        r = r - r.mean(axis=-1, keepdims=True)
        t = t - t.mean(axis=-1, keepdims=True)
    sig = float(np.mean(r ** 2))
    noise = float(np.mean((r - t) ** 2))
    if noise <= 1e-15:
        return 99.0
    return float(10.0 * np.log10(sig / noise))


def evaluate_fidelity(
    fp32_layers: dict[str, dict[str, np.ndarray]],
    cand_layers: dict[str, dict[str, np.ndarray]],
    states: np.ndarray,
) -> dict[str, float]:
    """Compute policy behavioral fidelity & layerwise SNR of `cand_layers` vs `fp32_layers`."""
    z1_f, h1_f, z2_f, h2_f, lg_f = forward_with_hidden(fp32_layers, states)
    z1_q, h1_q, z2_q, h2_q, lg_q = forward_with_hidden(cand_layers, states)

    p_f = softmax_np(lg_f)
    p_q = softmax_np(lg_q)
    eps = 1e-12
    kl_fq = float(np.mean(np.sum(p_f * (np.log(p_f + eps) - np.log(p_q + eps)), axis=-1)))
    tv = float(np.mean(0.5 * np.sum(np.abs(p_f - p_q), axis=-1)))
    greedy_agree = float(np.mean(np.argmax(lg_f, axis=-1) == np.argmax(lg_q, axis=-1)) * 100.0)
    # Expected probability assigned by quantized policy to the FP32 greedy action
    fp_best = np.argmax(lg_f, axis=-1)
    q_prob_on_fp_best = float(np.mean(p_q[np.arange(len(states)), fp_best]) * 100.0)

    return {
        "greedy_agree_pct": round(greedy_agree, 2),
        "kl_fp32_to_q": round(kl_fq, 4),
        "tv_dist": round(tv, 4),
        "q_prob_on_fp_best_pct": round(q_prob_on_fp_best, 2),
        "logit_snr_centered_db": round(snr_db(lg_f, lg_q, center_last_axis=True), 2),
        "logit_snr_raw_db": round(snr_db(lg_f, lg_q, center_last_axis=False), 2),
        "h1_snr_db": round(snr_db(h1_f, h1_q, center_last_axis=False), 2),
        "h2_snr_db": round(snr_db(h2_f, h2_q, center_last_axis=False), 2),
        "z1_snr_db": round(snr_db(z1_f, z1_q, center_last_axis=False), 2),
    }


def evaluate_all_metrics(
    game: str,
    fp32_layers: dict[str, dict[str, np.ndarray]],
    cand_layers: dict[str, dict[str, np.ndarray]],
    generic_states: np.ndarray,
    rollout_states: np.ndarray,
    n_episodes: int = 200,
    seed: int = 1000,
) -> dict[str, Any]:
    """Full evaluation bundle: generic fidelity + rollout-state fidelity + reconstructed episode returns."""
    fid_gen = evaluate_fidelity(fp32_layers, cand_layers, generic_states)
    fid_roll = evaluate_fidelity(fp32_layers, cand_layers, rollout_states)
    fn = lambda x: forward_logits(cand_layers, x)
    ep_greedy = evaluate_episodes(game, fn, n_episodes=n_episodes, greedy=True, seed=seed)
    ep_sample = evaluate_episodes(game, fn, n_episodes=n_episodes, greedy=False, seed=seed + 5000)
    return {
        "fidelity_rollout": fid_roll,
        "fidelity_generic": fid_gen,
        "episodes_greedy": {
            "mean_return": round(ep_greedy.mean_return, 3),
            "se_return": round(ep_greedy.se_return, 3),
            "mean_length": round(ep_greedy.mean_length, 2),
            "action_usage": ep_greedy.action_usage,
            "episodes": ep_greedy.episodes,
        },
        "episodes_sample": {
            "mean_return": round(ep_sample.mean_return, 3),
            "se_return": round(ep_sample.se_return, 3),
            "mean_length": round(ep_sample.mean_length, 2),
            "action_usage": ep_sample.action_usage,
            "episodes": ep_sample.episodes,
        },
    }


def validate_quantized_layers(ql: dict[str, dict[str, np.ndarray]], bits: int = 4) -> None:
    """Assert strict int4 contract: q integers in [-7, 7], positive finite scales, finite biases."""
    qmax = qmax_for(bits)
    for name in LAYERS:
        q = ql[name]["q"]
        s = ql[name]["scale"]
        b = ql[name]["bias"]
        assert q.shape == LAYER_SHAPES[name], f"{name} q shape {q.shape}"
        assert s.shape == (LAYER_SHAPES[name][0],), f"{name} scale shape {s.shape}"
        assert b.shape == (LAYER_SHAPES[name][0],), f"{name} bias shape {b.shape}"
        assert np.issubdtype(q.dtype, np.integer), f"{name} q not integer: {q.dtype}"
        assert int(q.min()) >= -qmax and int(q.max()) <= qmax, f"{name} q out of [-{qmax},{qmax}]"
        assert np.all(np.isfinite(s)) and np.all(s > 0), f"{name} invalid scales"
        assert np.all(np.isfinite(b)), f"{name} invalid biases"


def run_baselines(n_episodes: int = 200, n_states: int = 4096) -> dict[str, Any]:
    """Run all reference baselines across all 4 PPO policies and save to results/baselines.json."""
    generic_states = sample_generic_valid_states(n=n_states, seed=0)
    results: dict[str, Any] = {"config": {"bits": 4, "n_episodes": n_episodes, "n_states": n_states}, "games": {}}

    for game in GAMES:
        fl = load_fp32(game)
        # Disjoint calibration (seed=123) and held-out evaluation rollout states (seed=777)
        calib_states = collect_rollout_states(game, lambda x, f=fl: forward_logits(f, x), n_states=n_states, seed=123)
        eval_states = collect_rollout_states(game, lambda x, f=fl: forward_logits(f, x), n_states=n_states, seed=777)

        methods = {
            "fp32": fl,
            "rtn_int4": rtn_quantize(fl, bits=4),
            "wall_folded_rtn": baseline_wall_folded_rtn(fl, bits=4),
            "all_const_folded_rtn": baseline_all_const_folded_rtn(fl, game, bits=4),
            "wall_folded_mse": baseline_wall_folded_mse(fl, bits=4),
            "wall_folded_squant": baseline_wall_folded_squant(fl, bits=4),
            "rollout_calibrated_oracle": baseline_rollout_calibrated_oracle(fl, calib_states, bits=4),
        }
        game_res: dict[str, Any] = {"id": GAME_TO_ID[game], "methods": {}}
        rand_ep = evaluate_episodes(game, None, n_episodes=n_episodes, greedy=False, seed=1000)
        game_res["random_policy"] = {
            "mean_return": round(rand_ep.mean_return, 3),
            "se_return": round(rand_ep.se_return, 3),
            "mean_length": round(rand_ep.mean_length, 2),
        }
        for mname, mdict in methods.items():
            if mname != "fp32":
                validate_quantized_layers(mdict, bits=4)
            game_res["methods"][mname] = evaluate_all_metrics(
                game, fl, mdict, generic_states, eval_states, n_episodes=n_episodes, seed=1000
            )
        results["games"][game] = game_res
    return results


if __name__ == "__main__":
    import json

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_baselines(n_episodes=200, n_states=4096)
    (out_dir / "baselines.json").write_text(json.dumps(res, indent=2))

    # Print crisp summary table
    header = f"{'Game':9s} | {'Method':26s} | {'RollAgr%':8s} {'RollKL':7s} {'RollSNR':7s} | {'GenAgr%':7s} {'GenSNR':6s} | {'RetGrd':7s} {'RetSmp':7s}"
    print(header)
    print("-" * len(header))
    for g in GAMES:
        rp = res["games"][g]["random_policy"]["mean_return"]
        print(f"{g:9s} | {'(random policy)':26s} | {'--':>8s} {'--':>7s} {'--':>7s} | {'--':>7s} {'--':>6s} | {rp:7.2f} {rp:7.2f}")
        for mname, m in res["games"][g]["methods"].items():
            fr = m["fidelity_rollout"]
            fg = m["fidelity_generic"]
            eg = m["episodes_greedy"]["mean_return"]
            es = m["episodes_sample"]["mean_return"]
            print(
                f"{g:9s} | {mname:26s} | {fr['greedy_agree_pct']:7.2f}% {fr['kl_fp32_to_q']:7.3f} {fr['logit_snr_centered_db']:6.2f}dB"
                f" | {fg['greedy_agree_pct']:6.2f}% {fg['logit_snr_centered_db']:5.2f}dB"
                f" | {eg:7.2f} {es:7.2f}"
            )
        print("-" * len(header))
