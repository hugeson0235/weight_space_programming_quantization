"""Symmetric per-output-channel int4/int2 PTQ, baselines, and 3-axis DDPM evaluation.

Output-unit-major layer layout for quantization & LLM editing:
  W1: (64, 160), b1: (64,)     [cols 0..143 = 12x12 pixels, cols 144..159 = 16 timestep sin/cos]
  W2: (64, 64),  b2: (64,)
  W3: (144, 64), b3: (144,)    [rows 0..143 = 12x12 output clean pixels]
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from classifier import evaluate_generative_quality, load_clf
from data import load_mnist12
from ddpm import (
    PIXELS,
    SQRT_ABAR,
    SQRT_ONE_MINUS_ABAR,
    T_STEPS,
    TIME_EMB_TABLE,
    forward_ddpm_with_hidden,
    sample_ddpm_coupled,
)
from train_all import ALL_MODELS, MODEL_TO_ID, NETWORKS_DIR, ROOT

LAYERS = ("W1", "W2", "W3")
LAYER_SHAPES = {"W1": (64, 160), "W2": (64, 64), "W3": (144, 64)}


def qmax_for(bits: int) -> int:
    return (1 << (bits - 1)) - 1


def load_fp32_layers(model_name_or_id: str) -> dict[str, dict[str, np.ndarray]]:
    """Load FP32 DDPM checkpoint in output-unit-major layout {W1, W2, W3}."""
    nid = MODEL_TO_ID.get(model_name_or_id, model_name_or_id)
    d = np.load(NETWORKS_DIR / f"{nid}.npz")
    out: dict[str, dict[str, np.ndarray]] = {}
    for name in LAYERS:
        bname = "b" + name[1]
        W = d[name].T.astype(np.float32).copy()
        b = d[bname].astype(np.float32).copy()
        assert W.shape == LAYER_SHAPES[name], f"{name}: {W.shape} != {LAYER_SHAPES[name]}"
        out[name] = {"weight": W, "bias": b}
    return out


def to_ddpm_weights(layers: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Convert float or quantized output-unit-major layer dict to ddpm.py's (in, out) dict."""
    out: dict[str, np.ndarray] = {}
    for name in LAYERS:
        bname = "b" + name[1]
        if "q" in layers[name]:
            W = layers[name]["q"].astype(np.float32) * layers[name]["scale"].astype(np.float32)[:, None]
        else:
            W = layers[name]["weight"].astype(np.float32)
        out[name] = W.T.copy()
        out[bname] = layers[name]["bias"].astype(np.float32).copy()
    return out


def validate_quantized_layers(ql: dict[str, dict[str, np.ndarray]], bits: int) -> None:
    qmax = qmax_for(bits)
    for name in LAYERS:
        q = ql[name]["q"]
        s = ql[name]["scale"]
        b = ql[name]["bias"]
        assert q.shape == LAYER_SHAPES[name], f"{name} q shape {q.shape}"
        assert s.shape == (LAYER_SHAPES[name][0],), f"{name} scale shape {s.shape}"
        assert b.shape == (LAYER_SHAPES[name][0],), f"{name} bias shape {b.shape}"
        assert np.issubdtype(q.dtype, np.integer), f"{name} q not integer"
        assert int(q.min()) >= -qmax and int(q.max()) <= qmax, f"{name} q out of [-{qmax},{qmax}]"
        assert np.all(np.isfinite(s)) and np.all(s > 0.0), f"{name} invalid scales"
        assert np.all(np.isfinite(b)), f"{name} invalid biases"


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


def mse_scale_for_row(w: np.ndarray, qmax: int) -> tuple[float, np.ndarray]:
    """Grid search symmetric scale minimizing L2 weight quantization error on one output unit."""
    w64 = w.astype(np.float64)
    max_abs = float(np.max(np.abs(w64)))
    if max_abs < 1e-12:
        return 1.0, np.zeros_like(w64, dtype=np.int8)
    s_rtn = max_abs / qmax
    # Broad clipping sweep because W1 mixes small pixel weights with huge timestep weights (peak/rms up to 9.5)
    alphas = np.linspace(0.10, 1.05, 191)
    best_loss = float("inf")
    best_s = s_rtn
    best_q = np.clip(np.rint(w64 / s_rtn), -qmax, qmax).astype(np.int8)
    for a in alphas:
        s = s_rtn * float(a)
        q = np.clip(np.rint(w64 / s), -qmax, qmax)
        loss = float(np.sum((q * s - w64) ** 2))
        if loss < best_loss:
            best_loss = loss
            best_s = s
            best_q = q.astype(np.int8)
    return float(best_s), best_q


def baseline_mse_clipped(fl: dict[str, dict[str, np.ndarray]], bits: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Data-free baseline: per-output-unit MSE-optimal clipped symmetric scale."""
    qmax = qmax_for(bits)
    ql: dict[str, dict[str, np.ndarray]] = {}
    for name in LAYERS:
        W = fl[name]["weight"]
        b = fl[name]["bias"].copy()
        qs = np.zeros_like(W, dtype=np.int8)
        ss = np.zeros(W.shape[0], dtype=np.float32)
        for u in range(W.shape[0]):
            s, q = mse_scale_for_row(W[u], qmax)
            ss[u] = s
            qs[u] = q
        ql[name] = {"q": qs, "scale": ss, "bias": b}
    return ql


def _balance_row_rounding(w: np.ndarray, scale: float, qmax: int) -> np.ndarray:
    """SQuant-style exact sum-preserving rounding balancing: flip minimum-cost codes by +/-1."""
    w64 = w.astype(np.float64)
    u = w64 / scale
    q = np.clip(np.rint(u), -qmax, qmax).astype(np.int64)
    err = float(np.sum(q - u))
    k = int(np.rint(err))
    if k == 0:
        return q.astype(np.int8)
    step = -1 if k > 0 else 1
    need = abs(k)
    elig = np.where(q > -qmax)[0] if step == -1 else np.where(q < qmax)[0]
    costs = 1.0 + 2.0 * step * (q[elig] - u[elig])
    order = elig[np.argsort(costs)]
    for idx in order[:need]:
        q[idx] += step
    return q.astype(np.int8)


def baseline_squant_balanced(fl: dict[str, dict[str, np.ndarray]], bits: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Data-free strong baseline: MSE-optimal scale + SQuant exact sum balancing.

    In W1, balances the 144 pixel weights separately from the 16 timestep weights so background
    DC (pixels ~ -1) is preserved cleanly without mixing into sinusoidal time features.
    """
    qmax = qmax_for(bits)
    ql: dict[str, dict[str, np.ndarray]] = {}
    for name in LAYERS:
        W = fl[name]["weight"]
        b = fl[name]["bias"].copy()
        qs = np.zeros_like(W, dtype=np.int8)
        ss = np.zeros(W.shape[0], dtype=np.float32)
        for u in range(W.shape[0]):
            s, _ = mse_scale_for_row(W[u], qmax)
            ss[u] = s
            if name == "W1":
                q_row = np.empty(W.shape[1], dtype=np.int8)
                q_row[:PIXELS] = _balance_row_rounding(W[u, :PIXELS], s, qmax)
                q_row[PIXELS:] = _balance_row_rounding(W[u, PIXELS:], s, qmax)
                qs[u] = q_row
            else:
                qs[u] = _balance_row_rounding(W[u], s, qmax)
        ql[name] = {"q": qs, "scale": ss, "bias": b}
    return ql


def make_noisy_batch(
    x_clean: np.ndarray, n_pairs: int = 4096, seed: int = 123
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample deterministic (x_t, t_idx, x_0) pairs uniformly across all t in 0..999."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x_clean), size=n_pairs)
    x0 = x_clean[idx].astype(np.float32)
    t_idx = rng.integers(0, T_STEPS, size=n_pairs)
    eps = rng.standard_normal((n_pairs, PIXELS)).astype(np.float32)
    x_t = SQRT_ABAR[t_idx, None] * x0 + SQRT_ONE_MINUS_ABAR[t_idx, None] * eps
    return x_t, t_idx, x0


def baseline_calibrated_oracle(
    fl: dict[str, dict[str, np.ndarray]],
    x_calib_clean: np.ndarray,
    bits: int = 4,
    n_calib: int = 4096,
    coord_passes: int = 3,
    seed: int = 123,
) -> dict[str, dict[str, np.ndarray]]:
    """Data-calibrated PTQ oracle (upper bound using 4,096 real noisy (x_t, t) pairs).

    Sequential layer-by-layer (W1 -> W2 -> W3) Hessian-weighted scale search, exact mean bias
    compensation, and coordinate-descent integer rounding on the quantized upstream activations.
    """
    qmax = qmax_for(bits)
    x_t, t_idx, _ = make_noisy_batch(x_calib_clean, n_pairs=n_calib, seed=seed)
    w_fp = to_ddpm_weights(fl)
    z1_ref, _, z2_ref, _, z3_ref = forward_ddpm_with_hidden(w_fp, x_t, t_idx)
    targets = {"W1": z1_ref.astype(np.float64), "W2": z2_ref.astype(np.float64), "W3": z3_ref.astype(np.float64)}

    X_in = np.concatenate([x_t, TIME_EMB_TABLE[t_idx]], axis=1).astype(np.float64)
    ql: dict[str, dict[str, np.ndarray]] = {}

    for name in LAYERS:
        W_fp = fl[name]["weight"].astype(np.float64)
        out_dim, in_dim = W_fp.shape
        N = X_in.shape[0]
        X_mean = X_in.mean(axis=0)
        Xc = X_in - X_mean[None, :]
        H = (Xc.T @ Xc) / N
        diag_H = np.diag(H)

        Y_tgt = targets[name]
        Y_mean = Y_tgt.mean(axis=0)
        Yc = Y_tgt - Y_mean[None, :]
        C = (Yc.T @ Xc) / N

        qs = np.zeros((out_dim, in_dim), dtype=np.int8)
        ss = np.zeros(out_dim, dtype=np.float32)
        bs = np.zeros(out_dim, dtype=np.float32)

        for u in range(out_dim):
            if name == "W1":
                w_base = W_fp[u]
            else:
                w_base = np.linalg.solve(H + 1e-4 * np.eye(in_dim), C[u])
            max_abs = float(np.max(np.abs(w_base)))
            if max_abs < 1e-9:
                ss[u] = 1.0
                bs[u] = float(Y_mean[u])
                continue
            s_rtn = max_abs / qmax
            best_s = s_rtn
            best_loss = float("inf")
            best_q = np.zeros(in_dim, dtype=np.int64)
            for alpha in np.linspace(0.15, 1.15, 41):
                s = s_rtn * float(alpha)
                q = np.clip(np.rint(w_base / s), -qmax, qmax).astype(np.int64)
                w_eff = q * s
                loss = float(w_eff @ (H @ w_eff) - 2.0 * np.dot(C[u], w_eff))
                if loss < best_loss:
                    best_loss = loss
                    best_s = s
                    best_q = q

            q = best_q.copy()
            s = best_s
            Hw = H @ (q * s)
            for _ in range(coord_passes):
                Hq = H @ q
                denom = float(np.dot(q, Hq))
                if denom > 1e-12:
                    s_opt = float(np.dot(C[u], q)) / denom
                    if s_opt > 1e-6:
                        s = s_opt
                        Hw = Hq * s
                for j in range(in_dim):
                    hjj = diag_H[j]
                    if hjj < 1e-12:
                        continue
                    old_q = q[j]
                    opt_w = old_q * s - (Hw[j] - C[u, j]) / hjj
                    new_q = int(np.clip(np.rint(opt_w / s), -qmax, qmax))
                    if new_q != old_q:
                        q[j] = new_q
                        Hw += (new_q - old_q) * s * H[:, j]
            Hq = H @ q
            denom = float(np.dot(q, Hq))
            if denom > 1e-12:
                s_opt = float(np.dot(C[u], q)) / denom
                if s_opt > 1e-6:
                    s = s_opt
            w_eff = q * s
            bs[u] = float(Y_mean[u] - np.dot(w_eff, X_mean))
            qs[u] = q.astype(np.int8)
            ss[u] = float(s)

        ql[name] = {"q": qs, "scale": ss, "bias": bs}
        z_q = X_in @ (qs.astype(np.float64) * ss.astype(np.float64)[:, None]).T + bs.astype(np.float64)[None, :]
        if name != "W3":
            X_in = np.maximum(0.0, z_q)

    return ql


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    r = ref.astype(np.float64)
    t = test.astype(np.float64)
    sig = float(np.mean(r ** 2))
    noise = float(np.mean((r - t) ** 2))
    if noise <= 1e-15:
        return 99.0
    return float(10.0 * np.log10(sig / noise))


def evaluate_ddpm_all(
    model_name: str,
    fp32_layers: dict[str, dict[str, np.ndarray]],
    cand_layers: dict[str, dict[str, np.ndarray]],
    x_eval_clean: np.ndarray,
    clf: dict[str, np.ndarray],
    x_fp_samples: np.ndarray | None = None,
    n_step_pairs: int = 4096,
    n_samples: int = 500,
    seed_step: int = 777,
    seed_sample: int = 42,
) -> dict[str, Any]:
    """3-axis evaluation: (1) 1-step denoising SNR by t-bucket, (2) 1000-step coupled sample fidelity, (3) classifier/mini-FID."""
    target_digit = None if model_name == "all_digits" else int(model_name.split("_")[1])
    w_fp = to_ddpm_weights(fp32_layers)
    w_q = to_ddpm_weights(cand_layers)

    # Axis 1: 1-step x0_hat prediction fidelity stratified across timestep buckets
    x_t, t_idx, x0_true = make_noisy_batch(x_eval_clean, n_pairs=n_step_pairs, seed=seed_step)
    z1_f, h1_f, z2_f, h2_f, y_f = forward_ddpm_with_hidden(w_fp, x_t, t_idx)
    z1_q, h1_q, z2_q, h2_q, y_q = forward_ddpm_with_hidden(w_q, x_t, t_idx)

    mse_vs_fp = float(np.mean((y_q - y_f) ** 2))
    mse_vs_true = float(np.mean((y_q - x0_true) ** 2))
    fp_mse_vs_true = float(np.mean((y_f - x0_true) ** 2))

    buckets = {}
    for bname, lo, hi in (("low_t_0_299", 0, 300), ("mid_t_300_699", 300, 700), ("high_t_700_999", 700, 1000)):
        mask = (t_idx >= lo) & (t_idx < hi)
        buckets[bname] = {
            "mse_vs_fp32": round(float(np.mean((y_q[mask] - y_f[mask]) ** 2)), 6),
            "snr_vs_fp32_db": round(snr_db(y_f[mask], y_q[mask]), 2),
        }

    step1 = {
        "mse_vs_fp32": round(mse_vs_fp, 6),
        "snr_vs_fp32_db": round(snr_db(y_f, y_q), 2),
        "mse_vs_true_x0": round(mse_vs_true, 6),
        "fp32_mse_vs_true_x0": round(fp_mse_vs_true, 6),
        "z1_snr_db": round(snr_db(z1_f, z1_q), 2),
        "h1_snr_db": round(snr_db(h1_f, h1_q), 2),
        "h2_snr_db": round(snr_db(h2_f, h2_q), 2),
        "by_timestep": buckets,
    }

    # Axis 2: 1,000-step coupled-noise reverse DDPM sampling fidelity
    if x_fp_samples is None:
        x_fp_samples = sample_ddpm_coupled(w_fp, n_samples=n_samples, seed=seed_sample)
    x_q_samples = sample_ddpm_coupled(w_q, n_samples=n_samples, seed=seed_sample)
    coupled_mse = float(np.mean((x_q_samples - x_fp_samples) ** 2))
    # Pixel range is [-1, 1] -> peak-to-peak amplitude = 2.0, so PSNR = 10 * log10(4 / MSE)
    coupled_psnr = 99.0 if coupled_mse <= 1e-12 else float(10.0 * np.log10(4.0 / coupled_mse))
    dc_bias_err = float(x_q_samples.mean() - x_fp_samples.mean())

    coupled = {
        "n_samples": n_samples,
        "sample_mse_vs_fp32": round(coupled_mse, 5),
        "sample_psnr_vs_fp32_db": round(coupled_psnr, 2),
        "mean_pixel_fp32": round(float(x_fp_samples.mean()), 4),
        "mean_pixel_q": round(float(x_q_samples.mean()), 4),
        "dc_bias_shift": round(dc_bias_err, 4),
    }

    # Axis 3: Generative distribution quality via trained 12x12 MNIST classifier
    gen_qual = evaluate_generative_quality(clf, x_q_samples, x_eval_clean, target_digit=target_digit)

    return {
        "step1_denoising": step1,
        "coupled_1000step": coupled,
        "generative_quality": gen_qual,
    }


def run_baselines(models: tuple[str, ...] = ALL_MODELS, int2_models: tuple[str, ...] = ("all_digits", "digit_0", "digit_3")) -> dict[str, Any]:
    x_tr, y_tr, x_te, y_te = load_mnist12()
    clf = load_clf()
    out: dict[str, Any] = {"int4": {}, "int2": {}}

    for bits, target_models in ((4, models), (2, int2_models)):
        bkey = f"int{bits}"
        for name in target_models:
            fl = load_fp32_layers(name)
            if name == "all_digits":
                x_calib, x_eval, n_samp = x_tr, x_te, 1000
            else:
                d = int(name.split("_")[1])
                x_calib, x_eval, n_samp = x_tr[y_tr == d], x_te[y_te == d], 500

            x_fp_samp = sample_ddpm_coupled(to_ddpm_weights(fl), n_samples=n_samp, seed=42)
            methods = {
                "fp32": fl,
                "rtn": rtn_quantize(fl, bits=bits),
                "mse_clipped": baseline_mse_clipped(fl, bits=bits),
                "squant_balanced": baseline_squant_balanced(fl, bits=bits),
                "calibrated_oracle": baseline_calibrated_oracle(fl, x_calib, bits=bits),
            }
            m_res: dict[str, Any] = {"id": MODEL_TO_ID[name], "methods": {}}
            for mname, mdict in methods.items():
                if mname != "fp32":
                    validate_quantized_layers(mdict, bits=bits)
                m_res["methods"][mname] = evaluate_ddpm_all(
                    name, fl, mdict, x_eval, clf, x_fp_samples=x_fp_samp, n_samples=n_samp
                )
            out[bkey][name] = m_res
            # Print compact summary row per model
            r_rtn = m_res["methods"]["rtn"]
            r_sq = m_res["methods"]["squant_balanced"]
            r_or = m_res["methods"]["calibrated_oracle"]
            r_fp = m_res["methods"]["fp32"]
            if name == "all_digits":
                g_str = (
                    f"FID: FP={r_fp['generative_quality']['mini_fid']:.1f} "
                    f"RTN={r_rtn['generative_quality']['mini_fid']:.1f} "
                    f"SQ={r_sq['generative_quality']['mini_fid']:.1f} "
                    f"ORA={r_or['generative_quality']['mini_fid']:.1f}"
                )
            else:
                g_str = (
                    f"Acc%: FP={r_fp['generative_quality']['target_acc_pct']:.1f} "
                    f"RTN={r_rtn['generative_quality']['target_acc_pct']:.1f} "
                    f"SQ={r_sq['generative_quality']['target_acc_pct']:.1f} "
                    f"ORA={r_or['generative_quality']['target_acc_pct']:.1f} | "
                    f"FID RTN={r_rtn['generative_quality']['mini_fid']:.1f}->ORA={r_or['generative_quality']['mini_fid']:.1f}"
                )
            print(
                f"{bkey} {name:10s} | 1step SNR: RTN={r_rtn['step1_denoising']['snr_vs_fp32_db']:5.2f} "
                f"SQ={r_sq['step1_denoising']['snr_vs_fp32_db']:5.2f} "
                f"ORA={r_or['step1_denoising']['snr_vs_fp32_db']:5.2f} dB | "
                f"1000s MSE: RTN={r_rtn['coupled_1000step']['sample_mse_vs_fp32']:.3f} "
                f"SQ={r_sq['coupled_1000step']['sample_mse_vs_fp32']:.3f} "
                f"ORA={r_or['coupled_1000step']['sample_mse_vs_fp32']:.3f} | {g_str}",
                flush=True,
            )

    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "baselines.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_baselines()
