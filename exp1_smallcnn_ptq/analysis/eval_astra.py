#!/usr/bin/env python3
"""Comprehensive paper-style diagnostics and comparison plots for GPT-6.2 Astra vs. arXiv:2611.33031.

Computes:
  - Table 4 comparison (val/test accuracy, Δ vs RTN, FP32 agreement, changed weights, valid rows)
  - P1 & P2 diagnostics:
      * Component-wise ablations (Conv Q only, Conv Q + B, Conv Q + FC, FC only)
      * Exact edit overlap with exact kernel balancing (SQuant-K)
      * Per-layer kernel error sum mean |E_ker|, output-channel error sum mean |E_ch| (SQuant-C),
        and spatial gradient-moment error (horizontal/vertical [-1, 0, +1] dipole moments)
      * Cumulative layer-by-layer recovery curve (Fig 4)
      * Isolated & accumulated output SNR per layer (Fig 2)
      * First-order error decomposition (mean / diag / off-diag, Table 6)
  - P3 & P4 diagnostics (raw + fixed):
      * Row validity & fallback breakdown
      * % codes equal to exact round(w/s)
      * Exact re-rounding ablation at Astra's scales (separating scale vs. rounding gains)
      * Single-layer swap-into-RTN ablations & without-conv1 ablation
      * Scale-ratio medians/ranges & correlation with isolated outlier ratio (max|w| / 2nd_max|w|)
      * Per-layer mean |E_ker|, mean |E_ch|, and BN-predicted mean-shift cancellation test
  - Token usage, prompt-cache hit rate, reasoning token share, latency, and exact Letsur API cost
  - Five publication-quality comparison figures in figures/ (.png and .svg)

Output:
  results/astra_analysis.json
  figures/{table4_comparison,p2_recovery_and_snr,kernel_error_sums,p3_p4_diagnostics,p1_p2_ablation}.{png,svg}
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm")]
os.chdir(ROOT)

from eval_fp32_direct import build as build_rows, parse_rows  # noqa: E402
from eval_layerwise import chunk_blocks  # noqa: E402
from eval_llm import apply_edits, diff_stats, parse_edits  # noqa: E402
from evaluate import evaluate, get_data  # noqa: E402
from ptq_eval import load_layers  # noqa: E402
from quant import LAYERS, conv3x3, dequantize, fold_bn, load_npz, maxpool2, qmax_for, relu  # noqa: E402
from reference_methods import fc_row_balance, kernel_balance  # noqa: E402

CONVS = LAYERS[:4]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "svg.fonttype": "none",
    }
)


def squant_kc_quantize(fl: dict, q0: dict, bits: int = 4) -> dict:
    """Self-contained SQuant-K+C implementation matching llm/squant_ref.py without side effects."""
    qmax = qmax_for(bits)
    out = copy.deepcopy(q0)

    def flip(q: np.ndarray, u: np.ndarray, qmax_: int) -> None:
        e = q - u
        s = np.sign(e.sum(1, keepdims=True))
        cand = (e * s > 0) & (np.abs(q - s) <= qmax_)
        score = np.where(cand, np.abs(e), -np.inf)
        j = score.argmax(1)
        rows = np.where(np.isfinite(score[np.arange(len(q)), j]))[0]
        q[rows, j[rows]] -= s[rows, 0].astype(q.dtype)

    for n in LAYERS:
        w = fl[n]["weight"].astype(np.float64)
        sc = q0[n]["scale"].reshape((-1,) + (1,) * (w.ndim - 1)).astype(np.float64)
        u = w / sc
        q = np.clip(np.rint(u), -qmax, qmax).astype(np.int64)
        if w.ndim == 4:
            o, c = q.shape[:2]
            qk, uk = q.reshape(o * c, 9), u.reshape(o * c, 9)
            for _ in range(9):
                need = np.abs(np.rint((qk - uk).sum(1))) >= 1
                if not need.any():
                    break
                sub = qk[need]
                flip(sub, uk[need], qmax)
                qk[need] = sub
            qc, uc = qk.reshape(o, c, 9), uk.reshape(o, c, 9)
            for m in range(o):
                ks = (qc[m] - uc[m]).sum(1)
                tot = ks.sum()
                k = int(abs(np.rint(tot)))
                same = np.where(np.sign(ks) == np.sign(tot))[0]
                for idx in same[np.argsort(-np.abs(ks[same]))][:k]:
                    e = qc[m, idx] - uc[m, idx]
                    s = np.sign(tot)
                    cand = (e * s > 0) & (np.abs(qc[m, idx] - s) <= qmax)
                    if cand.any():
                        j = int(np.where(cand, np.abs(e), -np.inf).argmax())
                        qc[m, idx, j] -= int(s)
            out[n]["q"] = qc.reshape(q.shape).astype(np.int32)
        else:
            for _ in range(q.shape[1]):
                need = np.abs(np.rint((q - u).sum(1))) >= 1
                if not need.any():
                    break
                sub = q[need]
                flip(sub, u[need], qmax)
                q[need] = sub
            out[n]["q"] = q.astype(np.int32)
    return out


def forward_acts(L: dict, x: np.ndarray, bs: int = 500) -> dict[str, np.ndarray]:
    outs = {k: [] for k in LAYERS}
    for i in range(0, len(x), bs):
        h = x[i : i + bs]
        a1 = relu(conv3x3(h, L["conv1"]["weight"], L["conv1"]["bias"]))
        a2 = relu(conv3x3(a1, L["conv2"]["weight"], L["conv2"]["bias"]))
        a3 = relu(conv3x3(maxpool2(a2), L["conv3"]["weight"], L["conv3"]["bias"]))
        a4 = relu(conv3x3(maxpool2(a3), L["conv4"]["weight"], L["conv4"]["bias"]))
        lg = a4.mean((2, 3)) @ L["fc"]["weight"].T + L["fc"]["bias"]
        for k, v in zip(LAYERS, (a1, a2, a3, a4, lg)):
            outs[k].append(v)
    return {k: np.concatenate(v) for k, v in outs.items()}


def layer_inputs(acts: dict[str, np.ndarray], x: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "conv1": x,
        "conv2": acts["conv1"],
        "conv3": maxpool2(acts["conv2"]),
        "conv4": maxpool2(acts["conv3"]),
        "fc": acts["conv4"].mean((2, 3)),
    }


def apply_layer(name: str, w: np.ndarray, b: np.ndarray, inp: np.ndarray) -> np.ndarray:
    if name == "fc":
        return inp @ w.T + b
    return relu(conv3x3(inp, w, b))


def batched(f, x: np.ndarray, bs: int = 500) -> np.ndarray:
    return np.concatenate([f(x[i : i + bs]) for i in range(0, len(x), bs)])


def snr_db(y: np.ndarray, ref: np.ndarray) -> float:
    num = float((ref.astype(np.float64) ** 2).sum())
    den = max(float(((y - ref).astype(np.float64) ** 2).sum()), 1e-30)
    return float(10.0 * np.log10(num / den))


def layer_snr(L: dict, x_val: np.ndarray, acts_fp: dict, ins_fp: dict) -> dict[str, dict[str, float]]:
    acc = forward_acts(L, x_val)
    out = {}
    for n in LAYERS:
        iso = batched(lambda a: apply_layer(n, L[n]["weight"], L[n]["bias"], a), ins_fp[n])
        out[n] = {"accum": round(snr_db(acc[n], acts_fp[n]), 2), "iso": round(snr_db(iso, acts_fp[n]), 2)}
    return out


def u_of(fl: dict, q: dict, n: str) -> np.ndarray:
    w = fl[n]["weight"].astype(np.float64)
    s = q[n]["scale"].reshape((-1,) + (1,) * (w.ndim - 1)).astype(np.float64)
    return w / s


def kernel_sums(fl: dict, q: dict, n: str) -> np.ndarray:
    e = q[n]["q"].astype(np.float64) - u_of(fl, q, n)
    return e.reshape(e.shape[0], -1).sum(1) if n == "fc" else e.reshape(e.shape[0] * e.shape[1], -1).sum(1)


def kernel_sum_stats(fl: dict, q: dict, q0: dict) -> dict[str, dict[str, Any]]:
    gx = np.array([[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])
    gy = gx.T
    out = {}
    for n in LAYERS:
        e = q[n]["q"].astype(np.float64) - u_of(fl, q, n)
        ks = kernel_sums(fl, q, n)
        entry: dict[str, Any] = {
            "mean_abs": round(float(np.abs(ks).mean()), 4),
            "sd": round(float(ks.std()), 4),
            "frac_gt_half": round(float((np.abs(ks) > 0.5).mean()), 4),
            "n_gt_half": int((np.abs(ks) > 0.5).sum()),
            "n_total": int(ks.size),
            "codes_changed": int((q[n]["q"] != q0[n]["q"]).sum()),
        }
        if n != "fc":
            c_sum = e.sum((1, 2, 3))
            mx = float(np.abs((e * gx).sum((2, 3))).mean())
            my = float(np.abs((e * gy).sum((2, 3))).mean())
            entry["channel_mean_abs"] = round(float(np.abs(c_sum).mean()), 4)
            entry["grad_moment_mean"] = round((mx + my) / 2.0, 4)
        out[n] = entry
    return out


def kb_overlap(q_llm: dict, q_kb: dict, q0: dict) -> dict[str, Any]:
    per_layer = {}
    tot_llm = tot_pos = tot_exact = tot_kb = 0
    max_step = 0
    for n in LAYERS:
        ch_llm = q_llm[n]["q"] != q0[n]["q"]
        ch_kb = q_kb[n]["q"] != q0[n]["q"]
        pos_match = int((ch_llm & ch_kb).sum())
        exact_match = int((ch_llm & ch_kb & (q_llm[n]["q"] == q_kb[n]["q"])).sum())
        n_llm = int(ch_llm.sum())
        n_kb = int(ch_kb.sum())
        step_m = int(np.abs(q_llm[n]["q"] - q0[n]["q"]).max()) if n_llm > 0 else 0
        max_step = max(max_step, step_m)
        per_layer[n] = {
            "llm_edits": n_llm,
            "kb_edits": n_kb,
            "pos_match": pos_match,
            "exact_match": exact_match,
            "exact_match_rate": round(exact_match / n_llm, 4) if n_llm else None,
            "kb_recall": round(exact_match / n_kb, 4) if n_kb else None,
            "max_code_delta": step_m,
        }
        tot_llm += n_llm
        tot_kb += n_kb
        tot_pos += pos_match
        tot_exact += exact_match
    return {
        "total_llm_edits": tot_llm,
        "total_kb_edits": tot_kb,
        "total_pos_match": tot_pos,
        "total_exact_match": tot_exact,
        "exact_match_rate": round(tot_exact / tot_llm, 4) if tot_llm else None,
        "max_code_delta": max_step,
        "per_layer": per_layer,
    }


def patches(a: np.ndarray, n: str, maxn: int = 500) -> np.ndarray:
    a = a[:maxn]
    if n == "fc":
        return a.astype(np.float64)
    xp = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)))
    N, C, H, W = a.shape
    cols = np.stack([xp[:, :, i : i + H, j : j + W] for i in range(3) for j in range(3)], axis=2)
    return cols.transpose(0, 3, 4, 1, 2).reshape(-1, C * 9).astype(np.float64)


def error_decomposition(fl: dict, Lq: dict, ins_fp: dict, patch_cache: dict) -> dict[str, Any]:
    out = {}
    for n in LAYERS:
        if n not in patch_cache:
            P = patches(ins_fp[n], n)
            patch_cache[n] = (P.mean(0), np.cov(P.T))
        m, S = patch_cache[n]
        dw = (Lq[n]["weight"].astype(np.float64) - fl[n]["weight"].astype(np.float64)).reshape(
            fl[n]["weight"].shape[0], -1
        )
        wf = fl[n]["weight"].astype(np.float64).reshape(dw.shape[0], -1)
        db = Lq[n]["bias"].astype(np.float64) - fl[n]["bias"].astype(np.float64)
        var = np.einsum("oi,ij,oj->o", wf, S, wf)
        diag = (dw ** 2 * np.diag(S)).sum(1)
        full = np.einsum("oi,ij,oj->o", dw, S, dw)
        mean = (dw @ m + db) ** 2
        out[n] = {
            "mean": round(float((mean / var).mean()), 5),
            "diag": round(float((diag / var).mean()), 5),
            "off": round(float(((full - diag) / var).mean()), 5),
            "total": round(float(((mean + full) / var).mean()), 5),
        }
    out["avg_all"] = {
        k: round(float(np.mean([out[n][k] for n in LAYERS])), 5) for k in ("mean", "diag", "off", "total")
    }
    out["avg_conv"] = {
        k: round(float(np.mean([out[n][k] for n in CONVS])), 5) for k in ("mean", "diag", "off", "total")
    }
    return out


def bn_mean_shift_stats(fl: dict, sd: dict, q: dict, mu_val: dict[str, np.ndarray]) -> dict[str, Any]:
    bn_mu = {}
    for i, n in ((1, "conv2"), (4, "fc")):
        g = np.abs(sd[f"bn{i}.weight"].astype(np.float64))
        b = sd[f"bn{i}.bias"].astype(np.float64)
        t = b / g
        Phi = 0.5 * (1.0 + np.vectorize(math.erf)(t / math.sqrt(2.0)))
        phi = np.exp(-(t ** 2) / 2.0) / math.sqrt(2.0 * math.pi)
        bn_mu[n] = b * Phi + g * phi

    Lq = dequantize(q)
    out = {}
    for n in LAYERS[1:]:
        dw = Lq[n]["weight"].astype(np.float64) - fl[n]["weight"].astype(np.float64)
        dw_sum = dw.sum((2, 3)) if dw.ndim == 4 else dw
        shift_val = dw_sum @ mu_val[n]
        entry: dict[str, Any] = {
            "rms_mean_shift_val": round(float(np.sqrt((shift_val ** 2).mean())), 5),
            "mean_abs_shift_val": round(float(np.abs(shift_val).mean()), 5),
        }
        if n in bn_mu:
            shift_bn = dw_sum @ bn_mu[n]
            entry["rms_mean_shift_bn"] = round(float(np.sqrt((shift_bn ** 2).mean())), 5)
            entry["mean_abs_shift_bn"] = round(float(np.abs(shift_bn).mean()), 5)
        out[n] = entry
    return out


def ablate_edit_protocol(
    proto: str, q0: dict, q_full: dict, val_idx: np.ndarray, ref: np.ndarray, r_full: dict
) -> dict[str, Any]:
    def ev(qx: dict) -> dict[str, float]:
        r, _ = evaluate(dequantize(qx), val_idx, ref)
        return {"val": r["val"], "test": r["test"], "agree_fp32": r["agree_fp32"]}

    q_conv_q = copy.deepcopy(q0)
    for n in CONVS:
        q_conv_q[n]["q"] = q_full[n]["q"].copy()

    q_conv_qb = copy.deepcopy(q_conv_q)
    for n in CONVS:
        q_conv_qb[n]["bias"] = q_full[n]["bias"].copy()

    q_conv_q_fc = copy.deepcopy(q_conv_q)
    q_conv_q_fc["fc"] = copy.deepcopy(q_full["fc"])
    if proto == "p1":
        q_conv_q_fc["conv4"]["scale"] = q_full["conv4"]["scale"].copy()
        q_conv_q_fc["conv4"]["bias"] = q_full["conv4"]["bias"].copy()

    q_fc_only = copy.deepcopy(q0)
    q_fc_only["fc"] = copy.deepcopy(q_full["fc"])
    if proto == "p1":
        q_fc_only["conv4"]["scale"] = q_full["conv4"]["scale"].copy()
        q_fc_only["conv4"]["bias"] = q_full["conv4"]["bias"].copy()

    fc_sr = q_full["fc"]["scale"].astype(np.float64) / q0["fc"]["scale"].astype(np.float64)
    return {
        "full": {"val": r_full["val"], "test": r_full["test"], "agree_fp32": r_full["agree_fp32"]},
        "conv_q_only": ev(q_conv_q),
        "conv_q_plus_bias": ev(q_conv_qb),
        "conv_q_plus_fc": ev(q_conv_q_fc),
        "fc_only_on_rtn_conv": ev(q_fc_only),
        "fc_scale_ratio": {
            "min": round(float(fc_sr.min()), 4),
            "median": round(float(np.median(fc_sr)), 4),
            "max": round(float(fc_sr.max()), 4),
        },
    }


def diagnose_direct_quant(
    fl: dict,
    q0: dict,
    q: dict,
    val_idx: np.ndarray,
    ref: np.ndarray,
    sd: dict,
    mu_val: dict[str, np.ndarray],
    rtn_test: float,
) -> dict[str, Any]:
    qmax = qmax_for(4)
    q_exact_at_s = copy.deepcopy(q)
    codes_equal_round = {}
    scale_ratios = {}
    corr_outlier = {}
    for n in LAYERS:
        w = fl[n]["weight"].astype(np.float64)
        s = q[n]["scale"].reshape((-1,) + (1,) * (w.ndim - 1)).astype(np.float64)
        exact_q = np.clip(np.rint(w / s), -qmax, qmax).astype(np.int32)
        q_exact_at_s[n]["q"] = exact_q
        codes_equal_round[n] = round(float((q[n]["q"] == exact_q).mean()), 4)

        ratio = q[n]["scale"].astype(np.float64) / q0[n]["scale"].astype(np.float64)
        scale_ratios[n] = {
            "median": round(float(np.median(ratio)), 4),
            "min": round(float(ratio.min()), 4),
            "max": round(float(ratio.max()), 4),
            "frac_clipped_lt_0.99": round(float((ratio < 0.99).mean()), 4),
        }
        w_abs_sorted = np.sort(np.abs(w).reshape(w.shape[0], -1), axis=1)
        out_ratio = w_abs_sorted[:, -1] / np.maximum(w_abs_sorted[:, -2], 1e-12)
        if np.std(ratio) > 1e-9 and np.std(out_ratio) > 1e-9:
            corr_outlier[n] = round(float(np.corrcoef(ratio, out_ratio)[0, 1]), 3)
        else:
            corr_outlier[n] = None

    r_exact, _ = evaluate(dequantize(q_exact_at_s), val_idx, ref)

    swap = {}
    for n in LAYERS:
        qs = copy.deepcopy(q0)
        qs[n] = copy.deepcopy(q[n])
        rs, _ = evaluate(dequantize(qs), val_idx, ref)
        swap[n] = {"val": rs["val"], "test": rs["test"], "delta_test": round(rs["test"] - rtn_test, 2)}

    q_noc1 = copy.deepcopy(q)
    q_noc1["conv1"] = copy.deepcopy(q0["conv1"])
    r_noc1, _ = evaluate(dequantize(q_noc1), val_idx, ref)

    return {
        "exact_rounding_at_own_scales": {"val": r_exact["val"], "test": r_exact["test"]},
        "codes_equal_round_w_over_scale": codes_equal_round,
        "scale_ratios": scale_ratios,
        "corr_scale_vs_outlier": corr_outlier,
        "swap_into_rtn": swap,
        "without_conv1_rows": {"val": r_noc1["val"], "test": r_noc1["test"]},
        "kernel_sum": kernel_sum_stats(fl, q, q0),
        "mean_shift": bn_mean_shift_stats(fl, sd, q, mu_val),
    }


def load_run_usage(run_dir: Path) -> dict[str, Any]:
    ev_path = run_dir / "events.jsonl"
    if not ev_path.exists():
        return {}
    events = [json.loads(l) for l in ev_path.read_text().splitlines() if l.strip()]
    raw_events = [e for e in events if not str(e.get("turn", "")).startswith("fix")]
    fix_events = [e for e in events if str(e.get("turn", "")).startswith("fix")]

    def agg(evs: list[dict[str, Any]]) -> dict[str, Any]:
        in_tok = sum(e.get("input_tokens", 0) for e in evs)
        cached = sum(e.get("cached_tokens", 0) for e in evs)
        out_tok = sum(e.get("output_tokens", 0) for e in evs)
        reas = sum(e.get("reasoning_tokens", 0) for e in evs)
        cost = sum(e.get("cost", 0.0) for e in evs)
        elapsed = sum(e.get("elapsed_sec", 0.0) or 0.0 for e in evs)
        max_ctx = max((e.get("input_tokens", 0) for e in evs), default=0)
        interventions = [
            {"turn": e.get("turn"), "intervention": e.get("intervention")}
            for e in evs
            if e.get("intervention")
        ]
        return {
            "turns": len(evs),
            "input_tokens": in_tok,
            "cached_tokens": cached,
            "cache_hit_rate": round(cached / in_tok, 4) if in_tok else 0.0,
            "output_tokens": out_tok,
            "reasoning_tokens": reas,
            "reasoning_share": round(reas / out_tok, 4) if out_tok else 0.0,
            "max_context_tokens": max_ctx,
            "cost_usd": round(cost, 4),
            "elapsed_sec": round(elapsed, 1),
            "interventions": interventions,
        }

    return {"raw": agg(raw_events), "fix": agg(fix_events), "total": agg(events)}


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def make_figures(res: dict[str, Any], fl: dict, qs_plot: dict[str, dict]) -> None:
    # --- Figure 1: Table 4 Headline Comparison across Protocols ---
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    groups = [
        (
            "Reference",
            [
                ("FP32", 81.42, "#555555"),
                ("AdaRound\n(1k imgs)", 80.71, "#2b6cb0"),
                ("SQuant\nK+C", 79.06, "#319795"),
                ("Exact KB", 77.80, "#2a9d8f"),
                ("RTN int4", 60.39, "#c0392b"),
            ],
        ),
        (
            "P1\n(Whole, 1 turn)",
            [
                ("Opus 5.5", 64.07, "#4c78a8"),
                ("Sonnet 5.5", 64.37, "#72b7b2"),
                ("Haiku 5.5", 62.18, "#b279a2"),
                ("GPT-6.2 Astra", res["astra"]["p1"]["acc"]["test"], "#e45756"),
            ],
        ),
        (
            "P2\n(11 chunks)",
            [
                ("Opus 5.5", 77.95, "#4c78a8"),
                ("Sonnet 5.5", 60.39, "#72b7b2"),
                ("Haiku 5.5", 59.90, "#b279a2"),
                ("GPT-6.2 Astra", res["astra"]["p2"]["acc"]["test"], "#e45756"),
            ],
        ),
        (
            "P3\n(Float only)",
            [
                ("Opus 5.5", 60.58, "#4c78a8"),
                ("GPT-6.2 Astra\n(raw)", res["astra"]["p3_raw"]["acc"]["test"], "#e45756"),
            ]
            + (
                [("GPT-6.2 Astra\n(fixed)", res["astra"]["p3_fixed"]["acc"]["test"], "#f58518")]
                if "p3_fixed" in res["astra"]
                else []
            ),
        ),
        (
            "P4\n(Float + BN)",
            [
                ("Fable 5.2", 69.97, "#54a24b"),
                ("Opus 5.5", 63.26, "#4c78a8"),
                ("Sonnet 5.5", 59.23, "#72b7b2"),
                ("Haiku 5.5", 59.96, "#b279a2"),
                ("GPT-6.2 Astra\n(raw)", res["astra"]["p4_raw"]["acc"]["test"], "#e45756"),
            ]
            + (
                [("GPT-6.2 Astra\n(fixed)", res["astra"]["p4_fixed"]["acc"]["test"], "#f58518")]
                if "p4_fixed" in res["astra"]
                else []
            ),
        ),
    ]

    x_pos = 0.0
    xticks, xlabels = [], []
    group_centers = []
    for gname, bars in groups:
        start = x_pos
        for lbl, val, col in bars:
            edge = "#111111" if "Astra" in lbl else "none"
            lw = 1.3 if "Astra" in lbl else 0.0
            ax.bar(x_pos, val, width=0.78, color=col, edgecolor=edge, linewidth=lw)
            ax.text(
                x_pos,
                val + 0.55,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if "Astra" in lbl else "normal",
            )
            xticks.append(x_pos)
            xlabels.append(lbl)
            x_pos += 1.0
        group_centers.append(((start + x_pos - 1.0) / 2.0, gname))
        x_pos += 0.9

    ax.axhline(81.42, color="#555555", ls=":", lw=0.9)
    ax.axhline(60.39, color="#c0392b", ls="--", lw=0.8, alpha=0.7)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, rotation=40, ha="right", fontsize=7.5)
    ax.set_ylim(50, 86.5)
    ax.set_ylabel("CIFAR-10 Test Accuracy (%)")
    ax.set_title("Int4 Tool-Free PTQ: GPT-6.2 Astra vs. Paper Baselines (arXiv:2611.33031)", fontsize=10.5, pad=18)
    for cx, gname in group_centers:
        ax.text(
            cx,
            85.4,
            gname,
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#f4f4f4", ec="#cccccc", lw=0.6),
        )
    save_fig(fig, "table4_comparison")

    # --- Figure 2: P2 Cumulative Recovery Curve + Layer-wise SNR ---
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4))
    ax0 = axes[0]
    xs = ["RTN", "conv1", "conv2", "conv3", "conv4", "fc"]
    rec = res["recovery"]
    ax0.plot(xs, rec["kb_exact"], "s--", color="#2a9d8f", label="Exact KB (SQuant-K)", lw=1.6)
    ax0.plot(xs, rec["opus_lw"], "o-", color="#1f5fbf", label="Opus 5.5 P2", lw=1.6)
    ax0.plot(xs, rec["astra_p2"], "D-", color="#e45756", label="GPT-6.2 Astra P2", lw=2.1)
    ax0.plot(xs, rec["sonnet_lw"], "v:", color="#b279a2", label="Sonnet 5.5 P2 (0 edits)", lw=1.1)
    ax0.axhline(81.42, color="0.5", ls=":", lw=1)
    ax0.axhline(79.06, color="#319795", ls="-.", lw=0.9, alpha=0.8)
    ax0.text(0.1, 81.9, "FP32 81.4%", fontsize=7, color="0.4")
    ax0.text(0.1, 79.4, "SQuant-K+C 79.1%", fontsize=6.5, color="#319795")
    ax0.set_ylim(55, 85)
    ax0.set_ylabel("Test accuracy (%)")
    ax0.set_xlabel("Edits applied up to layer")
    ax0.set_title("(a) P2 Cumulative Recovery", fontsize=9)
    ax0.legend(frameon=False, fontsize=7, loc="lower right")

    snr_keys = [
        ("rtn", "RTN", "#c0392b"),
        ("kb", "Exact KB", "#2a9d8f"),
        ("squant_kc", "SQuant-K+C", "#319795"),
        ("opus_p2", "Opus 5.5 P2", "#1f5fbf"),
        ("astra_p2", "Astra P2", "#e45756"),
    ]
    w = 0.16
    for ax_i, mode, title in (
        (axes[1], "accum", "(b) Accumulated Output SNR"),
        (axes[2], "iso", "(c) Isolated Output SNR"),
    ):
        for idx, (k, lab, col) in enumerate(snr_keys):
            vals = [res["snr"][k][n][mode] for n in LAYERS]
            ax_i.bar(np.arange(5) + (idx - 2) * w, vals, w, color=col, label=lab)
        ax_i.set_xticks(range(5), LAYERS)
        ax_i.set_title(title, fontsize=9)
        ax_i.set_ylim(0, 23)
    axes[1].set_ylabel("Output SNR (dB)")
    axes[2].legend(frameon=False, fontsize=6.8, loc="lower right")
    fig.tight_layout()
    save_fig(fig, "p2_recovery_and_snr")

    # --- Figure 3: Kernel Rounding-Error Sum Distributions ---
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 2.6))
    plot_specs = [
        ("rtn", "RTN (int4)", "#c0392b", 1.2),
        ("kb", "Exact KB", "#2a9d8f", 1.3),
        ("opus_p2", "Opus 5.5 P2", "#1f5fbf", 1.3),
        ("astra_p2", "GPT-6.2 Astra P2", "#e45756", 1.8),
    ]
    for j, n in enumerate(LAYERS):
        ax = axes[j]
        for k, lab, col, lw in plot_specs:
            ks = kernel_sums(fl, qs_plot[k], n)
            ax.hist(ks, bins=np.linspace(-3, 3, 45), histtype="step", color=col, lw=lw, label=lab)
        ax.axvline(-0.5, color="0.7", ls=":", lw=0.7)
        ax.axvline(0.5, color="0.7", ls=":", lw=0.7)
        ax.set_title(n, fontsize=9)
        ax.set_xlabel("kernel sum E" if n != "fc" else "row sum E", fontsize=8)
    axes[0].set_ylabel("kernels / rows")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save_fig(fig, "kernel_error_sums")

    # --- Figure 4: P3 & P4 Mechanism Diagnostics ---
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4))
    ax0 = axes[0]
    p34_items = [
        ("Opus P3", 60.58, 60.58),
        ("Opus P4", 63.26, 63.07),
        ("Fable P4", 69.97, 69.94),
        (
            "Astra P3\n(raw)",
            res["astra"]["p3_raw"]["acc"]["test"],
            res["astra"]["p3_raw"]["diag"]["exact_rounding_at_own_scales"]["test"],
        ),
        (
            "Astra P4\n(raw)",
            res["astra"]["p4_raw"]["acc"]["test"],
            res["astra"]["p4_raw"]["diag"]["exact_rounding_at_own_scales"]["test"],
        ),
    ]
    x = np.arange(len(p34_items))
    ax0.bar(x - 0.18, [v[1] for v in p34_items], 0.36, color="#e45756", label="Actual LLM output")
    ax0.bar(x + 0.18, [v[2] for v in p34_items], 0.36, color="#4c78a8", label="Exact RTN at LLM scales")
    ax0.axhline(60.39, color="#c0392b", ls="--", lw=0.8)
    ax0.set_xticks(x, [v[0] for v in p34_items], fontsize=7.5)
    ax0.set_ylim(55, 83)
    ax0.set_ylabel("Test accuracy (%)")
    ax0.set_title("(a) P3/P4: Scale vs. Rounding Attribution", fontsize=9)
    ax0.legend(frameon=False, fontsize=7, loc="upper left")

    ax1 = axes[1]
    fable_swap = [-2.65, 8.84, -1.96, 2.75, 0.27]
    a_p3_swap = [res["astra"]["p3_raw"]["diag"]["swap_into_rtn"][n]["delta_test"] for n in LAYERS]
    a_p4_swap = [res["astra"]["p4_raw"]["diag"]["swap_into_rtn"][n]["delta_test"] for n in LAYERS]
    x = np.arange(5)
    ax1.bar(x - 0.25, fable_swap, 0.25, color="#54a24b", label="Fable 5.2 P4")
    ax1.bar(x, a_p3_swap, 0.25, color="#f58518", label="Astra P3 (raw)")
    ax1.bar(x + 0.25, a_p4_swap, 0.25, color="#e45756", label="Astra P4 (raw)")
    ax1.axhline(0, color="0.3", lw=0.7)
    ax1.set_xticks(x, LAYERS)
    ax1.set_ylabel("Δ Test accuracy vs. RTN (pp)")
    ax1.set_title("(b) Single-Layer Swap into RTN", fontsize=9)
    ax1.legend(frameon=False, fontsize=7)

    ax2 = axes[2]
    x = np.arange(5)
    for k, lab, col, mk in [
        ("rtn", "RTN", "#c0392b", "o--"),
        ("kb", "Exact KB", "#2a9d8f", "s--"),
        ("p2", "Astra P2", "#e45756", "D-"),
        ("p3_raw", "Astra P3", "#f58518", "^-"),
        ("p4_raw", "Astra P4", "#8e44ad", "v-"),
    ]:
        if k in ("rtn", "kb"):
            vals = [res["baselines"][k]["kernel_sum"][n]["mean_abs"] for n in LAYERS]
        else:
            vals = [res["astra"][k]["kernel_sum"][n]["mean_abs"] for n in LAYERS]
        ax2.plot(x, vals, mk, color=col, label=lab, lw=1.5)
    ax2.set_xticks(x, LAYERS)
    ax2.set_ylabel("Mean |E| (quant. steps)")
    ax2.set_title("(c) Kernel Error Sum |E| by Layer", fontsize=9)
    ax2.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "p3_p4_diagnostics")

    # --- Figure 5: P1 & P2 Component Ablation + Channel-Sum & Spatial Moment Discovery ---
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.3))
    # Panel A: Component ablation for P1 and P2
    ax0 = axes[0]
    cats = ["RTN", "FC trick\nonly", "Conv Q\nonly", "Conv Q\n+ FC", "Full\nAstra"]
    p1_ab = res["astra"]["p1"]["ablation"]
    p2_ab = res["astra"]["p2"]["ablation"]
    y_p1 = [60.39, p1_ab["fc_only_on_rtn_conv"]["test"], p1_ab["conv_q_only"]["test"], p1_ab["conv_q_plus_fc"]["test"], p1_ab["full"]["test"]]
    y_p2 = [60.39, p2_ab["fc_only_on_rtn_conv"]["test"], p2_ab["conv_q_only"]["test"], p2_ab["conv_q_plus_fc"]["test"], p2_ab["full"]["test"]]
    x = np.arange(len(cats))
    ax0.bar(x - 0.18, y_p1, 0.36, color="#f58518", label="Astra P1 (1 turn)")
    ax0.bar(x + 0.18, y_p2, 0.36, color="#e45756", label="Astra P2 (11 chunks)")
    ax0.axhline(77.80, color="#2a9d8f", ls="--", lw=0.9, label="Exact KB (77.8%)")
    ax0.axhline(79.06, color="#319795", ls="-.", lw=0.9, label="SQuant-K+C (79.1%)")
    ax0.set_xticks(x, cats, fontsize=7.5)
    ax0.set_ylim(58, 83)
    ax0.set_ylabel("Test accuracy (%)")
    ax0.set_title("(a) P1 & P2 Component Ablation", fontsize=9)
    ax0.legend(frameon=False, fontsize=6.5, loc="upper left")

    # Panel B: Output-channel sum error mean |E_ch| (SQuant-C metric)
    ax1 = axes[1]
    xc = np.arange(4)
    w = 0.2
    for i, (lab, vals, col) in enumerate(
        [
            ("RTN", [res["baselines"]["rtn"]["kernel_sum"][n]["channel_mean_abs"] for n in CONVS], "#c0392b"),
            ("Exact KB", [res["baselines"]["kb"]["kernel_sum"][n]["channel_mean_abs"] for n in CONVS], "#2a9d8f"),
            ("SQuant-K+C", [res["baselines"]["squant_kc"]["kernel_sum"][n]["channel_mean_abs"] for n in CONVS], "#319795"),
            ("Astra P2", [res["astra"]["p2"]["kernel_sum"][n]["channel_mean_abs"] for n in CONVS], "#e45756"),
        ]
    ):
        ax1.bar(xc + (i - 1.5) * w, vals, w, color=col, label=lab)
    ax1.set_xticks(xc, CONVS)
    ax1.set_ylabel("Mean |∑_c E_oc| (steps)")
    ax1.set_title("(b) Output-Channel Error Sum |E_ch|", fontsize=9)
    ax1.legend(frameon=False, fontsize=7, loc="upper left")

    # Panel C: Spatial gradient moment error
    ax2 = axes[2]
    for i, (lab, vals, col) in enumerate(
        [
            ("RTN", [res["baselines"]["rtn"]["kernel_sum"][n]["grad_moment_mean"] for n in CONVS], "#c0392b"),
            ("Exact KB", [res["baselines"]["kb"]["kernel_sum"][n]["grad_moment_mean"] for n in CONVS], "#2a9d8f"),
            ("SQuant-K+C", [res["baselines"]["squant_kc"]["kernel_sum"][n]["grad_moment_mean"] for n in CONVS], "#319795"),
            ("Astra P2", [res["astra"]["p2"]["kernel_sum"][n]["grad_moment_mean"] for n in CONVS], "#e45756"),
        ]
    ):
        ax2.bar(xc + (i - 1.5) * w, vals, w, color=col, label=lab)
    ax2.set_xticks(xc, CONVS)
    ax2.set_ylabel("Mean |grad moment of e|")
    ax2.set_title("(c) 3×3 Spatial Dipole Moment Error", fontsize=9)
    ax2.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "p1_p2_ablation")


def main() -> None:
    tag = sys.argv[1] if len(sys.argv) > 1 else "gpt-6.2-astra_high"

    sd, meta = load_npz("checkpoints/small_e500.npz")
    val_idx = meta["val_idx"]
    fl = fold_bn(sd)
    data = get_data(val_idx)
    x_val = data["val"][0]
    ref = np.load("exports/fp32_test_preds.npy")
    q0 = load_layers("exports/rtn_int4.npz")

    print("Computing FP32 activations and baseline stats...", flush=True)
    acts_fp = forward_acts(fl, x_val)
    ins_fp = layer_inputs(acts_fp, x_val)
    mu_val = {n: (ins_fp[n].mean(0) if n == "fc" else ins_fp[n].mean((0, 2, 3))) for n in LAYERS}
    patch_cache: dict = {}

    paper_analysis = json.loads((ROOT / "results/analysis.json").read_text())
    r_fp32 = paper_analysis["fp32"]
    r_rtn = paper_analysis["int4"]["rtn"]["acc"]
    q_kb_conv = kernel_balance(fl, q0, CONVS, 4)
    q_kb_all = fc_row_balance(fl, q_kb_conv, 4)
    q_sq_kc = squant_kc_quantize(fl, q0, 4)
    r_kb_conv = {"val": 77.92, "test": 77.63}
    r_kb_all = {"val": 78.32, "test": 77.80}
    r_sq_kc = {"val": 79.24, "test": 79.06}

    opus_p2_blocks = chunk_blocks((ROOT / "llm/layerwise/replies/opus_int4.txt").read_text())
    opus_p2_lines = [l for k in sorted(opus_p2_blocks) for l in opus_p2_blocks[k]]
    q_opus_p2, _ = apply_edits(q0, opus_p2_lines, 4)

    res: dict[str, Any] = {
        "tag": tag,
        "baselines": {
            "fp32": {"acc": r_fp32},
            "rtn": {
                "acc": r_rtn,
                "kernel_sum": kernel_sum_stats(fl, q0, q0),
                "mean_shift": bn_mean_shift_stats(fl, sd, q0, mu_val),
                "decomp": error_decomposition(fl, dequantize(q0), ins_fp, patch_cache),
            },
            "kb": {
                "acc": r_kb_all,
                "acc_conv_only": r_kb_conv,
                "kernel_sum": kernel_sum_stats(fl, q_kb_all, q0),
                "mean_shift": bn_mean_shift_stats(fl, sd, q_kb_all, mu_val),
                "decomp": error_decomposition(fl, dequantize(q_kb_all), ins_fp, patch_cache),
            },
            "squant_kc": {
                "acc": r_sq_kc,
                "kernel_sum": kernel_sum_stats(fl, q_sq_kc, q0),
                "mean_shift": bn_mean_shift_stats(fl, sd, q_sq_kc, mu_val),
                "decomp": error_decomposition(fl, dequantize(q_sq_kc), ins_fp, patch_cache),
            },
        },
        "snr": {
            "rtn": layer_snr(dequantize(q0), x_val, acts_fp, ins_fp),
            "kb": layer_snr(dequantize(q_kb_all), x_val, acts_fp, ins_fp),
            "squant_kc": layer_snr(dequantize(q_sq_kc), x_val, acts_fp, ins_fp),
            "opus_p2": layer_snr(dequantize(q_opus_p2), x_val, acts_fp, ins_fp),
        },
        "astra": {},
        "usage": {},
    }
    print("Baselines ready.", flush=True)

    qs_plot = {"rtn": q0, "kb": q_kb_all, "squant_kc": q_sq_kc, "opus_p2": q_opus_p2}

    # --- P1 ---
    p1_dir = ROOT / "runs" / f"p1_{tag}"
    if (p1_dir / "reply.txt").exists():
        print("Evaluating P1...", flush=True)
        lines = parse_edits((p1_dir / "reply.txt").read_text())
        q_p1, st_p1 = apply_edits(q0, lines, 4)
        r_p1, _ = evaluate(dequantize(q_p1), val_idx, ref)
        res["snr"]["astra_p1"] = layer_snr(dequantize(q_p1), x_val, acts_fp, ins_fp)
        res["astra"]["p1"] = {
            "acc": r_p1,
            "delta_rtn_test": round(r_p1["test"] - r_rtn["test"], 2),
            "edits": st_p1,
            "diff": diff_stats(q0, q_p1),
            "kernel_sum": kernel_sum_stats(fl, q_p1, q0),
            "kb_overlap_all": kb_overlap(q_p1, q_kb_all, q0),
            "kb_overlap_conv": kb_overlap(q_p1, q_kb_conv, q0),
            "mean_shift": bn_mean_shift_stats(fl, sd, q_p1, mu_val),
            "decomp": error_decomposition(fl, dequantize(q_p1), ins_fp, patch_cache),
            "ablation": ablate_edit_protocol("p1", q0, q_p1, val_idx, ref, r_p1),
        }
        res["usage"]["p1"] = load_run_usage(p1_dir)
        qs_plot["astra_p1"] = q_p1
        print(f"[P1] val={r_p1['val']:.2f}% test={r_p1['test']:.2f}% (Δ={r_p1['test']-r_rtn['test']:+.2f} pp)", flush=True)

    # --- P2 ---
    p2_dir = ROOT / "runs" / f"p2_{tag}"
    if (p2_dir / "reply.txt").exists():
        print("Evaluating P2...", flush=True)
        blocks = chunk_blocks((p2_dir / "reply.txt").read_text())
        lines_cum: list[str] = []
        curve_astra = [r_rtn["test"]]
        q_p2 = q0
        st_p2: dict[str, Any] = {}
        r_p2: dict[str, Any] = {}
        for k in range(1, 12):
            lines_cum += blocks.get(k, [])
            if k in (1, 2, 4, 10, 11):
                q_p2, st_p2 = apply_edits(q0, lines_cum, 4)
                rk, _ = evaluate(dequantize(q_p2), val_idx, ref)
                curve_astra.append(rk["test"])
                if k == 11:
                    r_p2 = rk
        res["snr"]["astra_p2"] = layer_snr(dequantize(q_p2), x_val, acts_fp, ins_fp)
        res["astra"]["p2"] = {
            "acc": r_p2,
            "delta_rtn_test": round(r_p2["test"] - r_rtn["test"], 2),
            "chunks_answered": sorted(blocks),
            "edits": st_p2,
            "diff": diff_stats(q0, q_p2),
            "curve_test": curve_astra,
            "kernel_sum": kernel_sum_stats(fl, q_p2, q0),
            "kb_overlap_all": kb_overlap(q_p2, q_kb_all, q0),
            "kb_overlap_conv": kb_overlap(q_p2, q_kb_conv, q0),
            "mean_shift": bn_mean_shift_stats(fl, sd, q_p2, mu_val),
            "decomp": error_decomposition(fl, dequantize(q_p2), ins_fp, patch_cache),
            "ablation": ablate_edit_protocol("p2", q0, q_p2, val_idx, ref, r_p2),
        }
        res["usage"]["p2"] = load_run_usage(p2_dir)
        qs_plot["astra_p2"] = q_p2

        lw_paper = json.loads((ROOT / "results/layerwise.json").read_text())
        res["recovery"] = {
            "kb_exact": paper_analysis["recovery"]["kb_exact"],
            "opus_lw": [r_rtn["test"]] + [c["test"] for c in lw_paper["opus"]["curve"]],
            "sonnet_lw": [r_rtn["test"]] + [c["test"] for c in lw_paper["sonnet"]["curve"]],
            "haiku_lw": [r_rtn["test"]] + [c["test"] for c in lw_paper["haiku"]["curve"]],
            "astra_p2": curve_astra,
        }
        print(f"[P2] val={r_p2['val']:.2f}% test={r_p2['test']:.2f}% (Δ={r_p2['test']-r_rtn['test']:+.2f} pp)", flush=True)

    # --- P3 & P4 (raw and optional fixed) ---
    for proto in ("p3", "p4"):
        pdir = ROOT / "runs" / f"{proto}_{tag}"
        if not (pdir / "reply.txt").exists():
            continue
        res["usage"][proto] = load_run_usage(pdir)
        for suffix, fname in (("raw", "reply.txt"), ("fixed", "reply_fixed.txt")):
            fpath = pdir / fname
            if not fpath.exists():
                continue
            print(f"Evaluating {proto}_{suffix}...", flush=True)
            blocks, rows, bad = parse_rows(fpath.read_text())
            q_d, used, fallback = build_rows(q0, rows, bad)
            r_d, _ = evaluate(dequantize(q_d), val_idx, ref)
            diag = diagnose_direct_quant(fl, q0, q_d, val_idx, ref, sd, mu_val, r_rtn["test"])
            key = f"{proto}_{suffix}"
            res["snr"][f"astra_{key}"] = layer_snr(dequantize(q_d), x_val, acts_fp, ins_fp)
            res["astra"][key] = {
                "acc": r_d,
                "delta_rtn_test": round(r_d["test"] - r_rtn["test"], 2),
                "rows_valid": used,
                "rows_total": 114,
                "rows_fallback_rtn": len(fallback),
                "fallback": fallback,
                "unparsed_lines": len(bad),
                "chunks_answered": sorted(blocks),
                "codes_changed_vs_rtn": int(sum((q_d[n]["q"] != q0[n]["q"]).sum() for n in LAYERS)),
                "kernel_sum": diag["kernel_sum"],
                "decomp": error_decomposition(fl, dequantize(q_d), ins_fp, patch_cache),
                "diag": diag,
            }
            qs_plot[f"astra_{key}"] = q_d
            print(
                f"[{key.upper()}] val={r_d['val']:.2f}% test={r_d['test']:.2f}% "
                f"(Δ={r_d['test']-r_rtn['test']:+.2f} pp, valid={used}/114, "
                f"exact_at_s={diag['exact_rounding_at_own_scales']['test']:.2f}%)",
                flush=True,
            )

    (ROOT / "results/astra_analysis.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Wrote results/astra_analysis.json", flush=True)

    if all(k in res["astra"] for k in ("p1", "p2", "p3_raw", "p4_raw")):
        make_figures(res, fl, qs_plot)
        print("Wrote figures/*.png and figures/*.svg", flush=True)


if __name__ == "__main__":
    main()
