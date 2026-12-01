#!/usr/bin/env python3
"""Verify RGB cross-channel cancellation in conv1, compute shift-invariant fc logit SNR,
update results/astra_analysis.json, and regenerate polished publication figures in figures/."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm"), str(ROOT / "analysis")]
os.chdir(ROOT)

from eval_astra import forward_acts, kernel_sums, layer_inputs, snr_db, squant_kc_quantize, u_of  # noqa: E402
from eval_fp32_direct import build as build_rows, parse_rows  # noqa: E402
from eval_layerwise import chunk_blocks  # noqa: E402
from eval_llm import apply_edits, parse_edits  # noqa: E402
from evaluate import get_data  # noqa: E402
from ptq_eval import load_layers  # noqa: E402
from quant import LAYERS, dequantize, fold_bn, load_npz  # noqa: E402
from reference_methods import fc_row_balance, kernel_balance  # noqa: E402

CONVS = LAYERS[:4]
FIG_DIR = ROOT / "figures"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "svg.fonttype": "none",
    }
)


def center_logits(y: np.ndarray) -> np.ndarray:
    return y - y.mean(axis=1, keepdims=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tag = "gpt-6.2-astra_high"
    res = json.loads((ROOT / "results/astra_analysis.json").read_text())

    sd, meta = load_npz("checkpoints/small_e500.npz")
    val_idx = meta["val_idx"]
    fl = fold_bn(sd)
    x_val = get_data(val_idx)["val"][0]
    q0 = load_layers("exports/rtn_int4.npz")

    q_kb = fc_row_balance(fl, kernel_balance(fl, q0, CONVS, 4), 4)
    q_sq = squant_kc_quantize(fl, q0, 4)

    opus_blocks = chunk_blocks((ROOT / "llm/layerwise/replies/opus_int4.txt").read_text())
    q_opus_p2, _ = apply_edits(q0, [l for k in sorted(opus_blocks) for l in opus_blocks[k]], 4)

    q_p1, _ = apply_edits(q0, parse_edits((ROOT / f"runs/p1_{tag}/reply.txt").read_text()), 4)
    p2_blocks = chunk_blocks((ROOT / f"runs/p2_{tag}/reply.txt").read_text())
    q_p2, _ = apply_edits(q0, [l for k in sorted(p2_blocks) for l in p2_blocks[k]], 4)

    _, r3, b3 = parse_rows((ROOT / f"runs/p3_{tag}/reply.txt").read_text())
    q_p3, _, _ = build_rows(q0, r3, b3)
    _, r4, b4 = parse_rows((ROOT / f"runs/p4_{tag}/reply.txt").read_text())
    q_p4, _, _ = build_rows(q0, r4, b4)

    models = {
        "rtn": q0,
        "kb": q_kb,
        "squant_kc": q_sq,
        "opus_p2": q_opus_p2,
        "astra_p1": q_p1,
        "astra_p2": q_p2,
        "astra_p3_raw": q_p3,
        "astra_p4_raw": q_p4,
    }

    # 1. Check RGB cross-channel spatial error cancellation in conv1:
    # For each output channel o and spatial position (kh, kw), compute |sum_{c=0..2} dW[o,c,kh,kw]| / scale[o]
    rgb_cancel = {}
    for k, q in models.items():
        w_deq = q["conv1"]["q"].astype(np.float64) * q["conv1"]["scale"].reshape(-1, 1, 1, 1).astype(np.float64)
        dw = w_deq - fl["conv1"]["weight"].astype(np.float64)
        # Normalize by RTN scale so all models are comparable in step units
        s_ref = q0["conv1"]["scale"].reshape(-1, 1, 1, 1).astype(np.float64)
        e_ref = dw / s_ref  # [8, 3, 3, 3]
        rgb_pos_rms = float(np.sqrt((e_ref.sum(1) ** 2).mean()))  # RMS of R+G+B sum at each (o, kh, kw)
        per_w_rms = float(np.sqrt((e_ref ** 2).mean()))
        ratio = rgb_pos_rms / (math.sqrt(3.0) * per_w_rms) if per_w_rms > 0 else 1.0  # 1.0 = uncorrelated, <1 = cancellation
        rgb_cancel[k] = {
            "rgb_pos_sum_rms": round(rgb_pos_rms, 4),
            "per_weight_rms": round(per_w_rms, 4),
            "rgb_corr_ratio": round(ratio, 4),
        }
    res["conv1_rgb_cancellation"] = rgb_cancel
    print("conv1 RGB pixel-wise error cancellation (ratio < 1.0 = cross-channel cancellation):")
    for k, v in rgb_cancel.items():
        print(f"  {k:14s}: rgb_sum_rms={v['rgb_pos_sum_rms']:.4f}, per_w_rms={v['per_weight_rms']:.4f}, ratio={v['rgb_corr_ratio']:.4f}")

    # 2. Compute shift-invariant (mean-centered) logit SNR for fc (accumulated & isolated)
    acts_fp = forward_acts(fl, x_val)
    ins_fp = layer_inputs(acts_fp, x_val)
    lg_fp_c = center_logits(acts_fp["fc"])

    fc_centered_snr = {}
    for k, q in models.items():
        Lq = dequantize(q)
        lg_acc = forward_acts(Lq, x_val)["fc"]
        lg_iso = ins_fp["fc"] @ Lq["fc"]["weight"].T + Lq["fc"]["bias"]
        fc_centered_snr[k] = {
            "accum_centered": round(snr_db(center_logits(lg_acc), lg_fp_c), 2),
            "iso_centered": round(snr_db(center_logits(lg_iso), lg_fp_c), 2),
        }
        res["snr"][k]["fc"]["accum_centered"] = fc_centered_snr[k]["accum_centered"]
        res["snr"][k]["fc"]["iso_centered"] = fc_centered_snr[k]["iso_centered"]
    print("\nShift-invariant (mean-centered) fc logit SNR (dB):")
    for k, v in fc_centered_snr.items():
        print(f"  {k:14s}: accum*={v['accum_centered']:6.2f} dB, iso*={v['iso_centered']:6.2f} dB")

    # Save updated JSON
    (ROOT / "results/astra_analysis.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    # --- Re-plot polished Figures 1–5 ---

    # Figure 1: Table 4 Headline Comparison (already super crisp, slight spacing polish)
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
                ("GPT-6.2 Astra", res["astra"]["p3_raw"]["acc"]["test"], "#e45756"),
            ],
        ),
        (
            "P4\n(Float + BN)",
            [
                ("Fable 5.2", 69.97, "#54a24b"),
                ("Opus 5.5", 63.26, "#4c78a8"),
                ("Sonnet 5.5", 59.23, "#72b7b2"),
                ("Haiku 5.5", 59.96, "#b279a2"),
                ("GPT-6.2 Astra", res["astra"]["p4_raw"]["acc"]["test"], "#e45756"),
            ],
        ),
    ]
    x_pos = 0.0
    xticks, xlabels, group_centers = [], [], []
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
                fontsize=7.3,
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
    ax.set_xticklabels(xlabels, rotation=38, ha="right", fontsize=7.6)
    ax.set_ylim(50, 87)
    ax.set_ylabel("CIFAR-10 Test Accuracy (%)")
    ax.set_title("Int4 Tool-Free PTQ: GPT-6.2 Astra vs. Paper Baselines (arXiv:2611.33031)", fontsize=10.5, pad=14)
    for cx, gname in group_centers:
        ax.text(
            cx,
            85.8,
            gname,
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#f4f4f4", ec="#cccccc", lw=0.6),
        )
    save_fig(fig, "table4_comparison")

    # Figure 2: P2 Cumulative Recovery + Layer-wise SNR (with shift-invariant fc* & clean ylim=27)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6))
    ax0 = axes[0]
    xs = ["RTN", "conv1", "conv2", "conv3", "conv4", "fc"]
    rec = res["recovery"]
    ax0.plot(xs, rec["kb_exact"], "s--", color="#2a9d8f", label="Exact KB (SQuant-K)", lw=1.6)
    ax0.plot(xs, rec["opus_lw"], "o-", color="#1f5fbf", label="Opus 5.5 P2", lw=1.6)
    ax0.plot(xs, rec["astra_p2"], "D-", color="#e45756", label="GPT-6.2 Astra P2", lw=2.1)
    ax0.plot(xs, rec["sonnet_lw"], "v:", color="#b279a2", label="Sonnet 5.5 P2 (0 edits)", lw=1.1)
    ax0.axhline(81.42, color="0.5", ls=":", lw=1)
    ax0.axhline(79.06, color="#2b6cb0", ls="-.", lw=0.9, alpha=0.7)
    ax0.text(0.08, 81.9, "FP32 81.4%", fontsize=7, color="0.4")
    ax0.text(0.08, 79.4, "SQuant-K+C 79.1%", fontsize=6.8, color="#2b6cb0")
    ax0.set_ylim(55, 85)
    ax0.set_ylabel("Test accuracy (%)")
    ax0.set_xlabel("Edits applied up to layer")
    ax0.set_title("(a) P2 Cumulative Recovery", fontsize=9.5)
    ax0.legend(frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", fontsize=7, loc="lower right")

    snr_keys = [
        ("rtn", "RTN", "#c0392b"),
        ("kb", "Exact KB", "#2a9d8f"),
        ("squant_kc", "SQuant-K+C", "#6b4c9a"),
        ("opus_p2", "Opus 5.5 P2", "#1f5fbf"),
        ("astra_p2", "GPT-6.2 Astra P2", "#e45756"),
    ]
    w = 0.16
    x_lbls = ["conv1", "conv2", "conv3", "conv4", "fc*"]
    for ax_i, mode, title in (
        (axes[1], "accum", "(b) Accumulated Output SNR"),
        (axes[2], "iso", "(c) Isolated Output SNR"),
    ):
        for idx, (k, lab, col) in enumerate(snr_keys):
            vals = [
                res["snr"][k][n][f"{mode}_centered"] if n == "fc" else res["snr"][k][n][mode]
                for n in LAYERS
            ]
            ax_i.bar(np.arange(5) + (idx - 2) * w, vals, w, color=col, label=lab)
        ax_i.set_xticks(range(5), x_lbls)
        ax_i.set_title(title, fontsize=9.5)
        ax_i.set_ylim(0, 27)
        ax_i.set_xlabel("*fc uses shift-invariant centered logits", fontsize=7, color="0.4")
    axes[1].set_ylabel("Output SNR (dB)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.66, 1.04), ncol=5, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save_fig(fig, "p2_recovery_and_snr")

    # Figure 3: Kernel Rounding-Error Sum Distributions (with class-centered fc* for shift invariance)
    fig, axes = plt.subplots(1, 5, figsize=(11.6, 2.7))
    plot_specs = [
        ("rtn", "RTN (int4)", "#c0392b", 1.2),
        ("kb", "Exact KB", "#2a9d8f", 1.3),
        ("opus_p2", "Opus 5.5 P2", "#1f5fbf", 1.3),
        ("astra_p2", "GPT-6.2 Astra P2", "#e45756", 1.8),
    ]
    for j, n in enumerate(LAYERS):
        ax = axes[j]
        for k, lab, col, lw in plot_specs:
            if n != "fc":
                ks = kernel_sums(fl, models[k], n)
            else:
                # Shift-invariant class-centered fc error sum in units of row scale
                w_deq = models[k]["fc"]["q"].astype(np.float64) * models[k]["fc"]["scale"][:, None].astype(np.float64)
                w_fp = fl["fc"]["weight"].astype(np.float64)
                dw_c = (w_deq - w_deq.mean(0, keepdims=True)) - (w_fp - w_fp.mean(0, keepdims=True))
                ks = (dw_c / models[k]["fc"]["scale"][:, None].astype(np.float64)).sum(1)
            ax.hist(ks, bins=np.linspace(-3, 3, 45), histtype="step", color=col, lw=lw, label=lab)
        ax.axvline(-0.5, color="0.7", ls=":", lw=0.7)
        ax.axvline(0.5, color="0.7", ls=":", lw=0.7)
        ax.set_title("fc* (centered)" if n == "fc" else n, fontsize=9)
        ax.set_xlabel("kernel sum E" if n != "fc" else "centered row sum E*", fontsize=8)
    axes[0].set_ylabel("kernels / rows")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save_fig(fig, "kernel_error_sums")

    # Figure 4: P3 & P4 Mechanism Diagnostics (with clean conv1-conv4 y-scale on panel c!)
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5))
    ax0 = axes[0]
    p34_items = [
        ("Opus P3", 60.58, 60.58),
        ("Opus P4", 63.26, 63.07),
        ("Fable P4", 69.97, 69.94),
        ("Astra P3", res["astra"]["p3_raw"]["acc"]["test"], res["astra"]["p3_raw"]["diag"]["exact_rounding_at_own_scales"]["test"]),
        ("Astra P4", res["astra"]["p4_raw"]["acc"]["test"], res["astra"]["p4_raw"]["diag"]["exact_rounding_at_own_scales"]["test"]),
    ]
    x = np.arange(len(p34_items))
    b1 = ax0.bar(x - 0.18, [v[1] for v in p34_items], 0.36, color="#e45756", label="Actual LLM output")
    b2 = ax0.bar(x + 0.18, [v[2] for v in p34_items], 0.36, color="#4c78a8", label="Exact RTN at LLM scales")
    for bars in (b1, b2):
        for bar in bars:
            h_val = bar.get_height()
            ax0.text(bar.get_x() + bar.get_width() / 2, h_val + 0.4, f"{h_val:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax0.axhline(60.39, color="#c0392b", ls="--", lw=0.8)
    ax0.set_xticks(x, [v[0] for v in p34_items], fontsize=7.8)
    ax0.set_ylim(55, 84)
    ax0.set_ylabel("Test accuracy (%)")
    ax0.set_title("(a) P3/P4: Scale vs. Rounding Gain", fontsize=9.5)
    ax0.legend(frameon=False, fontsize=7.2, loc="upper left")

    ax1 = axes[1]
    fable_swap = [-2.65, 8.84, -1.96, 2.75, 0.27]
    a_p3_swap = [res["astra"]["p3_raw"]["diag"]["swap_into_rtn"][n]["delta_test"] for n in LAYERS]
    a_p4_swap = [res["astra"]["p4_raw"]["diag"]["swap_into_rtn"][n]["delta_test"] for n in LAYERS]
    x = np.arange(5)
    ax1.bar(x - 0.25, fable_swap, 0.25, color="#54a24b", label="Fable 5.2 P4")
    ax1.bar(x, a_p3_swap, 0.25, color="#f58518", label="Astra P3")
    ax1.bar(x + 0.25, a_p4_swap, 0.25, color="#e45756", label="Astra P4")
    ax1.axhline(0, color="0.3", lw=0.7)
    ax1.set_xticks(x, LAYERS)
    ax1.set_ylabel("Δ Test accuracy vs. RTN (pp)")
    ax1.set_title("(b) Single-Layer Swap into RTN", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper right")

    ax2 = axes[2]
    xc = np.arange(4)
    for k, lab, col, mk in [
        ("rtn", "RTN", "#c0392b", "o--"),
        ("kb", "Exact KB", "#2a9d8f", "s--"),
        ("p2", "Astra P2", "#e45756", "D-"),
        ("p3_raw", "Astra P3", "#f58518", "^-"),
        ("p4_raw", "Astra P4", "#6b4c9a", "v-"),
    ]:
        vals = [
            res["baselines"][k]["kernel_sum"][n]["mean_abs"]
            if k in ("rtn", "kb")
            else res["astra"][k]["kernel_sum"][n]["mean_abs"]
            for n in CONVS
        ]
        ax2.plot(xc, vals, mk, color=col, label=lab, lw=1.6)
    ax2.set_xticks(xc, CONVS)
    ax2.set_ylim(0.15, 0.85)
    ax2.set_ylabel("Mean |E_ker| (quant. steps)")
    ax2.set_title("(c) Conv Kernel Error Sum |E_ker|", fontsize=9.5)
    ax2.legend(frameon=False, fontsize=7.2, loc="center right")
    fig.tight_layout()
    save_fig(fig, "p3_p4_diagnostics")

    # Figure 5: P1 & P2 Component Ablation + Channel-Sum & Spatial Moment Discovery (distinct colors, clean legends)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.5))
    ax0 = axes[0]
    cats = ["RTN", "FC trick\nonly", "Conv Q\nonly", "Conv Q\n+ FC", "Full\nAstra"]
    p1_ab = res["astra"]["p1"]["ablation"]
    p2_ab = res["astra"]["p2"]["ablation"]
    y_p1 = [60.39, p1_ab["fc_only_on_rtn_conv"]["test"], p1_ab["conv_q_only"]["test"], p1_ab["conv_q_plus_fc"]["test"], p1_ab["full"]["test"]]
    y_p2 = [60.39, p2_ab["fc_only_on_rtn_conv"]["test"], p2_ab["conv_q_only"]["test"], p2_ab["conv_q_plus_fc"]["test"], p2_ab["full"]["test"]]
    x = np.arange(len(cats))
    ax0.bar(x - 0.18, y_p1, 0.36, color="#f58518", label="Astra P1 (1 turn)")
    ax0.bar(x + 0.18, y_p2, 0.36, color="#e45756", label="Astra P2 (11 chunks)")
    ax0.axhline(77.80, color="#2a9d8f", ls="--", lw=1.0, label="Exact KB (77.8%)")
    ax0.axhline(79.06, color="#6b4c9a", ls="-.", lw=1.0, label="SQuant-K+C (79.1%)")
    ax0.set_xticks(x, cats, fontsize=7.5)
    ax0.set_ylim(58, 84)
    ax0.set_ylabel("Test accuracy (%)")
    ax0.set_title("(a) P1 & P2 Component Ablation", fontsize=9.5)
    ax0.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", fontsize=6.8, loc="upper left")

    bar_specs = [
        ("RTN", "rtn", "#c0392b"),
        ("Exact KB", "kb", "#2a9d8f"),
        ("SQuant-K+C", "squant_kc", "#6b4c9a"),
        ("Astra P2", "astra_p2", "#e45756"),
    ]
    xc = np.arange(4)
    w = 0.2
    ax1 = axes[1]
    for i, (lab, key, col) in enumerate(bar_specs):
        src = res["astra"]["p2"] if key == "astra_p2" else res["baselines"][key]
        vals = [src["kernel_sum"][n]["channel_mean_abs"] for n in CONVS]
        ax1.bar(xc + (i - 1.5) * w, vals, w, color=col, label=lab)
    ax1.set_xticks(xc, CONVS)
    ax1.set_ylabel("Mean |∑_c E_oc| (steps)")
    ax1.set_title("(b) Output-Channel Error Sum |E_ch|", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper left")

    ax2 = axes[2]
    for i, (lab, key, col) in enumerate(bar_specs):
        src = res["astra"]["p2"] if key == "astra_p2" else res["baselines"][key]
        vals = [src["kernel_sum"][n]["grad_moment_mean"] for n in CONVS]
        ax2.bar(xc + (i - 1.5) * w, vals, w, color=col, label=lab)
    ax2.set_xticks(xc, CONVS)
    ax2.set_ylim(0, 0.90)
    ax2.set_ylabel("Mean |grad moment of e|")
    ax2.set_title("(c) 3×3 Spatial Dipole Moment Error", fontsize=9.5)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper right")
    fig.tight_layout()
    save_fig(fig, "p1_p2_ablation")
    print("\nRegenerated all 5 polished figures!")


import math  # noqa: E402

if __name__ == "__main__":
    main()
