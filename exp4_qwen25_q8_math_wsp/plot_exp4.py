"""Generate publication figures for Experiment 4 (Qwen2.5-0.5B-Instruct Q8_0 Math WSP).

Reads:
  - exp4_qwen25_q8_math_wsp/results/exp4_summary.json

Writes:
  - exp4_qwen25_q8_math_wsp/figures/fig1_v6_p10c_trajectory_and_validation.png
  - exp4_qwen25_q8_math_wsp/figures/fig2_cross_format_quantization_and_editability.png
  - exp4_qwen25_q8_math_wsp/figures/fig3_formal_math_evaluations_comparison.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main() -> None:
    data = json.loads((ROOT / "results" / "exp4_summary.json").read_text())
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # -------------------------------------------------------------------------
    # Figure 1: Stage C (v6) 10-Pass Trajectory & Contrast vs Reference exp8_math
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: Paired accuracy delta across exploratory passes 2-6, locked held-out passes 7-10, pooled 1024, and formal MATH-500
    ax = axes[0]
    v6 = data["stage_c_exp8_p10c_v6"]
    paired_passes = [p for p in v6["passes"] if p["pass_index"] >= 2]
    pool = v6["locked_heldout_validation_1024"]
    m500 = v6["formal_evaluation"]["math500"]

    short_names = [
        "P2\nL21.H9\nα=+1",
        "P3\nL21.H9\nα=−1",
        "P4\nL21.H9\nα=−3",
        "P5\nL18.H2\ng=+0.5",
        "P6\nL18.H2\ng=−0.5",
        "P7\nVal A\n(256)",
        "P8\nVal B\n(256)",
        "P9\nVal C\n(256)",
        "P10\nVal D\n(256)",
        "Pooled\nVal\n(1,024)",
        "Formal\nMATH500\n(2,000)",
    ]
    deltas = [100.0 * p["delta"] for p in paired_passes] + [100.0 * pool["delta"], 100.0 * m500["delta"]]
    errs = [100.0 * p["se"] for p in paired_passes] + [100.0 * pool["paired_se"], 100.0 * m500["bootstrap_se"]]
    colors = (
        ["#4285f4"] * 5
        + ["#ea4335"] * 4
        + ["#b31412", "#34a853"]
    )
    x = np.arange(len(short_names))
    bars = ax.bar(x, deltas, yerr=errs, capsize=3.5, width=0.66, color=colors, edgecolor="#202124", lw=0.7, error_kw={"lw": 1.1, "ecolor": "#202124"})
    ax.axhline(0.0, color="#202124", lw=1.0)
    ax.axvline(4.5, color="#5f6368", ls="--", lw=1.0)
    ax.axvline(8.5, color="#5f6368", ls=":", lw=1.0)

    ax.text(2.0, 6.0, "Exploratory Diagnostic\n(Same 128×2 problems)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#174ea6")
    ax.text(6.5, 6.0, "Locked Held-Out\n(L21.H9 α=−1)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#a50e0e")
    ax.text(9.5, 6.0, "Pooled &\nFormal", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#137333")

    for xi, dv, ev in zip(x, deltas, errs):
        va = "bottom" if dv >= 0 else "top"
        yoff = dv + ev + 0.25 if dv >= 0 else dv - ev - 0.25
        ax.text(xi, yoff, f"{dv:+.2f}", ha="center", va=va, fontsize=7.6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.8)
    ax.set_ylabel("Paired Accuracy Δ vs. Source Q8_0 (pp, ±1 SE)")
    ax.set_title("A. Stage C (v6, gpt-6-astra): Exploratory Passes vs. Locked Validation & Formal MATH-500", fontweight="bold")
    ax.set_ylim(-10.8, 6.6)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Regime Contrast — Original exp8_math (Qwen3.5-0.8B) vs Model-Substitution (Qwen2.5-0.5B Q8_0)
    ax = axes[1]
    ref = data["reference_exp8_math_qwen35_08b"]
    cats = ["Baseline\nCutoff Rate (%)", "Baseline\nAccuracy (%)", "Post-WSP\nAccuracy (%)", "Paired WSP\nGain (pp)"]
    xc = np.arange(len(cats))
    bw = 0.24
    # Reference p10c, Reference p50c, Qwen2.5-0.5B Q8_0 v6 (pooled 1024)
    q35_p10 = [
        100.0 * ref["p10c_pooled_512"]["original_cutoff_rate"],
        100.0 * ref["p10c_pooled_512"]["original_acc"],
        100.0 * ref["p10c_pooled_512"]["edited_acc"],
        ref["p10c_pooled_512"]["gain_pp"],
    ]
    q35_p50 = [
        88.54,  # 85/96 initial cutoff rate cited in final_report.md
        100.0 * ref["p50c_pooled_1152"]["original_acc"],
        100.0 * ref["p50c_pooled_1152"]["edited_acc"],
        ref["p50c_pooled_1152"]["gain_pp"],
    ]
    q25_v6 = [
        1.17,
        100.0 * pool["original_acc"],
        100.0 * pool["edited_acc"],
        100.0 * pool["delta"],
    ]
    ax.bar(xc - bw, q35_p10, width=bw * 0.9, color="#7baaf7", label="Ref Qwen3.5-0.8B p10c (512)")
    ax.bar(xc, q35_p50, width=bw * 0.9, color="#1a73e8", label="Ref Qwen3.5-0.8B p50c (1,152)")
    ax.bar(xc + bw, q25_v6, width=bw * 0.9, color="#ea4335", edgecolor="#202124", lw=0.7, label="Qwen2.5-0.5B Q8_0 v6 p10c (1,024)")
    ax.axhline(0.0, color="#202124", lw=0.9)
    for arr, off in [(q35_p10, -bw), (q35_p50, 0.0), (q25_v6, bw)]:
        for i, val in enumerate(arr):
            va = "bottom" if val >= 0 else "top"
            yo = val + 1.2 if val >= 0 else val - 1.2
            ax.text(xc[i] + off, yo, f"{val:.1f}", ha="center", va=va, fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontweight="bold", fontsize=8.4)
    ax.set_ylabel("Percentage (%) / Percentage Points (pp)")
    ax.set_title("B. Failure-Regime Contrast: Repetition Loops vs. Reasoning Errors", fontweight="bold")
    ax.set_ylim(-10, 105)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True, fontsize=8)

    fig.suptitle("Experiment 4: Model-Substitution exp8_math Reproduction on Native GGUF Q8_0 (Qwen2.5-0.5B-Instruct)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_v6_p10c_trajectory_and_validation.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Stage A — 11-Format Quantization Sweep & Native Editability Gates
    # -------------------------------------------------------------------------
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    rows = data["stage_a_cross_format_v3"]["visible_baselines"]
    order = ["bf16", "gguf_fp16", "gptq_int8", "gguf_q8_0", "gguf_q6_k", "gguf_q5_k_m", "gguf_q4_k_m", "gguf_q3_k_m", "awq_int4", "gguf_q2_k", "gptq_int4"]
    rmap = {r["condition"]: r for r in rows}
    ordered = [rmap[c] for c in order]

    # Panel A: GSM8K, IFEval, Macro bar chart colored by native editability gate
    ax = axes[0]
    x2 = np.arange(len(ordered))
    w2 = 0.27
    gsm = [100.0 * r["gsm8k"] for r in ordered]
    ife = [100.0 * r["ifeval"] for r in ordered]
    mac = [100.0 * r["macro"] for r in ordered]
    gate_col = {
        "pass": "#34a853",
        "fail_baseline_only": "#fbbc04",
        "not_applicable": "#9aa0a6",
    }
    ax.bar(x2 - w2, gsm, width=w2 * 0.9, color="#4285f4", alpha=0.85)
    ax.bar(x2, ife, width=w2 * 0.9, color="#a142f4", alpha=0.85)
    for i, r in enumerate(ordered):
        ax.bar(x2[i] + w2, mac[i], width=w2 * 0.9, color=gate_col[r["native_gate"]], edgecolor="#202124", lw=0.7)
    legend_handles = [
        Patch(facecolor="#4285f4", alpha=0.85, label="GSM8K (%)"),
        Patch(facecolor="#a142f4", alpha=0.85, label="Visible IFEval (%)"),
        Patch(facecolor="#34a853", edgecolor="#202124", lw=0.7, label="Macro (Native Gate: PASS)"),
        Patch(facecolor="#fbbc04", edgecolor="#202124", lw=0.7, label="Macro (Native Gate: FAIL / Baseline-only)"),
        Patch(facecolor="#9aa0a6", edgecolor="#202124", lw=0.7, label="Macro (Float Reference: N/A)"),
    ]

    ax.set_xticks(x2)
    ax.set_xticklabels([r["condition"].replace("gguf_", "gguf\n").replace("gptq_", "gptq\n").replace("awq_", "awq\n") for r in ordered], fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Accuracy / Score (%)")
    ax.set_ylim(0, 68)
    ax.set_title("A. 11-Format Quantization Baseline & Bit-Exact Native Editability Gate", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(handles=legend_handles, ncol=2, fontsize=7.8, loc="upper right", frameon=True)

    # Panel B: Size/BF16 vs Macro Accuracy (marker size / color = throughput tok/s & gate)
    ax = axes[1]
    for r in ordered:
        c = gate_col[r["native_gate"]]
        mk = "D" if r["condition"] == "gguf_q8_0" else ("s" if r["native_gate"] == "pass" else ("o" if r["native_gate"] == "fail_baseline_only" else "^"))
        ms = 120 if r["condition"] == "gguf_q8_0" else 85
        ax.scatter(r["size_ratio"], 100.0 * r["macro"], s=ms, c=c, marker=mk, edgecolor="#202124", lw=0.9, zorder=4)
        # Careful label offsets to prevent overlap
        offsets = {
            "bf16": (0.02, 0.4),
            "gguf_fp16": (-0.18, -1.6),
            "gptq_int8": (-0.17, 0.7),
            "gguf_q8_0": (0.03, 0.5),
            "gguf_q6_k": (0.03, -1.2),
            "gguf_q5_k_m": (-0.16, 0.5),
            "gguf_q4_k_m": (0.025, 0.3),
            "gguf_q3_k_m": (0.025, 0.3),
            "awq_int4": (0.025, 0.2),
            "gguf_q2_k": (-0.01, -1.9),
            "gptq_int4": (0.025, -0.8),
        }
        dx, dy = offsets.get(r["condition"], (0.02, 0.3))
        lbl = f"{r['condition']} ({r['tok_s']:.0f} t/s)"
        ax.text(r["size_ratio"] + dx, 100.0 * r["macro"] + dy, lbl, fontsize=7.6, fontweight="bold" if r["condition"] == "gguf_q8_0" else "normal")

    ax.set_xlabel("Artifact Size Relative to BF16 (lower = smaller)")
    ax.set_ylabel("Macro Accuracy: Mean(GSM8K, Visible IFEval) (%)")
    ax.set_title("B. Accuracy–Size–Speed Tradeoff (GGUF Q8_0: 0.68× Size, 547 tok/s)", fontweight="bold")
    ax.set_xlim(0.35, 1.38)
    ax.set_ylim(33.5, 50.0)
    ax.grid(alpha=0.25, linestyle="--")

    fig.suptitle("Stage A (qwen25-05b-wsp10-corrected-v3): Cross-Format Quantization & Native Byte-Level Editability", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_cross_format_quantization_and_editability.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Formal Paired Evaluations (Stage B gpt-6.2-astra vs Stage C gpt-6-astra)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.9))

    # Panel A: Forest plot of paired deltas with 95% CIs across all formal / locked evaluations
    ax = axes[0]
    sb = data["stage_b_astra_math_q8_v1"]["formal_outcomes"]
    eval_rows = [
        ("Stage B (gpt-6.2-astra)\nFormal GSM8K (2,638)", 100 * sb["gsm8k"]["delta"], 100 * sb["gsm8k"]["ci_95"][0], 100 * sb["gsm8k"]["ci_95"][1], "p=0.793", "#1a73e8"),
        ("Stage B (gpt-6.2-astra)\nFormal MATH-500 (2,000)", 100 * sb["math500"]["delta"], 100 * sb["math500"]["ci_95"][0], 100 * sb["math500"]["ci_95"][1], "p=1.000", "#1a73e8"),
        ("Stage B (gpt-6.2-astra)\nMath Macro (4,638)", 100 * sb["macro"]["delta"], 100 * sb["macro"]["ci_95"][0], 100 * sb["macro"]["ci_95"][1], "CI covers 0", "#174ea6"),
        ("Stage C (gpt-6-astra v6)\nLocked Held-Out (1,024)", 100 * pool["delta"], 100 * (pool["delta"] - 1.96 * pool["paired_se"]), 100 * (pool["delta"] + 1.96 * pool["paired_se"]), "SE=1.26pp", "#ea4335"),
        ("Stage C (gpt-6-astra v6)\nFormal MATH-500 (2,000)", 100 * m500["delta"], 100 * m500["bootstrap_95ci"][0], 100 * m500["bootstrap_95ci"][1], "p=0.415", "#b31412"),
    ]
    y = np.arange(len(eval_rows))[::-1]
    ax.axvline(0.0, color="#202124", lw=1.1, ls="--")
    for yi, (lbl, est, lo, hi, pstr, col) in zip(y, eval_rows):
        ax.errorbar(est, yi, xerr=[[est - lo], [hi - est]], fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, markersize=8, markeredgecolor="#202124")
        ax.text(hi + 0.18, yi, f"{est:+.2f} pp [{lo:+.2f}, {hi:+.2f}] ({pstr})", va="center", ha="left", fontsize=8.2, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in eval_rows], fontweight="bold", fontsize=8.5)
    ax.set_xlabel("Paired Accuracy Δ (Edited Q8_0 − Source Q8_0, percentage points, 95% CI)")
    ax.set_title("A. All Formal & Locked Held-Out Paired Evaluations (95% CIs)", fontweight="bold")
    ax.set_xlim(-5.2, 6.2)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Panel B: Positive vs Negative Flip Symmetry Across All Formal / Locked Evaluations
    ax = axes[1]
    flip_labels = [
        "Stage B\nGSM8K\n(2,638)",
        "Stage B\nMATH-500\n(2,000)",
        "Stage C v6\nHeld-Out\n(1,024)",
        "Stage C v6\nMATH-500\n(2,000)",
    ]
    pos_flips = [sb["gsm8k"]["pos_flips"], sb["math500"]["pos_flips"], pool["rescued"], m500["sample_pos_flips"]]
    neg_flips = [sb["gsm8k"]["neg_flips"], sb["math500"]["neg_flips"], pool["regressed"], m500["sample_neg_flips"]]
    xf = np.arange(len(flip_labels))
    fw = 0.34
    ax.bar(xf - fw / 2, pos_flips, width=fw * 0.92, color="#34a853", edgecolor="#202124", lw=0.7, label="Positive Flips (Wrong → Right)")
    ax.bar(xf + fw / 2, neg_flips, width=fw * 0.92, color="#ea4335", edgecolor="#202124", lw=0.7, label="Negative Flips (Right → Wrong)")
    for i, (pf, nf) in enumerate(zip(pos_flips, neg_flips)):
        ax.text(xf[i] - fw / 2, pf + 5, str(pf), ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#137333")
        ax.text(xf[i] + fw / 2, nf + 5, str(nf), ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#a50e0e")
    ax.set_xticks(xf)
    ax.set_xticklabels(flip_labels, fontweight="bold", fontsize=8.5)
    ax.set_ylabel("Sample Flip Count (Paired Generations)")
    ax.set_title("B. Paired Sample Flip Symmetry (Null Effect Confirmed)", fontweight="bold")
    ax.set_ylim(0, 315)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True)

    fig.suptitle("Formal Paired Statistical Confirmation: Zero Established Gain Across Native Q8_0 Math WSP Studies", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_formal_math_evaluations_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3 figures to {fig_dir}")


if __name__ == "__main__":
    main()
