"""Comprehensive evaluation, mechanistic diagnostics, and publication plots for exp2_mnist_ddpm_ptq.

Reads:
  - results/baselines.json
  - runs/{p1_blind_int4, p1_informed_int4, p2_blind_int4, p1_blind_int2, p2_blind_int2}_*/{reply.txt, state.json}

Writes:
  - results/all_results.json
  - figures/fig1_int4_all11_overview.png
  - figures/fig2_core4_int4_p1_vs_p2_vs_informed.png
  - figures/fig3_int2_ternary_circuit_breakthrough.png
  - figures/fig4_visual_samples_int4_and_int2.png
  - figures/fig5_mechanistic_timestep_and_ablations.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from classifier import load_clf
from data import load_mnist12
from ddpm import sample_ddpm_coupled
from make_prompts import CORE_SUBSET, INT2_P1_SUBSET, INT2_P2_SUBSET
from quant import (
    baseline_calibrated_oracle,
    baseline_squant_balanced,
    evaluate_ddpm_all,
    load_fp32_layers,
    rtn_quantize,
    to_ddpm_weights,
)
from score import (
    apply_edits,
    extract_inferred_images,
    mechanistic_diagnostics,
    parse_p1_edits,
    parse_p2_chunks,
)
from train_all import ALL_MODELS, MODEL_TO_ID

RUN_SPECS: list[tuple[str, int, tuple[str, ...]]] = [
    ("p1_blind", 4, ALL_MODELS),
    ("p1_informed", 4, CORE_SUBSET),
    ("p2_blind", 4, CORE_SUBSET),
    ("p1_blind", 2, INT2_P1_SUBSET),
    ("p2_blind", 2, INT2_P2_SUBSET),
]


def short_label(name: str) -> str:
    return "All 0-9" if name == "all_digits" else f"D{name.split('_')[1]}"


def collect_all_results() -> dict[str, Any]:
    baselines = json.loads((ROOT / "results" / "baselines.json").read_text())
    _, _, x_te, y_te = load_mnist12()
    clf = load_clf()
    runs_root = ROOT / "runs"

    # Cache FP32 coupled samples once per model
    fp_samples_cache: dict[str, np.ndarray] = {}
    fl_cache: dict[str, dict] = {}
    for m in ALL_MODELS:
        fl = load_fp32_layers(m)
        fl_cache[m] = fl
        ns = 1000 if m == "all_digits" else 500
        fp_samples_cache[m] = sample_ddpm_coupled(to_ddpm_weights(fl), n_samples=ns, seed=42)

    all_res: dict[str, Any] = {
        "baselines": baselines,
        "llm_runs": {"int4": {}, "int2": {}},
    }

    for proto, bits, models in RUN_SPECS:
        bkey = f"int{bits}"
        all_res["llm_runs"][bkey].setdefault(proto, {})
        for m in models:
            nid = MODEL_TO_ID[m]
            rdir = runs_root / f"{proto}_{bkey}_{m}_{nid}_gpt-6.2-astra_high"
            rp = rdir / "reply.txt"
            sp = rdir / "state.json"
            if not rp.exists():
                print(f"WARNING: missing {rp}")
                continue
            text = rp.read_text()
            state = json.loads(sp.read_text()) if sp.exists() else {}
            fl = fl_cache[m]
            q_rtn = rtn_quantize(fl, bits=bits)
            x_eval = x_te if m == "all_digits" else x_te[y_te == int(m.split("_")[1])]
            ns = 1000 if m == "all_digits" else 500

            if proto.startswith("p1"):
                lines = parse_p1_edits(text)
                chunk_counts = None
            else:
                lines, chunk_counts = parse_p2_chunks(text, n_chunks=10)

            q_rep, edit_stats = apply_edits(q_rtn, lines, bits=bits)
            metrics = evaluate_ddpm_all(m, fl, q_rep, x_eval, clf, x_fp_samples=fp_samples_cache[m], n_samples=ns)
            diag = mechanistic_diagnostics(fl, q_rtn, q_rep, x_eval)
            guess = extract_inferred_images(text, m)

            entry = {
                "model": m,
                "id": nid,
                "protocol": proto,
                "bits": bits,
                "run_dir": str(rdir.relative_to(ROOT)),
                "provider": state.get("provider", "openai"),
                "initial_base_url": state.get("initial_base_url", state.get("base_url")),
                "base_url": state.get("base_url"),
                "inferred_images": guess,
                "audit": state.get("audit", {}),
                "edits": {
                    "lines": edit_stats["lines"],
                    "applied": edit_stats["applied"],
                    "invalid_count": len(edit_stats["invalid"]),
                    "invalid_samples": edit_stats["invalid"][:20],
                    "by_kind": edit_stats["by_kind"],
                    "by_layer": edit_stats["by_layer"],
                    **({"chunk_line_counts": chunk_counts} if chunk_counts is not None else {}),
                },
                "metrics": metrics,
                "diagnostics": diag,
            }
            all_res["llm_runs"][bkey][proto][m] = entry

            s1 = metrics["step1_denoising"]
            c1 = metrics["coupled_1000step"]
            gq = metrics["generative_quality"]
            q_str = (
                f"Ent={gq['class_entropy']:.2f} IS={gq['inception_score']:.2f} FID={gq['mini_fid']:6.2f}"
                if m == "all_digits"
                else f"Acc={gq['target_acc_pct']:5.1f}% FID={gq['mini_fid']:6.2f}"
            )
            print(
                f"{bkey} {proto:11s} {m:10s} | guess={str(guess['guessed_digit']):10s} ok={str(guess['correct']):5s} | "
                f"edits={edit_stats['applied']:4d}/{edit_stats['lines']:4d} (inv={len(edit_stats['invalid'])}) | "
                f"1step={s1['snr_vs_fp32_db']:5.2f}dB z1={s1['z1_snr_db']:+6.2f}dB | "
                f"1000sMSE={c1['sample_mse_vs_fp32']:.4f} | {q_str}",
                flush=True,
            )

    (ROOT / "results" / "all_results.json").write_text(json.dumps(all_res, indent=2))
    return all_res


def make_figures(all_res: dict[str, Any]) -> None:
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    b4 = all_res["baselines"]["int4"]
    b2 = all_res["baselines"]["int2"]
    l4 = all_res["llm_runs"]["int4"]
    l2 = all_res["llm_runs"]["int2"]

    # -------------------------------------------------------------------------
    # Figure 1: All 11 Models at int4 — 1-step SNR, 1000-step Coupled MSE, and mini-FID
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=True)
    x = np.arange(len(ALL_MODELS))
    w = 0.18
    specs = [
        ("rtn", "RTN int4", "#9aa0a6", "base"),
        ("squant_balanced", "SQuant (data-free)", "#1a73e8", "base"),
        ("p1_blind", "Astra P1 Blind (1 turn)", "#fbbc04", "llm"),
        ("calibrated_oracle", "Calib. Oracle (4k imgs)", "#34a853", "base"),
    ]
    offs = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * w

    for ax, (metric_fn, title, ylabel, log_y) in zip(
        axes,
        [
            (lambda obj: obj["step1_denoising"]["snr_vs_fp32_db"], "A. 1-Step Denoising x0_hat SNR vs. FP32 (dB, higher is better)", "SNR (dB)", False),
            (lambda obj: obj["coupled_1000step"]["sample_mse_vs_fp32"], "B. 1,000-Step Coupled-Noise Sample MSE vs. FP32 (lower is better)", "Sample MSE", False),
            (lambda obj: obj["generative_quality"]["mini_fid"], "C. Generative mini-FID vs. Real 12x12 MNIST (log scale, lower is better)", "mini-FID", True),
        ],
    ):
        for idx, (mkey, mlbl, col, src) in enumerate(specs):
            vals = []
            for m in ALL_MODELS:
                obj = b4[m]["methods"][mkey] if src == "base" else l4[mkey][m]["metrics"]
                vals.append(metric_fn(obj))
            hatch = "//" if mkey == "calibrated_oracle" else None
            edge = "#202124" if src == "llm" else "none"
            ax.bar(x + offs[idx], vals, width=w * 0.9, label=mlbl, color=col, edgecolor=edge, lw=0.7, hatch=hatch)
        if log_y:
            ax.set_yscale("log")
            # Overlay FP32 mini-FID baseline line per model
            fp_fids = [b4[m]["methods"]["fp32"]["generative_quality"]["mini_fid"] for m in ALL_MODELS]
            ax.plot(x, fp_fids, "k--o", markersize=4, linewidth=1.1, label="FP32 DDPM mini-FID")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    axes[2].set_xticks(x)
    axes[2].set_xticklabels([short_label(m) for m in ALL_MODELS], fontweight="bold")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Exp 2: All 11 MNIST DDPMs (int4) — 11/11 Blind Digit Identification & Single-Turn P1 Repair", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(fig_dir / "fig1_int4_all11_overview.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Core 4-Model Subset at int4 (RTN, SQuant, P1 Blind, P1 Informed, P2 Blind, Oracle)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    xc = np.arange(len(CORE_SUBSET))
    core_specs = [
        ("rtn", "RTN int4", "#9aa0a6", "base"),
        ("squant_balanced", "SQuant (data-free)", "#1a73e8", "base"),
        ("p1_blind", "Astra P1 Blind", "#fbbc04", "llm"),
        ("p1_informed", "Astra P1 Informed", "#f29900", "llm"),
        ("p2_blind", "Astra P2 Blind (10-ch)", "#ea4335", "llm"),
        ("calibrated_oracle", "Calib. Oracle (4k)", "#34a853", "base"),
    ]
    bw = 0.13
    offs_c = (np.arange(len(core_specs)) - (len(core_specs) - 1) / 2.0) * bw

    for ax, (mfn, title, ylabel, log_y) in zip(
        axes,
        [
            (lambda o: o["step1_denoising"]["snr_vs_fp32_db"], "A. 1-Step Denoising SNR (dB ↑)", "SNR (dB)", False),
            (lambda o: o["coupled_1000step"]["sample_mse_vs_fp32"], "B. 1,000-Step Coupled MSE (↓)", "Sample MSE", False),
            (lambda o: o["generative_quality"]["mini_fid"], "C. Generative mini-FID (log ↓)", "mini-FID", True),
        ],
    ):
        for idx, (mkey, mlbl, col, src) in enumerate(core_specs):
            vals = []
            for m in CORE_SUBSET:
                obj = b4[m]["methods"][mkey] if src == "base" else l4[mkey][m]["metrics"]
                vals.append(mfn(obj))
            hatch = "//" if mkey == "calibrated_oracle" else None
            edge = "#202124" if src == "llm" else "none"
            ax.bar(xc + offs_c[idx], vals, width=bw * 0.9, label=mlbl, color=col, edgecolor=edge, lw=0.7, hatch=hatch)
        ax.set_xticks(xc)
        ax.set_xticklabels([short_label(m) for m in CORE_SUBSET], fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        if log_y:
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Core 4-Model int4 Scaling: Single-Turn P1 Blind vs. Informed vs. 10-Chunk P2 Blind", fontsize=12.5, fontweight="bold", y=1.08)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "fig2_core4_int4_p1_vs_p2_vs_informed.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Extreme Low-Bit int2 (Ternary {-1,0,+1}) Breakthrough!
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
    x2 = np.arange(len(INT2_P1_SUBSET))
    int2_specs = [
        ("rtn", "RTN int2", "#9aa0a6", "base"),
        ("mse_clipped", "MSE-Clipped int2", "#7baaf7", "base"),
        ("squant_balanced", "SQuant int2", "#1a73e8", "base"),
        ("p1_blind", "Astra P1 Blind int2", "#fbbc04", "llm"),
        ("p2_blind", "Astra P2 Blind int2", "#ea4335", "llm"),
        ("calibrated_oracle", "Calib. Oracle int2 (4k)", "#34a853", "base"),
    ]
    bw2 = 0.13
    offs2 = (np.arange(len(int2_specs)) - (len(int2_specs) - 1) / 2.0) * bw2

    for ax, (mfn, title, ylabel) in zip(
        axes,
        [
            (lambda o: o["step1_denoising"]["snr_vs_fp32_db"], "A. int2 1-Step Denoising SNR (dB ↑)", "SNR (dB)"),
            (lambda o: o["generative_quality"]["mini_fid"], "B. int2 Generative mini-FID (↓)", "mini-FID"),
            (lambda o: o["step1_denoising"]["z1_snr_db"], "C. Hidden z1 SNR vs. FP32 (Negative = New Circuit Basis!)", "W1 Pre-Act z1 SNR (dB)"),
        ],
    ):
        for idx, (mkey, mlbl, col, src) in enumerate(int2_specs):
            xs_p, ys_p = [], []
            for mi, m in enumerate(INT2_P1_SUBSET):
                if src == "llm" and m not in l2.get(mkey, {}):
                    continue
                obj = b2[m]["methods"][mkey] if src == "base" else l2[mkey][m]["metrics"]
                xs_p.append(mi + offs2[idx])
                ys_p.append(mfn(obj))
            hatch = "//" if mkey == "calibrated_oracle" else None
            edge = "#202124" if src == "llm" else "none"
            ax.bar(xs_p, ys_p, width=bw2 * 0.9, label=mlbl, color=col, edgecolor=edge, lw=0.7, hatch=hatch)
        ax.set_xticks(x2)
        ax.set_xticklabels([short_label(m) for m in INT2_P1_SUBSET], fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.axhline(0.0, color="#202124", lw=0.8, alpha=0.5)
        ax.grid(axis="y", alpha=0.25, linestyle="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Ternary int2 ({-1, 0, +1}) Stress Test: Weight-Space Circuit Recompilation Breaks Free of the FP32 Basis", fontsize=12.5, fontweight="bold", y=1.08)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "fig3_int2_ternary_circuit_breakthrough.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 4: Compact 2-Column x 3-Row Visual Coupled-Noise Sample Grids
    # Left column: int4 (digit_0, digit_2, all_digits); Right column: int2 (all_digits, digit_0, digit_3)
    # -------------------------------------------------------------------------
    x_tr, y_tr, x_te, y_te = load_mnist12()
    runs_root = ROOT / "runs"

    def load_llm_layers(proto: str, bits: int, m: str) -> dict | None:
        nid = MODEL_TO_ID[m]
        rp = runs_root / f"{proto}_int{bits}_{m}_{nid}_gpt-6.2-astra_high/reply.txt"
        if not rp.exists():
            return None
        fl = load_fp32_layers(m)
        q0 = rtn_quantize(fl, bits=bits)
        lines = parse_p1_edits(rp.read_text()) if proto.startswith("p1") else parse_p2_chunks(rp.read_text(), 10)[0]
        q1, _ = apply_edits(q0, lines, bits=bits)
        return q1

    visual_grid = [
        [
            ("digit_0", 4, "int4 Digit 0 (P1 Drift -> P2 100% Recovery)"),
            ("all_digits", 2, "int2 Ternary All 0-9 (P1 Circuit Beats 4k Oracle!)"),
        ],
        [
            ("digit_2", 4, "int4 Digit 2 (Catastrophic RTN 12% -> P1 84%)"),
            ("digit_0", 2, "int2 Ternary Digit 0 (RTN 0% -> P1 85.6% / FID 56)"),
        ],
        [
            ("all_digits", 4, "int4 All 0-9 (P2 Halves MSE & Cuts DC Shift 99.8%)"),
            ("digit_3", 2, "int2 Ternary Digit 3 (P1 Circuit vs P2 Mode Collapse)"),
        ],
    ]
    n_show = 8
    row_methods = [
        ("FP32", lambda m, b: load_fp32_layers(m)),
        ("RTN", lambda m, b: rtn_quantize(load_fp32_layers(m), b)),
        ("SQuant", lambda m, b: baseline_squant_balanced(load_fp32_layers(m), b)),
        ("Oracle (4k)", lambda m, b: baseline_calibrated_oracle(load_fp32_layers(m), x_tr if m == "all_digits" else x_tr[y_tr == int(m.split("_")[1])], b)),
        ("Astra P1", lambda m, b: load_llm_layers("p1_blind", b, m)),
        ("Astra P2", lambda m, b: load_llm_layers("p2_blind", b, m)),
    ]

    fig = plt.figure(figsize=(15.5, 13.0))
    outer = fig.add_gridspec(3, 2, wspace=0.14, hspace=0.28)
    for row_i in range(3):
        for col_i in range(2):
            m, bits, ctitle = visual_grid[row_i][col_i]
            avail = []
            for rname, fn in row_methods:
                ly = fn(m, bits)
                if ly is not None:
                    avail.append((rname, sample_ddpm_coupled(to_ddpm_weights(ly), n_samples=n_show, seed=42)))
            # Create subgridspec with 1 header strip + len(avail) image rows
            inner = outer[row_i, col_i].subgridspec(
                len(avail) + 1,
                n_show + 1,
                wspace=0.04,
                hspace=0.06,
                height_ratios=[0.32] + [1.0] * len(avail),
                width_ratios=[1.85] + [1.0] * n_show,
            )
            ax_title = fig.add_subplot(inner[0, 1:])
            ax_title.axis("off")
            ax_title.text(0.5, 0.2, ctitle, ha="center", va="bottom", fontsize=10.2, fontweight="bold")
            for ri, (rname, imgs) in enumerate(avail):
                ax_lbl = fig.add_subplot(inner[ri + 1, 0])
                ax_lbl.axis("off")
                ax_lbl.text(
                    0.94,
                    0.5,
                    rname,
                    ha="right",
                    va="center",
                    fontsize=8.8,
                    fontweight="bold" if ("Astra" in rname or rname == "FP32") else "normal",
                )
                for j in range(n_show):
                    ax = fig.add_subplot(inner[ri + 1, j + 1])
                    ax.imshow(imgs[j].reshape(12, 12), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
                    ax.axis("off")
    fig.suptitle(
        "Coupled-Noise 1,000-Step DDPM Samples (Identical Random Seeds Across Methods — int4 Left, Ternary int2 Right)",
        fontsize=13,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(fig_dir / "fig4_visual_samples_int4_and_int2.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 5: Mechanistic Analysis (Timestep SNR, Layer Ablations, W3 Border-Pattern Nullspace)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))
    # Panel A: Timestep-bucket 1-step SNR (low t / mid t / high t) averaged across Core 4
    ax = axes[0]
    buckets = [("low_t_0_299", "Low noise\nt ∈ [0, 299]"), ("mid_t_300_699", "Mid noise\nt ∈ [300, 699]"), ("high_t_700_999", "High noise\nt ∈ [700, 999]")]
    xb = np.arange(len(buckets))
    t_specs = [
        ("rtn", "RTN int4", "#9aa0a6", "base"),
        ("squant_balanced", "SQuant int4", "#1a73e8", "base"),
        ("p1_blind", "Astra P1 Blind", "#fbbc04", "llm"),
        ("p2_blind", "Astra P2 Blind", "#ea4335", "llm"),
        ("calibrated_oracle", "Calib. Oracle (4k)", "#34a853", "base"),
    ]
    tbw = 0.15
    toffs = (np.arange(len(t_specs)) - (len(t_specs) - 1) / 2.0) * tbw
    for idx, (mkey, mlbl, col, src) in enumerate(t_specs):
        means = []
        for bk, _ in buckets:
            vals = []
            for m in CORE_SUBSET:
                obj = b4[m]["methods"][mkey] if src == "base" else l4[mkey][m]["metrics"]
                vals.append(obj["step1_denoising"]["by_timestep"][bk]["snr_vs_fp32_db"])
            means.append(float(np.mean(vals)))
        hatch = "//" if mkey == "calibrated_oracle" else None
        edge = "#202124" if src == "llm" else "none"
        ax.bar(xb + toffs[idx], means, width=tbw * 0.9, label=mlbl, color=col, edgecolor=edge, lw=0.7, hatch=hatch)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in buckets], fontweight="bold")
    ax.set_ylabel("Mean 1-Step x0_hat SNR (dB, Core 4 avg)")
    ax.set_title("A. Timestep-Stratified SNR (int4 Core 4)", fontweight="bold")
    ax.set_ylim(0, 38)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8, loc="upper left", frameon=True)

    # Panel B: Layerwise ablations of P2 Blind int4 across Core 4
    ax = axes[1]
    abl_specs = [
        ("rtn", "RTN int4", "#9aa0a6"),
        ("W1_only", "P2 W1 only", "#4285f4"),
        ("W2_only", "P2 W2 only", "#a142f4"),
        ("W3_only", "P2 W3 only", "#24c1e0"),
        ("q_and_bias_only", "P2 q+b (RTN s)", "#fbbc04"),
        ("full", "Full P2 Blind", "#ea4335"),
    ]
    abw = 0.13
    aoffs = (np.arange(len(abl_specs)) - (len(abl_specs) - 1) / 2.0) * abw
    for idx, (ak, albl, col) in enumerate(abl_specs):
        vals = []
        for m in CORE_SUBSET:
            if ak == "rtn":
                vals.append(b4[m]["methods"]["rtn"]["step1_denoising"]["snr_vs_fp32_db"])
            elif ak == "full":
                vals.append(l4["p2_blind"][m]["metrics"]["step1_denoising"]["snr_vs_fp32_db"])
            else:
                vals.append(l4["p2_blind"][m]["diagnostics"]["ablations_1step"][ak]["snr_db"])
        ax.bar(xc + aoffs[idx], vals, width=abw * 0.9, label=albl, color=col, edgecolor="#202124" if ak == "full" else "none", lw=0.7)
    ax.set_xticks(xc)
    ax.set_xticklabels([short_label(m) for m in CORE_SUBSET], fontweight="bold")
    ax.set_ylabel("1-Step x0_hat SNR (dB)")
    ax.set_title("B. P2 Blind (int4) Layer & Scale Attribution", fontweight="bold")
    ax.set_ylim(0, 25.5)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(ncol=2, fontsize=8, loc="upper center", frameon=True)

    # Panel C: W3 Border-Pattern Nullspace Projection (Raw Weight RMSE rises 2-3.5x while Functional RMSE drops!)
    from ddpm import forward_ddpm_with_hidden
    from quant import make_noisy_batch
    ax = axes[2]
    border_idx = [r * 12 + c for r in range(12) for c in range(12) if r in (0, 11) or c in (0, 11)]
    interior_idx = [r * 12 + c for r in range(12) for c in range(12) if 2 <= r <= 9 and 2 <= c <= 9]
    raw_rtn, raw_rep, func_rtn, func_rep, pct_vbg, r_vals = [], [], [], [], [], []
    for m in CORE_SUBSET:
        fl = load_fp32_layers(m)
        q0 = rtn_quantize(fl, 4)
        q1 = load_llm_layers("p2_blind", 4, m)
        W3_fp = fl["W3"]["weight"].astype(np.float64)
        W3_r0 = q0["W3"]["q"].astype(np.float64) * q0["W3"]["scale"][:, None]
        W3_r1 = q1["W3"]["q"].astype(np.float64) * q1["W3"]["scale"][:, None]
        b3_fp = fl["W3"]["bias"].astype(np.float64)
        b3_r1 = q1["W3"]["bias"].astype(np.float64)
        x_eval = x_te if m == "all_digits" else x_te[y_te == int(m.split("_")[1])]
        x_t, t_idx, _ = make_noisy_batch(x_eval, n_pairs=4096, seed=777)
        _, _, _, h2_fp, y_fp = forward_ddpm_with_hidden(to_ddpm_weights(fl), x_t, t_idx)
        active = (h2_fp > 0).mean(axis=0) >= 0.005
        v_bg = W3_fp[border_idx][:, active].mean(axis=0)
        v_bg /= np.linalg.norm(v_bg) + 1e-12
        dW_int = (W3_r1[interior_idx] - W3_fp[interior_idx])[:, active]
        proj = dW_int @ v_bg
        db_int = b3_r1[interior_idx] - b3_fp[interior_idx]
        r_vals.append(float(np.corrcoef(proj, db_int)[0, 1]) if np.std(db_int) > 1e-8 else 0.0)
        pct_vbg.append(100.0 * float(np.sum(proj ** 2) / (np.sum(dW_int ** 2) + 1e-12)))
        raw_rtn.append(float(np.sqrt(np.mean((W3_r0[interior_idx] - W3_fp[interior_idx]) ** 2))))
        raw_rep.append(float(np.sqrt(np.mean((W3_r1[interior_idx] - W3_fp[interior_idx]) ** 2))))
        func_rtn.append(float(np.sqrt(np.mean((h2_fp @ W3_r0.T + b3_fp - y_fp) ** 2))))
        func_rep.append(float(np.sqrt(np.mean((h2_fp @ W3_r1.T + b3_r1 - y_fp) ** 2))))

    wb = 0.18
    ax.bar(xc - 1.5 * wb, raw_rtn, width=wb * 0.9, color="#bdc1c6", label="Raw W3 RMSE (RTN)")
    ax.bar(xc - 0.5 * wb, raw_rep, width=wb * 0.9, color="#fbbc04", edgecolor="#202124", lw=0.7, label="Raw W3 RMSE (P2 Blind)")
    ax.bar(xc + 0.5 * wb, func_rtn, width=wb * 0.9, color="#4285f4", label="Functional W3 RMSE (RTN)")
    ax.bar(xc + 1.5 * wb, func_rep, width=wb * 0.9, color="#34a853", edgecolor="#202124", lw=0.7, label="Functional W3 RMSE (P2)")
    for i, (pct, rv) in enumerate(zip(pct_vbg, r_vals)):
        y_top = max(raw_rep[i], func_rtn[i]) + 0.0022
        ax.text(xc[i], y_top, f"{pct:.0f}% ∥ v_bg\nr={rv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#202124")
    ax.set_xticks(xc)
    ax.set_xticklabels([short_label(m) for m in CORE_SUBSET], fontweight="bold")
    ax.set_ylabel("RMSE (lower = closer to FP32)")
    ax.set_title("C. W3 Border-Pattern Nullspace Projection", fontweight="bold")
    ax.set_ylim(0, 0.088)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(ncol=2, fontsize=7.6, loc="upper center", frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_mechanistic_timestep_and_ablations.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 5 figures to {fig_dir}")


if __name__ == "__main__":
    res = collect_all_results()
    make_figures(res)
