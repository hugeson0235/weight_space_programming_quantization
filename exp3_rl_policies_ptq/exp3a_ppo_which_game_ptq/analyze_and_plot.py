"""Comprehensive evaluation, mechanistic diagnostics, and publication plots for exp3_ppo_which_game_ptq.

Reads:
  - results/baselines.json
  - runs/{p1_blind,p1_informed,p2_blind}_{game}_{nid}_gpt-6.2-astra_high/{reply.txt,state.json}

Writes:
  - results/all_results.json   (complete benchmark + mechanistic diagnostics + usage/audit)
  - figures/fig1_overview_4games.png
  - figures/fig2_fidelity_vs_return.png
  - figures/fig3_mechanistic_invariants.png
  - figures/fig4_layer_ablations_and_blind_vs_informed.png
  - figures/fig5_per_unit_z1_and_scales.png
"""
from __future__ import annotations

import copy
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

from envs import (
    GAME_TO_ID,
    GAMES,
    PACMAN_MAZE_WALLS,
    border_wall_indices,
    collect_rollout_states,
    game_constant_indices,
    sample_generic_valid_states,
)
from quant import (
    LAYERS,
    dequantize_layers,
    evaluate_all_metrics,
    evaluate_fidelity,
    forward_logits,
    forward_with_hidden,
    load_fp32,
    rtn_quantize,
    softmax_np,
)
from score import (
    apply_edits,
    extract_inferred_game,
    mechanistic_diagnostics,
    parse_p1_edits,
    parse_p2_chunks,
)

GAME_LABELS = {
    "breakout": "Breakout (a9f535cc)",
    "pong": "Pong (dfc6cb65)",
    "pacman": "Pac-Man (bdf99279)",
    "freeway": "Freeway (0bbcc3ea)",
}
SHORT_GAME = {"breakout": "Breakout", "pong": "Pong", "pacman": "Pac-Man", "freeway": "Freeway"}
PROTOCOLS = ("p1_blind", "p1_informed", "p2_blind")


def effective_action_agreement(game: str, lg_fp: np.ndarray, lg_q: np.ndarray) -> float:
    """Compute greedy action agreement collapsing game-equivalent stay actions (Breakout {0,1,2}, Pong {0,3,4})."""
    a_f = np.argmax(lg_fp, axis=-1).copy()
    a_q = np.argmax(lg_q, axis=-1).copy()
    if game == "breakout":
        a_f[np.isin(a_f, [0, 1, 2])] = 0
        a_q[np.isin(a_q, [0, 1, 2])] = 0
    elif game == "pong":
        a_f[np.isin(a_f, [0, 3, 4])] = 0
        a_q[np.isin(a_q, [0, 3, 4])] = 0
    return round(float(np.mean(a_f == a_q) * 100.0), 2)


def semantic_invariant_diagnostics(
    game: str,
    fl: dict[str, dict[str, np.ndarray]],
    q_rtn: dict[str, dict[str, np.ndarray]],
    q_rep: dict[str, dict[str, np.ndarray]],
    rollout_states: np.ndarray,
) -> dict[str, Any]:
    """Detect and quantify game-specific conservation-law repairs in W1 and W3."""
    W1_fp = fl["W1"]["weight"].astype(np.float64).reshape(32, 10, 10, 5)
    W1_rtn = (q_rtn["W1"]["q"].astype(np.float64) * q_rtn["W1"]["scale"].astype(np.float64)[:, None]).reshape(32, 10, 10, 5)
    W1_rep = (q_rep["W1"]["q"].astype(np.float64) * q_rep["W1"]["scale"].astype(np.float64)[:, None]).reshape(32, 10, 10, 5)

    # 1. Pre-activation z1 mean bias error and variance error on real rollout states
    z1_fp, _, _, _, lg_fp = forward_with_hidden(fl, rollout_states)
    z1_rtn, _, _, _, lg_rtn = forward_with_hidden(q_rtn, rollout_states)
    z1_rep, _, _, _, lg_rep = forward_with_hidden(q_rep, rollout_states)

    z1_mean_err_rtn = float(np.sqrt(np.mean((z1_rtn.mean(0) - z1_fp.mean(0)) ** 2)))
    z1_mean_err_rep = float(np.sqrt(np.mean((z1_rep.mean(0) - z1_fp.mean(0)) ** 2)))
    z1_std_err_rtn = float(np.sqrt(np.mean(((z1_rtn - z1_rtn.mean(0)) - (z1_fp - z1_fp.mean(0))) ** 2)))
    z1_std_err_rep = float(np.sqrt(np.mean(((z1_rep - z1_rep.mean(0)) - (z1_fp - z1_fp.mean(0))) ** 2)))

    # Per-unit z1 SNR
    per_unit_z1_rtn = []
    per_unit_z1_rep = []
    for u in range(32):
        sig = float(np.mean(z1_fp[:, u] ** 2))
        n_rtn = float(np.mean((z1_fp[:, u] - z1_rtn[:, u]) ** 2))
        n_rep = float(np.mean((z1_fp[:, u] - z1_rep[:, u]) ** 2))
        per_unit_z1_rtn.append(round(10.0 * np.log10(sig / max(n_rtn, 1e-12)), 2))
        per_unit_z1_rep.append(round(10.0 * np.log10(sig / max(n_rep, 1e-12)), 2))

    # 2. Constant-sum channel centering detection (sum_active(W1_rep - W1_fp) != 0, constant shift across active cells!)
    # For each channel ch in {0, 1, 2, 4}, check if the LLM applied a uniform shift to interior cells
    ch_shifts: dict[str, Any] = {}
    for ch in (0, 1, 2, 4):
        if game == "breakout" and ch == 0:
            coords = [(8, c) for c in range(1, 9)]
        elif game == "breakout" and ch == 1:
            coords = [(r, c) for r in range(1, 8) for c in range(1, 9)]
        elif game == "breakout" and ch == 2:
            coords = [(r, c) for r in range(1, 4) for c in range(1, 9)]
        elif game == "pong" and ch == 0:
            coords = [(r, 1) for r in range(1, 9)]
        elif game == "pong" and ch == 1:
            coords = [(r, c) for r in range(1, 9) for c in range(2, 9)]
        elif game == "pacman":
            coords = [(r, c) for r in range(1, 9) for c in range(1, 9) if (r, c) not in PACMAN_MAZE_WALLS]
        elif game == "freeway" and ch == 0:
            coords = [(r, c) for r in range(2, 9) for c in range(1, 9)]
        elif game == "freeway" and ch == 1:
            coords = [(r, c) for r in range(2, 8) for c in range(1, 9)]
        else:
            coords = [(r, c) for r in range(1, 9) for c in range(1, 9)]

        rs = np.array([p[0] for p in coords])
        cs = np.array([p[1] for p in coords])
        deltas = W1_rep[:, rs, cs, ch] - W1_fp[:, rs, cs, ch]  # (32, n_coords)
        mean_shift = deltas.mean(axis=1)  # (32,)
        std_shift = deltas.std(axis=1)
        # Significant constant shift: |mean_shift| > 0.35 and |mean_shift| > 1.2 * std_shift
        shifted_units = [
            int(u) for u in range(32)
            if abs(mean_shift[u]) > 0.35 and abs(mean_shift[u]) > 1.2 * std_shift[u]
        ]
        ch_shifts[f"ch{ch}"] = {
            "units_with_constant_shift": shifted_units,
            "count": len(shifted_units),
            "max_abs_shift": round(float(np.max(np.abs(mean_shift))), 3),
        }

    # 3. Freeway period-4 car-pair co-rounding error reduction
    period4_diag: dict[str, Any] = {}
    if game == "freeway":
        # For each lane r in 2..7 and phase p in 0..3, cars at (r, 1+p) and (r, 5+p) are ALWAYS active together!
        pair_fp = W1_fp[:, 2:8, 1:5, 1] + W1_fp[:, 2:8, 5:9, 1]
        pair_rtn = W1_rtn[:, 2:8, 1:5, 1] + W1_rtn[:, 2:8, 5:9, 1]
        pair_rep = W1_rep[:, 2:8, 1:5, 1] + W1_rep[:, 2:8, 5:9, 1]
        # Individual error vs paired sum error
        ind_rtn = float(np.sqrt(np.mean((W1_rtn[:, 2:8, 1:9, 1] - W1_fp[:, 2:8, 1:9, 1]) ** 2)))
        ind_rep = float(np.sqrt(np.mean((W1_rep[:, 2:8, 1:9, 1] - W1_fp[:, 2:8, 1:9, 1]) ** 2)))
        sum_rtn = float(np.sqrt(np.mean((pair_rtn - pair_fp) ** 2)))
        sum_rep = float(np.sqrt(np.mean((pair_rep - pair_fp) ** 2)))
        # Correlation of rounding errors between (r, c) and (r, c+4) — negative means anti-correlated co-rounding!
        e1_rtn = (W1_rtn[:, 2:8, 1:5, 1] - W1_fp[:, 2:8, 1:5, 1]).ravel()
        e2_rtn = (W1_rtn[:, 2:8, 5:9, 1] - W1_fp[:, 2:8, 5:9, 1]).ravel()
        e1_rep = (W1_rep[:, 2:8, 1:5, 1] - W1_fp[:, 2:8, 1:5, 1]).ravel()
        e2_rep = (W1_rep[:, 2:8, 5:9, 1] - W1_fp[:, 2:8, 5:9, 1]).ravel()
        corr_rtn = float(np.corrcoef(e1_rtn, e2_rtn)[0, 1])
        corr_rep = float(np.corrcoef(e1_rep, e2_rep)[0, 1])
        period4_diag = {
            "single_cell_rmse_rtn": round(ind_rtn, 4),
            "single_cell_rmse_rep": round(ind_rep, 4),
            "pair_sum_rmse_rtn": round(sum_rtn, 4),
            "pair_sum_rmse_rep": round(sum_rep, 4),
            "pair_error_corr_rtn": round(corr_rtn, 4),
            "pair_error_corr_rep": round(corr_rep, 4),
        }

    # 4. W3 shift-invariant logit-difference error vs raw W3 weight error
    W3_fp = fl["W3"]["weight"].astype(np.float64)
    W3_rtn = q_rtn["W3"]["q"].astype(np.float64) * q_rtn["W3"]["scale"].astype(np.float64)[:, None]
    W3_rep = q_rep["W3"]["q"].astype(np.float64) * q_rep["W3"]["scale"].astype(np.float64)[:, None]
    # Center across the 5 actions (axis=0) for each hidden input unit
    W3_fp_c = W3_fp - W3_fp.mean(axis=0, keepdims=True)
    W3_rtn_c = W3_rtn - W3_rtn.mean(axis=0, keepdims=True)
    W3_rep_c = W3_rep - W3_rep.mean(axis=0, keepdims=True)
    w3_raw_rmse_rtn = float(np.sqrt(np.mean((W3_rtn - W3_fp) ** 2)))
    w3_raw_rmse_rep = float(np.sqrt(np.mean((W3_rep - W3_fp) ** 2)))
    w3_centered_rmse_rtn = float(np.sqrt(np.mean((W3_rtn_c - W3_fp_c) ** 2)))
    w3_centered_rmse_rep = float(np.sqrt(np.mean((W3_rep_c - W3_fp_c) ** 2)))

    # 5. Effective action agreement
    eff_agree_rtn = effective_action_agreement(game, lg_fp, lg_rtn)
    eff_agree_rep = effective_action_agreement(game, lg_fp, lg_rep)

    return {
        "effective_action_agree_rtn_pct": eff_agree_rtn,
        "effective_action_agree_rep_pct": eff_agree_rep,
        "z1_rollout_mean_bias_rmse_rtn": round(z1_mean_err_rtn, 4),
        "z1_rollout_mean_bias_rmse_rep": round(z1_mean_err_rep, 4),
        "z1_rollout_centered_rmse_rtn": round(z1_std_err_rtn, 4),
        "z1_rollout_centered_rmse_rep": round(z1_std_err_rep, 4),
        "per_unit_z1_snr_rtn_db": per_unit_z1_rtn,
        "per_unit_z1_snr_rep_db": per_unit_z1_rep,
        "w1_scale_ratios": [round(float(x), 4) for x in (q_rep["W1"]["scale"] / q_rtn["W1"]["scale"])],
        "channel_constant_shifts": ch_shifts,
        "freeway_period4_corounding": period4_diag,
        "w3_logit_diff": {
            "raw_rmse_rtn": round(w3_raw_rmse_rtn, 4),
            "raw_rmse_rep": round(w3_raw_rmse_rep, 4),
            "centered_rmse_rtn": round(w3_centered_rmse_rtn, 4),
            "centered_rmse_rep": round(w3_centered_rmse_rep, 4),
        },
    }


def collect_all_results(n_episodes: int = 200, n_states: int = 4096) -> dict[str, Any]:
    baselines = json.loads((ROOT / "results" / "baselines.json").read_text())
    generic_states = sample_generic_valid_states(n=n_states, seed=0)
    runs_root = ROOT / "runs"

    all_res: dict[str, Any] = {
        "baselines": baselines,
        "llm_runs": {},
    }

    for game in GAMES:
        nid = GAME_TO_ID[game]
        fl = load_fp32(game)
        q_rtn = rtn_quantize(fl, bits=4)
        eval_states = collect_rollout_states(game, lambda x, f=fl: forward_logits(f, x), n_states=n_states, seed=777)

        # Also compute effective action agreement for baselines
        _, _, _, _, lg_fp = forward_with_hidden(fl, eval_states)
        all_res["llm_runs"][game] = {}

        for proto in PROTOCOLS:
            rdir = runs_root / f"{proto}_{game}_{nid}_gpt-6.2-astra_high"
            rp = rdir / "reply.txt"
            sp = rdir / "state.json"
            if not rp.exists():
                print(f"WARNING: missing {rp}")
                continue
            text = rp.read_text()
            state = json.loads(sp.read_text()) if sp.exists() else {}
            if proto.startswith("p1"):
                lines = parse_p1_edits(text)
                chunk_counts = None
            else:
                lines, chunk_counts = parse_p2_chunks(text, n_chunks=10)
            q_rep, edit_stats = apply_edits(q_rtn, lines, bits=4)
            metrics = evaluate_all_metrics(game, fl, q_rep, generic_states, eval_states, n_episodes=n_episodes, seed=1000)
            diag = mechanistic_diagnostics(game, fl, q_rtn, q_rep, eval_states)
            sem = semantic_invariant_diagnostics(game, fl, q_rtn, q_rep, eval_states)
            raw_guess, mapped_guess = extract_inferred_game(text)

            entry = {
                "game": game,
                "id": nid,
                "protocol": proto,
                "run_dir": str(rdir.relative_to(ROOT)),
                "inferred_game_raw": raw_guess,
                "inferred_game_mapped": mapped_guess,
                "inferred_game_correct": (mapped_guess == game) if mapped_guess is not None else None,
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
                "semantic_diagnostics": sem,
            }
            all_res["llm_runs"][game][proto] = entry
            fr = metrics["fidelity_rollout"]
            eg = metrics["episodes_greedy"]["mean_return"]
            es = metrics["episodes_sample"]["mean_return"]
            print(
                f"{game:8s} | {proto:11s} | guess={str(mapped_guess):7s} | "
                f"edits={edit_stats['applied']:4d}/{edit_stats['lines']:4d} (inv={len(edit_stats['invalid'])}) | "
                f"RollAgr={fr['greedy_agree_pct']:5.2f}% (eff={sem['effective_action_agree_rep_pct']:5.2f}%) "
                f"KL={fr['kl_fp32_to_q']:5.3f} SNR={fr['logit_snr_centered_db']:5.2f}dB z1={fr['z1_snr_db']:5.2f}dB | "
                f"RetG={eg:6.2f} RetS={es:6.2f}"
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
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    baselines = all_res["baselines"]["games"]
    llm = all_res["llm_runs"]

    # -------------------------------------------------------------------------
    # Figure 1: 4-game overview — Rollout Greedy Agreement %, KL, Centered SNR, and Episode Return
    # -------------------------------------------------------------------------
    methods = [
        ("rtn_int4", "RTN int4", "#9aa0a6", "base"),
        ("wall_folded_rtn", "Wall-Fold RTN", "#7baaf7", "base"),
        ("all_const_folded_rtn", "All-Const RTN", "#4285f4", "base"),
        ("wall_folded_squant", "Wall-Fold SQuant", "#1a73e8", "base"),
        ("p1_blind", "Astra P1 Blind", "#fbbc04", "llm"),
        ("p1_informed", "Astra P1 Informed", "#f29900", "llm"),
        ("p2_blind", "Astra P2 Blind (10-ch)", "#ea4335", "llm"),
        ("rollout_calibrated_oracle", "Calib. Oracle (4k states)", "#34a853", "base"),
    ]

    def get_metric(g: str, key: str, src: str, kind: str) -> float:
        obj = baselines[g]["methods"][key] if src == "base" else llm[g][key]["metrics"]
        if kind == "agree":
            return obj["fidelity_rollout"]["greedy_agree_pct"]
        if kind == "kl":
            return obj["fidelity_rollout"]["kl_fp32_to_q"]
        if kind == "snr":
            return obj["fidelity_rollout"]["logit_snr_centered_db"]
        if kind == "ret_norm":
            fp = baselines[g]["methods"]["fp32"]["episodes_greedy"]["mean_return"]
            rnd = baselines[g]["random_policy"]["mean_return"]
            val = obj["episodes_greedy"]["mean_return"]
            return 100.0 * (val - rnd) / max(1e-6, fp - rnd)
        return 0.0

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    panel_specs = [
        ("agree", "On-Policy Greedy Action Agreement (%)", "Agreement (%)", (0, 105)),
        ("snr", "Mean-Centered Logit SNR (dB, higher is better)", "SNR (dB)", None),
        ("kl", "Policy KL Divergence KL(FP32 || Q) (log scale, lower is better)", "KL Divergence", None),
        ("ret_norm", "Normalized Greedy Episode Return (% of FP32 vs Random)", "Normalized Return (%)", (-10, 125)),
    ]

    x = np.arange(len(GAMES))
    w = 0.095
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * w

    for ax, (kind, title, ylabel, ylim) in zip(axes.flat, panel_specs):
        for idx, (mkey, mlabel, color, src) in enumerate(methods):
            vals = [get_metric(g, mkey, src, kind) for g in GAMES]
            hatch = "//" if mkey == "rollout_calibrated_oracle" else None
            edge = "#202124" if src == "llm" else "none"
            lw = 0.9 if src == "llm" else 0.0
            ax.bar(x + offsets[idx], vals, width=w * 0.92, label=mlabel, color=color, edgecolor=edge, linewidth=lw, hatch=hatch)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_GAME[g] for g in GAMES], fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        if kind == "kl":
            ax.set_yscale("log")
        if ylim is not None:
            ax.set_ylim(*ylim)
        if kind == "ret_norm":
            ax.axhline(100.0, color="#34a853", linestyle=":", linewidth=1.2, alpha=0.8)
            ax.axhline(0.0, color="#5f6368", linestyle="-", linewidth=0.8, alpha=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        "Tool-Free Weight-Space Quantization Repair of 4 Blind PPO Policies (gpt-6.2-astra, int4)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "fig1_overview_4games.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Raw Episode Returns (Greedy + Sampled with SE) per game
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    ret_methods = [
        ("fp32", "FP32", "#202124", "base"),
        ("rtn_int4", "RTN int4", "#9aa0a6", "base"),
        ("wall_folded_rtn", "Wall-Fold", "#7baaf7", "base"),
        ("all_const_folded_rtn", "All-Const", "#4285f4", "base"),
        ("wall_folded_squant", "SQuant", "#1a73e8", "base"),
        ("p1_blind", "P1 Blind", "#fbbc04", "llm"),
        ("p1_informed", "P1 Inf.", "#f29900", "llm"),
        ("p2_blind", "P2 Blind", "#ea4335", "llm"),
        ("rollout_calibrated_oracle", "Oracle", "#34a853", "base"),
    ]
    for ax, g in zip(axes, GAMES):
        ys_g, ses_g, ys_s, cols, lbls = [], [], [], [], []
        for mkey, mlbl, col, src in ret_methods:
            obj = baselines[g]["methods"][mkey] if src == "base" else llm[g][mkey]["metrics"]
            ys_g.append(obj["episodes_greedy"]["mean_return"])
            ses_g.append(obj["episodes_greedy"]["se_return"])
            ys_s.append(obj["episodes_sample"]["mean_return"])
            cols.append(col)
            lbls.append(mlbl)
        y_pos = np.arange(len(ret_methods))
        ax.barh(y_pos - 0.18, ys_g, height=0.35, xerr=ses_g, color=cols, alpha=0.92, label="Greedy", capsize=2)
        ax.barh(y_pos + 0.18, ys_s, height=0.35, color=cols, alpha=0.45, hatch="..", edgecolor="#333333", linewidth=0.4, label="Sampled")
        rnd = baselines[g]["random_policy"]["mean_return"]
        ax.axvline(rnd, color="#d93025", linestyle="--", linewidth=1.0, alpha=0.7, label=f"Random ({rnd:.2f})")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(lbls, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(GAME_LABELS[g], fontweight="bold")
        ax.set_xlabel("Mean Episode Return (200 eps)")
        ax.grid(axis="x", alpha=0.25, linestyle="--")
    handles, labels = axes[0].get_legend_handles_labels()
    # Replace game-specific random value label with generic label in shared legend
    labels = ["Random Policy (dashed line)" if l.startswith("Random") else l for l in labels]
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Reconstructed 10x10 Grid Environment Episode Returns (Greedy vs. Sampled Softmax, 200 Episodes)", fontsize=12, fontweight="bold", y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(fig_dir / "fig2_fidelity_vs_return.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Mechanistic Invariants — Rollout vs. Generic SNR (Proving Game-Physics Exploitation!)
    #           + Pre-activation z1 bias error collapse + Freeway period-4 pair error correlation
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Rollout SNR vs Generic SNR for P1 Blind, P2 Blind, SQuant, Calib Oracle
    ax = axes[0]
    markers = {"breakout": "o", "pong": "s", "pacman": "^", "freeway": "D"}
    mstyles = [
        ("rtn_int4", "RTN int4", "#9aa0a6", "base"),
        ("wall_folded_squant", "Wall-Fold SQuant", "#1a73e8", "base"),
        ("p1_blind", "Astra P1 Blind", "#fbbc04", "llm"),
        ("p2_blind", "Astra P2 Blind", "#ea4335", "llm"),
        ("rollout_calibrated_oracle", "Calib. Oracle", "#34a853", "base"),
    ]
    for mkey, mlbl, col, src in mstyles:
        xs, ys = [], []
        for g in GAMES:
            obj = baselines[g]["methods"][mkey] if src == "base" else llm[g][mkey]["metrics"]
            xs.append(obj["fidelity_generic"]["logit_snr_centered_db"])
            ys.append(obj["fidelity_rollout"]["logit_snr_centered_db"])
            ax.scatter(xs[-1], ys[-1], color=col, marker=markers[g], s=75, edgecolor="#202124", linewidth=0.7, zorder=4)
        ax.plot([], [], color=col, marker="o", linestyle="none", label=mlbl, markersize=7)
    for g in GAMES:
        ax.plot([], [], color="#5f6368", marker=markers[g], linestyle="none", label=f"({SHORT_GAME[g]})", markersize=6)
    ax.plot([-9, 25], [-9, 25], linestyle="--", color="#5f6368", alpha=0.5, linewidth=1.0)
    ax.set_xlim(-9, 25)
    ax.set_ylim(-9, 22)
    ax.set_xlabel("Generic Multi-Object Valid States Logit SNR (dB)")
    ax.set_ylabel("Game-Realistic On-Policy Logit SNR (dB)")
    ax.set_title("A. Game-Invariant Specialization\n(Above diagonal = exploits game conservation laws)", fontweight="bold")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(ncol=2, fontsize=7.5, loc="lower right")

    # Panel B: z1 Pre-activation mean-bias RMSE (RTN -> P1 Blind -> P2 Blind)
    ax = axes[1]
    xg = np.arange(len(GAMES))
    bw = 0.25
    b_rtn = [llm[g]["p1_blind"]["semantic_diagnostics"]["z1_rollout_mean_bias_rmse_rtn"] for g in GAMES]
    b_p1 = [llm[g]["p1_blind"]["semantic_diagnostics"]["z1_rollout_mean_bias_rmse_rep"] for g in GAMES]
    b_p2 = [llm[g]["p2_blind"]["semantic_diagnostics"]["z1_rollout_mean_bias_rmse_rep"] for g in GAMES]
    ax.bar(xg - bw, b_rtn, width=bw * 0.9, label="RTN int4", color="#9aa0a6")
    ax.bar(xg, b_p1, width=bw * 0.9, label="Astra P1 Blind", color="#fbbc04", edgecolor="#202124", lw=0.7)
    ax.bar(xg + bw, b_p2, width=bw * 0.9, label="Astra P2 Blind", color="#ea4335", edgecolor="#202124", lw=0.7)
    ax.set_xticks(xg)
    ax.set_xticklabels([SHORT_GAME[g] for g in GAMES], fontweight="bold")
    ax.set_ylabel("z1 Mean-Bias RMSE across 32 Units")
    ax.set_title("B. Constant-Input & Offset Bias Error\n(Pre-tanh mean drift on rollout states)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8)

    # Panel C: W3 Centered (Logit-Difference) RMSE vs Raw RMSE (RTN -> P1 Blind -> P2 Blind)
    ax = axes[2]
    c_rtn = [llm[g]["p1_blind"]["semantic_diagnostics"]["w3_logit_diff"]["centered_rmse_rtn"] for g in GAMES]
    c_p1 = [llm[g]["p1_blind"]["semantic_diagnostics"]["w3_logit_diff"]["centered_rmse_rep"] for g in GAMES]
    c_p2 = [llm[g]["p2_blind"]["semantic_diagnostics"]["w3_logit_diff"]["centered_rmse_rep"] for g in GAMES]
    ax.bar(xg - bw, c_rtn, width=bw * 0.9, label="RTN int4", color="#9aa0a6")
    ax.bar(xg, c_p1, width=bw * 0.9, label="Astra P1 Blind", color="#fbbc04", edgecolor="#202124", lw=0.7)
    ax.bar(xg + bw, c_p2, width=bw * 0.9, label="Astra P2 Blind", color="#ea4335", edgecolor="#202124", lw=0.7)
    ax.set_xticks(xg)
    ax.set_xticklabels([SHORT_GAME[g] for g in GAMES], fontweight="bold")
    ax.set_ylabel("Centered W3 Weight RMSE")
    ax.set_title("C. Joint Logit-Difference Rounding in W3\n(Action-centered error driving softmax)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_mechanistic_invariants.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 4: Layerwise Attribution Ablations (P2 Blind) + Blind vs Informed P1 Delta
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))

    # Panel A: Layerwise ablations of P2 Blind (RTN, W1_only, W2_only, W3_only, Full P2 Blind)
    ax = axes[0]
    abl_keys = [
        ("rtn", "RTN int4", "#9aa0a6"),
        ("W1_only", "P2 W1 only", "#4285f4"),
        ("W2_only", "P2 W2 only", "#a142f4"),
        ("W3_only", "P2 W3 only", "#24c1e0"),
        ("q_and_bias_only", "P2 q+b (RTN scales)", "#fbbc04"),
        ("full", "Full P2 Blind", "#ea4335"),
    ]
    bw = 0.13
    offs = (np.arange(len(abl_keys)) - (len(abl_keys) - 1) / 2.0) * bw
    for idx, (ak, albl, col) in enumerate(abl_keys):
        vals = []
        for g in GAMES:
            if ak == "rtn":
                vals.append(baselines[g]["methods"]["rtn_int4"]["fidelity_rollout"]["logit_snr_centered_db"])
            elif ak == "full":
                vals.append(llm[g]["p2_blind"]["metrics"]["fidelity_rollout"]["logit_snr_centered_db"])
            else:
                vals.append(llm[g]["p2_blind"]["diagnostics"]["ablations_rollout"][ak]["logit_snr_centered_db"])
        ax.bar(xg + offs[idx], vals, width=bw * 0.9, label=albl, color=col, edgecolor="#202124" if ak == "full" else "none", lw=0.7)
    ax.set_xticks(xg)
    ax.set_xticklabels([SHORT_GAME[g] for g in GAMES], fontweight="bold")
    ax.set_ylabel("On-Policy Centered Logit SNR (dB)")
    ax.set_title("A. P2 Blind Layer & Parameter-Type Attribution", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(ncol=2, fontsize=8)

    # Panel B: Blind P1 vs Informed P1 vs Blind P2 (Rollout SNR dB)
    ax = axes[1]
    bw = 0.24
    s_p1b = [llm[g]["p1_blind"]["metrics"]["fidelity_rollout"]["logit_snr_centered_db"] for g in GAMES]
    s_p1i = [llm[g]["p1_informed"]["metrics"]["fidelity_rollout"]["logit_snr_centered_db"] for g in GAMES]
    s_p2b = [llm[g]["p2_blind"]["metrics"]["fidelity_rollout"]["logit_snr_centered_db"] for g in GAMES]
    s_ora = [baselines[g]["methods"]["rollout_calibrated_oracle"]["fidelity_rollout"]["logit_snr_centered_db"] for g in GAMES]
    ax.bar(xg - 1.5 * bw * 0.85, s_p1b, width=bw * 0.8, label="P1 Blind (1 turn)", color="#fbbc04", edgecolor="#202124", lw=0.7)
    ax.bar(xg - 0.5 * bw * 0.85, s_p1i, width=bw * 0.8, label="P1 Informed (1 turn)", color="#f29900", edgecolor="#202124", lw=0.7)
    ax.bar(xg + 0.5 * bw * 0.85, s_p2b, width=bw * 0.8, label="P2 Blind (10 chunks)", color="#ea4335", edgecolor="#202124", lw=0.7)
    ax.bar(xg + 1.5 * bw * 0.85, s_ora, width=bw * 0.8, label="Calib. Oracle (4k states)", color="#34a853", hatch="//")
    ax.set_xticks(xg)
    ax.set_xticklabels([SHORT_GAME[g] for g in GAMES], fontweight="bold")
    ax.set_ylabel("On-Policy Centered Logit SNR (dB)")
    ax.set_title("B. Blind vs. Game-Informed P1 & Chunked P2 Scaling", fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_layer_ablations_and_blind_vs_informed.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 5: Per-unit z1 SNR improvement across all 32 W1 hidden units (RTN vs P1 Blind vs P2 Blind)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15, 7.5), sharex=True)
    units = np.arange(32)
    for ax, g in zip(axes.flat, GAMES):
        z_rtn = llm[g]["p2_blind"]["semantic_diagnostics"]["per_unit_z1_snr_rtn_db"]
        z_p1 = llm[g]["p1_blind"]["semantic_diagnostics"]["per_unit_z1_snr_rep_db"]
        z_p2 = llm[g]["p2_blind"]["semantic_diagnostics"]["per_unit_z1_snr_rep_db"]
        sr_p2 = llm[g]["p2_blind"]["semantic_diagnostics"]["w1_scale_ratios"]
        ax.plot(units, z_rtn, "o-", color="#9aa0a6", markersize=4, linewidth=1.2, label="RTN int4")
        ax.plot(units, z_p1, "s-", color="#fbbc04", markersize=4, linewidth=1.3, label="Astra P1 Blind")
        ax.plot(units, z_p2, "^-", color="#ea4335", markersize=4.5, linewidth=1.6, label="Astra P2 Blind")
        # Highlight units where P2 changed scale (clipping/centering)
        clipped = [u for u, r in enumerate(sr_p2) if abs(r - 1.0) > 1e-3]
        if clipped:
            ax.scatter(clipped, [z_p2[u] for u in clipped], s=70, facecolors="none", edgecolors="#1a73e8", linewidths=1.5, zorder=5, label=f"P2 scale edited ({len(clipped)}/32)")
        ax.set_title(f"{GAME_LABELS[g]} — W1 Pre-Activation z1 SNR by Unit", fontweight="bold")
        ax.set_ylabel("z1 SNR (dB)")
        ax.grid(alpha=0.25, linestyle="--")
        ax.legend(fontsize=7.5, loc="lower right")
    axes[1, 0].set_xlabel("W1 Hidden Unit Index (0..31)")
    axes[1, 1].set_xlabel("W1 Hidden Unit Index (0..31)")
    fig.suptitle("Per-Unit W1 Pre-Activation SNR Recovery (32 Hidden Units × 4 PPO Policies)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_per_unit_z1_and_scales.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 5 figures to {fig_dir}")


if __name__ == "__main__":
    res = collect_all_results(n_episodes=200, n_states=4096)
    make_figures(res)
