"""Strict edit parser, scorer, and mechanistic diagnostics for exp3_ppo_which_game_ptq.

Follows the same strict audit discipline as `exp1_smallcnn_ptq/llm/score.py`:
  - Invalid edit lines are skipped and counted, never repaired.
  - Every repaired network is strictly validated against the int4 contract
    (q in [-7, 7] integer, positive finite per-unit scales, finite biases).
  - Extracts `INFERRED GAME:` guesses and computes mechanistic diagnostics:
      * wall-border folding detection (border ch3 zeroing + b1 compensation accuracy)
      * game-specific constant-cell folding detection (Pong col9 ch2, Freeway row1 ch2, Pac-Man maze walls)
      * dead/unvisited cell zeroing
      * scale clipping ratio & outlier compression
      * W3 logit shift invariance (raw vs. centered logit SNR)
      * layerwise attribution (W1-only, W2-only, W3-only, scales+biases vs q-only ablations)
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from envs import (
    GAME_TO_ID,
    GAMES,
    border_wall_indices,
    collect_rollout_states,
    game_constant_indices,
    sample_generic_valid_states,
)
from quant import (
    LAYERS,
    ROOT,
    evaluate_all_metrics,
    evaluate_fidelity,
    forward_logits,
    load_fp32,
    qmax_for,
    rtn_quantize,
    validate_quantized_layers,
)


def parse_p1_edits(text: str) -> list[str]:
    """Extract edit lines from the last BEGIN ... END block in a P1 reply."""
    matches = list(re.finditer(r"^BEGIN\s*$(.*?)^END\s*$", text, re.S | re.M))
    if not matches:
        raise ValueError("no BEGIN/END block found")
    body = matches[-1].group(1)
    return [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def parse_p2_chunks(text: str, n_chunks: int = 10) -> tuple[list[str], dict[int, int]]:
    """Extract edit lines from BEGIN CHUNK k ... END CHUNK k blocks (last block per chunk wins)."""
    blocks: dict[int, str] = {}
    for m in re.finditer(r"^BEGIN CHUNK (\d+)\s*$(.*?)^END CHUNK \1\s*$", text, re.S | re.M):
        blocks[int(m.group(1))] = m.group(2)
    lines: list[str] = []
    counts: dict[int, int] = {}
    for k in range(1, n_chunks + 1):
        body = blocks.get(k, "")
        clines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        counts[k] = len(clines)
        lines.extend(clines)
    return lines, counts


def extract_inferred_game(text: str) -> tuple[str | None, str | None]:
    """Extract INFERRED GAME line and map to canonical game keyword (Frogger counts as freeway)."""
    m = re.search(r"INFERRED GAME\s*:\s*(.+)", text, re.I)
    if not m:
        return None, None
    raw = m.group(1).strip()
    low = raw.lower()
    mapped = None
    if "breakout" in low or "brick" in low or "arkanoid" in low:
        mapped = "breakout"
    elif "pong" in low:
        mapped = "pong"
    elif "pac-man" in low or "pacman" in low or "pac man" in low:
        mapped = "pacman"
    elif "freeway" in low or "frogger" in low or "crossy" in low or "road-crossing" in low or "traffic-crossing" in low:
        mapped = "freeway"
    return raw, mapped


def apply_edits(
    ql_init: dict[str, dict[str, np.ndarray]], lines: list[str], bits: int = 4
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Apply edit lines strictly; invalid lines are skipped and logged, never repaired."""
    qmax = qmax_for(bits)
    ql = copy.deepcopy(ql_init)
    st: dict[str, Any] = {"lines": len(lines), "applied": 0, "invalid": [], "by_kind": {}, "by_layer": {}}

    def parse_code(s: str) -> int:
        v = int(s)
        if not -qmax <= v <= qmax:
            raise ValueError(f"code {v} out of [-{qmax},{qmax}]")
        return v

    for ln in lines:
        # Strip optional inline comments after '#'
        clean = ln.split("#", 1)[0].strip()
        if not clean:
            continue
        t = clean.replace(",", " ").split()
        try:
            kind = t[0].upper()
            layer = t[1].upper()
            if layer not in LAYERS:
                raise ValueError(f"unknown layer {t[1]}")
            unit = int(t[2])
            d = ql[layer]
            out_dim = d["q"].shape[0]
            if not 0 <= unit < out_dim:
                raise ValueError(f"unit {unit} out of [0,{out_dim - 1}]")

            if kind == "Q" and layer == "W1":
                if len(t) != 7:
                    raise ValueError(f"Q W1 expects 7 tokens, got {len(t)}")
                ch, r, c, val = int(t[3]), int(t[4]), int(t[5]), parse_code(t[6])
                if not (0 <= ch < 5 and 0 <= r < 10 and 0 <= c < 10):
                    raise ValueError("W1 index out of range")
                idx = (r * 10 + c) * 5 + ch
                d["q"][unit, idx] = val

            elif kind == "ROW" and layer == "W1":
                if len(t) != 15:
                    raise ValueError(f"ROW W1 expects 15 tokens, got {len(t)}")
                ch, r = int(t[3]), int(t[4])
                if not (0 <= ch < 5 and 0 <= r < 10):
                    raise ValueError("ROW W1 ch/row out of range")
                vals = [parse_code(x) for x in t[5:15]]
                for c, val in enumerate(vals):
                    d["q"][unit, (r * 10 + c) * 5 + ch] = val

            elif kind == "COL" and layer == "W1":
                if len(t) != 15:
                    raise ValueError(f"COL W1 expects 15 tokens, got {len(t)}")
                ch, c = int(t[3]), int(t[4])
                if not (0 <= ch < 5 and 0 <= c < 10):
                    raise ValueError("COL W1 ch/col out of range")
                vals = [parse_code(x) for x in t[5:15]]
                for r, val in enumerate(vals):
                    d["q"][unit, (r * 10 + c) * 5 + ch] = val

            elif kind == "ZERO" and layer == "W1":
                if len(t) != 4:
                    raise ValueError(f"ZERO W1 expects 4 tokens, got {len(t)}")
                ch = int(t[3])
                if not 0 <= ch < 5:
                    raise ValueError("ZERO W1 ch out of range")
                d["q"][unit, ch::5] = 0

            elif kind == "Q" and layer in ("W2", "W3"):
                if len(t) != 5:
                    raise ValueError(f"Q {layer} expects 5 tokens, got {len(t)}")
                in_idx, val = int(t[3]), parse_code(t[4])
                if not 0 <= in_idx < d["q"].shape[1]:
                    raise ValueError("in_idx out of range")
                d["q"][unit, in_idx] = val

            elif kind == "R" and layer in ("W2", "W3"):
                in_dim = d["q"].shape[1]
                if len(t) != 3 + in_dim:
                    raise ValueError(f"R {layer} expects {3 + in_dim} tokens, got {len(t)}")
                vals = [parse_code(x) for x in t[3:]]
                d["q"][unit] = np.array(vals, dtype=np.int8)

            elif kind == "S":
                if len(t) != 4:
                    raise ValueError(f"S expects 4 tokens, got {len(t)}")
                s = float(t[3])
                if not (np.isfinite(s) and s > 0.0):
                    raise ValueError("scale must be positive finite float")
                d["scale"][unit] = np.float32(s)

            elif kind == "B":
                if len(t) != 4:
                    raise ValueError(f"B expects 4 tokens, got {len(t)}")
                b = float(t[3])
                if not np.isfinite(b):
                    raise ValueError("bias must be finite float")
                d["bias"][unit] = np.float32(b)

            else:
                raise ValueError(f"unknown edit command {kind} for {layer}")

            st["applied"] += 1
            st["by_kind"][kind] = st["by_kind"].get(kind, 0) + 1
            st["by_layer"][layer] = st["by_layer"].get(layer, 0) + 1
        except (ValueError, IndexError) as e:
            st["invalid"].append(f"{ln}  <- {e}")

    validate_quantized_layers(ql, bits=bits)
    return ql, st


def mechanistic_diagnostics(
    game: str,
    fl: dict[str, dict[str, np.ndarray]],
    q_rtn: dict[str, dict[str, np.ndarray]],
    q_rep: dict[str, dict[str, np.ndarray]],
    eval_states: np.ndarray,
) -> dict[str, Any]:
    """Analyze HOW the LLM repaired the quantized network (wall folding, scales, layer ablations)."""
    border_idx = border_wall_indices()
    const_idx = game_constant_indices(game)
    extra_const_idx = np.array(sorted(set(const_idx.tolist()) - set(border_idx.tolist())), dtype=np.int64)

    # 1. Diff stats per layer
    diff: dict[str, Any] = {}
    for name in LAYERS:
        q0, q1 = q_rtn[name]["q"], q_rep[name]["q"]
        s0, s1 = q_rtn[name]["scale"], q_rep[name]["scale"]
        b0, b1 = q_rtn[name]["bias"], q_rep[name]["bias"]
        changed = q0 != q1
        diff[name] = {
            "codes_changed": int(changed.sum()),
            "codes_total": int(q0.size),
            "scales_changed": int((s0 != s1).sum()),
            "scale_ratio_median": round(float(np.median(s1 / s0)), 4),
            "scale_ratio_min": round(float(np.min(s1 / s0)), 4),
            "biases_changed": int((b0 != b1).sum()),
            "max_abs_bias_delta": round(float(np.max(np.abs(b1 - b0))), 4),
        }

    # 2. Wall-border folding analysis on W1
    W1_fp = fl["W1"]["weight"].astype(np.float64)
    b1_fp = fl["W1"]["bias"].astype(np.float64)
    W1_rtn_eff = q_rtn["W1"]["q"].astype(np.float64) * q_rtn["W1"]["scale"].astype(np.float64)[:, None]
    W1_rep_eff = q_rep["W1"]["q"].astype(np.float64) * q_rep["W1"]["scale"].astype(np.float64)[:, None]
    b1_rep = q_rep["W1"]["bias"].astype(np.float64)

    border_q_rtn_nz = int(np.count_nonzero(q_rtn["W1"]["q"][:, border_idx]))
    border_q_rep_nz = int(np.count_nonzero(q_rep["W1"]["q"][:, border_idx]))
    units_border_zeroed = int(np.sum(np.all(q_rep["W1"]["q"][:, border_idx] == 0, axis=1)))

    # True constant contribution of border + b1 vs RTN vs repaired
    true_border_total = b1_fp + W1_fp[:, border_idx].sum(axis=1)
    rtn_border_total = b1_fp + W1_rtn_eff[:, border_idx].sum(axis=1)
    rep_border_total = b1_rep + W1_rep_eff[:, border_idx].sum(axis=1)

    border_err_rtn_l2 = float(np.sqrt(np.mean((rtn_border_total - true_border_total) ** 2)))
    border_err_rep_l2 = float(np.sqrt(np.mean((rep_border_total - true_border_total) ** 2)))

    # Full constant-cell (border + game-specific) error
    true_const_total = b1_fp + W1_fp[:, const_idx].sum(axis=1)
    rtn_const_total = b1_fp + W1_rtn_eff[:, const_idx].sum(axis=1)
    rep_const_total = b1_rep + W1_rep_eff[:, const_idx].sum(axis=1)
    const_err_rtn_l2 = float(np.sqrt(np.mean((rtn_const_total - true_const_total) ** 2)))
    const_err_rep_l2 = float(np.sqrt(np.mean((rep_const_total - true_const_total) ** 2)))

    extra_const_info: dict[str, Any] = {"count": int(len(extra_const_idx))}
    if len(extra_const_idx) > 0:
        extra_const_info["rtn_nz"] = int(np.count_nonzero(q_rtn["W1"]["q"][:, extra_const_idx]))
        extra_const_info["rep_nz"] = int(np.count_nonzero(q_rep["W1"]["q"][:, extra_const_idx]))
        extra_const_info["units_all_zeroed"] = int(np.sum(np.all(q_rep["W1"]["q"][:, extra_const_idx] == 0, axis=1)))

    # 3. Layerwise & component attribution ablations (on rollout eval_states)
    ablations: dict[str, Any] = {}
    for layer in LAYERS:
        cand = copy.deepcopy(q_rtn)
        cand[layer] = copy.deepcopy(q_rep[layer])
        ablations[f"{layer}_only"] = evaluate_fidelity(fl, cand, eval_states)

    # Bias+border-only vs scale+interior-q attribution on W1
    cand_b_only = copy.deepcopy(q_rtn)
    for layer in LAYERS:
        cand_b_only[layer]["bias"] = q_rep[layer]["bias"].copy()
    ablations["biases_only"] = evaluate_fidelity(fl, cand_b_only, eval_states)

    cand_q_only = copy.deepcopy(q_rtn)
    for layer in LAYERS:
        cand_q_only[layer]["q"] = q_rep[layer]["q"].copy()
    ablations["q_only"] = evaluate_fidelity(fl, cand_q_only, eval_states)

    cand_no_s = copy.deepcopy(q_rep)
    for layer in LAYERS:
        cand_no_s[layer]["scale"] = q_rtn[layer]["scale"].copy()
    ablations["q_and_bias_only"] = evaluate_fidelity(fl, cand_no_s, eval_states)

    return {
        "diff": diff,
        "wall_border": {
            "border_q_rtn_nonzero": border_q_rtn_nz,
            "border_q_rep_nonzero": border_q_rep_nz,
            "units_border_fully_zeroed": units_border_zeroed,
            "border_plus_b1_rmse_rtn": round(border_err_rtn_l2, 4),
            "border_plus_b1_rmse_rep": round(border_err_rep_l2, 4),
            "all_const_plus_b1_rmse_rtn": round(const_err_rtn_l2, 4),
            "all_const_plus_b1_rmse_rep": round(const_err_rep_l2, 4),
            "game_extra_const": extra_const_info,
        },
        "ablations_rollout": ablations,
    }


def score_reply_file(
    game: str,
    protocol: str,
    reply_path: Path,
    n_episodes: int = 200,
    n_states: int = 4096,
) -> dict[str, Any]:
    text = reply_path.read_text()
    fl = load_fp32(game)
    q_rtn = rtn_quantize(fl, bits=4)

    generic_states = sample_generic_valid_states(n=n_states, seed=0)
    eval_states = collect_rollout_states(game, lambda x, f=fl: forward_logits(f, x), n_states=n_states, seed=777)

    chunk_counts = None
    if protocol.startswith("p1"):
        lines = parse_p1_edits(text)
    elif protocol.startswith("p2"):
        lines, chunk_counts = parse_p2_chunks(text, n_chunks=10)
    else:
        raise ValueError(f"Unknown protocol {protocol}")

    q_rep, edit_stats = apply_edits(q_rtn, lines, bits=4)
    metrics = evaluate_all_metrics(game, fl, q_rep, generic_states, eval_states, n_episodes=n_episodes, seed=1000)
    diag = mechanistic_diagnostics(game, fl, q_rtn, q_rep, eval_states)
    raw_guess, mapped_guess = extract_inferred_game(text)

    out: dict[str, Any] = {
        "game": game,
        "id": GAME_TO_ID[game],
        "protocol": protocol,
        "reply_path": str(reply_path),
        "inferred_game_raw": raw_guess,
        "inferred_game_mapped": mapped_guess,
        "inferred_game_correct": (mapped_guess == game) if mapped_guess is not None else None,
        "edits": {
            "lines": edit_stats["lines"],
            "applied": edit_stats["applied"],
            "invalid_count": len(edit_stats["invalid"]),
            "invalid_samples": edit_stats["invalid"][:20],
            "by_kind": edit_stats["by_kind"],
            "by_layer": edit_stats["by_layer"],
        },
        "metrics": metrics,
        "diagnostics": diag,
    }
    if chunk_counts is not None:
        out["edits"]["chunk_line_counts"] = chunk_counts
    return out


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python score.py <game> <p1_blind|p1_informed|p2_blind> <reply.txt> [n_episodes]")
        sys.exit(1)
    game = sys.argv[1]
    proto = sys.argv[2]
    path = Path(sys.argv[3])
    n_ep = int(sys.argv[4]) if len(sys.argv) > 4 else 200
    res = score_reply_file(game, proto, path, n_episodes=n_ep)
    print(json.dumps(res, indent=2))
