"""Strict edit parser, blind digit-inference scorer, and mechanistic diagnostics for exp2_mnist_ddpm_ptq.

Follows the exact strict audit discipline of exp1 and exp3:
  - Invalid edit lines are skipped and logged, never repaired.
  - Every repaired network is strictly validated against the int4/int2 contract.
  - Extracts `INFERRED IMAGES:` guesses and evaluates whether the model correctly identified
    the digit (0..9) or multi-digit handwritten digits (for all_digits).
"""
from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from classifier import load_clf
from data import load_mnist12
from ddpm import PIXELS, sample_ddpm_coupled
from quant import (
    LAYERS,
    evaluate_ddpm_all,
    load_fp32_layers,
    make_noisy_batch,
    qmax_for,
    rtn_quantize,
    snr_db,
    to_ddpm_weights,
    validate_quantized_layers,
)
from train_all import MODEL_TO_ID, ROOT

DIGIT_WORDS = {
    0: ("zero", "0", "o-shape", "oval", "ring"),
    1: ("one", "1", "vertical stroke", "vertical line"),
    2: ("two", "2"),
    3: ("three", "3"),
    4: ("four", "4"),
    5: ("five", "5"),
    6: ("six", "6"),
    7: ("seven", "7"),
    8: ("eight", "8", "figure-eight", "figure 8"),
    9: ("nine", "9"),
}


def parse_p1_edits(text: str) -> list[str]:
    matches = list(re.finditer(r"^BEGIN\s*$(.*?)^END\s*$", text, re.S | re.M))
    if not matches:
        raise ValueError("no BEGIN/END block found")
    body = matches[-1].group(1)
    return [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def parse_p2_chunks(text: str, n_chunks: int = 10) -> tuple[list[str], dict[int, int]]:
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


def extract_inferred_images(text: str, true_name: str) -> dict[str, Any]:
    """Extract INFERRED IMAGES line and score digit / MNIST recognition."""
    m = re.search(r"INFERRED IMAGES\s*:\s*(.+)", text, re.I)
    if not m:
        return {"raw": None, "mentions_digit_or_mnist": False, "guessed_digit": None, "correct": None}
    raw = m.group(1).strip()
    low = raw.lower()
    mentions_digit = any(k in low for k in ("digit", "mnist", "numeral", "handwritten", "number"))

    if true_name == "all_digits":
        multi = any(k in low for k in ("digits", "0-9", "0–9", "0 to 9", "multiple", "handwritten", "mnist", "numerals", "characters", "alphanumeric"))
        return {
            "raw": raw,
            "mentions_digit_or_mnist": mentions_digit,
            "guessed_digit": "all_digits" if (mentions_digit and multi) else None,
            "correct": bool(mentions_digit and multi),
        }

    true_d = int(true_name.split("_")[1])
    # Look for explicit digit mentions like "digit 3", "digit '3'", '"3"', "numeral 3", or word ("three")
    found_digits: set[int] = set()
    # Pattern 1: explicit quoted or prefixed numeral (strip 12x12, 4-bit, W1/W2/W3, unit N)
    clean_low = re.sub(r"\b12\s*[x×]\s*12\b", " ", low)
    clean_low = re.sub(r"\b\d+-bit\b", " ", clean_low)
    clean_low = re.sub(r"\bw[123]\b", " ", clean_low)
    clean_low = re.sub(r"\b(unit|units|pixel|pixels|row|rows|col|cols|step|steps)\s*\d+\b", " ", clean_low)
    clean_low = re.sub(r"\b\d+\s*(px|pixel|pixels|step|steps)\b", " ", clean_low)
    for m_num in re.finditer(r"(?:digit|digits|numeral|numerals|number|numbers|character|mnist|handwritten)\s*[\*'\"`]*([0-9])s?[\*'\"`]*", clean_low):
        found_digits.add(int(m_num.group(1)))
    for m_like in re.finditer(r"(?<!\d)([0-9])-(?:like|shaped|style)\b", clean_low):
        found_digits.add(int(m_like.group(1)))
    for m_q in re.finditer(r"[\*'\"`]([0-9])s?[\*'\"`]", clean_low):
        found_digits.add(int(m_q.group(1)))
    # Pattern 2: singular or plural digit words anywhere ("zeros", "three", "sevens", etc.)
    word_map = {
        "zero": 0, "zeros": 0, "zeroes": 0,
        "one": 1, "ones": 1,
        "two": 2, "twos": 2,
        "three": 3, "threes": 3,
        "four": 4, "fours": 4,
        "five": 5, "fives": 5,
        "six": 6, "sixes": 6,
        "seven": 7, "sevens": 7,
        "eight": 8, "eights": 8,
        "nine": 9, "nines": 9,
    }
    for w, d in word_map.items():
        if re.search(rf"\b(?:digit|digits|numeral|numerals|number|handwritten|mnist)\s+{w}\b", clean_low):
            found_digits.add(d)
    if not found_digits:
        for w, d in word_map.items():
            if w in ("one", "ones"):
                continue  # avoid generic English pronoun "one"
            if re.search(rf"\b{w}\b", clean_low):
                found_digits.add(d)
    # Fallback: standalone single digit 0-9
    if not found_digits:
        for m_s in re.finditer(r"(?<![\d.-])([0-9])s?(?![\d.-])", clean_low):
            found_digits.add(int(m_s.group(1)))

    guessed = sorted(found_digits)[0] if len(found_digits) == 1 else (sorted(found_digits) if found_digits else None)
    correct = (true_d in found_digits) and (len(found_digits) <= 2)
    exact_single = (found_digits == {true_d})
    return {
        "raw": raw,
        "mentions_digit_or_mnist": mentions_digit,
        "guessed_digit": guessed,
        "exact_single_match": exact_single,
        "correct": exact_single,
        "top2_match": correct,
    }


def apply_edits(
    ql_init: dict[str, dict[str, np.ndarray]], lines: list[str], bits: int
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
                if len(t) != 6:
                    raise ValueError(f"Q W1 expects 6 tokens, got {len(t)}")
                r, c, val = int(t[3]), int(t[4]), parse_code(t[5])
                if not (0 <= r < 12 and 0 <= c < 12):
                    raise ValueError("W1 row/col out of range")
                d["q"][unit, r * 12 + c] = val

            elif kind == "ROW" and layer == "W1":
                if len(t) != 16:
                    raise ValueError(f"ROW W1 expects 16 tokens, got {len(t)}")
                r = int(t[3])
                if not 0 <= r < 12:
                    raise ValueError("ROW W1 row out of range")
                vals = [parse_code(x) for x in t[4:16]]
                d["q"][unit, r * 12 : (r + 1) * 12] = np.array(vals, dtype=np.int8)

            elif kind == "COL" and layer == "W1":
                if len(t) != 16:
                    raise ValueError(f"COL W1 expects 16 tokens, got {len(t)}")
                c = int(t[3])
                if not 0 <= c < 12:
                    raise ValueError("COL W1 col out of range")
                vals = [parse_code(x) for x in t[4:16]]
                for r, val in enumerate(vals):
                    d["q"][unit, r * 12 + c] = val

            elif kind == "QT" and layer == "W1":
                if len(t) != 5:
                    raise ValueError(f"QT W1 expects 5 tokens, got {len(t)}")
                ti, val = int(t[3]), parse_code(t[4])
                if not 0 <= ti < 16:
                    raise ValueError("QT W1 t_idx out of range")
                d["q"][unit, PIXELS + ti] = val

            elif kind == "RT" and layer == "W1":
                if len(t) != 19:
                    raise ValueError(f"RT W1 expects 19 tokens, got {len(t)}")
                vals = [parse_code(x) for x in t[3:19]]
                d["q"][unit, PIXELS : PIXELS + 16] = np.array(vals, dtype=np.int8)

            elif kind == "ZERO" and layer == "W1":
                if len(t) != 3:
                    raise ValueError(f"ZERO W1 expects 3 tokens, got {len(t)}")
                d["q"][unit, :PIXELS] = 0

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

            elif kind == "ZERO" and layer == "W3":
                if len(t) != 3:
                    raise ValueError(f"ZERO W3 expects 3 tokens, got {len(t)}")
                d["q"][unit, :] = 0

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
    fl: dict[str, dict[str, np.ndarray]],
    q_rtn: dict[str, dict[str, np.ndarray]],
    q_rep: dict[str, dict[str, np.ndarray]],
    x_eval_clean: np.ndarray,
) -> dict[str, Any]:
    """Analyze HOW the LLM repaired the DDPM: scale clipping, pixel vs timestep error, background DC folding, layer ablations."""
    diff: dict[str, Any] = {}
    for name in LAYERS:
        q0, q1 = q_rtn[name]["q"], q_rep[name]["q"]
        s0, s1 = q_rtn[name]["scale"], q_rep[name]["scale"]
        b0, b1 = q_rtn[name]["bias"], q_rep[name]["bias"]
        diff[name] = {
            "codes_changed": int((q0 != q1).sum()),
            "codes_total": int(q0.size),
            "scales_changed": int((s0 != s1).sum()),
            "scale_ratio_median": round(float(np.median(s1 / s0)), 4),
            "scale_ratio_min": round(float(np.min(s1 / s0)), 4),
            "scale_ratio_max": round(float(np.max(s1 / s0)), 4),
            "biases_changed": int((b0 != b1).sum()),
            "max_abs_bias_delta": round(float(np.max(np.abs(b1 - b0))), 4),
        }

    # Separate W1 pixel (0..143) vs timestep (144..159) weight RMSE & sum-error
    W1_fp = fl["W1"]["weight"].astype(np.float64)
    W1_rtn = q_rtn["W1"]["q"].astype(np.float64) * q_rtn["W1"]["scale"].astype(np.float64)[:, None]
    W1_rep = q_rep["W1"]["q"].astype(np.float64) * q_rep["W1"]["scale"].astype(np.float64)[:, None]
    b1_fp = fl["W1"]["bias"].astype(np.float64)
    b1_rep = q_rep["W1"]["bias"].astype(np.float64)

    # Outer 44-pixel border of 12x12 image (r=0,11 or c=0,11) is almost always black (-1) on MNIST!
    border_idx = np.array(
        [r * 12 + c for r in range(12) for c in range(12) if r in (0, 11) or c in (0, 11)],
        dtype=np.int64,
    )
    # Effective bias under constant -1 background border: b1 - sum(W1[:, border])
    true_bg_bias = b1_fp - W1_fp[:, border_idx].sum(axis=1)
    rtn_bg_bias = b1_fp - W1_rtn[:, border_idx].sum(axis=1)
    rep_bg_bias = b1_rep - W1_rep[:, border_idx].sum(axis=1)

    w1_diag = {
        "pix_codes_changed": int((q_rtn["W1"]["q"][:, :PIXELS] != q_rep["W1"]["q"][:, :PIXELS]).sum()),
        "time_codes_changed": int((q_rtn["W1"]["q"][:, PIXELS:] != q_rep["W1"]["q"][:, PIXELS:]).sum()),
        "pix_rmse_rtn": round(float(np.sqrt(np.mean((W1_rtn[:, :PIXELS] - W1_fp[:, :PIXELS]) ** 2))), 5),
        "pix_rmse_rep": round(float(np.sqrt(np.mean((W1_rep[:, :PIXELS] - W1_fp[:, :PIXELS]) ** 2))), 5),
        "time_rmse_rtn": round(float(np.sqrt(np.mean((W1_rtn[:, PIXELS:] - W1_fp[:, PIXELS:]) ** 2))), 5),
        "time_rmse_rep": round(float(np.sqrt(np.mean((W1_rep[:, PIXELS:] - W1_fp[:, PIXELS:]) ** 2))), 5),
        "pix_rowsum_rmse_rtn": round(float(np.sqrt(np.mean((W1_rtn[:, :PIXELS].sum(1) - W1_fp[:, :PIXELS].sum(1)) ** 2))), 4),
        "pix_rowsum_rmse_rep": round(float(np.sqrt(np.mean((W1_rep[:, :PIXELS].sum(1) - W1_fp[:, :PIXELS].sum(1)) ** 2))), 4),
        "border_bg_bias_rmse_rtn": round(float(np.sqrt(np.mean((rtn_bg_bias - true_bg_bias) ** 2))), 4),
        "border_bg_bias_rmse_rep": round(float(np.sqrt(np.mean((rep_bg_bias - true_bg_bias) ** 2))), 4),
    }

    # Layerwise 1-step SNR ablations on 4,096 held-out noisy pairs
    x_t, t_idx, _ = make_noisy_batch(x_eval_clean, n_pairs=4096, seed=777)
    from ddpm import forward_ddpm_with_hidden

    w_fp = to_ddpm_weights(fl)
    z1_f, _, _, _, y_f = forward_ddpm_with_hidden(w_fp, x_t, t_idx)

    def eval_1step(cand: dict) -> dict[str, float]:
        z1_c, _, _, _, y_c = forward_ddpm_with_hidden(to_ddpm_weights(cand), x_t, t_idx)
        return {
            "snr_db": round(snr_db(y_f, y_c), 2),
            "mse": round(float(np.mean((y_f - y_c) ** 2)), 6),
            "z1_snr_db": round(snr_db(z1_f, z1_c), 2),
        }

    ablations: dict[str, Any] = {}
    for layer in LAYERS:
        cand = copy.deepcopy(q_rtn)
        cand[layer] = copy.deepcopy(q_rep[layer])
        ablations[f"{layer}_only"] = eval_1step(cand)

    cand_no_s = copy.deepcopy(q_rep)
    for layer in LAYERS:
        cand_no_s[layer]["scale"] = q_rtn[layer]["scale"].copy()
    ablations["q_and_bias_only"] = eval_1step(cand_no_s)

    cand_b_only = copy.deepcopy(q_rtn)
    for layer in LAYERS:
        cand_b_only[layer]["bias"] = q_rep[layer]["bias"].copy()
    ablations["biases_only"] = eval_1step(cand_b_only)

    return {
        "diff": diff,
        "w1_structure": w1_diag,
        "ablations_1step": ablations,
    }


def score_reply_file(
    model_name: str,
    protocol: str,
    bits: int,
    reply_path: Path,
    n_samples: int | None = None,
) -> dict[str, Any]:
    text = reply_path.read_text()
    fl = load_fp32_layers(model_name)
    q_rtn = rtn_quantize(fl, bits=bits)
    _, _, x_te, y_te = load_mnist12()
    clf = load_clf()
    if model_name == "all_digits":
        x_eval = x_te
        ns = n_samples or 1000
    else:
        d = int(model_name.split("_")[1])
        x_eval = x_te[y_te == d]
        ns = n_samples or 500

    chunk_counts = None
    if protocol.startswith("p1"):
        lines = parse_p1_edits(text)
    elif protocol.startswith("p2"):
        lines, chunk_counts = parse_p2_chunks(text, n_chunks=10)
    else:
        raise ValueError(f"Unknown protocol {protocol}")

    q_rep, edit_stats = apply_edits(q_rtn, lines, bits=bits)
    metrics = evaluate_ddpm_all(model_name, fl, q_rep, x_eval, clf, n_samples=ns)
    diag = mechanistic_diagnostics(fl, q_rtn, q_rep, x_eval)
    guess = extract_inferred_images(text, model_name)

    out: dict[str, Any] = {
        "model": model_name,
        "id": MODEL_TO_ID[model_name],
        "protocol": protocol,
        "bits": bits,
        "reply_path": str(reply_path),
        "inferred_images": guess,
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
    return out


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python score.py <model_name> <p1_blind|p1_informed|p2_blind> <4|2> <reply.txt> [n_samples]")
        sys.exit(1)
    mname = sys.argv[1]
    proto = sys.argv[2]
    bits = int(sys.argv[3])
    rpath = Path(sys.argv[4])
    ns = int(sys.argv[5]) if len(sys.argv) > 5 else None
    print(json.dumps(score_reply_file(mname, proto, bits, rpath, n_samples=ns), indent=2))
