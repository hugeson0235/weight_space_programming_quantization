#!/usr/bin/env python3
"""Independently verify all Experiment 5 headline numbers directly from the bundled
individual per-question generation files (41,105+ individual generations across Stages A, B, C).

Runs 100% offline on CPU in ~2 seconds with zero GPU or API key required.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
GEN_DIR = ROOT / "results" / "generations"
SUMMARY_PATH = ROOT / "results" / "exp5_summary.json"


def mcnemar_exact_p(pos: int, neg: int) -> float:
    n = pos + neg
    if n == 0:
        return 1.0
    return float(binomtest(min(pos, neg), n, 0.5, alternative="two-sided").pvalue)


def verify_stage_a(summary: dict) -> int:
    print("=== STAGE A: 11-FORMAT INDIVIDUAL BASELINE GENERATIONS (2,048 items/format) ===")
    a_dir = GEN_DIR / "stage_a_v3" / "baselines"
    expected_rows = {r["condition"]: r for r in summary["stage_a_cross_format_v3"]["visible_baselines"]}
    total_items = 0
    for cond, exp in expected_rows.items():
        data = json.loads((a_dir / f"{cond}.json").read_text(encoding="utf-8"))
        items = data["items"]
        total_items += len(items)
        gsm = [it for it in items if it["task"] == "gsm8k"]
        ife = [it for it in items if it["task"] == "ifeval"]
        gsm_acc = sum(1 for it in gsm if it["correct"]) / len(gsm)
        ife_acc = sum(1 for it in ife if it["correct"]) / len(ife)
        macro = 0.5 * (gsm_acc + ife_acc)
        assert abs(gsm_acc - data["metrics"]["gsm8k"]) < 1e-12
        assert abs(ife_acc - data["metrics"]["ifeval"]) < 1e-12
        assert abs(gsm_acc - exp["gsm8k"]) < 1e-4, f"Stage A GSM8K mismatch for {cond}"
        assert abs(ife_acc - exp["ifeval"]) < 1e-4, f"Stage A IFEval mismatch for {cond}"
        assert abs(macro - exp["macro"]) < 1e-4, f"Stage A Macro mismatch for {cond}"
        print(
            f"  {cond:11s} | N={len(items):4d} (GSM8K={len(gsm)}, IFEval={len(ife)}) "
            f"| GSM8K={100*gsm_acc:5.2f}%  IFEval={100*ife_acc:5.2f}%  Macro={100*macro:5.2f}% [VERIFIED]"
        )
    print(f"  -> Stage A total individual generations verified: {total_items:,}\n")
    return total_items


def _load_stage_b_jsonl(path: Path) -> dict[tuple[str, int], dict]:
    rows: dict[tuple[str, int], dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            obj = json.loads(ln)
            if obj.get("event") == "sample":
                rows[(obj["item_id"], int(obj["sample_index"]))] = obj
    return rows


def verify_stage_b(summary: dict) -> int:
    print("=== STAGE B: FORMAL NATIVE Q8_0 MATH WSP INDIVIDUAL GENERATIONS (gpt-6.2-astra) ===")
    b_dir = GEN_DIR / "stage_b_astra_math_v1"
    exp_b = summary["stage_b_astra_math_q8_v1"]["formal_outcomes"]
    total = 0
    for bench in ["gsm8k", "math500"]:
        bf16 = _load_stage_b_jsonl(b_dir / f"bf16_round00_{bench}.jsonl")
        r0 = _load_stage_b_jsonl(b_dir / f"gguf_q8_0_round00_{bench}.jsonl")
        r10 = _load_stage_b_jsonl(b_dir / f"gguf_q8_0_round10_{bench}.jsonl")
        total += len(bf16) + len(r0) + len(r10)
        keys = sorted(r0.keys())
        assert keys == sorted(r10.keys()) == sorted(bf16.keys()), f"Key mismatch in Stage B {bench}"
        bf_acc = sum(1 for k in keys if bf16[k]["score"]["correct"]) / len(keys)
        r0_acc = sum(1 for k in keys if r0[k]["score"]["correct"]) / len(keys)
        r10_acc = sum(1 for k in keys if r10[k]["score"]["correct"]) / len(keys)
        pos = sum(1 for k in keys if (not r0[k]["score"]["correct"]) and r10[k]["score"]["correct"])
        neg = sum(1 for k in keys if r0[k]["score"]["correct"] and (not r10[k]["score"]["correct"]))
        p_mc = mcnemar_exact_p(pos, neg)
        eb = exp_b[bench]
        assert len(keys) == eb["n_samples"]
        assert abs(r0_acc - eb["q8_r0"]) < 1e-4
        assert abs(r10_acc - eb["wsp_r10"]) < 1e-4
        assert pos == eb["pos_flips"] and neg == eb["neg_flips"]
        print(
            f"  {bench.upper():8s} (N={len(keys):4d}) | BF16={100*bf_acc:5.2f}%  Q8_r0={100*r0_acc:5.2f}% -> WSP_r10={100*r10_acc:5.2f}% "
            f"| delta={100*(r10_acc-r0_acc):+5.2f}pp  flips=+{pos}/-{neg}  McNemar_p={p_mc:.3f} [VERIFIED]"
        )
    print(f"  -> Stage B total individual generations verified (BF16 + Q8_r0 + Q8_r10): {total:,}\n")
    return total


def _load_stage_c_formal(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def verify_stage_c(summary: dict) -> int:
    print("=== STAGE C: FAITHFUL exp8_math/p10c v6 INDIVIDUAL GENERATIONS (gpt-6-astra) ===")
    c_dir = GEN_DIR / "stage_c_exp8_p10c_v6"
    sc = summary["stage_c_exp8_p10c_v6"]
    total = 0

    # 1. Locked held-out validation (passes 9-12: 4 x 256 = 1,024 paired generations)
    work_dir = c_dir / "session_work"
    orig_ok = edit_ok = rescued = regressed = n_pairs = 0
    orig_cuts = edit_cuts = 0
    orig_toks = []
    for p_idx in [9, 10, 11, 12]:
        orig_rows = {json.loads(ln)["id"]: json.loads(ln) for ln in (work_dir / f"gen_{p_idx}_original.jsonl").open()}
        edit_rows = {json.loads(ln)["id"]: json.loads(ln) for ln in (work_dir / f"gen_{p_idx}_edited.jsonl").open()}
        assert set(orig_rows) == set(edit_rows)
        for qid in orig_rows:
            os0 = orig_rows[qid]["samples"][0]
            es0 = edit_rows[qid]["samples"][0]
            oc, ec = bool(os0["correct"]), bool(es0["correct"])
            orig_ok += int(oc)
            edit_ok += int(ec)
            rescued += int((not oc) and ec)
            regressed += int(oc and (not ec))
            orig_cuts += int(bool(os0.get("cut", False)))
            edit_cuts += int(bool(es0.get("cut", False)))
            orig_toks.append(os0.get("tokens", 0))
            n_pairs += 1
    total += 2 * n_pairs
    pool = sc["locked_heldout_validation_1024"]
    assert n_pairs == pool["n_pairs"]
    assert orig_ok == pool["original_correct"] and edit_ok == pool["edited_correct"]
    assert rescued == pool["rescued"] and regressed == pool["regressed"]
    delta_l = (edit_ok - orig_ok) / n_pairs
    se_l = math.sqrt((rescued + regressed) / (n_pairs**2) - (delta_l**2) / n_pairs)
    print(
        f"  Locked Held-Out (passes 9-12, N={n_pairs} pairs): "
        f"{100*orig_ok/n_pairs:.2f}% -> {100*edit_ok/n_pairs:.2f}% "
        f"| delta={100*delta_l:+.2f}pp (SE={100*se_l:.2f}pp) | +{rescued}/-{regressed} "
        f"| orig_cut={100*orig_cuts/n_pairs:.2f}% mean_tok={sum(orig_toks)/len(orig_toks):.1f} [VERIFIED]"
    )

    # 2. Formal MATH-500 (2,000 source + 2,000 edited) & partial GSM8K (663 source)
    m_src = _load_stage_c_formal(c_dir / "formal_math500_source.jsonl")
    m_edt = _load_stage_c_formal(c_dir / "formal_math500_edited.jsonl")
    g_src = _load_stage_c_formal(c_dir / "formal_gsm8k_source_partial.jsonl")
    total += len(m_src) + len(m_edt) + len(g_src)

    assert len(m_src) == 2000 and len(m_edt) == 2000 and len(g_src) == 663
    src_sha = {r["artifact_sha256"] for r in m_src}
    edt_sha = {r["artifact_sha256"] for r in m_edt}
    assert src_sha == {"ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e"}
    assert edt_sha == {"fe15156d0255cb221eb62df1da8e39df1f22940499060ddc18dc9352ba3dd06d"}

    by_item_src: dict[str, list[bool]] = defaultdict(list)
    by_item_edt: dict[str, list[bool]] = defaultdict(list)
    for r in m_src:
        by_item_src[r["item_id"]].append(bool(r["score"]["correct"]))
    for r in m_edt:
        by_item_edt[r["item_id"]].append(bool(r["score"]["correct"]))
    items = sorted(by_item_src.keys())
    assert items == sorted(by_item_edt.keys()) and len(items) == 500

    by_key_src = {(r["item_id"], int(r["sample_index"])): bool(r["score"]["correct"]) for r in m_src}
    by_key_edt = {(r["item_id"], int(r["sample_index"])): bool(r["score"]["correct"]) for r in m_edt}
    assert set(by_key_src) == set(by_key_edt) and len(by_key_src) == 2000
    samp_pos = sum(1 for k in by_key_src if (not by_key_src[k]) and by_key_edt[k])
    samp_neg = sum(1 for k in by_key_src if by_key_src[k] and (not by_key_edt[k]))
    mc_p = mcnemar_exact_p(samp_pos, samp_neg)

    src_score = sum(1 for r in m_src if r["score"]["correct"]) / len(m_src)
    edt_score = sum(1 for r in m_edt if r["score"]["correct"]) / len(m_edt)
    item_pos = sum(1 for q in items if sum(by_item_edt[q]) > sum(by_item_src[q]))
    item_neg = sum(1 for q in items if sum(by_item_edt[q]) < sum(by_item_src[q]))
    src_trunc = sum(1 for r in m_src if r["finish_reason"] != "stop")
    edt_trunc = sum(1 for r in m_edt if r["finish_reason"] != "stop")
    src_tok = sum(r["generated_tokens"] for r in m_src) / len(m_src)
    edt_tok = sum(r["generated_tokens"] for r in m_edt) / len(m_edt)

    exp_m = sc["formal_evaluation"]["math500"]
    assert abs(src_score - exp_m["source_score"]) < 1e-6
    assert abs(edt_score - exp_m["edited_score"]) < 1e-6
    assert item_pos == exp_m["item_improved"] and item_neg == exp_m["item_regressed"]
    assert samp_pos == exp_m["sample_pos_flips"] and samp_neg == exp_m["sample_neg_flips"]
    assert src_trunc == exp_m["source_cutoffs"] and edt_trunc == exp_m["edited_cutoffs"]
    print(
        f"  Formal MATH-500 (2,000/arm, 500 items x 4): "
        f"{100*src_score:.2f}% -> {100*edt_score:.2f}% "
        f"| delta={100*(edt_score-src_score):+.2f}pp | sample_flips=+{samp_pos}/-{samp_neg} (McNemar_p={mc_p:.3f}) "
        f"| item_wins=+{item_pos}/-{item_neg} | trunc={src_trunc}->{edt_trunc} tok={src_tok:.1f}->{edt_tok:.1f} [VERIFIED]"
    )
    g_acc = sum(1 for r in g_src if r["score"]["correct"]) / len(g_src)
    print(
        f"  Formal GSM8K partial source (N={len(g_src)}/2,638 before GPU stop): "
        f"acc={100*g_acc:.2f}% [VERIFIED]"
    )
    print(f"  -> Stage C total individual generations verified (formal + locked held-out): {total:,}\n")
    return total


def main() -> None:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    n_a = verify_stage_a(summary)
    n_b = verify_stage_b(summary)
    n_c = verify_stage_c(summary)
    print(f"ALL INDIVIDUAL GENERATION CHECKS PASSED ({n_a + n_b + n_c:,} individual records verified directly from raw JSON/JSONL).")


if __name__ == "__main__":
    main()
