"""Up to N editor rounds on one game's quantized network, with per-round score feedback.

All state lives in files under run_dir; nothing is kept between rounds in memory, so a run can be
stopped and resumed. Layout:
    meta.json                     fp / quantized scores (1,000 episodes) and the 100-episode baseline
    round_NN/prompt.txt, reply.md, response.json, report.json, net.npz, score.json
    final.json                    the outcome (success / rounds exhausted / budget)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from wsp_lab.quantwsp.budget import cost_usd, record, spent
from wsp_lab.quantwsp.contracts import Editor, EvalResult, EvalSpec, Params, QuantizedPolicy
from wsp_lab.quantwsp.edit_lang import apply_edits, last_edits_block
from wsp_lab.quantwsp.prompting import RoundView, build_prompt
from wsp_lab.quantwsp.quantize import dequantize, load_quantized, on_grid, save_quantized


@dataclass(frozen=True)
class LoopConfig:
    game: str
    rounds: int
    target_fraction: float
    round_spec: EvalSpec  # the same 100 episodes every round
    final_spec: EvalSpec  # paper protocol, 1,000 episodes
    ledger: Path
    budget_usd: float
    price_per_m: dict
    stop_on_success: bool = False  # False: always run all rounds
    checkpoint_every: int = 5  # re-score the best-so-far network on final_spec every N rounds


def _read(p: Path) -> dict:
    return json.loads(p.read_text())


def _write(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)  # atomic


def _rounds_done(run_dir: Path) -> list[int]:
    return sorted(int(d.name.split("_")[1]) for d in run_dir.glob("round_*") if (d / "score.json").exists())


def _best(run_dir: Path, meta: dict, upto: int | None = None) -> tuple[Path, float, int]:
    """Best network among rounds <= upto (recomputed from files): (path, 100-episode score, round or -1)."""

    best_path, best_score, best_round = run_dir / "quantized.npz", meta["quant_round_eval"]["mean"], -1
    for r in _rounds_done(run_dir):
        if upto is not None and r > upto:
            break
        s = _read(run_dir / f"round_{r:02d}" / "score.json")["mean"]
        if s > best_score:
            best_path, best_score, best_round = run_dir / f"round_{r:02d}" / "net.npz", s, r
    return best_path, best_score, best_round


def _history(run_dir: Path, meta: dict) -> list[RoundView]:
    out: list[RoundView] = []
    best = meta["quant_round_eval"]["mean"]
    for r in _rounds_done(run_dir):
        d = run_dir / f"round_{r:02d}"
        s, rep = _read(d / "score.json"), _read(d / "report.json")
        kept = s["mean"] > best
        best = max(best, s["mean"])
        out.append(RoundView(r, s["mean"], s["se"], s["mean_length"], rep["applied"], rep["statements"],
                             len(rep["errors"]), rep["entries_changed"], kept))
    return out


def write_checkpoints(run_dir: Path, meta: dict, cfg: LoopConfig,
                      evaluate: Callable[[Params, EvalSpec], EvalResult], log: Callable[[str], None] = print) -> None:
    """After every `checkpoint_every` rounds, score the best-so-far network on final_spec. Idempotent."""

    done = _rounds_done(run_dir)
    for r in done:
        n = r + 1
        if n % cfg.checkpoint_every:
            continue
        p = run_dir / "checkpoints" / f"after_{n:02d}.json"
        if p.exists():
            continue
        path, score100, best_round = _best(run_dir, meta, upto=r)
        res = evaluate(dequantize(load_quantized(path)), cfg.final_spec)
        recent = [_read(run_dir / f"round_{k:02d}" / "score.json")["mean"] for k in range(n - cfg.checkpoint_every, n)
                  if (run_dir / f"round_{k:02d}" / "score.json").exists()]
        _write(p, {"rounds_done": n, "best_round": best_round, "best_round_score": score100,
                   "best_final": asdict(res), "recovery_of_fp": res.mean / meta["fp_final"]["mean"],
                   "window_round_scores": recent, "spent_usd_total": spent(cfg.ledger)})
        log(f"[{cfg.game}] checkpoint after {n} rounds: best=round {best_round}, "
            f"{res.mean:.2f} on {res.episodes} ep ({res.mean / meta['fp_final']['mean']:.1%} of fp)")


def prepare(run_dir: Path, fp: Params, quantized: QuantizedPolicy, cfg: LoopConfig,
            evaluate: Callable[[Params, EvalSpec], EvalResult]) -> dict:
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        return _read(meta_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_quantized(quantized, run_dir / "quantized.npz")
    meta = {
        "game": cfg.game,
        "bits": quantized.bits,
        "fp_final": asdict(evaluate(fp, cfg.final_spec)),
        "quant_final": asdict(evaluate(dequantize(quantized), cfg.final_spec)),
        "fp_round_eval": asdict(evaluate(fp, cfg.round_spec)),
        "quant_round_eval": asdict(evaluate(dequantize(quantized), cfg.round_spec)),
        "round_spec": asdict(cfg.round_spec),
        "final_spec": asdict(cfg.final_spec),
    }
    meta["target_final"] = cfg.target_fraction * meta["fp_final"]["mean"]
    meta["target_round"] = cfg.target_fraction * meta["fp_round_eval"]["mean"]
    _write(meta_path, meta)
    return meta


def run(run_dir: Path, paper_message: str, editor: Editor, cfg: LoopConfig,
        evaluate: Callable[[Params, EvalSpec], EvalResult], log: Callable[[str], None] = print) -> dict:
    meta = _read(run_dir / "meta.json")
    if (run_dir / "final.json").exists():
        return _read(run_dir / "final.json")
    outcome = "rounds_exhausted"
    while True:
        done = _rounds_done(run_dir)
        r = (done[-1] + 1) if done else 0
        best_path, best_score, best_round = _best(run_dir, meta)

        write_checkpoints(run_dir, meta, cfg, evaluate, log)
        if cfg.stop_on_success and best_round >= 0 and best_score >= meta["target_round"]:
            confirm_path = run_dir / f"round_{best_round:02d}" / "final_confirm.json"
            if not confirm_path.exists():
                res = evaluate(dequantize(load_quantized(best_path)), cfg.final_spec)
                _write(confirm_path, asdict(res))
                log(f"[{cfg.game}] round {best_round} confirm on {res.episodes} episodes: {res.mean:.2f}")
            if _read(confirm_path)["mean"] >= meta["target_final"]:
                outcome = "success"
                break
        if r >= cfg.rounds:
            break
        if spent(cfg.ledger) >= cfg.budget_usd:
            outcome = "budget"
            break

        current = load_quantized(best_path)
        last_dir = run_dir / f"round_{done[-1]:02d}" if done else None
        last_edits = last_errors = None
        if last_dir is not None:
            last_edits = last_edits_block((last_dir / "reply.md").read_text())
            last_errors = _read(last_dir / "report.json")["errors"]
        prompt = build_prompt(
            game=cfg.game, paper_message=paper_message, current=current,
            fp_score=meta["fp_final"]["mean"], quant_score=meta["quant_final"]["mean"],
            current_score=best_score, round_index=r, total_rounds=cfg.rounds,
            history=_history(run_dir, meta), last_reply_edits=last_edits, last_report_errors=last_errors or [],
        )
        d = run_dir / f"round_{r:02d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "prompt.txt").write_text(prompt)
        reply = editor.reply(prompt)
        usd = cost_usd(reply, cfg.price_per_m)
        record(cfg.ledger, f"{cfg.game}/round_{r:02d}", reply, usd)
        (d / "reply.md").write_text(reply.text)
        raw = getattr(editor, "last_raw", None)
        if raw is not None:
            _write(d / "response.json", raw)

        edited, report = apply_edits(current, reply.text)
        assert on_grid(edited), "edited network left the integer grid"
        save_quantized(edited, d / "net.npz")
        _write(d / "report.json", {**asdict(report), "base": str(best_path.name if best_round < 0 else f"round_{best_round:02d}"),
                                   "usage": {"input": reply.input_tokens, "cached": reply.cached_input_tokens,
                                             "output": reply.output_tokens, "reasoning": reply.reasoning_tokens},
                                   "seconds": reply.seconds, "usd": usd})
        res = evaluate(dequantize(edited), cfg.round_spec)
        _write(d / "score.json", asdict(res))
        log(f"[{cfg.game}] round {r}: {res.mean:.2f} ± {res.se:.2f} (best before {best_score:.2f}, "
            f"target {meta['target_round']:.2f}) applied {report.applied}/{report.statements} "
            f"changed {report.entries_changed} | ${usd:.2f}, total ${spent(cfg.ledger):.2f}, {reply.seconds:.0f}s")

    write_checkpoints(run_dir, meta, cfg, evaluate, log)
    best_path, best_score, best_round = _best(run_dir, meta)
    final_eval = evaluate(dequantize(load_quantized(best_path)), cfg.final_spec)
    result = {"outcome": outcome, "best_round": best_round, "best_round_score": best_score,
              "best_final": asdict(final_eval), "fp_final": meta["fp_final"], "quant_final": meta["quant_final"],
              "recovery_of_fp": final_eval.mean / meta["fp_final"]["mean"],
              "rounds_run": len(_rounds_done(run_dir)), "spent_usd_total": spent(cfg.ledger)}
    _write(run_dir / "final.json", result)
    return result
