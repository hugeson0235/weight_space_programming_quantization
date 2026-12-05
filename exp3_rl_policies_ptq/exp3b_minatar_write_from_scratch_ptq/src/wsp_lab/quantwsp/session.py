"""Exp8-style session: the editor repairs an existing (quantized) network through one continuing conversation,
a Python sandbox and a forward-pass budget. It ends when the passes are used, the budget is spent, or the edited
network reaches the recovery target on the hidden scoring episodes (checked after every forward pass).

All state is in files under run_dir (resumable):
    meta.json, state.json, message.txt, loop.log, tool_calls.jsonl, passes.jsonl, hidden_evals.jsonl, explanations.md
    work/                 sandbox working folder: original/ (as given), state/ (the edit), pass_<k>/, notes.md
    turns/tNNN/           prompt.txt, answer.md, run.json, response.json
    pass_nets/pass_KK.npz the edited network each forward pass ran
    checkpoints/pass_KK   the edited network after every N passes (and at 0), scored on the hidden evaluation
    final.json, final_net.npz
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from wsp_lab.quantwsp.budget import cost_usd, record, spent
from wsp_lab.quantwsp.contracts import TENSOR_NAMES, Conversation, EvalResult, EvalSpec, Params, QuantizedPolicy, Sandbox
from wsp_lab.quantwsp.passes import MAX_PLAY_EPISODES, MAX_READ_INPUTS, PassError, play_pass, read_pass
from wsp_lab.quantwsp.quantize import dequantize, load_quantized, save_quantized
from wsp_lab.quantwsp.sandbox_prelude import PRELUDE
from wsp_lab.quantwsp.session_prompt import (explain_error, first_message, handoff_message, one_block_error,
                                             reminder, target_reached_message)
from wsp_lab.quantwsp.state_store import read_state, whole_tensor_multiples, write_original, write_state

_BLOCK_RE = re.compile(r"```(python|forward)[ \t]*\n(.*?)```", re.DOTALL)
MIN_EXPLANATION_CHARS = 120  # "about 3 to 8 sentences"
MAX_EXPLAIN_REFUSALS = 2  # Exp8: a block without explanation is sent back unrun, at most twice in a row


@dataclass(frozen=True)
class SessionConfig:
    game: str
    run_name: str  # ledger tag prefix of this run
    passes: int
    python_runs: int
    run_timeout_s: int
    max_turns: int
    handoff_every_turns: int
    checkpoint_every: int
    target_fraction: float
    final_spec: EvalSpec  # test: the paper protocol (seed 0); never used to decide anything
    stop_spec: EvalSpec  # validation: decides early stopping (different seed, more episodes)
    sticky: float
    max_steps: int
    workers: int
    ledger: Path
    budget_usd: float  # for this run only
    price_per_m: dict
    stop_z: float = 1.96  # stop only if (val mean - z*se) >= target AND paired gain over original > z*se


def _read(p: Path) -> dict:
    return json.loads(p.read_text())


def _write(p: Path, obj: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def _append(p: Path, obj: dict) -> None:
    with open(p, "a") as f:
        f.write(json.dumps(obj) + "\n")


def _short(r: EvalResult) -> dict:
    d = asdict(r)
    d.pop("scores", None)
    d.pop("lengths", None)
    return d


def _digest(qp: QuantizedPolicy) -> str:
    h = hashlib.sha256()
    for n in TENSOR_NAMES:
        h.update(np.ascontiguousarray(qp.q[n].astype(np.int32)).tobytes())
    return h.hexdigest()[:16]


def prepare_session(run_dir: Path, *, fp: Params, quantized: QuantizedPolicy, paper_message: str,
                    cfg: SessionConfig, evaluate: Callable[[Params, EvalSpec], EvalResult]) -> dict:
    if (run_dir / "meta.json").exists():
        return _read(run_dir / "meta.json")
    run_dir.mkdir(parents=True, exist_ok=True)
    work = run_dir / "work"
    write_state(work, quantized)
    write_original(work, quantized)
    save_quantized(quantized, run_dir / "quantized.npz")
    fp_res, q_res = evaluate(fp, cfg.final_spec), evaluate(dequantize(quantized), cfg.final_spec)
    fp_stop, q_stop = evaluate(fp, cfg.stop_spec), evaluate(dequantize(quantized), cfg.stop_spec)
    cfg_d = asdict(cfg)
    cfg_d["ledger"] = str(cfg.ledger)
    meta = {"game": cfg.game, "grid": {"bits": quantized.bits, "qmax": quantized.qmax, "scale": dict(quantized.scale)},
            "fp_final": _short(fp_res), "quant_final": _short(q_res), "target": cfg.target_fraction * fp_res.mean,
            "fp_stop": _short(fp_stop), "quant_stop": _short(q_stop), "target_stop": cfg.target_fraction * fp_stop.mean,
            "config": cfg_d}
    first = first_message(game=cfg.game, paper_message=paper_message, qp=quantized, fp_score=fp_res.mean,
                          quant_score=q_res.mean, passes=cfg.passes, python_runs=cfg.python_runs,
                          run_timeout_s=cfg.run_timeout_s, max_play=MAX_PLAY_EPISODES, max_read=MAX_READ_INPUTS)
    (run_dir / "message.txt").write_text(first)
    _write(run_dir / "meta.json", meta)
    _write(run_dir / "state.json", {"turn": 1, "conversation_turns": 0, "passes_used": 0, "python_runs": 0,
                                    "previous_response_id": None, "handoffs": 0, "explain_refusals": 0,
                                    "pending_message": first, "finished": False, "target_reached": False,
                                    "last_hidden_digest": _digest(quantized)})
    _checkpoint(run_dir, 0, quantized, cfg, evaluate, meta, print)
    return meta


def _checkpoint(run_dir: Path, k: int, qp: QuantizedPolicy, cfg: SessionConfig,
                evaluate: Callable[[Params, EvalSpec], EvalResult], meta: dict, log: Callable[[str], None]) -> None:
    d = run_dir / "checkpoints"
    if (d / f"pass_{k:02d}.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    save_quantized(qp, d / f"pass_{k:02d}.npz")
    res = evaluate(dequantize(qp), cfg.final_spec)
    rec = {"passes_used": k, "hidden_eval": _short(res), "recovery_of_fp": res.mean / meta["fp_final"]["mean"],
           "spent_usd_run": spent(cfg.ledger, cfg.run_name)}
    _write(d / f"pass_{k:02d}.json", rec)
    log(f"[{cfg.game}] checkpoint pass {k}: hidden {res.mean:.2f} ± {res.se:.2f} "
        f"({rec['recovery_of_fp']:.1%} of fp {meta['fp_final']['mean']:.2f})")


def _quant_stop_scores(run_dir: Path, original: QuantizedPolicy, cfg: SessionConfig,
                       evaluate: Callable[[Params, EvalSpec], EvalResult]) -> np.ndarray:
    """Per-episode validation scores of the unedited network (computed once, kept in a file)."""

    p = run_dir / "quant_stop_scores.json"
    if not p.exists():
        _write(p, {"scores": list(evaluate(dequantize(original), cfg.stop_spec).scores)})
    return np.array(_read(p)["scores"])


def _pass_history(run_dir: Path) -> str:
    p = run_dir / "passes.jsonl"
    if not p.exists():
        return ""
    return "\n".join(json.loads(l)["summary"] for l in p.read_text().splitlines() if l.strip())[-15_000:]


def _explanation(text: str) -> str:
    return _BLOCK_RE.sub("", text).strip()


def _edited(work: Path, meta: dict, original: QuantizedPolicy) -> QuantizedPolicy:
    """The edit as stored, validated; refused whole-tensor multiples raise ValueError."""

    qp = read_state(work, meta["grid"])
    bad = whole_tensor_multiples(original, qp)
    if bad:
        raise ValueError(f"refused: the edit of {', '.join(bad)} only multiplies the whole tensor by a constant")
    return qp


def run_session(run_dir: Path, conv: Conversation, sandbox: Sandbox, cfg: SessionConfig,
                evaluate: Callable[[Params, EvalSpec], EvalResult], log: Callable[[str], None] = print) -> dict:
    meta = _read(run_dir / "meta.json")
    if (run_dir / "final.json").exists():
        return _read(run_dir / "final.json")
    work = run_dir / "work"
    original = load_quantized(run_dir / "quantized.npz")
    st = _read(run_dir / "state.json")
    if st["previous_response_id"] and hasattr(conv, "previous_response_id"):
        conv.previous_response_id = st["previous_response_id"]  # type: ignore[attr-defined]
    outcome = "passes_used"

    def loglog(s: str) -> None:
        with open(run_dir / "loop.log", "a") as f:
            f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {s}\n")
        log(s)

    while not st["finished"]:
        if st["turn"] > cfg.max_turns:
            outcome = "max_turns"
            break
        if spent(cfg.ledger, cfg.run_name) >= cfg.budget_usd:
            outcome = "budget"
            break
        t = st["turn"]
        tdir = run_dir / "turns" / f"t{t:03d}"
        tdir.mkdir(parents=True, exist_ok=True)
        msg = st["pending_message"]
        (tdir / "prompt.txt").write_text(msg)
        reply = conv.send(msg)
        usd = cost_usd(reply, cfg.price_per_m)
        record(cfg.ledger, f"{cfg.run_name}/t{t:03d}", reply, usd)
        (tdir / "answer.md").write_text(reply.text)
        raw = getattr(conv, "last_raw", None)
        if raw is not None:
            _write(tdir / "response.json", raw)
        _write(tdir / "run.json", {"model": reply.model, "effort": reply.effort, "input": reply.input_tokens,
                                   "cached": reply.cached_input_tokens, "output": reply.output_tokens,
                                   "reasoning": reply.reasoning_tokens, "seconds": round(reply.seconds, 1),
                                   "usd": round(usd, 4), "tool_free": True})
        st["previous_response_id"] = getattr(conv, "previous_response_id", None)
        st["conversation_turns"] += 1

        blocks = _BLOCK_RE.findall(reply.text)
        explanation = _explanation(reply.text)
        if explanation:
            with open(run_dir / "explanations.md", "a") as f:
                f.write(f"\n## turn {t}\n\n{explanation}\n")
        kind = "none"
        if st["target_reached"] or (not blocks and st["passes_used"] >= cfg.passes):
            st["finished"] = True
            kind = "final"
            next_msg = ""
        elif not blocks:
            next_msg = reminder(cfg.passes - st["passes_used"])
        elif len(blocks) > 1:
            kind, next_msg = "multiple", one_block_error(len(blocks))
        elif len(explanation) < MIN_EXPLANATION_CHARS and st["explain_refusals"] < MAX_EXPLAIN_REFUSALS:
            kind, next_msg = "unexplained", explain_error()
            st["explain_refusals"] += 1
        else:
            st["explain_refusals"] = 0
            kind, body = blocks[0]
            next_msg = _act(kind, body, st, run_dir, work, original, sandbox, cfg, evaluate, meta, loglog)
            if st["target_reached"]:
                next_msg = next_msg + "\n\n" + target_reached_message(st["passes_used"])

        loglog(f"turn {t}: {kind}; runs {st['python_runs']}/{cfg.python_runs}, passes {st['passes_used']}/{cfg.passes}, "
               f"in {reply.input_tokens} (cached {reply.cached_input_tokens}) out {reply.output_tokens} | "
               f"${usd:.2f}, run ${spent(cfg.ledger, cfg.run_name):.2f}, {reply.seconds:.0f}s")

        if not st["finished"] and st["conversation_turns"] >= cfg.handoff_every_turns:
            conv.restart()
            notes_p = work / "notes.md"
            notes = notes_p.read_text()[:20_000] if notes_p.exists() else ""
            next_msg = (handoff_message(first=(run_dir / "message.txt").read_text(), notes=notes,
                                        history=_pass_history(run_dir), passes_left=cfg.passes - st["passes_used"],
                                        runs_left=cfg.python_runs - st["python_runs"])
                        + "\n\nTHE RESULT OF YOUR LAST ACTION:\n" + next_msg)
            st["handoffs"] += 1
            st["conversation_turns"] = 0
            st["previous_response_id"] = None
            loglog(f"handoff {st['handoffs']}")
        st["pending_message"] = next_msg
        st["turn"] = t + 1
        _write(run_dir / "state.json", st)

    if st["target_reached"]:
        outcome = "target_reached"
    try:
        qp = _edited(work, meta, original)
        refused = []
    except ValueError as exc:  # a refused tensor is submitted as the original
        qp = read_state(work, meta["grid"])
        refused = whole_tensor_multiples(original, qp)
        qp = QuantizedPolicy(qp.bits, {n: (original.q[n] if n in refused else qp.q[n]) for n in TENSOR_NAMES},
                             dict(qp.scale))
        loglog(f"final edit: {exc}; those tensors are submitted unedited")
    save_quantized(qp, run_dir / "final_net.npz")
    res = evaluate(dequantize(qp), cfg.final_spec)
    changed = int(sum(np.count_nonzero(qp.q[n] != original.q[n]) for n in TENSOR_NAMES))
    final = {"outcome": outcome, "turns": st["turn"] - 1, "passes_used": st["passes_used"],
             "python_runs": st["python_runs"], "handoffs": st["handoffs"], "integers_changed": changed,
             "refused_tensors": refused, "hidden_eval": _short(res),
             "recovery_of_fp": res.mean / meta["fp_final"]["mean"], "fp_final": meta["fp_final"],
             "quant_final": meta["quant_final"], "target": meta["target"],
             "spent_usd_run": spent(cfg.ledger, cfg.run_name)}
    _write(run_dir / "final.json", final)
    loglog(f"[{cfg.game}] FINAL ({outcome}): hidden {res.mean:.2f} ({final['recovery_of_fp']:.1%} of fp), "
           f"{changed} integers changed, ${final['spent_usd_run']:.2f}")
    return final


def _act(kind: str, body: str, st: dict, run_dir: Path, work: Path, original: QuantizedPolicy, sandbox: Sandbox,
         cfg: SessionConfig, evaluate: Callable[[Params, EvalSpec], EvalResult], meta: dict,
         log: Callable[[str], None]) -> str:
    t0 = time.time()
    if kind == "python":
        if st["python_runs"] >= cfg.python_runs:
            return f"No Python runs left (limit {cfg.python_runs}). Nothing was run."
        write_original(work, original)  # the original is the harness's, re-written before every run
        res = sandbox.run(PRELUDE + "\n" + body, str(work), cfg.run_timeout_s)
        st["python_runs"] += 1
        _append(run_dir / "tool_calls.jsonl", {"turn": st["turn"], "kind": "python", "code": body, "output": res.output,
                                               "seconds": round(res.seconds, 1), "exit_code": res.exit_code})
        out = res.output.strip() or "(no output)"
        return f"Python run {st['python_runs']} of {cfg.python_runs} (exit code {res.exit_code}, {res.seconds:.0f} s):\n{out}"

    if st["passes_used"] >= cfg.passes:
        return "No forward passes left. Nothing was run. Make your final choice and reply without a code block."
    try:
        request = json.loads(body)
        if not isinstance(request, dict):
            raise PassError("the block must contain one JSON object")
        edited = _edited(work, meta, original)
    except (json.JSONDecodeError, PassError, ValueError, OSError) as exc:
        return f"The forward request failed and was not counted: {exc}"
    k = st["passes_used"] + 1
    nets = {"original": dequantize(original), "edited": dequantize(edited)}
    try:
        mode = request.get("mode")
        if mode == "play":
            summary = play_pass(nets, request, cfg.game, k, work, cfg.sticky, cfg.max_steps, cfg.workers)
        elif mode == "read":
            summary = read_pass(nets, request, k, work)
        else:
            raise PassError('"mode" must be "play" or "read"')
    except (PassError, KeyError, TypeError, ValueError) as exc:
        return f"The forward request failed and was not counted: {exc}"
    st["passes_used"] = k
    (run_dir / "pass_nets").mkdir(exist_ok=True)
    save_quantized(edited, run_dir / "pass_nets" / f"pass_{k:02d}.npz")
    _append(run_dir / "passes.jsonl", {"pass": k, "turn": st["turn"], "request": _compact(request),
                                       "summary": summary, "seconds": round(time.time() - t0, 1)})
    _append(run_dir / "tool_calls.jsonl", {"turn": st["turn"], "kind": "forward", "request": _compact(request),
                                           "output": summary})
    if k % cfg.checkpoint_every == 0:
        _checkpoint(run_dir, k, edited, cfg, evaluate, meta, log)
    digest = _digest(edited)
    if digest != st["last_hidden_digest"]:  # the edit changed since the last validation check
        res = evaluate(nets["edited"], cfg.stop_spec)
        st["last_hidden_digest"] = digest
        _append(run_dir / "hidden_evals.jsonl", {"pass": k, "turn": st["turn"], "digest": digest, "set": "validation",
                                                 **_short(res), "recovery_of_fp": res.mean / meta["fp_stop"]["mean"]})
        log(f"[{cfg.game}] validation check after pass {k}: {res.mean:.2f} ± {res.se:.2f} "
            f"({res.mean / meta['fp_stop']['mean']:.1%} of fp {meta['fp_stop']['mean']:.2f} on the same episodes; "
            f"lower bound {(res.mean - cfg.stop_z * res.se) / meta['fp_stop']['mean']:.1%})")
        d = np.array(res.scores) - _quant_stop_scores(run_dir, original, cfg, evaluate)
        d_se = float(d.std(ddof=1) / np.sqrt(len(d)))
        _append(run_dir / "hidden_evals.jsonl", {"pass": k, "paired_vs_original": float(d.mean()), "paired_se": d_se})
        log(f"[{cfg.game}]   paired vs original on validation: {d.mean():+.2f} ± {d_se:.2f}")
        if res.mean - cfg.stop_z * res.se >= meta["target_stop"] and d.mean() > cfg.stop_z * d_se:
            st["target_reached"] = True
            _checkpoint(run_dir, k, edited, cfg, evaluate, meta, log)
    return f"Forward pass {k} of {cfg.passes} used.\n{summary}"


def _compact(request: dict) -> dict:
    r = dict(request)
    if isinstance(r.get("inputs"), list):
        r["inputs"] = f"<{len(r['inputs'])} inputs>"
    return r
