"""Exp8-style session on one game's quantized network: one conversation, forward-pass budget, Python sandbox.
Ends when the edit reaches RECOVERY_TARGET of the fp32 score on the hidden evaluation, the passes run out, or the budget.

Key: OPENAI_API_KEY from the environment, the repo's .env, or Colab Secrets.
Sandbox: macOS sandbox-exec or Linux bwrap, interpreter from WSP_SANDBOX_PYTHON (numpy/scipy/..., no minatar).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from exp5_recover import api_key  # noqa: E402
from wsp_lab.quantwsp import settings as S  # noqa: E402
from wsp_lab.quantwsp.contracts import EvalSpec  # noqa: E402
from wsp_lab.quantwsp.conversation_openai import OpenAIConversation  # noqa: E402
from wsp_lab.quantwsp.evaluate import evaluate  # noqa: E402
from wsp_lab.quantwsp.policy import load_policy  # noqa: E402
from wsp_lab.quantwsp.quantize import quantize  # noqa: E402
from wsp_lab.quantwsp.sandbox import make_sandbox  # noqa: E402
from wsp_lab.quantwsp.session import SessionConfig, prepare_session, run_session  # noqa: E402

FINAL_EVAL_SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="seaquest", choices=list(S.GAMES))
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--passes", type=int, default=S.SESSION_PASSES)
    ap.add_argument("--model", default=S.EDITOR_MODEL)
    ap.add_argument("--effort", default=S.SESSION_EFFORT)
    ap.add_argument("--budget", type=float, default=S.SESSION_BUDGET_USD)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    workers = S.default_workers()
    run_name = f"{args.game}_int{args.bits}_p{args.passes}_{args.model}_{args.effort}{args.tag}"
    cfg = SessionConfig(
        game=args.game, run_name=run_name, passes=args.passes, python_runs=S.SESSION_PYTHON_RUNS,
        run_timeout_s=S.SESSION_RUN_TIMEOUT_S, max_turns=S.SESSION_MAX_TURNS,
        handoff_every_turns=S.SESSION_HANDOFF_EVERY_TURNS, checkpoint_every=S.SESSION_CHECKPOINT_EVERY,
        target_fraction=S.RECOVERY_TARGET,
        final_spec=EvalSpec(args.game, S.PAPER_EPISODES, FINAL_EVAL_SEED, S.STICKY_ACTION_PROB, S.MAX_EPISODE_STEPS, workers),
        stop_spec=EvalSpec(args.game, S.STOP_EVAL_EPISODES, S.STOP_EVAL_SEED, S.STICKY_ACTION_PROB, S.MAX_EPISODE_STEPS, workers),
        stop_z=S.STOP_Z, sticky=S.STICKY_ACTION_PROB, max_steps=S.MAX_EPISODE_STEPS, workers=workers,
        ledger=S.runs_dir() / "spend.jsonl", budget_usd=args.budget, price_per_m=S.PRICE_PER_M,
    )
    run_dir = S.runs_dir() / "session8" / run_name
    fp = load_policy(S.data_dir() / f"networks/{args.game}/hand.npz")
    message = (S.data_dir() / f"runs/{args.game}/message.txt").read_text()
    meta = prepare_session(run_dir, fp=fp, quantized=quantize(fp, args.bits), paper_message=message, cfg=cfg,
                           evaluate=evaluate)
    print(f"[{args.game}] fp {meta['fp_final']['mean']:.2f}  int{args.bits} {meta['quant_final']['mean']:.2f}  -> {run_dir}",
          flush=True)

    from openai import OpenAI

    st_path = run_dir / "state.json"
    import json

    prev = json.loads(st_path.read_text()).get("previous_response_id")
    conv = OpenAIConversation(OpenAI(api_key=api_key(), timeout=3600), args.model, args.effort,
                              S.EDITOR_MAX_OUTPUT_TOKENS, previous_response_id=prev)
    final = run_session(run_dir, conv, make_sandbox(ROOT), cfg, evaluate, log=lambda s: print(s, flush=True))
    print(json.dumps({k: final[k] for k in ("outcome", "passes_used", "turns", "recovery_of_fp", "spent_usd_run")}))


if __name__ == "__main__":
    main()
