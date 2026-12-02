"""Step 3: quantize hand.npz, then let the editor model repair the integers for up to N rounds.

Key: OPENAI_API_KEY from the environment, a .env file next to this repo's root, or Colab Secrets.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wsp_lab.quantwsp import settings as S  # noqa: E402
from wsp_lab.quantwsp.contracts import EvalSpec  # noqa: E402
from wsp_lab.quantwsp.editor_openai import OpenAIResponsesEditor  # noqa: E402
from wsp_lab.quantwsp.evaluate import evaluate  # noqa: E402
from wsp_lab.quantwsp.policy import load_policy  # noqa: E402
from wsp_lab.quantwsp.quantize import quantize  # noqa: E402
from wsp_lab.quantwsp.recovery_loop import LoopConfig, prepare, run  # noqa: E402

ROUND_EVAL_SEED = 12345
FINAL_EVAL_SEED = 0


def api_key() -> str:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("OPENAI_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        try:
            from google.colab import userdata  # type: ignore

            key = (userdata.get("OPENAI_API_KEY") or "").strip()
        except Exception:
            pass
    if not key:
        raise SystemExit("OPENAI_API_KEY missing")
    return key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=list(S.GAMES))
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=S.ROUNDS)
    ap.add_argument("--model", default=S.EDITOR_MODEL)
    ap.add_argument("--effort", default=S.EDITOR_EFFORT)
    ap.add_argument("--budget", type=float, default=S.BUDGET_USD)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(api_key=api_key(), timeout=3600)
    editor = OpenAIResponsesEditor(client, args.model, args.effort, S.EDITOR_MAX_OUTPUT_TOKENS)
    workers = S.default_workers()
    summary = {}
    for g in args.games:
        cfg = LoopConfig(
            game=g, rounds=args.rounds, target_fraction=S.RECOVERY_TARGET,
            round_spec=EvalSpec(g, S.ROUND_EVAL_EPISODES, ROUND_EVAL_SEED, S.STICKY_ACTION_PROB, S.MAX_EPISODE_STEPS, workers),
            final_spec=EvalSpec(g, S.PAPER_EPISODES, FINAL_EVAL_SEED, S.STICKY_ACTION_PROB, S.MAX_EPISODE_STEPS, workers),
            ledger=S.runs_dir() / "spend.jsonl", budget_usd=args.budget, price_per_m=S.PRICE_PER_M,
        )
        run_dir = S.runs_dir() / "recover" / f"{g}_int{args.bits}_{args.model}_{args.effort}{args.tag}"
        fp = load_policy(S.data_dir() / f"networks/{g}/hand.npz")
        meta = prepare(run_dir, fp, quantize(fp, args.bits), cfg, evaluate)
        print(f"[{g}] fp {meta['fp_final']['mean']:.2f}  int{args.bits} {meta['quant_final']['mean']:.2f}  "
              f"target(1000ep) {meta['target_final']:.2f}  | 100ep: fp {meta['fp_round_eval']['mean']:.2f} "
              f"q {meta['quant_round_eval']['mean']:.2f} target {meta['target_round']:.2f}", flush=True)
        message = (S.data_dir() / f"runs/{g}/message.txt").read_text()
        summary[g] = run(run_dir, message, editor, cfg, evaluate, log=lambda s: print(s, flush=True))
        print(json.dumps({k: summary[g][k] for k in ("outcome", "best_round", "recovery_of_fp", "rounds_run", "spent_usd_total")}), flush=True)


if __name__ == "__main__":
    main()
