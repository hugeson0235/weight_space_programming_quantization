"""Step 1: score the released hand.npz networks and compare with the paper's numbers."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_lab.quantwsp import settings as S  # noqa: E402
from wsp_lab.quantwsp.contracts import EvalSpec  # noqa: E402
from wsp_lab.quantwsp.evaluate import evaluate  # noqa: E402
from wsp_lab.quantwsp.policy import load_policy  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=list(S.GAMES))
    ap.add_argument("--episodes", type=int, default=S.PAPER_EPISODES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    paper = json.loads((S.data_dir() / "eval/minatar_eval.json").read_text())
    out = {}
    for g in args.games:
        spec = EvalSpec(g, args.episodes, args.seed, S.STICKY_ACTION_PROB, S.MAX_EPISODE_STEPS, S.default_workers())
        res = evaluate(load_policy(S.data_dir() / f"networks/{g}/hand.npz"), spec)
        p = paper[g]["hand"]
        tol = S.REPRO_SE_MULTIPLE * math.hypot(res.se, p["se"])
        ok = abs(res.mean - p["mean"]) <= tol
        out[g] = {"ours": asdict(res), "paper": p, "tolerance": tol, "reproduced": ok}
        print(f"{g:9s} ours {res.mean:8.2f} ± {res.se:5.2f}  paper {p['mean']:8.2f} ± {p['se']:5.2f}  "
              f"len {res.mean_length:7.1f}/{p['mean_length']:7.1f}  {'OK' if ok else 'MISMATCH'}  ({res.seconds:.0f}s)")
    dst = S.runs_dir() / "reproduce.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print("wrote", dst)


if __name__ == "__main__":
    main()
