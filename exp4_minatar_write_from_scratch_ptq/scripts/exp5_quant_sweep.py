"""Step 2: quantize hand.npz at each bit width and score it (paper protocol, 1,000 episodes)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_lab.quantwsp import settings as S  # noqa: E402
from wsp_lab.quantwsp.contracts import TENSOR_NAMES, EvalSpec  # noqa: E402
from wsp_lab.quantwsp.evaluate import evaluate  # noqa: E402
from wsp_lab.quantwsp.policy import load_policy  # noqa: E402
from wsp_lab.quantwsp.quantize import dequantize, quantize, save_quantized  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", default=list(S.GAMES))
    ap.add_argument("--bits", nargs="+", type=int, default=list(S.SWEEP_BITS))
    ap.add_argument("--episodes", type=int, default=S.PAPER_EPISODES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = S.runs_dir() / "quant"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for g in args.games:
        fp = load_policy(S.data_dir() / f"networks/{g}/hand.npz")
        spec = EvalSpec(g, args.episodes, args.seed, S.STICKY_ACTION_PROB, S.MAX_EPISODE_STEPS, S.default_workers())
        base = evaluate(fp, spec)
        out[g] = {"fp32": asdict(base)}
        print(f"{g:9s} fp32  {base.mean:8.2f} ± {base.se:5.2f}")
        for b in args.bits:
            qp = quantize(fp, b)
            save_quantized(qp, out_dir / f"{g}_int{b}.npz")
            res = evaluate(dequantize(qp), spec)
            fp_nz = sum(int(np.count_nonzero(fp[n])) for n in TENSOR_NAMES)
            q_nz = sum(int(np.count_nonzero(qp.q[n])) for n in TENSOR_NAMES)
            out[g][f"int{b}"] = {**asdict(res), "nonzero": q_nz, "fp_nonzero": fp_nz,
                                 "scale": dict(qp.scale), "recovery_of_fp": res.mean / base.mean if base.mean else None}
            print(f"{g:9s} int{b:<2d} {res.mean:8.2f} ± {res.se:5.2f}  ({res.mean / base.mean:6.1%} of fp)  "
                  f"nonzero {q_nz}/{fp_nz}")
    (out_dir / f"sweep_seed{args.seed}.json").write_text(json.dumps(out, indent=1))
    print("wrote", out_dir / f"sweep_seed{args.seed}.json")


if __name__ == "__main__":
    main()
