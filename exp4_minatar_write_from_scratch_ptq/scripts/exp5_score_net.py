"""Score saved quantized networks (*.npz from save_quantized) on the hidden 1,000-episode evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_lab.quantwsp import settings as S  # noqa: E402
from wsp_lab.quantwsp.contracts import EvalSpec  # noqa: E402
from wsp_lab.quantwsp.evaluate import evaluate  # noqa: E402
from wsp_lab.quantwsp.quantize import dequantize, load_quantized  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("game", choices=list(S.GAMES))
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--episodes", type=int, default=S.PAPER_EPISODES)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for p in args.nets:
        spec = EvalSpec(args.game, args.episodes, args.seed, S.STICKY_ACTION_PROB, S.MAX_EPISODE_STEPS, S.default_workers())
        res = evaluate(dequantize(load_quantized(p)), spec)
        d = asdict(res)
        d.pop("scores")
        d.pop("lengths")
        out = Path(p).with_name(Path(p).stem + f"_hidden{args.episodes}_s{args.seed}.json")
        out.write_text(json.dumps(d, indent=1))
        print(f"{args.game} {p}: {res.mean:.2f} ± {res.se:.2f} (len {res.mean_length:.0f}) -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
