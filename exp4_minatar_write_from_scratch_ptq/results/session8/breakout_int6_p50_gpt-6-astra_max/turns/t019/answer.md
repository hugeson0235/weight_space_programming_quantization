The margin repair raised the mean to 16.99 ± 1.85, with a paired gain of +16.45 ± 1.84 over the original. That is a substantial improvement, but failures are still frequent and scores vary widely. I’ll save this candidate and examine its ending traces to see whether the remaining misses are late positioning failures. If so, I’ll change only the ascent target calculations, keeping the now-validated gates and output readout fixed.
```python
# Hypothesis: after fixing weak vertical gating, residual failures come from insufficient preparation before descent.
import json, numpy as np, shutil
from pathlib import Path

np.savez("best_B.npz", **{n: load(n) for n in NAMES})
if Path("best_B_state").exists():
    shutil.rmtree("best_B_state")
shutil.copytree("state", "best_B_state")

def extract(grid):
    out = {k: None for k in "PJT"}
    rows = grid.splitlines() if isinstance(grid, str) else grid
    for r, row in enumerate(rows):
        for c, cell in enumerate(row.split("|")):
            for k in out:
                if k in cell:
                    out[k] = (r, c)
    return out

tr = json.loads(Path("pass_9/traces.json").read_text())
for ep in tr["episodes"]:
    print("\nepisode", ep["episode"], "score", ep["score"], "length", ep["length"])
    for s in ep["steps_kept"][-14:]:
        p = extract(s["grid"])
        print("t", s["t"], "P", p["P"][1], "B", p["J"], "T", p["T"],
              "a", s["action"], "r", s["reward"], "terminal", s["terminal"])

with Path("notes.md").open("a") as f:
    f.write(
        "\n## Forward passes 8–9: candidate B, error gain 4\n"
        "READ: all twelve weak/strong direction and alignment probes correct. "
        "PLAY paired 128: original 0.55 ±0.04 SE; edited 16.99 ±1.85, "
        "paired +16.45 ±1.84; 122 better, 0 worse. Median 7, max 91, "
        "mean length 210. Clearly improves on original and candidate A. "
        "Saved best_B.npz / best_B_state/.\n"
    )
```
