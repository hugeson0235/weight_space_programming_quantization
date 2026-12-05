The anticipatory repair raised the mean to 482.89 ± 25.38, with a paired gain of +482.37 ± 25.38; all 128 edited episodes beat the original, and 37 reached the step limit. That is close to the reported full-precision mean, though these practice results do not establish its hidden-test score. I’ll checkpoint this strong candidate before making any further changes. The next step is to inspect its remaining failures and determine whether a small, evidence-based robustness edit is justified.
```python
# Hypothesis: the main quantization failure is repaired; any further edit must address specific residual misses.
import json, numpy as np, shutil
from pathlib import Path

np.savez("best_C.npz", **{n: load(n) for n in NAMES})
if Path("best_C_state").exists():
    shutil.rmtree("best_C_state")
shutil.copytree("state", "best_C_state")

def extract(grid):
    out = {k: None for k in "PJT"}
    rows = grid.splitlines() if isinstance(grid, str) else grid
    for r, row in enumerate(rows):
        for c, cell in enumerate(row.split("|")):
            for k in out:
                if k in cell:
                    out[k] = (r, c)
    return out

tr = json.loads(Path("pass_11/traces.json").read_text())
for ep in tr["episodes"]:
    print("\nepisode", ep["episode"], "score", ep["score"], "length", ep["length"])
    for s in ep["steps_kept"][-16:]:
        p = extract(s["grid"])
        print("t", s["t"], "P", p["P"][1], "B", p["J"], "T", p["T"],
              "a", s["action"], "r", s["reward"], "end", s["terminal"])

episodes = json.loads(Path("pass_11/episodes.json").read_text())
scores = np.asarray(episodes["edited"]["scores"])
lengths = np.asarray(episodes["edited"]["lengths"])
print("\nScore quantiles:", np.quantile(scores, [0, .1, .25, .5, .75, .9, 1]).round(1).tolist())
print("Finished under 100 steps:", int(np.sum(lengths < 100)))
print("Exact edited entries by tensor:",
      {n: int(np.count_nonzero(load(n) != load_original(n))) for n in NAMES})

with Path("notes.md").open("a") as f:
    f.write(
        "\n## Forward passes 10–11: anticipatory candidate C\n"
        "READ: all ten anticipation/alignment probes correct.\n"
        "Paired PLAY 128: edited 482.89 ±25.38 SE, original 0.52 ±0.04; "
        "paired gain +482.37 ±25.38, 128/128 better. Median 503.5, "
        "min19 max834, mean length5873, 37/128 at step cap. "
        "Current best saved best_C.npz and best_C_state/. "
        "This approaches supplied full-precision mean500.6; hidden score unknown.\n"
    )
```
