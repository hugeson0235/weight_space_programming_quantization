The interval repair greatly improved survival—113 of 128 episodes reached the step limit—but lowered mean reward to 131.00. Long survival with much less brick reward suggests that allowing either bounce direction creates repetitive trajectories that stop clearing bricks. I will inspect the recorded late-episode states and test a narrower change: aim for the original row-8 column early in descent, then accept either catch column from row 6 onward. This should preserve a consistent bounce preference while relaxing the dangerous late corrections seen in the failure traces.

```python
# Hypothesis: early single-column targeting preserves brick coverage, while a late catch interval reduces sticky misses.
import numpy as np
import json
from pathlib import Path

def extract(grid):
    rows = grid.splitlines() if isinstance(grid, str) else grid
    out = {"P": [], "J": [], "T": [], "R": []}
    for r, row in enumerate(rows):
        for c, cell in enumerate(row.split("|") if isinstance(row, str) else row):
            for letter in out:
                if letter in cell:
                    out[letter].append((r, c))
    return out

tr = json.loads(Path("pass_11/traces.json").read_text())
for ep in tr["episodes"]:
    tail = ep["steps_kept"][-100:]
    grids = [json.dumps(s["grid"]) for s in tail]
    bricks = [len(extract(s["grid"])["R"]) for s in tail]
    rewards = sum(s["reward"] for s in tail)
    print("Episode", ep["episode"], "score", ep["score"], "length", ep["length"],
          "last100 reward", rewards, "unique grids", len(set(grids)),
          "brick count range", (min(bricks), max(bricks)))
    printed = 0
    for s in tail:
        z = extract(s["grid"])
        if z["J"] and z["J"][0][0] == 8 and printed < 8:
            print("  bottom:", s["t"], "P", z["P"], "ball", z["J"],
                  "trail", z["T"], "action", s["action"])
            printed += 1

def reflected_column(z):
    z = int(z) % 20
    return z if z < 10 else 19-z

w1 = np.load("candidate_down_interval/W1.npy").copy()
for j, direction in ((0, 1), (1, -1)):
    for r in range(6):
        for c in range(10):
            target = reflected_column(c + direction*(8-r))
            w1[inp(r, c, 3), j] = target-4
            w1[inp(r, c, 3), 6+j] = target-4
save_edit("W1", w1)
Path("candidate_late_interval6").mkdir(exist_ok=True)
for name in NAMES:
    np.save(Path("candidate_late_interval6") / (name + ".npy"), load(name))
print("Late interval W1 changes versus full interval:",
      int(np.count_nonzero(w1 != np.load("candidate_down_interval/W1.npy"))))

with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes 10--11: full descending catch interval\n"
        "READ: all 16 lower/inside/upper/wall probes correct.\n"
        "Paired PLAY 128: 131.00 +/-7.95 vs original 0.52; gain "
        "+130.48 +/-7.96. Mean length 9242; 113/128 reach cap. "
        "Survival improves dramatically but reward falls below best_310, "
        "suggesting trajectory loops rather than missed catches.\n"
        "Current hypothesis-driven variant: single row-8 target for rows 0--5, "
        "full legal interval for rows >=6. This preserves early bounce preference "
        "and avoids late endpoint correction cycles. Saved "
        "candidate_late_interval6/. Best score checkpoint remains best_310/.\n"
        "Forward passes used: 11/50.\n"
    )
```
