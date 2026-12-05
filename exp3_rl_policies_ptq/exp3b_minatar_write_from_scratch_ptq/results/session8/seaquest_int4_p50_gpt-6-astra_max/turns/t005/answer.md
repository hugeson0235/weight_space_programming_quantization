The saved files contain the first four episodes, including observations and action probabilities, so they can distinguish a policy failure from unlucky collisions. I’ll summarize row changes, visible divers, oxygen-gauge cells, and terminal situations rather than dump entire grids. In particular, I want to know whether a diver changes the action distribution at all and whether firing remains dominant when movement is needed. This will give us concrete states for controlled activation probes.

```python
# Hypothesis: the original policy ignores diver locations and can stall at specific row/gauge combinations.
import json
import numpy as np
from pathlib import Path

data = json.loads(Path("pass_1/traces.json").read_text())
print("First step keys:", list(data["episodes"][0]["steps_kept"][0]))
def cells_of(step):
    grid = step["grid"]
    rows = grid.splitlines() if isinstance(grid, str) else grid
    cells = {}
    for r, row in enumerate(rows):
        cols = row.split("|") if isinstance(row, str) else row
        for c, cell in enumerate(cols):
            for letter in "PDRJTG":
                if letter in cell:
                    cells.setdefault(letter, []).append((r, c))
    return cells

for ep in data["episodes"]:
    steps = ep["steps_kept"]
    print("\nEP", ep["episode"], "score", ep["score"], "length", ep["length"])
    last_signature = None
    printed = 0
    for i, s in enumerate(steps):
        c = cells_of(s)
        players = c.get("P", [])
        row = players[0][0] if players else -1
        divers = sorted(set(c.get("R", [])) - set(c.get("D", [])))
        probs = np.asarray(s["probs"])
        signature = (row, tuple(divers), tuple(c.get("G", [])))
        noteworthy = (i < 4 or s["action"] != 5 or s["reward"] or
                      s["terminal"] or (divers and signature != last_signature and s["t"] % 10 == 0))
        if noteworthy and printed < 42:
            print("t", s["t"], "row", row, "divers", divers,
                  "danger", c.get("D", []), "gauge", [v[1] for v in c.get("G", [])],
                  "p(U,D,F)", probs[[2,4,5]].round(3).tolist(),
                  "a", s["action"], "r", s["reward"], "end", s["terminal"])
            printed += 1
        last_signature = signature
    if printed >= 42:
        print("Last step:", {k:v for k,v in steps[-1].items() if k != "grid"})
        print("Last cells:", cells_of(steps[-1]))
```
