The paired test shows a real but modest improvement: +1.20 points with a standard error of 0.39. Movement increased in the predicted directions, but the edited network’s shorter episodes suggest that pursuit is introducing risks rather than fully restoring the policy. I’ll save this as the first supported checkpoint and inspect the edited traces for collisions, oxygen failures, and oscillation between diver rows. That should tell us whether to weaken pursuit, repair the danger interaction, or give oxygen control priority.

```python
# Hypothesis: the modest gain is limited by unsafe diver pursuit or competition with the oxygen ascent signal.
import json
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
checkpoint("checkpoints/best_1.npz")
print(Path("pass_4/README.txt").read_text())
d = json.loads(Path("pass_4/traces.json").read_text())
print("Trace top keys:", list(d))
print("Trace network:", d.get("network"))
e = json.loads(Path("pass_4/episodes.json").read_text())
for net, vals in e.items():
    print(net, "keys", list(vals))
    for key, v in vals.items():
        a = np.asarray(v)
        if a.ndim == 1:
            print(" ", key, "quantiles", np.quantile(a, [0,.25,.5,.75,.9,1]).round(1).tolist())

helper = '''
import json
import numpy as np
from pathlib import Path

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

def summarize_traces(pass_num, max_lines=28):
    d = json.loads(Path(f"pass_{pass_num}/traces.json").read_text())
    print("NETWORK", d.get("network", "?"))
    for ep in d.get("episodes", []):
        steps = ep["steps_kept"]
        print("\\nEP", ep["episode"], "score", ep["score"], "length", ep["length"])
        selected = []
        for i, s in enumerate(steps):
            c = cells_of(s)
            p = c.get("P", [])
            row = p[0][0] if p else -1
            divers = sorted(set(c.get("R", [])) - set(c.get("D", [])))
            if i < 3 or s["terminal"] or s["reward"] or (s["action"] != 5 and s["t"] % 5 == 0) or (s["t"] % 40 == 0):
                selected.append((s, c, row, divers))
        if len(selected) > max_lines:
            selected = selected[:max_lines//2] + selected[-max_lines//2:]
        for s, c, row, divers in selected:
            print("t", s["t"], "row", row, "div", divers,
                  "danger", c.get("D", []), "G", [v[1] for v in c.get("G", [])],
                  "pUDF", np.asarray(s["probs"])[[2,4,5]].round(3).tolist(),
                  "a", s["action"], "r", s["reward"], "end", s["terminal"])
'''
Path("trace_helpers.py").write_text(helper)
exec(helper)
summarize_traces(4)

with open("notes.md", "a") as f:
    f.write("""
## Pass 3 (causal D1 read) and pass 4 (paired play)
Read: safe diver above -> up .998, below -> down .999; original fire .996 for both.
Neutral -> fire .999; dangerous target row still blocked.
Current-row diver can suppress urgent ascent; also masks danger via negative reward weights.
128 paired episodes: original 2.25(SE .25), D1 3.45(SE .33), paired +1.20(SE .39).
D1 mean length385, fire87.3%, up5.7%, down7.0%.
First supported checkpoint: checkpoints/best_1.npz (same as diver1.npz).
""")
```
