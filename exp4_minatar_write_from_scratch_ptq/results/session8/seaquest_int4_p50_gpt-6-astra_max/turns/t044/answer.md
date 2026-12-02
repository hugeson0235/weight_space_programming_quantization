The supported checkpoint is restored. I’ll summarize the recorded states around those late evasions, then change only the column-7 reward weights in the eight danger detectors, from −3 to −2. This raises the net signal for a fish or submarine at that column without changing bullet weights or diver-pursuit connections. Earlier evasion and safer destination selection, with ordinary collection preserved, would support this repair.
```python
# Hypothesis: a one-grid-step reduction in c7 reward cancellation gives earlier right-side threat detection.
import numpy as np, json
from collections import defaultdict

def cells_from_grid(grid):
    letters = dict(player="P", danger="D", reward="R", projectile="J", trail="T", gauge="G")
    return {name: [(r,c) for r,row in enumerate(grid) for c,v in enumerate(row.split("|")) if ch in v]
            for name,ch in letters.items()}

tr = json.load(open("pass_22/traces.json"))
counts = defaultdict(list)
for ep in tr["episodes"]:
    steps = ep["steps_kept"]
    print("episode", ep["episode"], "score", ep["score"], "length",ep["length"])
    for s in steps[-4:]:
        cell = cells_from_grid(s["grid"])
        r = cell["player"][0][0]
        print(" t",s["t"],"row",r,
              "D", [p for p in cell["danger"] if abs(p[0]-r)<=1],
              "R", [p for p in cell["reward"] if abs(p[0]-r)<=1],
              "pUDF",[s["probs"][a] for a in [2,4,5]],"a",s["action"])
    for s in steps:
        cell = cells_from_grid(s["grid"])
        r = cell["player"][0][0]
        for c in [6,7]:
            if (r,c) in cell["danger"] and (r,c) in cell["reward"]:
                counts[c].append(s["probs"][5])
print("Recorded current-row enemy encounters:",
      {c: {"n":len(v),"mean_fire_prob":round(float(np.mean(v)),3),
           "fraction_fire_prob_gt_95pct":round(float(np.mean(np.array(v)>.95)),3)}
       for c,v in counts.items()})
w = load("W1")
for r in range(1,9):
    w[inp(r,7,2),15+r] = -2
save_edit("W1",w)
np.savez("checkpoints/right_warning1.npz", **{n:load(n) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Candidate right_warning1\nFrom best_5, only W1[reward(r,7), danger-unit(r)] changes -3 -> -2 in rows1:8. Intended to detect right-side fish/sub at c7 rather than c6; bullets unchanged. Causal probes next.\n")
print("Saved right_warning1: eight W1 integers changed from best_5.")
```
