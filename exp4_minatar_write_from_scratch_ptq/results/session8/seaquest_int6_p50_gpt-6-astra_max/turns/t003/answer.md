The connectivity reveals a specific problem to test: a diver in the destination row has weight 2, but divers one through four rows away all have weight 1. Those equal weights can erase the incentive to move toward a diver until it is already adjacent. The action circuits also have different rounded biases, so some rows may become unintended resting places. I’ll summarize the recorded decisions around divers and danger before probing these effects directly.
```python
# Hypothesis: flattened diver-distance weights create row traps; trace probabilities should reveal weak pursuit beyond adjacent rows.
import json
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path

data=json.loads(Path("pass_1/traces.json").read_text())
def features(step):
    grid=[row.split("|") for row in step["grid"]]
    player=[(r,c) for r,row in enumerate(grid) for c,cell in enumerate(row) if "P" in cell]
    divers=[(r,c) for r,row in enumerate(grid[:9]) for c,cell in enumerate(row) if "R" in cell and "D" not in cell]
    dangers=[(r,c) for r,row in enumerate(grid[:9]) for c,cell in enumerate(row) if "D" in cell]
    gauge=[c for c,cell in enumerate(grid[9]) if "G" in cell]
    return player[0][0],divers,dangers,gauge
for ep in data["episodes"]:
    rows=Counter()
    print("\nEP",ep["episode"],"score",ep["score"],"length",ep["length"])
    for st in ep["steps_kept"]:
        rows[features(st)[0]]+=1
    print("row counts in kept trace",dict(sorted(rows.items())))
    print("last steps: t,row,divers,dangers,gauge,P(up/down/fire),action,terminal")
    for st in ep["steps_kept"][-8:]:
        row,ds,es,g=features(st)
        print(st["t"],row,ds,es,g,[st["probs"][i] for i in [2,4,5]],st["action"],st["terminal"])

print("\nFirst distinct safe pursuit states (nearest diver at least two rows away):")
seen=set()
for ep in data["episodes"]:
    for st in ep["steps_kept"]:
        row,ds,es,g=features(st)
        if not ds or row<2 or any(abs(r-row)<=1 and 3<=c<=7 for r,c in es):
            continue
        distances=[r-row for r,c in ds]
        if min(abs(d) for d in distances)<2: continue
        key=(row,tuple(sorted(set(r for r,c in ds))))
        if key in seen: continue
        seen.add(key)
        print("ep",ep["episode"],"t",st["t"],"row",row,"divers",ds,
              "p(up/down/fire)",[st["probs"][i] for i in [2,4,5]])
        if len(seen)>=18: break
    if len(seen)>=18: break

print("\nDiver distance q-profile by destination row, fire circuit:")
w2=load_original("W2")
for r in range(1,9):
    print("row",r,"diver rows2..8",w2[9:16,r-1].tolist())
with open("notes.md","a") as f:
    f.write("\n## Specific hypothesis\nDiver attraction W2 profile is q=2 at distance 0, q=1 at distances 1–4, q=0 beyond. This loses relative distance ordering and may trap the policy away from divers. Need controlled READ tests and causal edits.\n")
```
