The relative-gate candidate falls to 11.37 points, so passing a few local probes was not sufficient. Removing two-row protection was too aggressive: a sticky repeat can cross an otherwise safe intermediate row and hit an enemy beyond it. I’ll restore lookahead, but encode immediate destinations more strongly than two-step destinations and give all danger groups matching horizontal filters. This should preserve both sticky protection and the ability to prefer an immediate escape over a weaker future concern.

```python
# Hypothesis: matched spatial filters and graded immediate/two-step player codes repair relative-gate sticky failures.
import numpy as np, json
from pathlib import Path

tr=json.loads(Path("pass_15/traces.json").read_text())
for ep in tr["episodes"]:
    print("episode",ep["episode"],"score",ep["score"],"length",ep["length"])
    for s in ep["steps_kept"][-2:]:
        cells={ch:[] for ch in ["P","D","R","T"]}
        for r,row in enumerate(s["grid"]):
            for c,cell in enumerate(row.split("|")):
                for ch in cells:
                    if ch in cell:
                        cells[ch].append([r,c])
        print(" t",s["t"],"a",s["action"],"p(n,u,d)",
              np.round(np.asarray(s["probs"])[[0,2,4]],3).tolist(),"cells",cells)

w1=load("W1").copy()
w1[:,:24]=0
danger_profile=[0,0,1,1,2,2,2,1,1,0]
trail_profile=[0,0,0,-1,-1,-2,-1,-1,0,0]
for r in range(1,9):
    for u in [r-1,r+7,r+15]:
        for c in range(10):
            w1[inp(r,c,1),u]=danger_profile[c]
            w1[inp(r,c,4),u]=trail_profile[c]
    for p in range(1,9):
        up1=max(1,p-1)
        up2=max(1,p-2)
        dn1=min(8,p+1)
        dn2=min(8,p+2)
        w1[inp(p,5,0),r-1]=2 if up1==r else (1 if up2==r else 0)
        w1[inp(p,5,0),r+7]=2 if dn1==r else (1 if dn2==r else 0)
        w1[inp(p,5,0),r+15]=2 if p==r else 0
save_edit("W1",w1)
Path("graded_relative").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("graded_relative")/(n+".npy"),load(n))
print("Hazard code: approaching signal 1; player immediate=2, future=1; matched filters for all three actions.")
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes14–15: immediate-only relative_safety rejected\n"
        "- READ fixes selected boundary escapes and keeps directional vetoes.\n"
        "- PLAY128 only11.37±1.31 vs original.27±.06, length301. Removing two-step protection was harmful.\n"
        "\n## Current trial graded_relative\n"
        "- Retain relative gates, but restore two-step lookahead with q1 versus immediate-destination q2.\n"
        "- Match all three groups' horizontal profiles: approaching enemy signal1, passed signal0.\n"
        "- This yields a weaker future detector than immediate detector, instead of equal saturated vetoes.\n"
        "- Treasure circuit unchanged. No default-wait bias yet.\n"
    )
```
