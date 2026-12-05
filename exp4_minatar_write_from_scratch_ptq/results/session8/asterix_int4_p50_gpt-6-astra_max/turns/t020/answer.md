The boundary repair scores 39.66 ± 1.97 and lengthens episodes to 753 steps on average, though its score advantage over the previous candidate is not yet statistically clear. Its targeted probes and traces justify keeping it as a provisional safety correction, not claiming a proven extra gain. Next I’ll address sticky overshoot: an enemy two rows ahead can be missed until it is too late to cancel a repeated vertical action. Increasing only those two-row player offsets should veto the move one column earlier while preserving the immediate-danger detectors.

```python
# Hypothesis: stronger two-row lookahead prevents sticky vertical overshoot into approaching enemies.
import numpy as np, json
from pathlib import Path

tr=json.loads(Path("pass_11/traces.json").read_text())
for ep in tr["episodes"]:
    print("episode",ep["episode"],"score",ep["score"],"length",ep["length"])
    for s in ep["steps_kept"][-3:]:
        coords={ch:[] for ch in ["P","D","R","T"]}
        for r,row in enumerate(s["grid"]):
            for c,cell in enumerate(row.split("|")):
                for ch in coords:
                    if ch in cell:
                        coords[ch].append([r,c])
        print(" t",s["t"],"action",s["action"],"p(n,u,d)",
              np.round(np.asarray(s["probs"])[[0,2,4]],3).tolist(),"cells",coords)

w1=load("W1").copy()
changes=[]
for r in range(1,9):
    if r+2<=8:
        i,u=inp(r+2,5,0),r-1
        changes.append((r+2,u,int(w1[i,u]),2))
        w1[i,u]=2
    if r-2>=1:
        i,u=inp(r-2,5,0),r+7
        changes.append((r-2,u,int(w1[i,u]),2))
        w1[i,u]=2
save_edit("W1",w1)
Path("lookahead2").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("lookahead2")/(n+".npy"),load(n))
print("Lookahead changes:",changes)
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes10–11: boundary_late\n"
        "- READ confirms safe waiting in recorded boundary trap and immediate escape once exit clears, both boundaries.\n"
        "- Paired PLAY128:39.66±1.97 vs.40±.07; gain39.26±1.97; length753. Increment over38-point candidate not statistically clear.\n"
        "- boundary_late saved; provisional mechanistic improvement.\n"
        "\n## Current trial lookahead2\n"
        "- On boundary_late, increase12 two-row-ahead player coefficients in up/down danger detectors from1 to2.\n"
        "- Intended to block movement before a sticky repeat can enter an approaching enemy row.\n"
    )
```
