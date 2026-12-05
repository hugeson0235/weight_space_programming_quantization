Stronger lookahead reaches 43.20 ± 2.63, but the probe still exposes a preventable escape failure. I’ll now test a different repair of the same danger pathway: compare each vertical action’s danger evidence with the evidence for staying, rather than saturating three independent “any danger” gates. Shared background enemy responses should then cancel, and an immediate escape should not be blocked merely because a more distant row contains an enemy. I’ll also remove the hard two-row veto in this trial; early adjacent-row warnings should handle sticky risk more selectively.

```python
# Hypothesis: relative danger gates preserve urgency and cancel irrelevant-row activity better than saturated independent OR gates.
import numpy as np
from pathlib import Path

# Preserve the strongest episode result so far.
Path("best_43").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("best_43")/(n+".npy"),load(n))

# Start from the boundary-corrected treasure repair.
for n in NAMES:
    target=np.load(Path("boundary_late")/(n+".npy"))
    if not np.array_equal(load(n),target):
        save_edit(n,target)

w1=load("W1").copy()
for r in range(1,9):
    for p in range(1,9):
        for u in [r-1,r+7,r+15]:
            w1[inp(p,5,0),u]=0
    if r<8:
        w1[inp(r+1,5,0),r-1]=1
    if r==1:
        w1[inp(1,5,0),r-1]=1
    if r>1:
        w1[inp(r-1,5,0),r+7]=1
    if r==8:
        w1[inp(8,5,0),r+7]=1
    w1[inp(r,5,0),r+15]=1

w2=load("W2").copy()
w2[:,:3]=0
w2[0:8,0]=1
w2[16:24,0]=-1
w2[8:16,1]=1
w2[16:24,1]=-1
b2=load("b2").copy()
b2[:3]=0
w3=load("W3").copy()
w3[:3,:]=0
# Common-mode-balanced readout: up - wait = -14*g_up; down - wait = -14*g_down.
w3[0,[0,2,4]]=[7,-7,7]
w3[1,[0,2,4]]=[7,7,-7]
for n,a in [("W1",w1),("W2",w2),("b2",b2),("W3",w3)]:
    save_edit(n,a)
Path("relative_safety").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("relative_safety")/(n+".npy"),load(n))
print("Relative gates: up group minus stay group; down group minus stay group.")
print("Player conditioning: one-step destinations only; original horizontal danger/trail filters retained.")
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes12–13: lookahead2\n"
        "- READ: earlier two-row veto works, but unsafe boundary holding remains (safe escape only .086 probability).\n"
        "- Paired PLAY128:43.20±2.63 vs.36±.06; gain42.84±2.63; length763. Saved best_43/.\n"
        "\n## Current trial relative_safety\n"
        "- Restore boundary_late treasure circuit; hazard player coefficients now encode one-step destinations with q1.\n"
        "- W2 gates compare up-versus-stay and down-versus-stay detector sums, biases0; common irrelevant danger should cancel.\n"
        "- W3 common-mode-balanced readout provides action-vs-wait penalties up to160 without exceeding integer limits.\n"
        "- Third old danger gate is unused (zero activation). No episode results yet.\n"
    )
```
