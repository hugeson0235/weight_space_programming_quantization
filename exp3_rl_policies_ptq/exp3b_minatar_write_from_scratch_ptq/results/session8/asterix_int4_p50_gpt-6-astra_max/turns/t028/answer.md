The probes exposed another quantization artifact: with the first graded code, a treasure trail could lower the apparent danger of moving toward it enough to cancel a future-enemy warning. Passed treasure also caused an unwanted attraction. I’ll shift every danger detector’s player code down one integer and raise its approaching-enemy signal by one, preserving the enemy-present codes while pushing empty and treasure-only states into the inactive tail. I’ll also use the now-unused third danger unit for a modest waiting preference, so equal danger estimates do not trigger random boundary escapes.

```python
# Hypothesis: offsetting the danger code removes treasure-trail leakage; a constant wait preference resolves equal-danger boundary ties.
import numpy as np
from pathlib import Path

w1=load("W1").copy()
danger_profile=[0,0,2,2,4,4,4,2,2,0]
trail_profile=[0,0,0,-2,-2,-4,-2,-2,0,0]
for r in range(1,9):
    for u in [r-1,r+7,r+15]:
        for c in range(10):
            w1[inp(r,c,1),u]=danger_profile[c]
            w1[inp(r,c,4),u]=trail_profile[c]
        for p in range(1,9):
            w1[inp(p,5,0),u]-=1
b2=load("b2").copy()
w3=load("W3").copy()
b2[2]=1
w3[2,0]=1
for n,a in [("W1",w1),("b2",b2),("W3",w3)]:
    save_edit(n,a)
Path("offset_relative_wait1").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("offset_relative_wait1")/(n+".npy"),load(n))
print("Danger player codes: immediate1, two-step0, irrelevant-1; approaching signal2.")
print("Wait tie-break: b2[2]=1, W3[2,no-op]=1; all other third-unit connections remain zero.")
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Pass16: graded_relative diagnostic failure\n"
        "- Future danger blocks movement alone, but intermediate treasure cancels the warning; passed gold attracts movement.\n"
        "- Cause: q2 player-only activation is insufficiently saturated; negative treasure trails alter the relative-danger baseline.\n"
        "- Boundary equal-danger ties still choose unsafe escape with appreciable probability.\n"
        "\n## Current trial offset_relative_wait1\n"
        "- Shift all hazard player codes down1 (immediate1/future0/irrelevant-1), raise approaching signal from1 to2.\n"
        "- Enemy-present codes unchanged; player-only/treasure-trail states now deeply inactive.\n"
        "- Use unused h2 unit2 for a small fixed no-op tie-break, b2=1/W3noop=1.\n"
        "- Not evaluated yet. Earlier established best remains best_43/.\n"
    )
```
