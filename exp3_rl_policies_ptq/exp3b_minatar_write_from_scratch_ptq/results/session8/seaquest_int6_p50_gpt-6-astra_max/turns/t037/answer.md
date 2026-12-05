The halved-cancellation edit does not improve score: −1.41 ± 3.10 points, despite longer episodes. That is consistent with its observed cost of dodging shootable enemies on the left too early, so I’ll reject it. A more selective repair is to leave all reward cancellation and left-side sensing intact, but strengthen danger inputs on the right, where this left-facing submarine cannot shoot incoming threats. I’ll test whether that unmasks the same bullets without changing the left-enemy decisions.
```python
# Hypothesis: strengthening only right-side danger inputs unmasks incoming threats without sacrificing the original left-side firing behavior.
import numpy as np
from pathlib import Path
z=np.load("candidates/best_E2.npz")
for n in NAMES: save_edit(n,z[n])
w1=load_original("W1")
for r in range(1,9):
    j=r+15
    for c,q in [(6,31),(7,31),(8,16)]:
        w1[inp(r,c,1),j]=q
save_edit("W1",w1)
np.savez("candidates/danger_right_strong_E2.npz",**{n:load(n) for n in NAMES})
print("Right danger profile cols6/7/8: original [27,19,8] -> [31,31,16], in 8 row detectors.")
print("Negative reward weights restored to original; left side unchanged.")
with open("notes.md","a") as f:
    f.write("""
## Forward20–21: Fhalf rejected
- Unmasked 1-diver and col6 2-diver bullets, but changed left-side enemy col3 from firing to evasion.
- Paired128: original33.07, Fhalf31.66; -1.41±3.10 SE. Length1496 vs1403 but lower score, consistent with a shooting cost.
## Current Gstrong: selective right-side warning
- Base E2 restored.
- Only danger-channel W1 cols6,7,8 into units16–23: [27,19,8] -> [31,31,16].
- All reward cancellation and left-side weights unchanged.
- Hypothesis: unmask unshootable right-side incoming threats without losing left-side kills. Pending causal read/play.
""")
```
