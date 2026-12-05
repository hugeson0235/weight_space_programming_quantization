The edited traces show that diver collection now works, but pursuit can override surfacing and can pull the submarine into a row where a diver masks danger. The one-grid-step reconnection is therefore too strong for these nearly binary diver units. I’ll test a weaker effective signal by keeping reward–danger cancellation intact while moving the diver detectors below saturation: one diver will produce a smaller activation change. This should still guide movement, but it should no longer cancel the low-oxygen ascent signal or suppress escape so strongly.

```python
# Hypothesis: a sub-saturated diver detector restores a small effective downstream influence despite the coarse W2 grid.
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
q = diver_candidate(strength=1)
for row in range(2, 9):
    unit = row + 7
    for col in range(10):
        q["W1"][inp(row, col, 1), unit] = -4
        q["W1"][inp(row, col, 2), unit] = 4
    q["b1"][unit] = -6

apply_candidate(q)
checkpoint("checkpoints/diver_soft.npz")
print("Changed entries vs original:",
      {n: int(np.count_nonzero(q[n] != load_original(n))) for n in NAMES})
print("Diver units now use W1 reward/danger +/-4 and b1=-6; directional W2 remains +/-1.")

with open("notes.md", "a") as f:
    f.write("""
## D1 trace findings; candidate DS
D1 collects divers but current-row inhibition and competing downward pursuit delay oxygen ascent.
Example pass4 ep0: low-oxygen ascent interrupted repeatedly; oxygen death at390.
Ep3 enters diver row with nearby enemy and dies at44; negative reward terms mask danger.
Test weaker effective diver strength: H1 diver units9:15 W1 +/-7 -> +/-4, b1 -5 -> -6.
Reward-danger cancellation preserved. Same restored W2 and calibration.
Saved checkpoints/diver_soft.npz; not yet measured.
""")
```
