The restored left-side signal correctly brings firing at a shootable enemy back to essentially 100%, and it still yields to bullets and low oxygen. However, a three-object probe exposed an overcorrection: a left-side enemy plus a diver can make firing override an immediate threat on the right. I won’t rely on that strength. I’ll reduce the left detector’s effective activation change, as with the diver repair, and check that safe firing survives while the combined-threat failure disappears.

```python
# Hypothesis: a smaller effective left-feature signal preserves safe firing without overriding combined central threats.
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
q = {n: load(n).copy() for n in NAMES}
for row in range(2, 9):
    unit = row + 23
    for col in range(4):
        q["W1"][inp(row, col, 1), unit] = 4
    q["b1"][unit] = -5
apply_candidate(q)
checkpoint("checkpoints/danger2_left_soft.npz")
print("Left detectors now: W1=4 on cols0:3, b1=-5; W2 fire link still +1.")
print("Changed entries vs original:",
      {n: int(np.count_nonzero(q[n] != load_original(n))) for n in NAMES})

with open("notes.md", "a") as f:
    f.write("""
## Pass11: full left reconnection causal probes
Shootable left enemy: fire .243 -> ~1. Bullets and separate central threats still escaped.
Low-oxygen ascent .996; left enemy plus diver above: fire .601/up .399.
But simultaneous left enemy + current diver + right threat -> fire1 (unsafe).
Rejected this strength before episode evaluation.
## Candidate danger2-left-soft
Compress left detector activation: H1 units25:31 W1=4 (was5), b1=-5 (was-4).
Keep W2 link+1 and absent-feature compensation.
Saved checkpoints/danger2_left_soft.npz.
""")
```
