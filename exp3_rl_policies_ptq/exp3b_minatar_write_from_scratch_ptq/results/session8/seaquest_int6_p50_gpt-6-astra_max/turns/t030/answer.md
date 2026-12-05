The one-step correction also trends positive, at +5.84 ± 3.05 points, with almost no change in the action mix. Together, the strength tests support a modest output-balance repair, though they do not precisely locate the best dose. I’ll restore the two-step, four-weight version and run an independent paired batch. Replication is important here because choosing the largest noisy result would overstate the evidence.
```python
# Hypothesis: the E2 gain reflects a reproducible circuit correction, not merely a favorable practice batch.
import numpy as np
from pathlib import Path
z=np.load("candidates/best_E2.npz")
for n in NAMES: save_edit(n,z[n])
with open("notes.md","a") as f:
    f.write("""
## Forward17: E1 strength
- Original31.15, E1 36.98; +5.84±3.05 SE. Fire88.6% vs88.7%.
- All three modest correction strengths trend positive; E2 strongest current evidence.
## Current
- Restored E2 (four W3 edits) for independent paired replication.
""")
print("Restored E2; changed entries:",{n:int(np.count_nonzero(load(n)!=load_original(n))) for n in NAMES})
```
