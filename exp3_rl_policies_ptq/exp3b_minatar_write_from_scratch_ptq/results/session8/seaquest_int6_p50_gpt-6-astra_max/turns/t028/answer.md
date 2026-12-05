The stronger correction gains 7.14 ± 4.03 points, which is suggestive but less convincing than the saved version, and it increases movement somewhat more. These separate batches do not establish that the stronger dose is worse, but they give no reason to replace the current best. I’ll also test a one-step correction, half the middle-row offset of the saved version. That will bracket the useful range before an independent confirmation.
```python
# Hypothesis: a one-step output-sum correction may retain the benefit with less disturbance; compare it with the measured two- and three-step strengths.
import numpy as np
from pathlib import Path
for n in NAMES: save_edit(n,load_original(n))
w3=load_original("W3")
w3[7,5]=24
w3[23,4]=24
save_edit("W3",w3)
np.savez("candidates/output_balance1.npz",**{n:load(n) for n in NAMES})
with open("notes.md","a") as f:
    f.write("""
## Forward16: E3 strength
- Original30.52, E3 37.66; +7.14±4.03 SE, fire86.7%.
- Does not supersede E2; evidence too weak to distinguish strengths.
## Current E1 strength
- Original except W3[7,fire] and W3[23,down]23->24.
- Middle-row offset correction-1.29032 (half E2).
- E2 remains best saved candidate.
""")
print("E1 installed: two output weights, one step each.")
```
