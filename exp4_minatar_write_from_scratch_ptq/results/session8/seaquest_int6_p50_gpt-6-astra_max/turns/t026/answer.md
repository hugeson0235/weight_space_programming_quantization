The four-weight correction gains 11.38 points with a 3.69-point paired standard error, and firing stays near baseline at 88.1%. That is the first clear score improvement, so I’ll preserve it as the current best rather than retaining the more extensive hidden-layer edits. I’ll now test one additional output-grid step in the same two action groups. This checks whether the benefit is a local correction or whether a stronger upward preference starts to hurt.
```python
# Hypothesis: a slightly stronger correction to the same fire/down background sums may improve ascent further, but must not induce row oscillation.
import numpy as np, shutil
from pathlib import Path
np.savez("candidates/best_E2.npz",**{n:load(n) for n in NAMES})
if Path("state").is_dir():
    shutil.copytree("state","best_E2_state",dirs_exist_ok=True)
w3=load("W3")
w3[7,5]=25
w3[23,4]=25
save_edit("W3",w3)
np.savez("candidates/output_balance3.npz",**{n:load(n) for n in NAMES})
print("E3 W3 output-sum changes:",
      {"fire_sum":float(w3[:8,5].sum()*SCALE["W3"]),
       "down_sum":float(w3[16:24,4].sum()*SCALE["W3"])})
with open("notes.md","a") as f:
    f.write("""
## Forward 14–15: E2 is first clearly positive candidate
- READ confirms middle-row fire/down shifts of-2.58065 while hidden computations unchanged.
- Empty row4 fire98.2% (not global wandering); emergency same-row-diver up16.7%->72.5%.
- Paired128: original30.09, E2 41.48; gain+11.38±3.69 SE (~3.1SE).
- Fire88.1% vs88.9%, so improvement not merely increased movement.
- CURRENT BEST: candidates/best_E2.npz (also best_E2_state if state folder exists), exactly four W3 entries23->24.
## Current E3 strength test
- Based on E2, W3[7,fire] and W3[23,down]24->25.
- Common middle-row fire/down background correction now-3.87097; same mechanism, no hidden changes.
""")
```
