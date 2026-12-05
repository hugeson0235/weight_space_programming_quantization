The probes confirm that the correction removes much of the empty-water directional bias while preserving decisive diver pursuit and threat evasion. However, it also makes the submarine linger on row 1, where the separate descent circuit is supposed to move it away from the surface. I will exempt that one boundary scorer rather than override an intentional special case. The episode test will therefore evaluate consistency repair in the ordinary rows while retaining the previously successful initial-descent behavior.
```python
# Hypothesis: preserve the special row-1 descent policy while correcting duplicate scorer offsets elsewhere.
import numpy as np
base=np.load("candidates/best_Hlocal.npz")
w2=load("W2")
w2[1,17]=base["W2"][1,17]
save_edit("W2",w2)
np.savez("candidates/scorer_sync_boundary_Hlocal.npz",**{n:load(n) for n in NAMES})
print("Restored boundary descent gate W2[1,17] =",int(w2[1,17]))
print("Extra edits vs Hlocal:",{n:int(np.count_nonzero(load(n)!=base[n])) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Forward27: Jsync causal check\n"
            "- Empty rows4–6 fire96–98%; near-diver pursuit remains~100%; bullet evasion preserved, with direction now favoring the central safer row.\n"
            "- Unwanted row1 trapping: fire~100% instead of Hlocal~82%; therefore exempted W2[1,17] (special initial-descent scorer) from calibration before play.\n"
            "- Candidate now scorer_sync_boundary_Hlocal.npz. Low-oxygen row4 same-row diver up53% vs Hlocal73%, an acknowledged small tradeoff.\n")
```
