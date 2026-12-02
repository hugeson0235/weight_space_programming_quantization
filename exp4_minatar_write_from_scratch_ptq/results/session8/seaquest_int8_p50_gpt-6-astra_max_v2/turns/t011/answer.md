The first paired test gave +2.05 ± 3.50 points, so the symmetry repair is not yet a demonstrated improvement. It increased firing as predicted, but the score evidence is too noisy to retain it as the best network. I’ll test the predeclared half-strength correction next to see whether a partial adjustment preserves useful movement that the full repair reduced.
```python
# Hypothesis: a half-strength correction may retain useful exploration while reducing the largest quantization-induced row asymmetries.
import json, numpy as np
p=json.load(open("pass_4/episodes.json"))
a=np.asarray(p["original"]["scores"]); b=np.asarray(p["edited"]["scores"]); delta=b-a
print("Full neutral correction:",len(delta),"paired episodes",
      "delta",round(delta.mean(),4),"SE",round(delta.std(ddof=1)/np.sqrt(len(delta)),4))
q=np.load("snapshots/neutral_half.npz")
for n in NAMES:
    if np.any(load(n)!=q[n]): save_edit(n,q[n])
with open("notes.md","a") as f:
    f.write("\n## Passes 3–4: full neutral correction\nRead confirmed empty middle-row fire .804–.810 vs original .510–.798; diver, danger and low-O2 responses retained. Paired 128: original 38.52, edited 40.57, delta +2.05 SE 3.50. Not a demonstrated gain; do not declare best. Current candidate switched to predeclared neutral_half. Passes used 4/50.\n")
print("Loaded neutral_half; original remains the validated fallback.")
```
