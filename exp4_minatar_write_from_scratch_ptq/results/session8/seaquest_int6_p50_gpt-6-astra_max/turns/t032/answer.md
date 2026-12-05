The replication is much smaller, at +0.52 ± 3.64 points, so the first batch overstated the likely gain. I’ll pool both batches and keep the four-weight repair only as a modestly supported base. The next question is whether diver inputs can mask an approaching bullet inside the danger detectors: those units subtract reward-channel weights, including diver cells, from danger. I’ll inspect matched masked and unmasked threats before making any threshold change.
```python
# Hypothesis: E2 has a modest pooled benefit, while remaining failures may involve diver-induced masking of danger detector thresholds.
import json
import numpy as np
from pathlib import Path
diffs=[]; oscores=[]; escores=[]
for k in [15,18]:
    d=json.loads(Path(f"pass_{k}/episodes.json").read_text())
    o=np.array(d["original"]["scores"],float); e=np.array(d["edited"]["scores"],float)
    diffs.extend(e-o); oscores.extend(o); escores.extend(e)
diffs=np.array(diffs)
mean=float(diffs.mean()); se=float(diffs.std(ddof=1)/np.sqrt(len(diffs)))
print("E2 pooled n",len(diffs),"original",np.mean(oscores),"edited",np.mean(escores),
      "paired gain",round(mean,3),"SE",round(se,3))
print("Danger unit row3 inputs: bullet(col7), diver(col3), bias",
      int(load_original("W1")[inp(3,7,1),18]),
      int(load_original("W1")[inp(3,3,2),18]),
      int(load_original("b1")[18]))
with open("notes.md","a") as f:
    f.write(f"""
## Forward18: E2 replication / pooled result
- Replication original33.66, E2 34.18; +0.52±3.64 SE.
- Pooled passes15+18, n={len(diffs)}: original{np.mean(oscores):.3f}, edited{np.mean(escores):.3f}; paired gain{mean:.3f}±{se:.3f} SE.
- E2 remains best supported, but initial estimate was optimistic. Do not claim full recovery.
## Next diagnosis
- Danger units16–23 subtract reward-channel inputs (including divers) from positive danger.
- A diver at col3 contributes q=-14, potentially masking approaching bullet col7 q=19.
- Probe E2 first, then consider a small danger-bias threshold shift. Preserve original/E2 copies.
""")
```
