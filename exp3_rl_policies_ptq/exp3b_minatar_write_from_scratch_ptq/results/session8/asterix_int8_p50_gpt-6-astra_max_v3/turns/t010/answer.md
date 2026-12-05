The mild reduction produced no measurable score gain: +0.05 ± 1.63 over 128 paired episodes, so I won’t treat it as a successful repair. It did change the intended decisions, which supports the localization, but not strongly enough to resolve the traps. I’ll now test weights of 26, still above the interior value of 21. This should separate the approaching boundary threat more clearly from an enemy already occupying the adjacent destination.

```python
# Hypothesis: a stronger, still-local boundary gain reduction will restore a meaningful threat-ordering margin.
import numpy as np, json
from pathlib import Path

d = json.loads(Path("pass_3/read.json").read_text())
for idx in [1,5,6,7]:
    print("Probe",idx)
    for which in ["original","edited"]:
        v=d[which]
        print(which,
              "h1(stay edges)", np.round(np.array(v["h1"])[idx,[16,23]],5).tolist(),
              "h2 danger", np.round(np.array(v["h2"])[idx,:3],5).tolist(),
              "logits(n,u,d)", np.round(np.array(v["logits"])[idx,[0,2,4]],3).tolist())
q=load_original("W1").copy()
q[inp(1,5,0),16]=26
q[inp(8,5,0),23]=26
save_edit("W1",q)
np.savez("boundary26.npz", **{n: load(n) for n in NAMES})
with open("notes.md","a") as f:
    f.write("""
## Boundary strength 31: passes 3–4
Controlled bottom trap safe no-op 0.157 -> 0.306; top 0.110 -> 0.226.
Interior controls identical; imminent-threat escape preserved.
Paired 128 episodes: original 50.90, edited 50.95; gain +0.05 SE 1.63 (15 better /17 worse /96 equal).
No established gain; do not retain as best.
## Current trial
Same two boundary player weights now 26 (original 37; interior detectors use 21).
Passes used: 4/50.
""")
print("Saved boundary26: exactly two W1 entries changed.")
```
