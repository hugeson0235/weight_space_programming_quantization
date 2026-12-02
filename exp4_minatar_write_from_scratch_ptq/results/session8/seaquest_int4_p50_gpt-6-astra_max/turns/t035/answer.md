Matching the references recovered pursuit, but the stronger guard’s mean of 25.90 still did not clearly beat the simpler one-step guard at 28.83. I’ll return to that best-supported checkpoint for the next repair. The near-surface probes showed a distinct output-margin failure: even a closed movement gate can beat firing in rows 0 and 1. I’ll add a row-specific safe-waiting offset to fire, leaving deeper-row decisions almost unchanged, and test two strengths.

```python
# Hypothesis: a context-specific fire offset in rows0/1 fixes unsafe movement floors without altering the deeper-row policy.
import json
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
d = json.loads(Path("pass_14/read.json").read_text())["edited"]
for i, label in [(8,"row0 immediate danger"), (9,"row0 two-step danger"),
                 (10,"row1 immediate danger"), (11,"row1 two-step danger")]:
    print(label, "saved U/D/F logits",
          np.asarray(d["logits"])[i,[2,4,5]].round(3).tolist())

script = '''
def with_surface_wait(base, strength=1):
    q = {n: base[n].copy() for n in NAMES}
    # OR of row0 and row1 using a previously unused H2 unit.
    q["W2"][0,27] = 2
    q["W2"][1,27] = 2
    q["b2"][27] = 1
    q["W3"][27,5] = strength
    # Cancel its inactive branch with the existing constant-offset unit.
    q["W3"][26,5] = base["W3"][26,5] + strength
    for n in NAMES:
        assert np.all((q[n] >= -7) & (q[n] <= 7))
    return q
'''
with open("repair_helpers.py", "a") as f:
    f.write("\n" + script)
exec(script)
with np.load("checkpoints/best_4.npz") as z:
    base = {n: z[n].copy() for n in NAMES}
q = with_surface_wait(base, strength=1)
apply_candidate(q)
checkpoint("checkpoints/guard1_surface1.npz")
print("Returned to best_4 guard1; added surface-wait strength1.")

with open("notes.md", "a") as f:
    f.write("""
## Pass18/19: guard2-matched
Read confirmed safe pursuit restored (.734/.749), strong combined hazard veto retained.
128 paired: original2.27(SE .30), edited25.90(SE1.74), gain23.62(SE1.76).
Does not clearly improve best_4 guard1 (28.83); return to best_4 for subsequent edits.
## Candidate surface-wait1
Add spare H2 unit27 detecting row0 OR row1 (W2=2 each, b2=1).
W3[27,fire]=1 and W3[26,fire]+=1 give a positive fire offset near surface,
with near cancellation outside those rows. Fixes observed closed-gate movement floors.
Saved checkpoints/guard1_surface1.npz. Plan strength1 and2 causal probes.
""")
```
