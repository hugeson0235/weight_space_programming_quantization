The stronger guard scored 22.52, below the one-step guard’s 28.83, so I won’t keep it as tested. The probes suggest a specific confound: the “absent danger” activation is not exactly −1, so doubling the guard also shifts safe movement thresholds and slows pursuit. I’ll correct that baseline mismatch using two existing position units as matched inactive references, while preserving their row-detection function. This will test stronger hazard rejection without the unintended safe-state penalty.

```python
# Hypothesis: matching guard reference activations to absent-danger activations removes the unintended safe-pursuit penalty.
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())

script = '''
def with_matched_guards(base, strength=2):
    q = with_two_step_guard(base, strength)
    # These position units remain strongly positive on their own row.
    # Their inactive bias now matches the empty danger detectors.
    q["b1"][0] = base["b1"][16]
    q["b1"][8] = base["b1"][16]
    # Diver/fire baseline references require the original near-minus-one
    # activation, so move those references from row0 to inactive row1.
    gates = list(range(1, 8)) + list(range(9, 15)) + list(range(18, 24))
    for gate in gates:
        old_reference = base["W2"][0, gate]
        q["W2"][0, gate] -= old_reference
        q["W2"][1, gate] += old_reference
    for n in NAMES:
        assert np.all((q[n] >= -7) & (q[n] <= 7))
    return q
'''
with open("repair_helpers.py", "a") as f:
    f.write("\n" + script)
exec(script)
with np.load("checkpoints/best_3.npz") as z:
    base = {n: z[n].copy() for n in NAMES}
q = with_matched_guards(base, 2)
apply_candidate(q)
checkpoint("checkpoints/guard2_matched.npz")
print("Position-reference biases:", q["b1"][[0,8]].tolist(),
      "matching danger bias", int(q["b1"][16]))
print("Row0 retained W2 links:", [(int(j),int(q["W2"][0,j])) for j in np.flatnonzero(q["W2"][0])])
print("Changed entries vs unmatched guard2:",
      {n: int(np.count_nonzero(q[n] != np.load("checkpoints/guard2.npz")[n])) for n in NAMES})

with open("notes.md", "a") as f:
    f.write("""
## Pass16/17: unmatched guard2
Read: urgent+diver two-step hazard blocked; safe pursuit slowed to up .233/down .247.
128 paired: original1.87(SE .31), edited22.52(SE1.61), gain20.66(SE1.68).
Worse than guard1; do not replace best_4.
## Candidate guard2-matched
Diagnosed baseline drift: empty danger H1 differs from inactive row reference.
Set row0/row8 position biases to same integer -2 as danger units; true-row activations stay saturated.
Relocate diver/fire baseline references from row0 to inactive row1, preserving their old cancellation.
Two-step guard now uses matched inactive references; strength2 unchanged.
Saved checkpoints/guard2_matched.npz.
""")
```
