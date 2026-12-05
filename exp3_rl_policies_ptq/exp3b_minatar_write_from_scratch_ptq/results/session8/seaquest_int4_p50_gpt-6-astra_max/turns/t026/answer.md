Restoring the left-side feature at the weaker strength raised the mean to 17.12, with a paired gain of 14.48 ± 1.58 over the original. That is the strongest checkpoint so far, and its median also rose to 13. I’ll now add a small safety veto from the danger detector two rows ahead to each vertical movement gate. This directly addresses the observed sticky-action deaths: a move should be discouraged when one unintended repeat would enter a dangerous row.

```python
# Hypothesis: two-row-ahead danger vetoes prevent the sticky-action overshoot deaths seen in practice traces.
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
checkpoint("checkpoints/best_3.npz")

script = '''
def with_two_step_guard(base, strength=1):
    q = {n: base[n].copy() for n in NAMES}
    for row in range(3, 9):
        gate = row + 6
        q["W2"][row + 13, gate] -= strength
        # Row0 is inactive while this upward gate can be selected.
        q["W2"][0, gate] += strength
    for row in range(0, 7):
        gate = row + 16
        q["W2"][row + 17, gate] -= strength
        # Row8 is inactive for these downward gates.
        q["W2"][8, gate] += strength
    for n in NAMES:
        assert np.all((q[n] >= -7) & (q[n] <= 7))
    return q
'''
with open("repair_helpers.py", "a") as f:
    f.write("\n" + script)
exec(script)

base = {n: load(n).copy() for n in NAMES}
q = with_two_step_guard(base, strength=1)
apply_candidate(q)
checkpoint("checkpoints/guard1.npz")
print("Two-step vetoes: 6 upward and 7 downward gates; integer strength -1.")
print("Changed entries vs best_3:",
      {n: int(np.count_nonzero(q[n] != base[n])) for n in NAMES})

with open("notes.md", "a") as f:
    f.write("""
## Pass12/13: danger2-left-soft
Controlled probes: safe front enemy -> fire1; combined left enemy/diver/right threat -> escape1.
Left enemy plus diver above: fire .508/up .492; urgent ascent .997.
128 paired: original2.64(SE .51), edited17.12(SE1.47), gain14.48(SE1.58).
Median13, max79, length1134. Best supported checkpoint: checkpoints/best_3.npz.
## Candidate guard1
Add W2=-1 from danger two rows ahead to each applicable up/down gate.
Cancel absent-danger baseline using an inactive position unit.
Up rows3:8, down rows0:6; no nonexistent out-of-bounds hazards.
Motivation: repeated trace deaths after a safe first move and sticky repeat into next-row danger.
Saved checkpoints/guard1.npz.
""")
```
