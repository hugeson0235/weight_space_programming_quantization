The two-step guard produced a substantial gain: 28.83 points, with a paired improvement of 26.66 ± 1.93 over the original. The rise from the previous 17.12 mean is also large relative to the reported errors, supporting sticky-action overshoot as a major failure mode. I’ll preserve this checkpoint and test a two-integer-step guard. It should block the combined oxygen-and-diver drive, but the test will also reveal whether the stronger safety margin slows collection too much.

```python
# Hypothesis: a two-step guard of strength 2 blocks combined urgency and pursuit, at the cost of slower safe collection.
import json
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
exec(Path("trace_helpers.py").read_text())
checkpoint("checkpoints/best_4.npz")

d = json.loads(Path("pass_15/traces.json").read_text())
for ep in d["episodes"]:
    print("\nGuard1 episode", ep["episode"], "score", ep["score"], "length", ep["length"])
    for s in ep["steps_kept"][-3:]:
        c = cells_of(s)
        print("t", s["t"], "P", c.get("P"), "div",
              sorted(set(c.get("R", []))-set(c.get("D", []))),
              "D", c.get("D", []), "G", [v[1] for v in c.get("G", [])],
              "pUDF", np.asarray(s["probs"])[[2,4,5]].round(3).tolist(),
              "a", s["action"], "end", s["terminal"])

with np.load("checkpoints/best_3.npz") as z:
    base = {n: z[n].copy() for n in NAMES}
q = with_two_step_guard(base, strength=2)
apply_candidate(q)
checkpoint("checkpoints/guard2.npz")
print("\nGuard strength 2 saved; all other features match best_3.")

with open("notes.md", "a") as f:
    f.write("""
## Pass14/15: guard1
Read: ordinary two-step hazard blocks pursuit; urgent ascent+diver still overrides (up .684).
Safe pursuit up .496/down .516 (slower than without guard).
Found unsafe near-surface movement floors: row0 danger -> down .517; row1 danger below -> down .134.
128 paired: original2.16(SE .31), edited28.83(SE1.88), gain26.66(SE1.93).
Median28, max76, mean length1700. New best: checkpoints/best_4.npz = guard1.
## Candidate guard2
Same as best_3 plus two-step veto strength2 instead of1.
Next fixes under consideration: context-specific safe waiting near surface; low-oxygen suppression of downward pursuit.
""")
```
