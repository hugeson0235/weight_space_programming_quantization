The surface repair raised the mean to 34.51, with a paired gain of 32.23 ± 2.01 and a median of 39. I’ll save it as the new best checkpoint. The next targeted issue is oxygen priority: when ascent is temporarily blocked, the restored diver pathway can send the submarine downward again, creating oscillation and more sticky-action exposure. I’ll add a low-oxygen veto to downward pursuit, while leaving downward escape possible when the current row is dangerous.

```python
# Hypothesis: low-oxygen inhibition of downward pursuit prevents oscillation below blocked ascent routes without preventing emergency escape.
import json
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
exec(Path("trace_helpers.py").read_text())
checkpoint("checkpoints/best_5.npz")

d = json.loads(Path("pass_22/traces.json").read_text())
for ep in d["episodes"]:
    print("\nSurface2 episode", ep["episode"], "score", ep["score"], "length", ep["length"])
    for s in ep["steps_kept"][-3:]:
        c = cells_of(s)
        print("t", s["t"], "P", c.get("P"), "div",
              sorted(set(c.get("R", []))-set(c.get("D", []))),
              "D", c.get("D", []), "G", [v[1] for v in c.get("G", [])],
              "pUDF", np.asarray(s["probs"])[[2,4,5]].round(3).tolist(),
              "a", s["action"], "end", s["terminal"])

script = '''
def with_oxygen_priority(base, strength=1):
    q = {n: base[n].copy() for n in NAMES}
    for row in range(2, 8):
        gate = row + 16
        q["W2"][24, gate] -= strength
        q["W2"][0, gate] += strength
    for n in NAMES:
        assert np.all((q[n] >= -7) & (q[n] <= 7))
    return q
'''
with open("repair_helpers.py", "a") as f:
    f.write("\n" + script)
exec(script)
base = {n: load(n).copy() for n in NAMES}
q = with_oxygen_priority(base, strength=1)
apply_candidate(q)
checkpoint("checkpoints/oxygen1.npz")
print("\nAdded low-oxygen downward-pursuit veto to six gates, strength1.")

with open("notes.md", "a") as f:
    f.write("""
## Pass21/22: surface-wait2
Read: dangerous descent suppressed; safe surface exit down .455/step; urgent surfacing intact.
128 paired: original2.28(SE .29), edited34.51(SE2.02), gain32.23(SE2.01).
Median39, max80, mean length1978. Best supported: checkpoints/best_5.npz.
## Candidate oxygen1
Add W2 mode24 -> downward gates for rows2:7, weight -1;
cancel healthy-oxygen baseline through inactive row0 reference.
Intended behavior: wait/fire if ascent is blocked rather than pursue divers downward;
retain downward escape if staying is worse.
Saved checkpoints/oxygen1.npz.
""")
```
