The more sensitive danger version scored 13.42, with a paired gain of 11.27 ± 1.35 over the original. Its advantage over the 12.20 checkpoint is not yet statistically clear, although the controlled safety improvement is clear. I’ll keep both checkpoints and test one further threshold step rather than assume that more sensitivity is always better. This stronger setting may prevent more collisions, but it could also abandon enemies that the submarine should shoot.

```python
# Hypothesis: a second danger-threshold step trades additional safety against unnecessary avoidance of shootable enemies.
import json
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
exec(Path("trace_helpers.py").read_text())
checkpoint("checkpoints/danger3_supported.npz")

d = json.loads(Path("pass_8/traces.json").read_text())
for ep in d["episodes"]:
    print("\nDanger3 episode", ep["episode"], "score", ep["score"], "length", ep["length"])
    for s in ep["steps_kept"][-4:]:
        c = cells_of(s)
        print("t", s["t"], "P", c.get("P"), "div",
              sorted(set(c.get("R", []))-set(c.get("D", []))),
              "D", c.get("D", []), "G", [v[1] for v in c.get("G", [])],
              "pUDF", np.asarray(s["probs"])[[2,4,5]].round(3).tolist(),
              "a", s["action"], "end", s["terminal"])

b1 = load("b1").copy()
b1[16:24] = -2
save_edit("b1", b1)
checkpoint("checkpoints/soft_danger2.npz")
print("\nCandidate: b1[16:24]=-2; other weights unchanged.")

with open("notes.md", "a") as f:
    f.write("""
## Pass7/8: DS-danger3
Controlled read: masked current threat -> escape .976; masked destination entry suppressed.
Safe pursuit up .885/down .892; urgent-current-diver ascent .998.
128 paired: original2.16(SE .33), edited13.42(SE1.28), gain11.27(SE1.35).
Mean length964, median8, max60. Improvement over DS12.20 not yet statistically clear.
Saved checkpoints/danger3_supported.npz.
## Candidate DS-danger2
Further threshold strength test: danger b1[16:24] = -2; no other change.
Prediction: safer masked-threat handling, but may dodge shootable left-side enemies.
""")
```
