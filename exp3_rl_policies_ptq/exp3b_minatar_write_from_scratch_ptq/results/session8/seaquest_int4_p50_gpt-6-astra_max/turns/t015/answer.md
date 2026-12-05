The weaker diver signal produced a much larger gain: 12.20 versus 2.16, with a paired improvement of 10.04 ± 1.02 standard error. That strongly supports repairing effective signal strength rather than simply adding the largest possible connection. I’ll preserve this checkpoint and make the next change narrowly: move the eight danger-detector biases one integer step toward greater sensitivity. The prediction is that combined diver-and-enemy states will trigger avoidance, while distant enemies that can safely be shot will still permit firing.

```python
# Hypothesis: one-step danger-threshold correction prevents diver-induced masking without destroying safe firing.
import json
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
exec(Path("trace_helpers.py").read_text())
checkpoint("checkpoints/best_2.npz")

for p in (3, 5):
    d = json.loads(Path(f"pass_{p}/read.json").read_text())["edited"]
    h1 = np.asarray(d["h1"])
    print("Pass", p, "diver detector unit10, absent/present:",
          h1[[0, 1], 10].round(6).tolist())

traces = json.loads(Path("pass_6/traces.json").read_text())
for ep in traces["episodes"]:
    print("\nDS episode", ep["episode"], "score", ep["score"], "length", ep["length"])
    for s in ep["steps_kept"][-4:]:
        c = cells_of(s)
        print("t", s["t"], "P", c.get("P"), "div",
              sorted(set(c.get("R", []))-set(c.get("D", []))),
              "D", c.get("D", []), "G", [v[1] for v in c.get("G", [])],
              "pUDF", np.asarray(s["probs"])[[2,4,5]].round(3).tolist(),
              "a", s["action"], "terminal", s["terminal"])

b1 = load("b1").copy()
b1[16:24] = -3
save_edit("b1", b1)
checkpoint("checkpoints/soft_danger3.npz")
print("\nNew change: b1[16:24] = -3 (was -4).")

with open("notes.md", "a") as f:
    f.write("""
## Pass 5 and pass 6: soft diver strength DS
Read: safe pursuit up .901/down .907; urgent ascent with current-row diver .998.
Masked danger remains problematic (target-entry ~1.5%, poor escape).
128 paired: original2.16(SE .29), DS12.20(SE1.01); gain+10.04(SE1.02).
DS mean length926; median8, max49; fire85.1%, up7.3%, down7.6%.
Best supported: checkpoints/best_2.npz = diver_soft.npz.
## Candidate DS-danger3
Only further change: b1 danger units16:23 -4 -> -3.
Tests slightly increased sensitivity to prevent combined diver/enemy masking.
Saved checkpoints/soft_danger3.npz.
""")
```
