Magnitude 1 made the same decisions as magnitude 2 on all twelve shared probes, and all three failure configurations showed the predicted unnecessary movement away from a valid catch column. I will retain magnitude 2 for its larger activation margin and split each descending comparison into lower- and upper-bound detectors. Two unused first-layer units will provide the upper bounds, while the existing decision pairs will move right only below the interval and left only above it. Ascending behavior will remain unchanged, so this test isolates the interception margin.

```python
# Hypothesis: a two-column descending interception interval prevents sticky-action correction cycles.
import numpy as np
import json
from pathlib import Path

a = json.loads(Path("pass_6/read.json").read_text())["edited"]
b = json.loads(Path("pass_9/read.json").read_text())["edited"]
for key in ("probs", "h1", "h2"):
    aa, bb = np.asarray(a[key]), np.asarray(b[key])[:12]
    print("Gain-2 versus gain-1 shared probes:", key,
          "maximum absolute difference", float(np.max(np.abs(aa-bb))))

def reflected_column(z):
    z = int(z) % 20
    return z if z < 10 else 19-z

w1 = np.load("best_310/W1.npy").copy()
w2 = np.load("best_310/W2.npy").copy()
for j, direction in ((0, 1), (1, -1)):
    upper_unit = 6+j
    w1[:, upper_unit] = 0
    for p in range(10):
        w1[inp(9, p, 0), upper_unit] = 4-p
    for r in range(10):
        for c in range(10):
            a = reflected_column(c + direction*(8-r))
            b = reflected_column(c + direction*(9-r))
            lo, hi = min(a, b), max(a, b)
            w1[inp(r, c, 3), j] = lo-4
            w1[inp(r, c, 3), upper_unit] = hi-4
    w2[j, 2*j] = 0
    w2[upper_unit, 2*j] = -2

save_edit("W1", w1)
save_edit("W2", w2)
Path("candidate_down_interval").mkdir(exist_ok=True)
for name in NAMES:
    np.save(Path("candidate_down_interval") / (name + ".npy"), load(name))
print("Interval change versus best_310:",
      {name: int(np.count_nonzero(load(name) != np.load(f"best_310/{name}.npy")))
       for name in NAMES})

with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes 8--9: third comparator strength and terminal diagnosis\n"
        "Gain 1 paired PLAY 128: 240.22 +/-19.64 vs original 0.49; gain "
        "+239.73 +/-19.64. Separate samples do not give a paired gain-1/gain-2 "
        "comparison. READ on twelve shared probes confirms effectively "
        "identical outputs. Retain gain 2 for larger gate margin.\n"
        "Pass-7 terminal traces show sticky overshoot/reversal around a single "
        "target despite two legal catch columns. READ verified unnecessary "
        "movement in three observed failure configurations: ball(4,9), paddle5; "
        "ball(3,1), paddle4; ball(6,0), paddle2.\n"
        "New targeted repair: descending h1 units 0/1 encode the lower bound "
        "of the legal catch interval; new units 6/7 encode its upper bound. "
        "Only left-decision comparator connections move to units 6/7. "
        "Interval endpoints are analytic reflected columns at rows 8 and 9. "
        "Ascending behavior unchanged. Candidate: candidate_down_interval/.\n"
        "Forward passes used: 9/50.\n"
    )
```
