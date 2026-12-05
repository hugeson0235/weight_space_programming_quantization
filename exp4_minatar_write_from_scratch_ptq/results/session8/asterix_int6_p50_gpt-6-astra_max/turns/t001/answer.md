I’ll start by checking the network’s apparent design: stay in column 5, dodge enemies vertically, and use treasure detectors to choose a row. Two rounding-sensitive points stand out: treasure and trail weights must cancel precisely, and the no-op bias has a much coarser grid than the other output weights. I’ll inspect those relationships before changing anything, then use controlled forward passes to see whether they cause the predicted mistakes.
```python
# Hypothesis: rounding disrupted treasure/trail cancellation and the relative no-op offset.
from pathlib import Path
import numpy as np
import json

print("Files:", [p.name for p in Path(".").iterdir()])
print("Tensor summaries:")
for name in NAMES:
    q = load_original(name)
    print(name, q.shape, "scale", SCALE[name], "nonzero", int(np.count_nonzero(q)),
          "range", (int(q.min()), int(q.max())))

w1 = load_original("W1")
j = 24
gold = np.array([w1[inp(1,c,2),j] for c in range(10)])
trail = np.array([w1[inp(1,c,4),j] for c in range(10)])
print("Row-1 treasure integer profile:", gold.tolist())
print("Row-1 trail integer profile:", trail.tolist())
print("Treasure+trailing-cell coefficients, moving right:",
      (gold + np.r_[0,trail[:-1]]).tolist())
print("Treasure+trailing-cell coefficients, moving left:",
      (gold + np.r_[trail[1:],0]).tolist())
print("First-layer bias / W1 scale:", float(load_original("b1")[24]*SCALE["b1"]/SCALE["W1"]))
print("Output bias integer/scale:", load_original("b3").tolist(), SCALE["b3"])

Path("snapshots").mkdir(exist_ok=True)
np.savez("snapshots/original.npz", **{n:load_original(n) for n in NAMES})
Path("notes.md").write_text("""# Asterix integer repair
## Constraints
Fixed tensor scales, integer edits only; no training, sandbox inference, or game simulation.
Use official forward tool for all behavior measurements. Budget: 50 passes.

## Initial structural hypotheses
- Policy is a column-5 vertical controller. h1 0:8 blocks up, 8:16 blocks down,
  16:24 blocks staying; h1 24:32 encode treasure row and relative player row.
- Treasure/trail profiles should cancel into a position-independent gate.
  Quantized profiles instead have incoming totals 10 or 11 integer ticks.
  Bias is -31 b1 ticks = -10.333 W1 ticks.
- Output no-op bias has 32.258-unit resolution; truncated last treasure decoder
  also contributes a constant-like no-op offset. Need measure net behavior.
- Safety aggregation may be overly saturated after rounding W2 and b2.

## Measurements / edits
No forward passes yet. No edits.
Original saved as snapshots/original.npz.
""")
```
I’ll start by checking the network’s apparent design: stay in column 5, dodge enemies vertically, and use treasure detectors to choose a row. Two rounding-sensitive points stand out: treasure and trail weights must cancel precisely, and the no-op bias has a much coarser grid than the other output weights. I’ll inspect those relationships before changing anything, then use controlled forward passes to see whether they cause the predicted mistakes.

```python
# Hypothesis: rounding disrupted treasure/trail cancellation and the relative no-op offset.
from pathlib import Path
import numpy as np
import json

print("Files:", [p.name for p in Path(".").iterdir()])
print("Tensor summaries:")
for name in NAMES:
    q = load_original(name)
    print(name, q.shape, "scale", SCALE[name], "nonzero", int(np.count_nonzero(q)),
          "range", (int(q.min()), int(q.max())))

w1 = load_original("W1")
j = 24
gold = np.array([w1[inp(1,c,2),j] for c in range(10)])
trail = np.array([w1[inp(1,c,4),j] for c in range(10)])
print("Row-1 treasure integer profile:", gold.tolist())
print("Row-1 trail integer profile:", trail.tolist())
print("Treasure+trailing-cell coefficients, moving right:",
      (gold + np.r_[0,trail[:-1]]).tolist())
print("Treasure+trailing-cell coefficients, moving left:",
      (gold + np.r_[trail[1:],0]).tolist())
print("First-layer bias / W1 scale:",
      float(load_original("b1")[24]*SCALE["b1"]/SCALE["W1"]))
print("Output bias integer/scale:", load_original("b3").tolist(), SCALE["b3"])

Path("snapshots").mkdir(exist_ok=True)
np.savez("snapshots/original.npz", **{n:load_original(n) for n in NAMES})
Path("notes.md").write_text("""# Asterix integer repair
## Constraints
Fixed tensor scales, integer edits only; no training, sandbox inference, or game simulation.
Use official forward tool for all behavior measurements. Budget: 50 passes.

## Initial structural hypotheses
- Policy is a column-5 vertical controller. h1 0:8 blocks up, 8:16 blocks down,
  16:24 blocks staying; h1 24:32 encode treasure row and relative player row.
- Treasure/trail profiles should cancel into a position-independent gate.
  Quantized profiles instead have incoming totals 10 or 11 integer ticks.
  Bias is -31 b1 ticks = -10.333 W1 ticks.
- Output no-op bias has 32.258-unit resolution; truncated last treasure decoder
  also contributes a constant-like no-op offset. Need measure net behavior.
- Safety aggregation may be overly saturated after rounding W2 and b2.

## Measurements / edits
No forward passes yet. No edits.
Original saved as snapshots/original.npz.
""")
```