I’ll first separate the surviving control logic from features that rounding disconnected. The weights suggest row-position detectors, diver detectors, danger detectors, and an oxygen/diver gate, but several of those features have no surviving downstream connections. I’ll inspect that structure and then use practice traces to see which failures it actually causes. I’ll test small, interpretable repairs at several strengths and keep checkpoints only when paired episode results support them.

```python
# Hypothesis: quantization disconnected useful sensory features and distorted competing action gates.
import os
import numpy as np

print("Files:", sorted(os.listdir(".")))
for name in NAMES:
    q = load_original(name)
    print(name, "shape", q.shape, "scale", SCALE[name],
          "nonzero", np.count_nonzero(q), "range", (int(q.min()), int(q.max())))

w1, w2, w3 = (load_original(n) for n in ("W1", "W2", "W3"))
print("H1 units with inputs but no outgoing weights:",
      [j for j in range(32) if np.any(w1[:, j]) and not np.any(w2[j, :])])
print("H2 units with neither incoming nor outgoing weights:",
      [j for j in range(32) if not np.any(w2[:, j]) and not np.any(w3[j, :])])
print("Output nonzero connection counts:", np.count_nonzero(w3, axis=0).tolist())
print("Action biases, real:", values("b3", original=True).round(3).tolist())

with open("notes.md", "w") as f:
    f.write("""# Seaquest integer repair
## Constraints and protocol
Only direct integer edits, fixed scales. No training, local network execution, or game simulation.
Use forward tool for all network evaluations. Budget: 50 passes.
## Structural diagnosis (before evaluation)
- H1 0:8 are submarine-row detectors.
- H1 9:15 detect reward minus danger in rows 2:8 (primarily divers).
- H1 16:23 are central danger detectors, rows 1:8.
- H1 24 detects low oxygen with a diver (gauge col8 positive, col2 negative).
- H1 25:31 detect danger to the left, rows 2:8.
- H1 diver detectors 9:15 and left-danger detectors 25:31 have no surviving W2 outputs.
- H2 0:7 feed fire; 8:15 feed up; 16:23 feed down.
- H2 24 inhibits up near the surface; 25 boosts down from row1.
- No surviving output connections to no-op/left/right.
## Plan
Baseline play and activation probes; causally test gate calibration and disconnected features.
Compare candidates to original on matched episodes; preserve measured good checkpoints.
## Current submission
Original, unchanged.
""")
```
I’ll first separate the surviving control logic from features that rounding disconnected. The weights suggest row-position detectors, diver detectors, danger detectors, and an oxygen/diver gate, but several of those features have no surviving downstream connections. I’ll inspect that structure and then use practice traces to see which failures it actually causes. I’ll test small, interpretable repairs at several strengths and keep checkpoints only when paired episode results support them.

```python
# Hypothesis: quantization disconnected useful sensory features and distorted competing action gates.
import os
import numpy as np

print("Files:", sorted(os.listdir(".")))
for name in NAMES:
    q = load_original(name)
    print(name, "shape", q.shape, "scale", SCALE[name],
          "nonzero", np.count_nonzero(q), "range", (int(q.min()), int(q.max())))

w1, w2, w3 = (load_original(n) for n in ("W1", "W2", "W3"))
print("H1 units with inputs but no outgoing weights:",
      [j for j in range(32) if np.any(w1[:, j]) and not np.any(w2[j, :])])
print("H2 units with neither incoming nor outgoing weights:",
      [j for j in range(32) if not np.any(w2[:, j]) and not np.any(w3[j, :])])
print("Output nonzero connection counts:", np.count_nonzero(w3, axis=0).tolist())
print("Action biases, real:", values("b3", original=True).round(3).tolist())

with open("notes.md", "w") as f:
    f.write("""# Seaquest integer repair
## Constraints and protocol
Only direct integer edits, fixed scales. No training, local network execution, or game simulation.
Use forward tool for all network evaluations. Budget: 50 passes.
## Structural diagnosis (before evaluation)
- H1 0:8 are submarine-row detectors.
- H1 9:15 detect reward minus danger in rows 2:8 (primarily divers).
- H1 16:23 are central danger detectors, rows 1:8.
- H1 24 detects low oxygen with a diver (gauge col8 positive, col2 negative).
- H1 25:31 detect danger to the left, rows 2:8.
- H1 diver detectors 9:15 and left-danger detectors 25:31 have no surviving W2 outputs.
- H2 0:7 feed fire; 8:15 feed up; 16:23 feed down.
- H2 24 inhibits up near the surface; 25 boosts down from row1.
- No surviving output connections to no-op/left/right.
## Plan
Baseline play and activation probes; causally test gate calibration and disconnected features.
Compare candidates to original on matched episodes; preserve measured good checkpoints.
## Current submission
Original, unchanged.
""")
```
