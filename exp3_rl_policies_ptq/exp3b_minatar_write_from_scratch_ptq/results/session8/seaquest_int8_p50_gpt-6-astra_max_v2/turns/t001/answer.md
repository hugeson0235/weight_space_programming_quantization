I’ll first map the network’s repeated circuits and inspect its behavior before changing any integers. The weights suggest separate circuits for row selection, diver attraction, nearby danger, and low-oxygen surfacing; rounding could upset the cancellations between them. I’ll look for a specific behavioral error, test changes at several strengths, and retain only edits supported by paired episode comparisons.
```python
# Hypothesis: quantization has disturbed offsets in repeated action-selection circuits, rather than destroyed the saturated row detectors.
import os, json, numpy as np
print("Files:", sorted(os.listdir("."))[:30])
for name in NAMES:
    q = load_original(name)
    print(name, "shape", q.shape, "scale", SCALE[name],
          "nonzero", np.count_nonzero(q), "range", (int(q.min()), int(q.max())))
os.makedirs("snapshots", exist_ok=True)
np.savez("snapshots/original.npz", **{n: load_original(n) for n in NAMES})
with open("notes.md", "w") as f:
    f.write("""# Seaquest integer repair
## Rules and budget
No network evaluation outside the forward tool; no game simulation, training, or tensor-wide scaling.
Forward passes used: 0/50.
## Structural hypotheses
- h1 0:8: submarine-row detectors.
- h1 9:15: reward-minus-danger (diver) detectors for rows 2:8.
- h1 16:23: danger near the fixed submarine column, rows 1:8.
- h1 24: low oxygen AND at least one diver (merged gauge cells 2 and 8).
- h1 25:31: left-side enemies, rows 2:8.
- h2 0:7 fire, 8:15 up, 16:23 down; 24:25 special near-surface constraints.
- Large output weights cancel large output biases. Coarse output-bias quantization and summed small W2 weights may alter action margins.
## Current best
Original, unchanged. No empirical conclusions yet.
""")
print("Original backed up; notes.md initialized.")
```
