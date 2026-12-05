I’ll start by checking the network’s structure, then use practice traces and controlled inputs to locate failures. The weights suggest three danger-gating circuits and eight treasure-seeking circuits, with horizontal movement deliberately suppressed. One possible quantization issue is that the danger gates’ incoming weights and biases were rounded on different grids, shifting their thresholds. The treasure circuits also depend on differences between large weights, where one integer step may matter. I’ll examine those relationships first without running the network in the sandbox; all behavioral tests will use the forward tool.
```python
# Hypothesis: independently rounded weights and biases displaced the danger and treasure gates' thresholds.
import numpy as np, os, json
from pathlib import Path

original = {n: load_original(n) for n in NAMES}
np.savez("original_snapshot.npz", **original)
print("Files:", sorted(os.listdir("."))[:20])
print("Tensor checks:")
for n in NAMES:
    q = original[n]
    print(n, "shape", q.shape, "nonzero", np.count_nonzero(q),
          "scale", float(SCALE[n]), "integer range", (int(q.min()), int(q.max())))

w2 = original["W2"] * SCALE["W2"]
b2 = original["b2"] * SCALE["b2"]
print("Danger-gate weight sums:", np.round(w2[:, :3].sum(axis=0), 6))
print("Danger-gate biases:", np.round(b2[:3], 6))
print("Bias minus incoming-weight sum:", np.round(b2[:3]-w2[:, :3].sum(axis=0), 6))
print("Treasure-gate thresholds (-bias / nonzero incoming weight):")
for j in range(3, 10):
    ii = np.flatnonzero(w2[:, j])
    print(j, "source", ii.tolist(), "threshold", np.round(-b2[j]/w2[ii, j], 6).tolist())

p = original["W1"]
r = 1
print("Treasure row-1 reward-weight integer levels:",
      [int(p[inp(r,c,2),24]) for c in range(10)])
print("Treasure row-1 trail-weight integer levels:",
      [int(p[inp(r,c,4),24]) for c in range(10)])
print("Representable treasure increments q42/q43:",
      np.round(np.array([42,43])*SCALE["W1"], 6).tolist())
print("Treasure first-layer bias:", float(original["b1"][24]*SCALE["b1"]))
print("No-op bias and one hold-gate coefficient:",
      float(original["b3"][0]*SCALE["b3"]),
      float(original["W3"][3,0]*SCALE["W3"]))

Path("notes.md").write_text("""# Quantized Asterix repair
## Constraints
No sandbox network execution, game simulation, training, or whole-tensor rescaling.
Only forward-tool outputs are used to assess behavior. Fixed integer scales.
## Initial weight-only hypotheses
- Hidden-1 units 0:8 / 8:16 / 16:24 gate danger for up / down / stay.
- Hidden-2 units 0:3 pool those danger gates; independent W2/b2 rounding may shift their thresholds.
- Hidden-1 units 24:32 encode treasure row and player-row displacement.
- Treasure direction filters subtract large quantized reward/trail weights; their intended increments are not uniform after rounding.
- Hidden-2 units 3:32 form treasure-response windows.
- Left, right, fire are intentionally suppressed; no attempt to revive them without evidence.
## Status
No edits. Original integer snapshot saved in original_snapshot.npz.
Forward passes used: 0/50.
Next: baseline practice play, then controlled-input diagnosis.
""")
```
I’ll start by checking the network’s structure, then use practice traces and controlled inputs to locate failures. The weights suggest three danger-gating circuits and eight treasure-seeking circuits, with horizontal movement deliberately suppressed. One possible quantization issue is that the danger gates’ incoming weights and biases were rounded on different grids, shifting their thresholds. The treasure circuits also depend on differences between large weights, where one integer step may matter. I’ll examine those relationships first without running the network in the sandbox; all behavioral tests will use the forward tool.

```python
# Hypothesis: independently rounded weights and biases displaced the danger and treasure gates' thresholds.
import numpy as np, os, json
from pathlib import Path

original = {n: load_original(n) for n in NAMES}
np.savez("original_snapshot.npz", **original)
print("Files:", sorted(os.listdir("."))[:20])
print("Tensor checks:")
for n in NAMES:
    q = original[n]
    print(n, "shape", q.shape, "nonzero", np.count_nonzero(q),
          "scale", float(SCALE[n]), "integer range", (int(q.min()), int(q.max())))

w2 = original["W2"] * SCALE["W2"]
b2 = original["b2"] * SCALE["b2"]
print("Danger-gate weight sums:", np.round(w2[:, :3].sum(axis=0), 6))
print("Danger-gate biases:", np.round(b2[:3], 6))
print("Bias minus incoming-weight sum:", np.round(b2[:3]-w2[:, :3].sum(axis=0), 6))
print("Treasure-gate thresholds (-bias / nonzero incoming weight):")
for j in range(3, 10):
    ii = np.flatnonzero(w2[:, j])
    print(j, "source", ii.tolist(), "threshold", np.round(-b2[j]/w2[ii, j], 6).tolist())

p = original["W1"]
r = 1
print("Treasure row-1 reward-weight integer levels:",
      [int(p[inp(r,c,2),24]) for c in range(10)])
print("Treasure row-1 trail-weight integer levels:",
      [int(p[inp(r,c,4),24]) for c in range(10)])
print("Representable treasure increments q42/q43:",
      np.round(np.array([42,43])*SCALE["W1"], 6).tolist())
print("Treasure first-layer bias:", float(original["b1"][24]*SCALE["b1"]))
print("No-op bias and one hold-gate coefficient:",
      float(original["b3"][0]*SCALE["b3"]),
      float(original["W3"][3,0]*SCALE["W3"]))

Path("notes.md").write_text("""# Quantized Asterix repair
## Constraints
No sandbox network execution, game simulation, training, or whole-tensor rescaling.
Only forward-tool outputs are used to assess behavior. Fixed integer scales.
## Initial weight-only hypotheses
- Hidden-1 units 0:8 / 8:16 / 16:24 gate danger for up / down / stay.
- Hidden-2 units 0:3 pool those danger gates; independent W2/b2 rounding may shift their thresholds.
- Hidden-1 units 24:32 encode treasure row and player-row displacement.
- Treasure direction filters subtract large quantized reward/trail weights; their intended increments are not uniform after rounding.
- Hidden-2 units 3:32 form treasure-response windows.
- Left, right, fire are intentionally suppressed; no attempt to revive them without evidence.
## Status
No edits. Original integer snapshot saved in original_snapshot.npz.
Forward passes used: 0/50.
Next: baseline practice play, then controlled-input diagnosis.
""")
```