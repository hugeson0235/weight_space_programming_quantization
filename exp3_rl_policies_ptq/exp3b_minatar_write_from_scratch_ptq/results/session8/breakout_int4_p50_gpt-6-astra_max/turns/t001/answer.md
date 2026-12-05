The four first-layer units feeding the left/right decision pairs have no surviving input weights, so paddle position currently cannot influence the policy. The remaining two active units appear to detect horizontal and vertical motion, but rounding has given several adjacent coordinates identical weights. I will first inspect the tensors and probe these failures directly. If this diagnosis is right, moving the paddle in an otherwise identical observation will leave the original network’s activations and action probabilities unchanged.
```python
# Hypothesis: quantization erased all four position-comparison units and aliased the two motion detectors.
import numpy as np
import os, json
from pathlib import Path

print("Tensor summaries:")
for name in NAMES:
    q = load_original(name)
    print(name, "shape", q.shape, "scale", SCALE[name],
          "nonzero", int(np.count_nonzero(q)),
          "range", (int(q.min()), int(q.max())))

w1 = load_original("W1")
print("W1 nonzeros per unit:", [(j, int(np.count_nonzero(w1[:, j])))
                                  for j in range(32) if np.any(w1[:, j])])
print("Horizontal projectile codes:",
      [int(w1[inp(5, c, 3), 4]) for c in range(10)])
print("Vertical projectile codes:",
      [int(w1[inp(r, 5, 3), 5]) for r in range(10)])
print("Decision-unit input nonzeros:",
      [int(np.count_nonzero(w1[:, j])) for j in range(4)])
print("Working-folder entries:", sorted(os.listdir(".")))

Path("notes.md").write_text(
    "# Quantized Breakout repair\n\n"
    "## Structural diagnosis\n"
    "- W1 units 0--3 have no surviving weights or biases; these feed four "
    "left/right decision pairs in W2. Paddle information is completely absent.\n"
    "- W1 unit 4 encodes projectile minus trail horizontal coordinate; "
    "adjacent-column aliases include 2/3 and 6/7.\n"
    "- W1 unit 5 encodes vertical displacement with positive bias; repeated "
    "row codes erase some upward/downward distinctions.\n"
    "- W2 pairs are gated by (+dx,+dy), (-dx,+dy), (+dx,-dy), (-dx,-dy). "
    "Their comparator weights are +/-7, motion gates +/-1, and b2=-7.\n"
    "- Fixed scales make a nonzero W1 integer a saturated sign feature. "
    "A repair must accommodate this in W2 rather than attempting to restore "
    "unrepresentable small real-valued inputs.\n\n"
    "## Planned causal tests\n"
    "1. Probe original hidden activations and paddle invariance.\n"
    "2. Restore integer position comparators; vary W2 comparator strength.\n"
    "3. Repair motion-coordinate aliases; evaluate paired episodes.\n"
    "4. Refine geometrically justified targets only if evidence supports it.\n\n"
    "Forward passes used: 0/50. No edits saved yet.\n"
)
```
