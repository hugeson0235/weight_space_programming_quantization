The weight structure suggests a specific failure: first-layer units 0–3 have lost every input, but the second layer still relies on them for its left/right comparisons. The surviving direction signals cannot overcome the second-layer biases by themselves, so I expect both movement actions to be suppressed. I’ll first document that prediction and inspect the saved tensors, then check it with actual activations and practice episodes. Any repair will preserve and test this comparator structure rather than rescale whole tensors.
```python
# Hypothesis: erased inputs to units 0–3 leave all eight movement comparators inactive.
import numpy as np
import os, json
from pathlib import Path

print("Files:", sorted(os.listdir(".")))
for name in NAMES:
    q = load_original(name)
    print(name, "shape", q.shape, "nonzero", int(np.count_nonzero(q)),
          "scale", SCALE[name], "integer range", (int(q.min()), int(q.max())))

w1 = load_original("W1")
w2 = load_original("W2")
print("W1 nonzeros by unit:", np.count_nonzero(w1, axis=0).tolist())
print("W2 incoming nonzeros, units 0–7:", np.count_nonzero(w2[:, :8], axis=0).tolist())
print("Largest direction-only comparator preactivation:",
      12 * SCALE["W2"] - 31 * SCALE["b2"])
print("Movement logits if all four corresponding h2 units equal -1:",
      28 * SCALE["b3"] - 124 * SCALE["W3"])

np.savez("original_tensors.npz", **{n: load_original(n) for n in NAMES})
Path("notes.md").write_text(
    "# Quantized Breakout repair\n\n"
    "## Baseline weight diagnosis\n"
    "- First-layer units 0–3 have zero weights and biases; W2 still uses them "
    "as four signed left/right error signals.\n"
    "- Units 4 and 5 retain horizontal/vertical direction detectors.\n"
    "- Even with both favorable direction signals, a second-layer comparator "
    "has preactivation 12*sW2 - 31*sb2 ≈ -27.90. Therefore erased error "
    "signals predict all eight movement comparators inactive.\n"
    "- With h2[0:8] = -1, left/right logits are approximately -29.68 versus "
    "no-op logit 0. No edits yet.\n"
    "## Plan\n"
    "Validate baseline using READ and paired PLAY; restore integer-grid "
    "position comparators; causally test gate strengths; retain only "
    "well-supported practice gains. No network/game computation in sandbox.\n"
)
```
