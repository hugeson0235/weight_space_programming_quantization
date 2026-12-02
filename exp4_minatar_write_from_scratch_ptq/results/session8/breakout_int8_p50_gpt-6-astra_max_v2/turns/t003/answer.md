All eight probes chose no-op, including states where the ball is about to miss on opposite sides of the paddle. That matches the predicted loss of position-dependent decisions, but I still need to inspect the hidden activations to distinguish dead inputs from a broken output layer. I’ll inspect those saved results and record the diagnosis before making any edits. The key check is whether units 0–3 stay at zero while the direction units change sign.

```python
# Hypothesis: dead position units, rather than the output weights, suppress both movement actions.
import json, pathlib, numpy as np
p = pathlib.Path("pass_1/read.json")
data = json.loads(p.read_text())
print("Read result structure:", type(data).__name__)
if isinstance(data, dict):
    print("Top-level keys:", list(data))
    for key, value in data.items():
        if isinstance(value, list):
            print(key, "length", len(value), "first-record", str(value[0])[:2800] if value else "")
        else:
            print(key, str(value)[:500])
else:
    print("First record:", str(data[0])[:5000])
print("Tensor summary:")
for name in NAMES:
    a = load_original(name)
    print(name, "shape", a.shape, "nonzeros", np.count_nonzero(a), "scale", SCALE[name])
pathlib.Path("notes.md").write_text(
    "# Quantized Breakout repair\n"
    "## Rules and budget\n"
    "Network execution only through forward tool; no training or game simulation.\n"
    "Forward passes used: 1/50. No edits yet.\n"
    "## Diagnosis\n"
    "Original W1 units 0-3 are entirely zero, but W2 uses them as signed movement comparisons.\n"
    "W1 units 4 and 5 appear to encode horizontal and vertical direction.\n"
    "Pass 1: eight left/right, ascending/descending and initial-state probes all choose no-op with probability essentially 1.\n"
    "Next: inspect hidden activations, then restore coordinate comparisons using integer-safe coding and retune only their downstream gains/gates.\n"
)
```
