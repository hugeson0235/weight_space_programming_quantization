The weights suggest a column-5 policy with separate danger and treasure pathways. All connections from the 24 first-layer danger units into the second layer are zero, so the large danger penalties appear disconnected from the observation. Treasure sensing also relies on small position offsets that mostly rounded to zero. I’ll record these hypotheses and inspect the tensors before making any edits.

```python
# Hypothesis: quantization disconnected danger detection and corrupted the treasure-position code.
import numpy as np
from pathlib import Path

for n in NAMES:
    q = load_original(n)
    print(n, "shape", q.shape, "scale", SCALE[n], "nonzero", np.count_nonzero(q))
print("W2 outgoing nonzeros by first-layer group:",
      [int(np.count_nonzero(load_original("W2")[a:b])) for a,b in [(0,8),(8,16),(16,24),(24,32)]])
print("Constant second-layer units:",
      np.where(np.all(load_original("W2")==0, axis=0))[0].tolist())

Path("original_backup").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("original_backup")/(n+".npy"), load_original(n))
Path("notes.md").write_text(
    "# Quantized Asterix repair\n"
    "## Constraints\nInteger edits only; fixed scales. No training, external network computation, or game simulation.\n"
    "## Structural diagnosis\n"
    "- Left/right/fire have -1000 output biases; intended policy stays in column 5.\n"
    "- First-layer groups 0:8, 8:16, 16:24 appear to detect danger relevant to up, down, and staying.\n"
    "- All their W2 connections are zero; second-layer units 0:3 are constant action penalties.\n"
    "- Units 24:32 encode treasure by row; second-layer threshold pairs form directional reward windows.\n"
    "- Treasure/trail rounding makes approach signals vary with horizontal position, while player-distance coefficients mostly vanished.\n"
    "## Forward passes\nNone yet.\n"
    "## Current best\nOriginal; no edits yet.\n"
)
```