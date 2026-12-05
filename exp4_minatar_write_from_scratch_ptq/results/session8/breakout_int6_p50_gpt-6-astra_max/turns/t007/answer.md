The restored inputs revived movement, but exactly the predicted interference appeared: identical ball positions produced 50/50 left/right choices regardless of travel direction. Two probes that were already aligned with their descending intercept moved away from it. I’ll reduce the eight error-to-comparator coefficients from magnitude 31 to 14, just above the analytically predicted leakage threshold. This intermediate test should still allow a comparator with one wrong direction condition to fire; a lower gain should eliminate that leakage.
```python
# Hypothesis: gain 14 still defeats one direction condition, while gain 2 should require both conditions.
import numpy as np, json
from pathlib import Path

d = json.loads(Path("pass_3/read.json").read_text())
h1 = np.asarray(d["edited"]["h1"])
h2 = np.asarray(d["edited"]["h2"])
for i in range(6):
    print("probe", i, "h1[0:6]", np.round(h1[i, :6], 3).tolist(),
          "active h2", np.flatnonzero(h2[i, :8] > 0).tolist())

w2 = load_original("W2").copy()
for j in range(4):
    w2[j, 2*j] = -14
    w2[j, 2*j+1] = 14
save_edit("W2", w2)
print("Gain 14, one-wrong-direction preactivation margin:",
      14*SCALE["W2"] - 31*SCALE["b2"])
print("Gain 2, both-directions-correct preactivation margin:",
      14*SCALE["W2"] - 31*SCALE["b2"])
print("Gain 2, one-wrong-direction preactivation margin:",
      2*SCALE["W2"] - 31*SCALE["b2"])
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Forward pass 3: restored inputs, original comparator gain 31\n"
        "READ confirmed gate leakage: probes 0–3 chose left/right 50/50 "
        "despite distinct direction conditions. Aligned descending probes 4/5 "
        "incorrectly chose left/right. First-layer position signals are now live.\n"
        "Testing magnitude 14 on only the eight W2 error edges next. "
        "Its one-wrong-direction margin is +36.61, predicting residual leakage. "
        "Magnitude 2 instead has +36.61 with both directions correct and "
        "-350.48 with one incorrect.\n"
    )
```
