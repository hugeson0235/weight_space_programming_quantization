Every probe selected no-op, including states requiring opposite paddle movements. I will restore the four missing comparison units using integer differences between paddle position and a direction-dependent target: the wall-reflected interception column when descending, and a central position when ascending. This preserves the existing four-way decision structure, but the restored units will be saturated sign signals rather than small analog signals. I will initially leave the second-layer gains unchanged to test the predicted failure: their original strength should let comparisons override the direction gates.

```python
# Hypothesis: restoring position signs without reducing W2's comparator gains makes direction gates ineffective.
import numpy as np
import json
from pathlib import Path

data = json.loads(Path("pass_1/read.json").read_text())
def outline(obj, depth=0):
    if depth > 3:
        return
    if isinstance(obj, dict):
        print("  " * depth + "keys: " + str(list(obj.keys())))
        for k, v in obj.items():
            if k in ("h1", "h2", "logits", "probs", "probabilities"):
                a = np.asarray(v)
                print("  " * (depth+1), k, "shape", a.shape,
                      "sample", a.reshape(-1)[:12].round(5).tolist())
            elif isinstance(v, (dict, list)) and k not in ("x", "inputs"):
                print("  " * depth + str(k))
                outline(v, depth+1)
    elif isinstance(obj, list):
        print("  " * depth + f"list length {len(obj)}; first item:")
        if obj:
            outline(obj[0], depth+1)
outline(data)

def reflected_column(z):
    z = int(z) % 20
    return z if z < 10 else 19-z

w1 = load_original("W1").copy()
for j in range(4):
    for p in range(10):
        w1[inp(9, p, 0), j] = 4-p
    for r in range(10):
        for c in range(10):
            if j == 0:
                target = reflected_column(c + (8-r))
            elif j == 1:
                target = reflected_column(c - (8-r))
            else:
                target = 5 if j == 2 else 4
            w1[inp(r, c, 3), j] = target-4
save_edit("W1", w1)

Path("candidate_restore").mkdir(exist_ok=True)
for name in NAMES:
    np.save(Path("candidate_restore") / (name + ".npy"), load(name))
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Pass 1: original READ, 10 diagnostic inputs\n"
        "All ten choose no-op with probability effectively 1, including paddle "
        "positions 0, 5, and 9 for the same descending ball.\n"
        "Restored W1 units 0--3 as target-minus-paddle signs. Downward targets "
        "use the analytic wall-reflection formula for the ball's row-8 column; "
        "upward targets are central columns 5 and 4. All coefficients fit [-5,5].\n"
        "Current causal ablation retains original motion detectors and W2 gains "
        "+/-7. Prediction: ungated conflicting comparisons dominate.\n"
        "Forward passes used: 1/50.\n"
    )
print("Saved comparator-only restoration; W1 changed entries:",
      int(np.count_nonzero(w1 != load_original("W1"))))
print("Downward targets at ball (6,5):",
      reflected_column(5+2), reflected_column(5-2))
```
