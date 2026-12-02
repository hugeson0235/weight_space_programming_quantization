The targeted probes confirm the missed defect: all four weak upward-motion cases choose no-op, while the controls move correctly. I’ll move the vertical detector’s bias from integer 31 to 18, placing its threshold halfway between a zero row difference and a negative one-integer difference. This preserves the sign convention for brick and paddle reflections while giving both sides more balanced activation margins. Only one bias changes, so any recovery on these probes can be attributed directly to that threshold repair.
```python
# Hypothesis: centering the vertical threshold between integer differences 0 and -1 fixes weak upward activations.
import numpy as np, json
from pathlib import Path

d = json.loads(Path("pass_7/read.json").read_text())
h1 = np.asarray(d["edited"]["h1"])
h2 = np.asarray(d["edited"]["h2"])
for i in range(8):
    print("probe", i, "vertical activation", round(float(h1[i, 5]), 6),
          "active comparators", np.flatnonzero(h2[i, :8] > 0).tolist())

b1 = load("b1").copy()
b1[5] = 18
save_edit("b1", b1)
print("Vertical bias:", SCALE["b1"] * 31, "->", SCALE["b1"] * 18)
print("One W1 grid step:", SCALE["W1"])
np.savez("candidate_B_vertical18.npz", **{n: load(n) for n in NAMES})

with Path("notes.md").open("a") as f:
    f.write(
        "\n## Trace-localized second defect and forward pass 7\n"
        "Candidate A failure traces contain an unexplained no-op at rising "
        "row 5 (e.g. ep0 t41: paddle0, ball(5,1), trail(6,0)). "
        "The vertical W1 difference is -1 integer at rising rows 5 and 1; "
        "original +5 bias leaves preactivation -0.80645. READ pass7 measured "
        f"h1[5]={h1[0,5]:.6f}; four weak-up probes no-op, four controls correct.\n"
        "Candidate B changes only b1[5]: 31 -> 18, real bias 2.9032258 "
        "= half a W1 grid step. This symmetrically separates zero from -1 "
        "integer vertical differences. Saved candidate_B_vertical18.npz. "
        "Ascent-target anticipation remains a separate hypothesis, not yet edited.\n"
    )
```
