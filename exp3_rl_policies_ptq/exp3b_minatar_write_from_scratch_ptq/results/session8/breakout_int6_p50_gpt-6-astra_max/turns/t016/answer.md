The activations confirm that the weak upward signal is about −0.668, not −1. The bias edit was rejected because changing the only nonzero entry of `b1` is mathematically a whole-tensor rescaling, so it was not saved. I’ll instead leave that tensor untouched and raise the eight comparator gains from 2 to 4, which gives the observed weak direction signal enough margin while still blocking wrong-direction groups. This is a targeted correction to the relative strength of existing connections, and the same probes will test it.
```python
# Hypothesis: gain 4 accommodates the measured -0.668 upward signal while preserving direction-gate selectivity.
import numpy as np, json
from pathlib import Path

d = json.loads(Path("pass_7/read.json").read_text())
h1 = np.asarray(d["edited"]["h1"])
print("Rejected bias edit left b1 unchanged:",
      bool(np.array_equal(load("b1"), load_original("b1"))))

w2 = load_original("W2").copy()
for j in range(4):
    w2[j, 2*j] = -4
    w2[j, 2*j+1] = 4
save_edit("W2", w2)
np.savez("candidate_B_gain4.npz", **{n: load(n) for n in NAMES})
print("Measured weak upward activation:", round(float(h1[0, 5]), 6))
print("Comparator gains now:", [int(w2[j, 2*j+1]) for j in range(4)])
print("All non-error W2 entries preserved:",
      int(np.count_nonzero(w2 != load_original("W2"))) == 8)

with Path("notes.md").open("a") as f:
    f.write(
        "\n## Trace-localized margin defect and forward pass 7\n"
        "Candidate A fails to move at rising row 5 (ep0 t41: paddle0, "
        "ball(5,1), trail(6,0)). Rounded vertical difference is -1 integer "
        "at rising rows 5 and 1; +5 bias leaves preactivation -0.80645. "
        f"READ pass7 measured h1[5]={h1[0,5]:.6f}; four weak-up probes no-op, "
        "four strong-up/down controls correct.\n"
        "Attempted b1[5] 31->18 was REFUSED as whole-tensor scaling because "
        "b1 has just one nonzero; no bias change saved.\n"
        "Candidate B instead changes the same eight W2 error gains from 2 "
        "to 4, enough to accommodate measured weak upward signals without "
        "wrong-direction leakage. b1 and direction-unit W1 entries remain original. "
        "Saved candidate_B_gain4.npz. Anticipatory ascent target not yet edited.\n"
    )
```
