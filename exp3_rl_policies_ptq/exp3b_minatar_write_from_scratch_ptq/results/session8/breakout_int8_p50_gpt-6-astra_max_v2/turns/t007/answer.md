Restoring the position features changed behavior, but exposed the predicted gain problem: many probes now split 50/50 between left and right, and safe positions are pushed out of place. The original ±1000 comparison weights let inactive direction branches fire despite their gates. I’ll reduce only those comparison connections and slightly adjust the existing direction-gate connections, starting with a deliberately weak comparison strength of 4 integer steps. This should eliminate branch leakage but remain too weak to command movement.

```python
# Hypothesis: reducing comparator gain restores direction gating; gain 4 is a deliberate under-strength control.
import numpy as np, json, pathlib
from repair_helpers import comparator_gains
d = json.loads(pathlib.Path("pass_3/read.json").read_text())["edited"]
h2 = np.asarray(d["h2"])[:, :8]
branches = [0,0,0,0,1,1,1,1,0,0,1,1,0,1,2,3]
leak = []
for row, branch in zip(h2, branches):
    mask = np.ones(8, dtype=bool)
    mask[2*branch:2*branch+2] = False
    leak.append(int(np.sum(row[mask] > 0)))
print("Wrong-direction gates firing per probe:", leak)
print("W1-only h1 first six, selected probes:",
      np.round(np.asarray(d["h1"])[[0,1,2,8,14], :6], 4).tolist())
save_edit("W2", comparator_gains(load_original("W2"), gain=4, gate=24))
print("W2 changed entries:", np.count_nonzero(load("W2") != load_original("W2")))
print("Gate residual when both directions agree (weight algebra only):",
      48*SCALE["W2"] - 127*SCALE["b2"])
print("Comparator magnitudes for planned strengths 4,5,6:",
      [k*SCALE["W2"] for k in (4,5,6)])
with open("notes.md","a") as f:
    f.write(
        "\nPass 3: W1-only repair causes many 50/50 left/right choices and movement at safe positions.\n"
        f"Wrong-direction positive h2 counts over 16 probes: {leak}.\n"
        "Causal conclusion: original comparator magnitude 1000 overwhelms branch suppression after integer-safe W1 restoration.\n"
        "Now W2 comparator integers +/-4; direction-gate magnitudes 24 rather than 25. Both agreeing gates leave -37.047 preactivation before comparator contribution.\n"
        "Planned strengths 4/5/6 correspond to 31.496/39.370/47.244. Strength 4 should be unable to fire; 5 should preserve a two-cell safe interval; 6 should move unnecessarily inside it.\n"
    )
```
