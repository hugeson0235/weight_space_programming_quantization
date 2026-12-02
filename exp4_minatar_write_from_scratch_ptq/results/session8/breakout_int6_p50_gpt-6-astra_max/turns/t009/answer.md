Gain 14 behaved as predicted: descending probes remained ambiguous, and rising probes moved even though their active target was aligned. I’ll now set the eight comparator gains to magnitude 2, leaving all direction-gate weights and biases unchanged. At this strength, a nonzero error can activate the comparator only when both direction conditions agree; zero error remains inactive. Correct right/left choices on the two descending probes, and no-op on all four aligned probes, would validate the repaired logic.
```python
# Hypothesis: magnitude-2 error edges restore direction-conditioned comparison without cross-gate leakage.
import numpy as np
from pathlib import Path

w2 = load_original("W2").copy()
for j in range(4):
    w2[j, 2*j] = -2
    w2[j, 2*j+1] = 2
save_edit("W2", w2)
np.savez("candidate_A_gain2.npz", **{n: load(n) for n in NAMES})
print("W2 changed entries:", int(np.count_nonzero(w2 != load_original("W2"))))
print("Direction-gate entries preserved:",
      bool(np.array_equal(w2[4:6], load_original("W2")[4:6])))
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Forward pass 4: comparator gain 14\n"
        "READ matched predicted leakage: probes 0/1 left/right 50/50; "
        "aligned rising probes 2/3 incorrectly right/left. Aligned descending "
        "probes 4/5 incorrectly left/right. Rejected.\n"
        "\n## Candidate A gain 2\n"
        "Only eight signed W2 comparator edges changed from ±31 to ±2. "
        "Direction gates, all biases, and W3 retained. Saved as candidate_A_gain2.npz.\n"
    )
```
