Restoring the missing inputs alone raised the mean only from 0.47 to 0.71, and the paddle never chose no-op. That matches the probe evidence: conflicting comparison units are driving movement even when their direction gates should be closed. I will reduce only the eight comparison connections in W2 from magnitude 7 to 2, leaving the motion gates and all other tensors unchanged. At this strength, both direction gates must agree before a positional error can activate a decision unit; the opposite-direction probes should therefore separate correctly.

```python
# Hypothesis: reducing only W2's eight comparator weights to magnitude 2 restores direction-selective decisions.
import numpy as np
import json
from pathlib import Path

for pass_id in (1, 2):
    d = json.loads(Path(f"pass_{pass_id}/read.json").read_text())
    for which in ("original", "edited"):
        if which not in d:
            continue
        h1 = np.asarray(d[which]["h1"])
        h2 = np.asarray(d[which]["h2"])
        print(f"pass {pass_id} {which}:")
        for i in range(min(len(h1), 8)):
            print(i, "h1[0:6]", np.round(h1[i, :6], 4).tolist(),
                  "active decisions", np.flatnonzero(h2[i, :8] > 0).tolist())

w2 = load_original("W2").copy()
for j in range(4):
    w2[j, 2*j] = -2
    w2[j, 2*j+1] = 2
save_edit("W2", w2)
print("W2 changed entries:", int(np.count_nonzero(w2 != load_original("W2"))))
print("Decision threshold in W2 integer-weight units:",
      float(7 * SCALE["b2"] / SCALE["W2"]))

with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes 2--3: restored comparators, original W2 magnitude 7\n"
        "READ: downward-right at ball(6,5), paddle5 chose LEFT; downward-left "
        "at ball(6,5), paddle4 chose RIGHT. Multiple incompatible decision "
        "units activate. Original h1[0:4]=0 and h2[0:8]=-1.\n"
        "Paired PLAY 128: original 0.47 +/-0.04 SE; edited 0.71 +/-0.10; "
        "difference +0.24 +/-0.09. Edited never no-ops. This is not a useful "
        "completed repair.\n"
        "Now testing only eight W2 comparator entries at +/-2; direction gates "
        "remain +/-1 and the effective threshold is 2.905.\n"
        "Forward passes used: 3/50.\n"
    )
```
