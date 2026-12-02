The stronger danger threshold scored 11.71, so it did not improve the previous checkpoint’s mean. Its controlled behavior suggests a reason: it treats a left-side shooting opportunity much like an approaching threat from behind. I’ll now reconnect the seven existing left-danger detectors to their matching fire gates, with baseline cancellation so empty rows are unchanged. This should restore firing at enemies in front while leaving the central danger signal strong enough to demand escape from immediate threats.

```python
# Hypothesis: reconnecting left-side danger features selectively restores safe firing lost under the more sensitive danger threshold.
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
q = {n: load(n).copy() for n in NAMES}
for row in range(2, 9):
    fire_gate = row - 1
    left_feature = row + 23
    q["W2"][left_feature, fire_gate] = 1
    q["W2"][0, fire_gate] = -1

apply_candidate(q)
checkpoint("checkpoints/danger2_left1.npz")
print("Restored left-feature/fire-gate pairs:",
      [(r+23, r-1) for r in range(2,9)])
print("Changed entries vs original:",
      {n: int(np.count_nonzero(q[n] != load_original(n))) for n in NAMES})

with open("notes.md", "a") as f:
    f.write("""
## Pass9/10: DS-danger2
Read: stronger threshold avoids masked threats but fires only .243 at shootable left enemy col3.
Safe diver pursuit falls to up .734/down .749. Two-step hazards remain ignored.
128 paired: original1.75(SE .20), edited11.71(SE1.07), gain9.96(SE1.10); length896.
No clear improvement over danger3.
## Candidate danger2-left1
Restore H1 left-danger units25:31 -> matching fire gates1:7, W2=+1.
W2 row0 -> those gates=-1 cancels absent-feature baseline underwater.
Prediction: fire at left-side fish/sub, still evade bullets/immediate central danger.
Saved checkpoints/danger2_left1.npz.
""")
```
