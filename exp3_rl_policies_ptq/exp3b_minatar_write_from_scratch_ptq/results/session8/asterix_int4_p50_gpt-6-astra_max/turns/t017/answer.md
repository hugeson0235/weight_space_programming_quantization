The traces reveal a specific boundary trap: the policy sometimes leaves row 8 by moving up directly into an enemy, even though waiting is still safe. Its boundary detectors treat a farther approaching enemy as strongly as the immediate enemy blocking the exit, so all actions are penalized and their small residual differences choose the collision. I’ll restore the 38-point candidate and reduce only the four boundary “stay in place” player weights from two to one. The intended result is to wait for the exit row to clear instead of escaping prematurely.

```python
# Hypothesis: overstrong boundary stay detectors cause premature escape into an immediately occupied exit row.
import numpy as np
from pathlib import Path

for n in NAMES:
    target=np.load(Path("best_38")/(n+".npy"))
    if not np.array_equal(load(n),target):
        save_edit(n,target)
w1=load("W1").copy()
changes=[(1,0),(8,15),(1,16),(8,23)]
for r,u in changes:
    w1[inp(r,5,0),u]=1
save_edit("W1",w1)
Path("boundary_late").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("boundary_late")/(n+".npy"),load(n))
print("Boundary player changes:",[(r,u,2,1) for r,u in changes])
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Terminal-trace diagnosis\n"
        "- Pass7: three of four recorded deaths involve premature boundary escape into an enemy at column5 in the adjacent row.\n"
        "- Boundary same-row player weight2 activates on a farther enemy; immediate exit-row danger is not given higher priority.\n"
        "- Other traces show sticky vertical overshoot (requested safe action, preceding movement repeats).\n"
        "\n## Current trial boundary_late\n"
        "- Restore best_38; set same-boundary player weights in units0,15,16,23 from2 to1.\n"
        "- Keep adjacent-to-boundary lookahead weights unchanged. Intended to wait until exit clears.\n"
    )
```
