The one-connection repair raised the mean score from 18.79 to 48.98 on paired episodes, a gain of 30.20 ± 1.97 standard error. That is strong evidence that the excessive no-op offset was a major failure, so I’ve kept this version as a checkpoint. I’ll test the two nearby, preselected strengths to check whether four ticks is a sensible correction rather than an isolated lucky result. First I’ll use a slightly weaker three-tick correction.

```python
# Hypothesis: a slightly weaker no-op correction will preserve pursuit but reduce unnecessary movement.
from pathlib import Path
import numpy as np
import shutil

shutil.copytree("state","best_1",dirs_exist_ok=True)
w3=load_original("W3").copy()
w3[31,0]=9
save_edit("W3",w3)
np.savez("snapshots/offset9.npz", **{n:load(n) for n in NAMES})

with Path("notes.md").open("a") as f:
    f.write("""
## Pass 3: offset10 causal READ
Near-up pursuit 0.001 -> 0.950; near-down 0.003 -> 0.987.
Empty interior no-op 0.996. Safety escape unchanged.
As predicted, net11 treasure still misdecoded: same-row treasure causes up 0.950;
one-row-below treasure incorrectly causes no-op ~1.
Bottom-row alignment remains no-op ~1.

## Pass 4: offset10 paired PLAY, 128 episodes
Original 18.79 (SE .94), edited 48.98 (SE 1.72).
Paired gain +30.20 (SE 1.97), wins/losses 116/12.
CURRENT CONFIRMED BEST: offset10, snapshots/offset10.npz and best_1/.
Strong evidence for restoring pursuit via W3[31,0].
Now testing predeclared weaker strength 9 (original 6), all else original.
Forward passes used: 4/50.
""")
print("Current tentative W3[31,0] = 9. Confirmed checkpoint remains offset10.")
```
