The first paired edit blocks the masked immediate threat and restores escape from the masked current-row threat. It still permits movement toward the two-step hazard when three divers are pulling the same way, so it does not solve every priority conflict. I’ll test a second paired reduction, again preserving fish/submarine signals exactly. This further reduces diver masking but removes the earliest bullet warning at columns 2 and 8, so the closer-bullet controls are especially important.
```python
# Hypothesis: a second paired reduction removes more diver masking while retaining detection of bullets near the submarine.
import numpy as np

w=load("W1")
for r in range(1,9):
    for c in [2,3,7,8]:
        w[inp(r,c,1),15+r]-=1
        w[inp(r,c,2),15+r]+=1
save_edit("W1",w)
np.savez("checkpoints/unmask2.npz", **{n:load(n) for n in NAMES})
print("Danger c2:8:",[int(w[inp(4,c,1),19]) for c in range(2,9)])
print("Reward c2:8:",[int(w[inp(4,c,2),19]) for c in range(2,9)])
with open("notes.md","a") as f:
    f.write("\n## Pass37: unmask1 causal probes\nMasked immediate target entry blocked; masked current-row threat escaped. Left enemy fire1, bullets c3/c7 escaped. Three-diver attraction still overrides two-step guard (.997 down); urgent masked immediate enemy permits only.004 up. Stronger unmask2 now pending: further paired edits at c2,c3,c7,c8, preserving all fish/sub net signals.\n")
print("unmask2 saved; no downstream tensors changed from best_5.")
```
