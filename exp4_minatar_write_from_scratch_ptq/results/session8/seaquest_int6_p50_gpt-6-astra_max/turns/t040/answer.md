The strong right-side warning also fails its play test, at −1.79 ± 3.06 points, so I’ll discard it rather than trust the isolated safety probes. I’ll return to the confirmed diver-distance plateau with a simpler repair than the earlier detector rescaling: retain the original diver detectors, keep weights 2 for the same row and 1 for an adjacent row, and remove the equal-weight distant plateau. A small row-gate compensation will preserve no-diver scores. This should restore useful two-row pursuit without introducing the bullet-response problem of the earlier analog detectors.
```python
# Hypothesis: removing only the flattened distant-diver plateau restores local distance ordering while retaining original detector clipping and bullet safety.
import numpy as np
from pathlib import Path
z=np.load("candidates/best_E2.npz")
for n in NAMES: save_edit(n,z[n])
w2=load_original("W2")
records=[]
for j in list(range(8))+list(range(8,15))+list(range(16,24)):
    if j<8: current=target=j+1
    elif j<15: target=j-7; current=target+1
    else: target=j-15; current=target-1
    oldsum=int(w2[9:16,j].sum())
    new=np.array([2 if r==target else 1 if abs(r-target)==1 else 0 for r in range(2,9)])
    removed=oldsum-int(new.sum())
    assert removed>=0
    w2[9:16,j]=new
    w2[current,j]-=removed
    records.append((j,target,removed))
save_edit("W2",w2)
np.savez("candidates/diver_local_E2.npz",**{n:load(n) for n in NAMES})
print("Local profile [2,1,0,0,0,0,0,0]; removed q sums by fire target:",records[:8])
print("Changes:",{n:int(np.count_nonzero(load(n)!=load_original(n))) for n in NAMES})
with open("notes.md","a") as f:
    f.write("""
## Forward22–23: Gstrong rejected
- Right-side masked threats evade; left firing unchanged in READ.
- Paired128: original29.88, Gstrong28.09; -1.79±3.06 SE. Strong warning not beneficial in play; restored E2.
## Current Hlocal: remove distant-diver plateau
- Retain all original H1 diver/danger detectors.
- W2 diver distance profile becomes [2,1,0,0,0,0,0,0].
- Reduce each active player-row gate by sum of removed diver coefficients, preserving absent-diver row scores.
- Base E2 output repair remains.
- This simpler quantized ordering targets two-row pursuit and avoids analog detector negative-bullet side effects. Pending reads/play.
""")
```
