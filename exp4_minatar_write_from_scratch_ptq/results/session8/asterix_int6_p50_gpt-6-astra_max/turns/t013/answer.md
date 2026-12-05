The stronger correction scored 49.49, statistically indistinguishable from the four-tick version, while moving more often. I’ll keep the more conservative four-tick setting and now repair the independently demonstrated treasure-decoding error. I’ll replace the rounded 10/21/31 staircase with an exact 10/20/30 staircase and match each treasure unit’s bias to its incoming gate. This should make treasure direction depend on the player’s row, not on which horizontal column the treasure occupies.

```python
# Hypothesis: exact integer treasure/trail cancellation removes column-dependent row misclassification.
from pathlib import Path
import numpy as np

w3=load_original("W3").copy()
w3[31,0]=10
save_edit("W3",w3)

w1=load_original("W1").copy()
b1=load_original("b1").copy()
gold=np.array([10,10,20,20,30,30,30,20,20,10],dtype=np.int64)
trail=np.array([0,-10,-10,-20,-20,-30,-20,-20,-10,-10],dtype=np.int64)
for r in range(1,9):
    j=23+r
    for c in range(10):
        w1[inp(r,c,2),j]=gold[c]
        w1[inp(r,c,4),j]=trail[c]
    b1[j]=-30
save_edit("W1",w1)
save_edit("b1",b1)
np.savez("snapshots/exact_gate_offset10.npz", **{n:load(n) for n in NAMES})

print("Incoming totals right:", (gold+np.r_[0,trail[:-1]]).tolist())
print("Incoming totals left:", (gold+np.r_[trail[1:],0]).tolist())
print("Bias equivalence: -30 b1 ticks =", -30*SCALE["b1"]/SCALE["W1"], "W1 ticks")
for n in NAMES:
    changed=np.count_nonzero(load(n)!=load_original(n))
    if changed: print(n, "changed entries:", int(changed))
with Path("notes.md").open("a") as f:
    f.write("""
## Pass 6: offset11 paired PLAY, 128 episodes
Original 19.23 (SE 1.06), edited 49.49 (SE 1.76).
Paired gain +30.27 (SE 2.01), wins/losses/ties 116/11/1.
No-op 77.7%, length 928. Indistinguishable from offset10's 48.98;
retain offset10 as conservative checkpoint (less empty-scene motion).

## Next targeted repair: exact treasure gate, offset10 retained
For h1 units 24:32 only, reward/trail staircase 10/21/31 -> 10/20/30,
matching b1 -31 -> -30. Incoming reward+trail is exactly 10 W1 ticks,
cancelled by -30 b1 ticks; outgoing contribution remains zero.
Player-relative-row weights and all safety weights unchanged.
Prediction: same-row gold always decodes aligned, above/below remain symmetric
across all incoming columns. Far-distance decoder cutoff remains a possible issue.
Candidate snapshot: snapshots/exact_gate_offset10.npz.
Forward passes used: 6/50.
""")
```
