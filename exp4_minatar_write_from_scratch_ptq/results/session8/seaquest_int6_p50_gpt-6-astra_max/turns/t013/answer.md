Doubling the oxygen relay did not improve play: its paired difference was −0.95 ± 2.91 points. I won’t retain an emergency-only repair on the current evidence. I’ll now test the other confirmed defect—the flattened diver-distance weights—by making the seven diver detectors less saturated and giving their outgoing weights a hand-chosen, distance-decreasing integer profile. I’ll compensate each affected row gate for the removed “no diver” offset, so the intended change is distance sensitivity rather than a general movement bias.
```python
# Hypothesis: redistributing precision across the diver detectors and their outgoing row scores restores distance gradients without shifting empty-row decisions.
import numpy as np
from pathlib import Path

# Remove all earlier experimental changes.
for name in NAMES:
    save_edit(name,load_original(name))
w1=load_original("W1"); b1=load_original("b1"); w2=load_original("W2")
oldw2=w2.copy()
for j in range(9,16):
    mask=w1[:,j]!=0
    w1[mask,j]=np.sign(w1[mask,j])
b1[9:16]=0

# Hand-specified smooth distance taper. No fitting, training, or network evaluation.
profile=np.array([15,11,8,6,4,3,2,2],dtype=np.int64)
mapping=[]
for j in list(range(8))+list(range(8,15))+list(range(16,24)):
    if j<8: current=target=j+1
    elif j<15: target=j-7; current=target+1
    else: target=j-15; current=target-1
    oldsum=int(oldw2[9:16,j].sum())
    w2[9:16,j]=[profile[abs(r-target)] for r in range(2,9)]
    # Original inactive diver detectors contributed approximately -oldsum*scale.
    # Subtract the same integer sum from the active row gate instead.
    w2[current,j]-=oldsum
    mapping.append((j,current,target,oldsum,int(w2[current,j])))
for name,arr in [("W1",w1),("b1",b1),("W2",w2)]:
    save_edit(name,arr)
np.savez("candidates/diver_analog15.npz",**{n:load(n) for n in NAMES})
print("Diver q-profile by row distance:",profile.tolist())
print("Gate compensation examples (unit,current,target,old diver q sum,new gate q):",mapping[:4]+mapping[8:10]+mapping[-3:])
print("Changed entries:",{n:int(np.count_nonzero(load(n)!=load_original(n))) for n in NAMES})
with open("notes.md","a") as f:
    f.write("""
## Forward 7: oxygen relay strength 8 not retained
- Paired 128: original 33.56, B8 32.61; difference -0.95 ±2.91 SE.
- B4 remains only suggestive; neither relay has demonstrated a sufficiently clear gain. All relay edits removed.
## Candidate C15: diver precision redistribution
- H1 diver units 9–15: W1 signed 31 -> signed 1, biases -21 -> 0. Count differences now represented in a less saturated range.
- W2 diver-to-row-scoring profile by distance 0..7: [15,11,8,6,4,3,2,2].
- For each affected H2 unit, reduce its active player-row gate by the original diver coefficient sum. This algebraically replaces the old absent-diver negative offset, approximately preserving empty-row scores.
- All danger, oxygen, output weights and biases otherwise original.
- Test whether restored smooth attraction fixes far-diver pursuit without empty-row oscillation. Must also inspect bullet-only cases because the linearized detector can represent negative counts.
""")
```
