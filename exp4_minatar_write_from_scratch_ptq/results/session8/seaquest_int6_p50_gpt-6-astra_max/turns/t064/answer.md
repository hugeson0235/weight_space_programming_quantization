The weak oxygen relay scored 42.09, so it has not shown an advantage over the saved candidate despite improving the synthetic surfacing cases. I will remove it. The most successful repair so far was restoring a useful diver-distance gradient; I will now test a slightly wider gradient while avoiding the earlier analog detector’s main flaw. This time the diver detector’s strongly negative bias stays unchanged, so empty and bullet-only rows should remain clamped near −1, while a single diver uses an intermediate activation that allows finer distance ordering.
```python
# Hypothesis: a partially activated single-diver signal with the original negative clamp permits a wider distance gradient without bullet-only side effects.
import numpy as np
z=np.load("candidates/best_K1.npz")
for n in NAMES: save_edit(n,z[n])
w1=load("W1")
orig1=load_original("W1")
for j in range(9,16):
    mask=orig1[:,j]!=0
    w1[mask,j]=17*np.sign(orig1[mask,j])
# Keep b1 unchanged: empty and negative-count inputs retain their strongly negative clamp.
w2=load("W2"); orig2=load_original("W2")
profile=[3,2,1,0,0,0,0,0]
summary=[]
for j in list(range(8))+list(range(8,15))+list(range(16,24)):
    if j<8:
        current=target=j+1
    elif j<15:
        target=j-7; current=target+1
    else:
        target=j-15; current=target-1
    coeff=np.array([profile[abs(r-target)] for r in range(2,9)],dtype=np.int64)
    oldsum=int(orig2[9:16,j].sum())
    diff=int(coeff.sum())-oldsum
    w2[9:16,j]=coeff
    w2[current,j]=31+min(diff,0)
    if diff>0:
        donor=0 if current!=0 else 8
        w2[donor,j]-=diff
    summary.append((j,target,diff))
save_edit("W1",w1); save_edit("W2",w2)
np.savez("candidates/rectified_wide17_K1.npz",**{n:load(n) for n in NAMES})
print("Diver input magnitudes q17; b1[9:16] unchanged at -21.")
print("Distance profile:",profile)
print("Sum-compensation changes by fire target:",summary[:8])
print("Changes vs original:",{n:int(np.count_nonzero(load(n)!=load_original(n))) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Forward36–37: M2 not retained\n"
            "- READ: same-row-diver emergency up96.9%, two-diver99.5%; blocked ascent/no-diver controls intact.\n"
            "- Paired128: original33.18, edited42.09; +8.91±4.01 SE, no advantage over K1. Restored K1.\n"
            "## Current N17: wider local gradient with strong negative clamp\n"
            "- H1 diver signed input weights ±31->±17; biases remain -21, unlike rejected analog experiments that weakened the negative clamp.\n"
            "- W2 diver distance profile [3,2,1,0,0,0,0,0]. One-diver activation should be intermediate, empty/bullet-only near-1, multiple-diver bounded by tanh.\n"
            "- Preserve empty background with original-gate + sum difference; excess above q31 supplied by a negative off-row indicator weight.\n"
            "- Other K1 repairs retained. Saved rectified_wide17_K1.npz; pending READ safety check.\n")
```
