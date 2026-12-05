The surface margin scored 37.90, below the 42.27 checkpoint, so I won’t keep it or strengthen an inhibition that already nearly eliminates the targeted pursuit. I’ll restore the best checkpoint for one final mechanistic test: the confirmed failure to ascend when two divers occupy the current row. The candidate will strengthen oxygen and emergency-escape inputs together, with still stronger immediate-danger vetoes and a matched two-step guard. A small oxygen-specific upward offset will also address the near-tie between ascent and downward pursuit when both gates saturate.
```python
# Hypothesis: a safer upward-gate priority hierarchy fixes multi-diver oxygen suppression without losing emergency route selection.
import numpy as np

base=np.load("checkpoints/best_7.npz")
for n in NAMES:
    save_edit(n,base[n])
w=load("W2"); b=load("b2"); out=load("W3")
for r in range(3,9):
    j=r+6
    assert w[24,j]==1 and w[r+15,j]==1 and w[r+14,j]==-2 and w[r+13,j]==-1
    w[24,j]+=1            # oxygen mode 1 -> 2
    w[r+15,j]+=1          # current-danger escape 1 -> 2
    w[r+14,j]-=3          # immediate-destination veto -2 -> -5
    w[r+13,j]-=1          # two-step veto -1 -> -2
    w[0,j]+=2            # cancel absent-feature contributions
assert not np.any(w[:,29]) and b[29]==0 and not np.any(out[29])
w[24,29]=1
b[29]=-1
out[29,2]=1
out[26,2]+=1
assert np.max(np.abs(w))<=QMAX and np.max(np.abs(out))<=QMAX
save_edit("W2",w); save_edit("b2",b); save_edit("W3",out)
np.savez("checkpoints/priority_safe.npz", **{n:load(n) for n in NAMES})
print("Changed six ordinary up gates: mode2/current-danger2/immediate-veto-5/two-step-veto-2.")
print("Added oxygen-specific fine upward offset using spare unit29 and constant unit26.")
with open("notes.md","a") as f:
    f.write("\n## Pass43/44: surface_margin1 not retained\nCausal suppression works: row3 ordinary upward pursuit ~0 (two divers .002), urgent up.993, emergency up1; other rows unchanged. Paired128:37.90(SE1.89), original2.41, gain35.49(SE1.91). Below best7 42.27; no reason to further strengthen already near-complete inhibition. Reverted.\n## Final candidate priority_safe\nFrom best7, up gates rows3:8: mode1->2, current-danger1->2, immediate-danger -2->-5, two-step danger -1->-2; row0 reference+=2 compensates healthy baselines. Existing escape-vs-two-step relation retained while immediate danger outweighs combined urgency/escape/diver cues. Oxygen-specific fine up offset: W2[24,29]=1,b2[29]=-1,W3[29,up]=1,W3[26,up]+=1. Pending read45 and play46; then final validation on selected fixed candidate.\n")
print("Best_7 remains preserved; 6 forward passes remain before the final two tests and validation.")
```
