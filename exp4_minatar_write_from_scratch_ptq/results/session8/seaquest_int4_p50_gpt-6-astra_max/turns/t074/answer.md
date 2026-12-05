The combination scored 42.27, with a paired gain of 40.22 ± 1.90 over the original. It also exceeds the separate unmasking and escape candidates by more than their approximate combined uncertainty, supporting the idea that these repairs complement each other. I’ll preserve it as the new best checkpoint. Next I’ll test a two-connection extension of the existing near-surface inhibitor to row 3, aimed at the observed sticky-action surface death while preserving urgent ascent.
```python
# Hypothesis: extending the existing near-surface up inhibitor to row3 prevents sticky-action surface deaths without blocking urgent ascent.
import numpy as np

np.savez("checkpoints/best_7.npz", **{n:load(n) for n in NAMES})
w=load("W2")
print("Existing guard inputs:",
      [(int(i),int(w[i,24])) for i in np.flatnonzero(w[:,24])])
w[3,24]+=1
w[0,24]-=1
save_edit("W2",w)
np.savez("checkpoints/surface_margin1.npz", **{n:load(n) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Pass41/42: unmask_escape, new best\nCausal: masked target entry blocked, left firing.999, close bullet escapes retained; mirrored emergency route preference1; safe pursuit.587/.606. Paired128:42.27(SE1.88), original2.05, gain40.22(SE1.90), median45.5,max89,length2272. Improvement over unmask2 about7.1 (unpaired SE2.66). Saved best_7.\n## Candidate surface_margin1\nOnly W2[3,24]+=1 and W2[0,24]-=1 relative to best7. Extends existing near-surface upward inhibitor into row3 when mode is not urgent; baseline cancellation leaves other submerged rows unchanged. Motivated by pass39 ep3 sticky chain row3->2->1->surface despite subsequent fire/down choices. Test strengths1 and2.\n")
print("Saved surface_margin1: two W2 entries changed from new best_7.")
```
