The probes confirmed a specific failure: with low oxygen, one current-row diver gives 99.9% upward movement, but two make the submarine keep firing. Two divers below also compete almost evenly with urgent ascent, and two peripheral divers can mask a central threat. I’ll first strengthen oxygen priority in the six ordinary upward gates, while strengthening their immediate and two-step danger vetoes so urgency cannot simply force unsafe ascent. A small upward-logit correction will compensate for the changed empty-row baseline.
```python
# Hypothesis: stronger oxygen priority, paired with stronger upward safety vetoes, fixes multi-diver ascent suppression.
import numpy as np, json

rd=json.load(open("pass_34/read.json"))
ed=rd["edited"]
print("Read-result structure:",type(ed).__name__,
      list(ed[0]) if isinstance(ed,list) and isinstance(ed[0],dict) else list(ed)[:5] if isinstance(ed,dict) else "")
if isinstance(ed,list) and isinstance(ed[0],dict):
    for i in [0,1,2,3,7,11]:
        rec=ed[i]
        if "h1" in rec and "h2" in rec:
            print("probe",i,"diver_h1[11:13]",np.round(np.array(rec["h1"])[11:13],4).tolist(),
                  "h2_up10",round(rec["h2"][10],4),"h2_down20",round(rec["h2"][20],4))
w=load("W2"); b=load("b2"); out=load("W3")
for r in range(3,9):
    j=r+6
    assert w[24,j]==1 and w[r+14,j]==-2 and w[r+13,j]==-1
    w[24,j]+=1
    w[r+14,j]-=1
    w[r+13,j]-=1
    w[0,j]+=1
w[0,28]=1
b[28]=1
out[28,2]=-1
out[26,2]+=1
assert np.max(np.abs(w))<=QMAX
save_edit("W2",w); save_edit("b2",b); save_edit("W3",out)
np.savez("checkpoints/up_mode2.npz", **{n:load(n) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Pass34: baseline multiplicity diagnosis (best5)\nSingle-current-diver low-O up.999; two-current-divers low-O fire1 (also row8). Two-divers-below low-O up.535/down.465. Two peripheral divers mask a central enemy: unsafe target entry.998. Single safe pursuit.583 vs double.999.\n## Candidate up_mode2\nBest5 plus upward gates rows3:8 mode weight1->2, immediate danger -2->-3, two-step danger -1->-2; row0 reference+1 compensates healthy inputs. Spare H2 unit28 gives small upward-logit correction: W2[0,28]=1,b2[28]=1,W3[28,up]=-1, W3[26,up]+=1. Targets oxygen priority while keeping destination veto stronger.\n")
print("Saved up_mode2; only six ordinary upward gates and one fine-offset branch changed.")
```
