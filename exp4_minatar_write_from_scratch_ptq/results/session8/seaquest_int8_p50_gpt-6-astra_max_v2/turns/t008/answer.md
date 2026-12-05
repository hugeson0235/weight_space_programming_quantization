The hidden activations localize the asymmetry: equivalent fire units have neutral preactivations from −0.826 to −0.729, while regular movement units also vary by roughly a tenth. A 30-unit output weight makes those differences consequential. I’ll test a symmetry repair that brings the regular route units close to a common −0.8 threshold, using compensating integer changes to each row-gating weight and bias while leaving the sensory connections and special surfacing gates unchanged.
```python
# Hypothesis: restoring a common neutral threshold in repeated route units will remove spurious row preferences without weakening their sensory distinctions.
import json, numpy as np
d=json.load(open("pass_2/read.json"))["original"]
h1=np.asarray(d["h1"]); h2=np.asarray(d["h2"])
z=np.arctanh(np.clip(h2,-1+1e-15,1-1e-15))
# Each tuple identifies a real, tool-observed empty-state route and its row-gating connection.
routes=[]
for r in range(1,9):
    routes.append((r-1, r, r-1, "fire"))
for r in range(3,9):
    routes.append((r-1, r, r+6, "up"))
for r in range(1,8):
    routes.append((r-1, r, r+16, "down"))

orig={n:load_original(n) for n in NAMES}
def balanced_rounding_edit(strength):
    out={n:q.copy() for n,q in orig.items()}
    report=[]
    for probe,row,j,action in routes:
        observed=float(z[probe,j])
        correction=strength*(-0.8-observed)
        # Fixed-point encoding of a prescribed offset, NOT reward/loss fitting.
        # The row gate remains >=8; inactive-row gates remain strongly saturated.
        gate_grid=np.arange(102,128,dtype=np.int64)
        gate_offset=(gate_grid-127)*SCALE["W2"]*float(h1[probe,row])
        bias_delta=np.rint((correction-gate_offset)/SCALE["b2"]).astype(np.int64)
        remainder=correction-gate_offset-bias_delta*SCALE["b2"]
        order=np.lexsort((127-gate_grid,np.abs(remainder)))
        k=int(order[0])
        out["W2"][row,j]=gate_grid[k]
        out["b2"][j]+=bias_delta[k]
        report.append((j,action,round(observed,5),int(gate_grid[k]),
                       int(bias_delta[k]),round(float(remainder[k]),6)))
    return out,report

for strength,tag in [(0.5,"neutral_half"),(1.0,"neutral_full"),(1.5,"neutral_strong")]:
    out,report=balanced_rounding_edit(strength)
    np.savez("snapshots/"+tag+".npz",**out)
    print(tag,"max rounding remainder",max(abs(t[-1]) for t in report),
          "changed weights",sum(np.count_nonzero(out[n]!=orig[n]) for n in NAMES))
out,report=balanced_rounding_edit(1.0)
for name in ["W2","b2"]:
    save_edit(name,out[name])
print("Full-strength route corrections (unit,action,old z,new gate q,bias delta,encoding residual):")
for t in report: print(t)
with open("notes.md","a") as f:
    f.write("""
## Candidate N: neutral-threshold symmetry repair
Reported empty-state fire z: [-.72870,-.75465,-.82577,-.82199,-.78092,-.82199,-.82577,-.75465].
Regular movement z also varies; down from row1 -.68070 versus down from row4 -.82673.
Direct fixed-point offset encoding targets z=-.8 in 21 regular route units, using only each existing player-row gate and b2. Gate >=8 retained. No sensory kernel or oxygen/surface gate changed.
Snapshots neutral_half/full/strong encode predeclared strengths .5/1/1.5; no training or model execution.
Current candidate: neutral_full, unvalidated. Next: causal read and paired play.
""")
```
