The output layer confirms the cancellation issue: the eight fire weights total 239.370, while the fire bias is 242.079. The output-bias grid step is 1.921, which is coarse for adjusting action margins. I’ll measure the hidden-unit thresholds first, because their finer grid may allow a more precise repair than changing a whole action’s bias.
```python
# Hypothesis: a small number of biased row-route thresholds accounts for the empty-state asymmetry.
import json, numpy as np
d=json.load(open("pass_2/read.json"))["original"]
print("Result array shapes:",{k:np.asarray(v).shape for k,v in d.items()})
h1=np.asarray(d["h1"]); h2=np.asarray(d["h2"])
logits=np.asarray(d["logits"])
probs=np.asarray(d.get("probs", d.get("probabilities")))
z2=np.arctanh(np.clip(h2,-1+1e-15,1-1e-15)) # inversion of tool-reported activations only
print("Empty-state routes: row | fire(z2,logit) up(z2,logit) down(z2,logit)")
for r in range(1,9):
    fi=r-1
    ui=15 if r==1 else r+6
    di=r+16 if r<8 else None
    print(r,"F",np.round([z2[r-1,fi],logits[r-1,5]],5),
          "U",np.round([z2[r-1,ui],logits[r-1,2]],5),
          "D", np.round([z2[r-1,di],logits[r-1,4]],5) if di is not None else ["n/a",round(logits[r-1,4],5)])
print("No-object h1 negative outputs:",np.round(h1[3,[0,9,16,24,25]],7))
print("Empty row4 h2 activated units:",[(int(j),round(float(h2[3,j]),7)) for j in np.flatnonzero(h2[3]>-0.9999)])
print("Diver effects at row4 (reported logit margins U-F,D-F)")
for idx in [3,8,9,10]:
    print(idx,np.round(logits[idx,[2,4]]-logits[idx,5],5))
# Static symmetry: destination-row circuits have identical sensory weights apart from explicit safety/gauge terms.
w2=load_original("W2")
print("Fire/up destination-pair b2 integer offsets:",
      [int(load_original("b2")[j+8]-load_original("b2")[j]) for j in range(7)])
print("Fire/down destination-pair b2 integer offsets:",
      [int(load_original("b2")[j+16]-load_original("b2")[j]) for j in range(8)])
np.savez("probe2_analysis.npz",h1=h1,h2=h2,z2=z2,logits=logits)
```
