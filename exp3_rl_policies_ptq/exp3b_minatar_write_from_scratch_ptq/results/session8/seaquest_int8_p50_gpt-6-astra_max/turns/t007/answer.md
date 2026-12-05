The forward file includes both hidden layers, so I can inspect the measured thresholds without executing the network in the sandbox. I will compare the active fire, up, and down units on each empty-row probe and check the detector activations separately. The key prediction is that row detectors will be nearly identical, while the active second-layer units differ more than their matched structure suggests. If so, a small set of second-layer bias corrections is a more defensible first intervention than changing feature detectors.
```python
# Hypothesis: the measured second-layer preactivations, not first-layer detection, explain empty-row asymmetry.
import json
from pathlib import Path
import numpy as np
o=json.loads(Path("pass_2/read.json").read_text())["original"]
h1=np.asarray(o["h1"]); h2=np.asarray(o["h2"])
logits=np.asarray(o["logits"]); probs=np.asarray(o["probs"])
def recorded_z(v):
    return float(np.arctanh(np.clip(v,-1+1e-12,1-1e-12)))
print("Empty-row measured active-unit preactivations and logits:")
print("row  z_fire   z_up    z_down      L_up   L_down  L_fire")
for r in range(9):
    jf=r-1 if r>=1 else None
    ju=r+6 if r>=2 else (15 if r==1 else None)
    jd=r+16 if r<=7 else None
    zz=[None if j is None else round(recorded_z(h2[r,j]),5) for j in [jf,ju,jd]]
    print(r,zz,np.round(logits[r,[2,4,5]],5).tolist())
print("Row detectors (on / off):",round(h1[4,4],8),round(h1[4,3],8))
print("Diver detector no / yes:",
      round(h1[4,11],8),round(h1[10,11],8))
print("Danger detector empty / bullet c2 / c3 / c4 / fish c4:",
      np.round(h1[[4,24,25,26,31],19],7).tolist())
print("Oxygen detector safe / urgent / low without diver:",
      np.round(h1[[4,18,23],24],7).tolist())
print("Left-danger detector no / fish-left:",
      np.round(h1[[4,13],27],7).tolist())

# Static structural symmetry: paired same-target circuits.
w2=load_original("W2")
b2=load_original("b2")
print("Matched target-row bias integers: fire, up-to-target, down-to-target")
for target in range(1,9):
    ids=[target-1, target+7 if target<=7 else None, target+15]
    print(target,[None if j is None else int(b2[j]) for j in ids],
          "diver coefficient sum",int(w2[9:16,target-1].sum()),
          "left-danger coefficient sum",int(w2[25:32,target-1].sum()))
Path("measured_empty_preacts.json").write_text(json.dumps({
    "fire":{str(r):recorded_z(h2[r,r-1]) for r in range(1,9)},
    "up":{str(r):recorded_z(h2[r,r+6]) for r in range(2,9)},
    "down":{str(r):recorded_z(h2[r,r+16]) for r in range(8)}
},indent=2))
```
