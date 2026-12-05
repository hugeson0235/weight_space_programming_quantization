The saved results will let me separate the safety penalty from the treasure-direction signal without running the network in the sandbox. There is also a useful local correction point: second-layer unit 31 is the bottom-row treasure alignment detector, and its positive connection to no-op contributes negatively when that detector is inactive. Increasing just that connection should lower the usual no-op advantage while strengthening the appropriate decision to wait for bottom-row treasure. I’ll start with a four-tick increase and verify that prediction before judging episode scores.

```python
# Hypothesis: increasing W3[31,0] compensates the coarse no-op bias without weakening safety.
from pathlib import Path
import json
import numpy as np

d=json.loads(Path("pass_1/read.json").read_text())["original"]
print("Recorded fields:", list(d))
for k,v in d.items():
    print(k, np.asarray(v).shape)
h1=np.asarray(d["h1"])
h2=np.asarray(d["h2"])
logits=np.asarray(d["logits"])
probs=np.asarray(d.get("probs",d.get("probabilities")))

labels=["empty","up1/g10","up1/g11","down1/g10","down1/g11",
        "same/g10","same/g11","up2/g10","up2/g11","down2/g10","down2/g11",
        "enemy early","enemy left","enemy right","up blocked","down blocked",
        "escape down","escape up","top empty","bottom empty"]
print("scene | logits[n,u,d] | safety h2 | active treasure h1 | h2[31]")
for i,label in enumerate(labels):
    target={1:27,2:27,3:29,4:29,5:28,6:28,7:26,8:26,9:30,10:30}.get(i)
    print(label, np.round(logits[i,[0,2,4]],2).tolist(),
          np.round(h2[i,:3],3).tolist(),
          None if target is None else round(float(h1[i,target]),4),
          round(float(h2[i,31]),4))

w3=load_original("W3").copy()
w3[31,0]=10
save_edit("W3",w3)
np.savez("snapshots/offset10.npz", **{n:load(n) for n in NAMES})
print("Tentative edit: W3[31,0] 6 -> 10; all other parameters unchanged.")
with Path("notes.md").open("a") as f:
    f.write("""
## First causal intervention (tentative)
W3[31,0]: 6 -> 10, all other parameters original.
Unit h2[31] is bottom-row alignment detector (negative when inactive).
Adding +4 outgoing ticks subtracts about 10.32 from usual no-op logits,
but adds support for waiting when bottom-row treasure is aligned.
Predeclared nearby strengths for comparison: 9, 10, 11.
Snapshot: snapshots/offset10.npz. Not yet behaviorally tested.
""")
```
