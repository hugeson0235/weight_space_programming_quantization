The modest relay gains 5.77 points with a 3.08-point paired standard error, while leaving the firing rate near baseline. That is encouraging, but not strong enough evidence to retain it without further testing. Since the controlled read showed residual emergency failures, I’ll double only the relay’s output weight. This tests a specific strength prediction: more ascent in saturated emergency cases, without the broad movement increase caused by lowering the fire bias.
```python
# Hypothesis: doubling only the emergency relay output will overcome the remaining saturated fire advantage while preserving ordinary policy behavior.
import json
import numpy as np
from pathlib import Path

d=json.loads(Path("pass_5/read.json").read_text())
a=d["original"]; b=d["edited"]
dh1=np.max(np.abs(np.asarray(a["h1"])-np.asarray(b["h1"])))
dh2=np.asarray(b["h2"])-np.asarray(a["h2"])
print("Max H1 difference",dh1)
print("Max H2 difference excluding relay",np.max(np.abs(np.delete(dh2,26,axis=1))))
print("Measured relay activations normal/emergency/no-diver:",
      [round(float(b["h2"][i][26]),6) for i in [0,3,7,10]])
print("Measured up-logit shifts:",np.round(np.array(b["logits"])[[0,3,7,10],2]-np.array(a["logits"])[[0,3,7,10],2],4).tolist())
w3=load("W3"); w3[26,2]=8
save_edit("W3",w3)
np.savez("candidates/oxygen_relay8.npz",**{n:load(n) for n in NAMES})
with open("notes.md","a") as f:
    f.write("""
## Forward 5–6: oxygen relay strength 4
- READ normal decisions unchanged to displayed precision; H1 and all pre-existing H2 activations unchanged.
- Emergency up probabilities: same-row diver 16.7% -> 96.6%; two divers 1.0% -> 59.4%; four divers 0.2% -> 18.4%.
- Destination danger still avoids up; no-diver low-oxygen case unchanged.
- Paired 128: original 32.84, B4 38.61; +5.77 ±3.08 SE. Promising, not decisive.
- Fire rate 88.5% vs 89.0% original: no global wandering.
## Current test B8
- Same relay, W3[26,up] 4 -> 8; predicted ~10-logit emergency bonus. Saved candidates/oxygen_relay8.npz.
""")
print("Set W3[26,up] = 8; all other candidate B4 weights unchanged.")
```
