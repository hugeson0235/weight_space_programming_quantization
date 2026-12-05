The paired test rejects the unconditional fire-bias edit: it loses 8.98 points, with a 3.14-point standard error, and movement rises from about 11% to 53% of actions. I’ll restore that bias. The useful part of the diagnosis remains: the oxygen signal works, but it needs more influence specifically during an emergency. I’ll test a spare second-layer unit as a relay from the existing oxygen detector to the up output, with nearly zero activation under normal oxygen, starting at a modest strength.
```python
# Hypothesis: a conditional oxygen-to-up relay repairs emergency headroom without the harmful normal-oxygen wandering caused by a global fire-bias change.
import json
import numpy as np
from pathlib import Path

d=json.loads(Path("pass_2/read.json").read_text())["original"]
print("Recorded activation keys:",list(d))
for idx in [3,11,19,26,30,31]:
    print("case",idx,"logits up/down/fire",np.round(np.array(d["logits"])[idx,[2,4,5]],3).tolist())
    for key in ["h1","h2"]:
        if key in d:
            a=np.asarray(d[key])[idx]
            ix=[24] if key=="h1" else [3,10,15,19,24,25]
            print(key, {i:round(float(a[i]),5) for i in ix})

save_edit("b3",load_original("b3"))
w2=load_original("W2"); b2=load_original("b2"); w3=load_original("W3")
w2[24,26]=3
b2[26]=2
w3[26,2]=4
for name,arr in [("W2",w2),("b2",b2),("W3",w3)]:
    save_edit(name,arr)
np.savez("candidates/oxygen_relay4.npz",**{n:load(n) for n in NAMES})
print("Relay: H1[24] -> H2[26] q=3, b2[26]=2, H2[26] -> up q=4")
print("Non-emergency nominal offset (before tanh):",2*SCALE["b2"]-3*SCALE["W2"])
print("New up weight:",4*SCALE["W3"])
with open("notes.md","a") as f:
    f.write("""
## Forward 3–4: candidate A rejected
- Matched READ: same-row-diver low oxygen up 16.7% -> 99.8%; two-diver up ~1% -> 96.4%.
- But empty row3 becomes down 92.4%, empty row4 up 66.6%, creating oscillation.
- Paired 128: original 31.29, edited 22.31; difference -8.98 ±3.14 SE. Fire only 47.3%.
- Restored b3 to original. Candidate A NOT retained.
## Candidate B4: conditional emergency relay
- Previously unused H2[26] receives existing low-oxygen-with-diver H1[24]: W2[24,26]=3, b2[26]=2.
- W3[26,up]=4, all original paths and output biases unchanged.
- Relay's normal-oxygen preactivation is near zero because fixed scales nearly cancel (b=0.98129, w=0.96774). Positive emergency activation provides up bonus.
- Goal: repair output saturation specifically in low-oxygen states, without global movement increase. Not yet measured.
""")
```
