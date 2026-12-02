The controlled inputs confirm that the oxygen detector works, but its signal can lose at the output: with a diver in the submarine’s row, low oxygen still gives firing 83.3% probability; with two nearby divers, it gives firing 99.0%. The distant-diver tests also confirm the flat response—row 4 fires about 99.8% of the time with a diver two rows away. I’ll first test the smallest possible intervention: lower only the fire output bias by one integer step. This should expose movement signals already present in the network; if it merely causes excessive wandering, the play test will reject it.
```python
# Hypothesis: an excessive fire-logit offset hides functioning movement and emergency signals; one b3 grid step should release them.
import json, os, shutil
import numpy as np
from pathlib import Path
obj=json.loads(Path("pass_2/read.json").read_text())
print("READ structure",type(obj).__name__,list(obj)[:8] if isinstance(obj,dict) else len(obj))
if isinstance(obj,dict):
    for k,v in obj.items():
        print(k,type(v).__name__,str(v)[:1000])
else:
    print(str(obj[0])[:2200])

w3=values("W3",original=True)
b3=values("b3",original=True)
print("Output biases:",np.round(b3,4).tolist())
print("Sum of fire row weights:",round(w3[:8,5].sum(),4),
      "fire residual with all row gates off:",round(b3[5]-w3[:8,5].sum(),4))
print("Down analogous residual, excluding h2[25]:",round(b3[4]-w3[16:24,4].sum(),4))
print("Up residual with row gates off, surface gate off, inhibitor=-1:",
      round(b3[2]-w3[8:16,2].sum()-w3[24,2],4))

Path("candidates").mkdir(exist_ok=True)
np.savez("candidates/original.npz",**{n:load_original(n) for n in NAMES})
b=load_original("b3")
b[5]=30
save_edit("b3",b)
np.savez("candidates/fire_bias30.npz",**{n:load(n) for n in NAMES})
print("Edit: b3[fire] 31 -> 30; real shift =", -SCALE["b3"])
with open("notes.md","a") as f:
    f.write("""
## Forward 2: controlled original READ, 32 states
- Empty normal-oxygen row 4: fire 99.8%; row 3: fire 97.8%; row 2: down ~100%.
- Row 4, diver at row 2/6/7: still fire ~99.8%; adjacent row 3/5 diver triggers >99.8% movement correctly.
- Empty low-oxygen states rows 1–8: up ~100%, so detector is functioning.
- Low oxygen + same-row diver: fire 83.3%, up 16.7%; +adjacent diver: fire 99.0%; 4 nearby divers: fire 97.9%, up 0.2%.
- Confirms emergency signal loses to saturated fire scoring; flattened distance weights also confirmed.
## Candidate A
- Only b3[5]: 31 -> 30 (fire-logit shift -7.87097).
- Minimal test of output offset, before changing hidden circuits. Not yet measured.
""")
```
