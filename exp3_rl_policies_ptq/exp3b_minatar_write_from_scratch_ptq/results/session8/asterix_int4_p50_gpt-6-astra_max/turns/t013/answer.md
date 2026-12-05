The combined repair reaches 38.27 points, a paired improvement of 37.90 ± 2.29 standard error over the original. Collection is now much better, but episode length barely exceeds the safety-only candidate, suggesting that collision avoidance is the next bottleneck. The current-row detectors react late enough that a sticky repeat of “wait” could still be fatal. I’ll inspect terminal traces and test one extra integer step in the six interior current-row player connections, leaving route blocking and treasure pursuit unchanged.

```python
# Hypothesis: earlier current-row danger warnings reduce sticky-action deaths without disturbing treasure pursuit.
import numpy as np, json
from pathlib import Path

Path("best_38").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("best_38")/(n+".npy"),load(n))

tr=json.loads(Path("pass_7/traces.json").read_text())
print("Trace container:",type(tr).__name__)
if isinstance(tr,dict):
    print("Trace keys:",list(tr.keys()))
    for k,v in tr.items():
        print(k, type(v).__name__, "length",len(v) if hasattr(v,"__len__") else "-")
        if isinstance(v,list) and v:
            e=v[0]
            print("first item keys",list(e.keys()) if isinstance(e,dict) else type(e).__name__)
            if isinstance(e,dict):
                for kk,vv in e.items():
                    if isinstance(vv,list) and vv:
                        print(" ",kk,"length",len(vv),"first keys",
                              list(vv[0].keys()) if isinstance(vv[0],dict) else type(vv[0]).__name__)
elif isinstance(tr,list) and tr:
    print("First trace keys:",list(tr[0].keys()))

w1=load("W1").copy()
for r in range(2,8):
    w1[inp(r,5,0),15+r]=2
save_edit("W1",w1)
Path("early_stay").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("early_stay")/(n+".npy"),load(n))
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes 6–7: treasure recoding confirmed\n"
        "- READ: correct up/down; same-row wait >=.998; consistent at multiple x positions; passed gold ignored; safety overrides gold.\n"
        "- Paired PLAY128: edited38.27±2.30 vs original.37±.06; gain37.90±2.29;126 better,0 worse.\n"
        "- Mean length703; actions wait38.0%,up23.9%,down38.1%.\n"
        "- Established best saved in best_38/ and reward_code_v1/.\n"
        "\n## Current trial early_stay\n"
        "- Increase six interior current-row player coefficients (units17:23) from1 to2 to anticipate sticky waiting.\n"
        "- Everything else identical to best_38. Not evaluated yet.\n"
    )
```
