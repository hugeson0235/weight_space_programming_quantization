The probes show that the main detectors still work: divers attract the policy, nearby bullets trigger vertical escape, and low oxygen with a diver triggers ascent. The conspicuous defect is row-dependent action calibration: on otherwise empty rows 3–7, fire probability varies from 51.0% to 79.8%, with uneven up/down preferences. That is consistent with rounded small connections and biases upsetting matched action circuits. I will inspect the recorded hidden activations to identify those threshold differences before choosing a localized correction.
```python
# Hypothesis: rounded fan-in sums leave row-specific offsets in second-layer action units.
import json
from pathlib import Path
import numpy as np
obj=json.loads(Path("pass_2/read.json").read_text())
print("Read schema:",type(obj).__name__)
if isinstance(obj,dict):
    print("keys:",list(obj))
    for k,v in obj.items():
        print(k, type(v).__name__,len(v) if hasattr(v,"__len__") else "")
        if isinstance(v,list) and v: print(" first entry:",str(v[0])[:2200])
        elif isinstance(v,dict): print(" nested keys:",list(v)[:20])
elif isinstance(obj,list):
    print("first entry:",str(obj[0])[:3200])

# Correct label order to match the actual submitted bullet probes.
labels=json.loads(Path("probe_labels_2.json").read_text())
labels[24:31]=[f"bullet_r4_c{c}" for c in [2,3,4,5,7,8,6]]
Path("probe_labels_2.json").write_text(json.dumps(labels))
with Path("notes.md").open("a") as f:
    f.write("\n## Pass 2 — 37 controlled original probes\n"
            "- Row/diver/danger/oxygen detectors respond correctly in isolated probes.\n"
            "- Empty rows 3–7: fire probabilities 0.510, 0.798, 0.779, 0.591, 0.644.\n"
            "- Up/down asymmetry also varies by row without environmental cause.\n"
            "- Hypothesis narrowed to matched action-unit threshold calibration.\n"
            "- Forward passes used: 2/50.\n")
```
