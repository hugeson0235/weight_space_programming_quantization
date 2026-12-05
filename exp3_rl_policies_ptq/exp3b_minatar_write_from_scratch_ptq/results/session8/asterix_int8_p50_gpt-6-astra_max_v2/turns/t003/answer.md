The baseline scored 50.31 ± 2.01, consistent with the reported degradation, and it never left column 5. That supports analyzing this as a vertical controller rather than trying to repair horizontal movement. I will inspect the recorded traces for treasure approaches and danger-related decisions, then construct controlled probes that separate the two suspected faults. Repeated directional asymmetries or excessive danger penalties would provide stronger evidence than the aggregate score alone.
```python
# Hypothesis: baseline traces can distinguish treasure-direction errors from excessive danger-pool sensitivity.
import os, json
import numpy as np

print(open("pass_1/README.txt").read())
for fn in ("episodes.json", "traces.json"):
    obj = json.load(open("pass_1/" + fn))
    print("\n", fn, "type", type(obj).__name__)
    if isinstance(obj, dict):
        print("keys", list(obj.keys()))
        for k, v in list(obj.items())[:2]:
            print("sample", k, str(v)[:1800])
    elif isinstance(obj, list):
        print("length", len(obj))
        print("first sample", str(obj[0])[:4500])
with open("notes.md", "a") as f:
    f.write("\n## Pass 1: baseline PLAY, 256 episodes\n"
            "Original mean 50.31, SE 2.01, median 53, mean length 833.\n"
            "Actions: no-op 59.1%, up 20.3%, down 20.6%; horizontal/fire 0%.\n"
            "Forward passes used: 1 / 50.\n")
```
