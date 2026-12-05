All eight probes chose no-op, including states that require opposite paddle movements. I’ll inspect the saved hidden activations to verify that the direction detectors survived while the movement comparators remained inactive. I also want a practice baseline before changing anything, so later gains can be compared against the original on matched episodes. The repair hypothesis remains that the network needs its position-error signals restored, followed by gate coefficients suited to their coarse integer-grid outputs.
```python
# Hypothesis: the recorded activations separate working direction detectors from dead error comparators.
import json
from pathlib import Path
import numpy as np

data = json.loads(Path("pass_1/read.json").read_text())
print("READ container:", type(data).__name__)
if isinstance(data, dict):
    print("Top-level keys:", list(data))
    for k, v in data.items():
        if isinstance(v, list):
            print(k, "length", len(v), "first element keys",
                  list(v[0]) if v and isinstance(v[0], dict) else type(v[0]).__name__ if v else "empty")
        elif isinstance(v, dict):
            print(k, "keys:", list(v)[:12])
else:
    print("First entry keys:", list(data[0]) if data else [])

def show_records(obj):
    if isinstance(obj, dict):
        if "h1" in obj and "h2" in obj:
            print("h1[:6]", np.round(np.asarray(obj["h1"])[:6], 5).tolist(),
                  "h2[:8]", np.round(np.asarray(obj["h2"])[:8], 5).tolist(),
                  "logits", np.round(obj.get("logits", []), 3).tolist())
        else:
            for v in obj.values():
                show_records(v)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, (dict, list)):
                show_records(v)
show_records(data)
with Path("notes.md").open("a") as f:
    f.write("\n## Forward pass 1: original READ\n"
            "Eight contrasting direction/boundary probes all chose no-op with probability "
            "reported as 1.000. Hidden activations inspected from pass_1/read.json.\n")
```
