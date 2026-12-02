The baseline scored 49.56 ± 2.65, consistent with the supplied quantized score, and it used only stay, up, and down as the weights predict. Its broad score range means small apparent gains will need paired comparisons rather than separate averages. I’ll inspect the trace format and look for missed treasure, unsafe vertical moves, and boundary behavior. Those observations will determine which controlled inputs are worth testing.

```python
# Hypothesis: baseline failures can be localized to treasure pursuit, danger avoidance, or boundary handling from saved traces.
import json, numpy as np
from pathlib import Path

print(Path("pass_1/README.txt").read_text()[:7000])
for name in ["episodes", "traces"]:
    data = json.loads(Path(f"pass_1/{name}.json").read_text())
    print("\n", name, "type:", type(data).__name__)
    if isinstance(data, dict):
        print("keys:", list(data.keys()))
        for k, v in data.items():
            print(" ", k, type(v).__name__, "length", len(v) if hasattr(v, "__len__") else "-")
            if isinstance(v, list) and v:
                first = v[0]
                print(" first item's keys/value:",
                      list(first.keys()) if isinstance(first, dict) else str(first)[:500])
            elif isinstance(v, dict):
                print(" nested keys:", list(v.keys())[:20])
    elif isinstance(data, list):
        print("length", len(data))
        print("first:", str(data[0])[:4500] if data else "empty")
with open("notes.md", "a") as f:
    f.write("\n## Baseline: pass 1\n128 original episodes: mean 49.56, SE 2.65, median 53, range 0–148; mean length 829. Stay 59.2%, up 20.3%, down 20.6%; horizontal/fire unused. Passes used 1/50.\n")
```
