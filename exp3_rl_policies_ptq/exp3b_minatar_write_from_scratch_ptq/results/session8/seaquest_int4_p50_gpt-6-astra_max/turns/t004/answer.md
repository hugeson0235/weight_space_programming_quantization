The baseline mostly fires: 96.7% of actions, with a mean score of 2.30. That fits the disconnected-feature hypothesis, but the long mean episode length means I should check for another failure, such as getting stranded at the surface. I’ll inspect the saved traces and terminal states before changing weights. A useful repair should restore purposeful movement, not merely reduce firing indiscriminately.

```python
# Hypothesis: traces will distinguish ignored divers from surface or oxygen-control failures.
import json
from pathlib import Path

print(Path("pass_1/README.txt").read_text()[:7000])
for filename in ("episodes.json", "traces.json"):
    data = json.loads(Path("pass_1", filename).read_text())
    print("\n", filename, "type", type(data).__name__)
    if isinstance(data, dict):
        print("top keys:", list(data)[:20])
        for key, val in list(data.items())[:2]:
            print(" ", key, type(val).__name__, "length", len(val) if hasattr(val, "__len__") else "-")
            if isinstance(val, list) and val:
                entry = val[0]
                print(" first entry keys:", list(entry) if isinstance(entry, dict) else str(entry)[:250])
                if isinstance(entry, dict):
                    for k, v in entry.items():
                        print("  ", k, type(v).__name__,
                              str(v)[:500] if not isinstance(v, list) else "list length " + str(len(v)))
    elif isinstance(data, list) and data:
        print("length:", len(data), "first entry:", str(data[0])[:1800])

with open("notes.md", "a") as f:
    f.write("\n## Pass 1: original, 128 episodes\nMean 2.30, SE 0.32, median 1, max23; mean length459; fire96.7%, up1.3%, down2.0%. No horizontal actions.\n")
```
