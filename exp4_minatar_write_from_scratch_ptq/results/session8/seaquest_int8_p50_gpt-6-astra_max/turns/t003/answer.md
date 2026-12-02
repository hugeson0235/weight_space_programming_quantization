The original network scored 42.21 ± 3.15 in this practice batch, consistent with the stated quantized score. It uses only up, down, and fire, which matches the fixed-column design inferred from the weights. I will inspect the saved traces for terminal causes, oxygen-return behavior, and repeated vertical movements, then use those observations to choose controlled inputs. This separates faults we can attribute to the network from episode-to-episode score variation.
```python
# Hypothesis: trace-level vertical choices will reveal which matched action circuits are miscalibrated.
import json
from pathlib import Path
import numpy as np

print(Path("pass_1/README.txt").read_text()[:6500])
for filename in ["episodes.json", "traces.json"]:
    obj = json.loads(Path("pass_1", filename).read_text())
    print(filename, "type", type(obj).__name__)
    if isinstance(obj, dict):
        print("top keys:", list(obj)[:20])
        for k,v in list(obj.items())[:3]:
            print(" ", k, type(v).__name__, len(v) if hasattr(v,"__len__") else "")
            if isinstance(v, list) and v:
                a=v[0]
                print(" first entry:", str(a)[:2400])
            elif isinstance(v, dict):
                print(" nested keys:", list(v)[:20])
    elif isinstance(obj,list):
        print("entries:",len(obj))
        if obj: print("first entry:", str(obj[0])[:4500])

with Path("notes.md").open("a") as f:
    f.write("\n## Pass 1 — original gameplay\n"
            "- 128 episodes: mean 42.21, SE 3.15; median 36.5; mean length 1334.\n"
            "- Actions: up 10.3%, down 10.6%, fire 79.1%; no horizontal movement.\n"
            "- Forward passes used: 1/50. No edits yet.\n")
```
