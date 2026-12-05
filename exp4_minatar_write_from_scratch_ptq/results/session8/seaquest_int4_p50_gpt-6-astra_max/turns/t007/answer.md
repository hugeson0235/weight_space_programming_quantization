The probes confirm that moving a diver above, below, or into the current row does not change the original action probabilities. They also expose a second problem: even with a safe destination, the down gate competes poorly with fire, while the oxygen signal only weakly promotes ascent from row 2. I’ll inspect the saved hidden activations and logits to quantify those margins. Then I can reconnect diver information without merely driving already-saturated gates harder.

```python
# Hypothesis: disconnected diver activations and unequal action ceilings jointly prevent purposeful vertical movement.
import json
import numpy as np
from pathlib import Path

d = json.loads(Path("pass_2/read.json").read_text())
print("Read JSON type:", type(d).__name__)
if isinstance(d, dict):
    print("Top keys:", list(d))
    for k, v in d.items():
        print(k, type(v).__name__, "length", len(v) if hasattr(v, "__len__") else "-")
        if isinstance(v, list) and v:
            print("First entry keys:", list(v[0]) if isinstance(v[0], dict) else str(v[0])[:200])
            if isinstance(v[0], dict):
                print("First entry compact:", {kk: (list(vv) if isinstance(vv, dict) else
                      ("list length " + str(len(vv)) if isinstance(vv, list) else vv))
                      for kk, vv in v[0].items()})
elif isinstance(d, list):
    print("First entry keys:", list(d[0]))
    print("First entry compact:", {k: (list(v) if isinstance(v, dict) else
          ("list length " + str(len(v)) if isinstance(v, list) else v))
          for k, v in d[0].items()})

with open("notes.md", "a") as f:
    f.write("""
## Trace diagnosis and pass 2
First four original traces all oxygen deaths at 201-202 steps; divers ignored.
Read 16 controlled inputs:
- Row4 neutral/diver-above/diver-below/diver-current all fire .996, down .004.
- Immediate right danger -> down .999; destination danger suppresses movement.
- Low oxygen + diver: row4 up .728; row2 up .391 (fire .607); row1 up1.
- Low oxygen without diver does not change policy.
- Row8 ignores diver above.
Hypothesis: restore diver-to-direction paths AND correct relative gate operating points/ceilings.
""")
```
