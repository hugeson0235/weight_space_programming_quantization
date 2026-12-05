The baseline averaged 18.44 points and chose no-op on 95.2% of steps, consistent with collecting mostly incidental treasure while dodging enemies. The first intervention should therefore address pursuit rather than replace the working avoidance logic. I’ll inspect the recorded logits and decoder activations to identify a small, interpretable way to reduce the no-op advantage. A useful repair should restore directional pursuit without making the policy wander when no treasure is present.

```python
# Hypothesis: a coarse output offset masks genuine treasure-direction signals.
from pathlib import Path
import json
import numpy as np

d = json.loads(Path("pass_1/read.json").read_text())
print("Read structure:", type(d).__name__)
if isinstance(d, dict):
    print("Top keys:", list(d.keys()))
    for k,v in d.items():
        print(k, type(v).__name__, len(v) if hasattr(v,"__len__") else "")
    print("Schema sample:", str(d)[:2200])
else:
    print("First record:", str(d[0])[:2200])

print("Play README:", Path("pass_2/README.txt").read_text()[:3500])
e=json.loads(Path("pass_2/episodes.json").read_text())
print("Episode schema:", str(e)[:600])
t=json.loads(Path("pass_2/traces.json").read_text())
print("Trace schema:", str(t)[:1800])

with Path("notes.md").open("a") as f:
    f.write("""
## Pass 1: original controlled READ (20 scenes)
- No treasure: no-op approximately 1.
- Treasure one row up/down: no-op >= 0.997, despite an unobstructed target.
- Same-row incoming enemies: escapes vertically; with one exit blocked it chooses
  the other with probability >= 0.998. Basic safety circuits still work.
- Inputs 0 empty; 1/2 up-near net10/net11; 3/4 down-near;
  5/6 aligned; 7/8 up-far; 9/10 down-far; 11 early same-row danger;
  12/13 imminent same-row danger from left/right; 14/15 adjacent-row danger;
  16/17 imminent danger with up/down blocked; 18/19 empty top/bottom.

## Pass 2: original PLAY, 128 episodes
Mean 18.44, SE 0.88; median 18, max 60; mean length 867.
No-op 95.2%, up/down 2.4% each.
No edits yet. Forward passes used: 2/50.
""")
```
