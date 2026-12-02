The controlled inputs confirm the boundary failure: with an enemy directly above at column 5 and another still two columns away in the current row, the network chooses the immediately fatal move with probability 0.548; the mirrored top-edge case is worse at 0.789. Ordinary one-threat cases are handled correctly, so this is a threat-ranking problem rather than a missing enemy detector. I’ll first reduce only the two boundary player-to-stay-detector weights, from 37 to 31, leaving all other circuits untouched. If the diagnosis is right, this should increase safe waiting in the trapped probes while retaining the tendency to leave an empty boundary.

```python
# Hypothesis: excess player gain in boundary stay-detectors makes distant threats outrank immediate collisions.
import numpy as np, json
from pathlib import Path

d = json.loads(Path("pass_2/read.json").read_text())
print("Read-file structure:", type(d).__name__,
      list(d.keys()) if isinstance(d,dict) else f"length={len(d)}")
if isinstance(d,dict):
    for k,v in d.items():
        print(k, type(v).__name__,
              list(v.keys())[:10] if isinstance(v,dict) else f"length={len(v)}" if hasattr(v,"__len__") else "")
elif isinstance(d,list) and d:
    print("Item keys:", list(d[0].keys()))
    print("First item compact:", str(d[0])[:900])

q = load_original("W1").copy()
q[inp(1,5,0),16] = 31
q[inp(8,5,0),23] = 31
save_edit("W1",q)
np.savez("boundary31.npz", **{n: load(n) for n in NAMES})
print("Changed W1 entries:", int(np.count_nonzero(q != load_original("W1"))))
print("Boundary player coefficients: original 37 -> trial 31")
with open("notes.md","a") as f:
    f.write("""
## Diagnosis: passes 1–2
Two baseline traces die by moving into occupied adjacent rows at the bottom boundary.
Controlled probes confirm:
- P(8,5), D(7,5) trail(7,6), D(8,7) trail(8,8): original p(up)=0.548, p(stay)=0.157, p(down)=0.294.
- Mirrored top-boundary trap: original p(down)=0.789.
- Single adjacent threat alone: safely stays with p≈1.
- Empty interior: p(down)=0.506, p(up)=0.246, p(stay)=0.248.
- Treasure three rows above at column 2: p(up)=0.837, versus three below p(down)≈1; confirms asymmetry.
## Current trial
Boundary player weights W1[(1,5,player),16] and W1[(8,5,player),23]: 37 -> 31. Only two entries changed; unmeasured.
Passes used: 2/50.
""")
```
