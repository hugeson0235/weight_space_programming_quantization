The next 256 episodes averaged 40.22 ± 1.37 standard error, consistent with the first validation batch’s 39.13. This supports a mean near 40 rather than relying on the higher selection result. Before the final two batches, I will verify that the saved integers still match the frozen checkpoint and record both results in the notes. This audit only reads weights and existing results; it does not evaluate the network or change any parameters.

```python
# Hypothesis: the validation gains belong to the unchanged, frozen 419-integer repair.
import json
from pathlib import Path
import numpy as np

frozen = np.load("checkpoints/best_7.npz", allow_pickle=False)
submission = np.load("submission.npz", allow_pickle=False)
counts = {}
for name in NAMES:
    a = load(name)
    assert np.issubdtype(a.dtype, np.integer)
    assert a.shape == tuple(SHAPES[name])
    assert np.all((a >= -7) & (a <= 7))
    assert np.array_equal(a, frozen[name]), name
    assert np.array_equal(a, submission[name]), name
    counts[name] = int(np.count_nonzero(a != load_original(name)))
print("Frozen checkpoint and submission match current edits.")
print("Changed integers:", counts, "total:", sum(counts.values()))

def compact_schema(obj, depth=0):
    if depth >= 4:
        return type(obj).__name__
    if isinstance(obj, dict):
        return {k: compact_schema(v, depth+1) for k, v in list(obj.items())[:10]}
    if isinstance(obj, list):
        return {"length": len(obj),
                "first": compact_schema(obj[0], depth+1) if obj else None}
    if isinstance(obj, str) and len(obj) > 100:
        return obj[:100] + "..."
    return obj

for k in [47, 48]:
    data = json.loads(Path(f"pass_{k}/episodes.json").read_text())
    print(f"Pass {k} episode schema:", json.dumps(compact_schema(data)))

p = Path("notes.md")
notes = p.read_text()
notes = notes.replace(
    "## Current submission\nOriginal, unchanged.",
    "## Current submission\nFrozen best_7 (unmask_escape), also saved as submission.npz. "
    "419 changed integers; fixed scales and b3 unchanged. Fresh validation in progress."
)
notes += """
## Frozen validation passes 47/48
No parameter changes; current load() tensors, best_7 and submission.npz verified identical.
- Pass47, paired128: original2.75(SE.36), edited39.13(SE1.92);
  paired gain36.38(SE1.85), better125/worse2/equal1, edited length2166.
- Pass48, edited256: mean40.22(SE1.37), median47, max83, length2184.
Results consistently support performance near40. Selection pass42 remains excluded
from the final validation estimate. Next: pass49 edited256, pass50 paired128.
"""
p.write_text(notes)
print("Notes updated; no edits made.")
```