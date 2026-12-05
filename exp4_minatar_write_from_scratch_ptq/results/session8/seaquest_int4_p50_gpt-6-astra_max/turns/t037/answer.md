The first strength fixed the large failure: waiting now wins about 99.3% of the time at an unsafe surface, and row-1 entry into danger is effectively suppressed. Clear descent and urgent surfacing still work. Because a residual 0.4% unsafe-down probability can accumulate during repeated waits, I’ll test a second strength. The important safeguard is that it must not strand the submarine at a safe surface.

```python
# Hypothesis: surface-wait strength2 removes accumulated unsafe-descent risk while retaining a clear-path exit.
import numpy as np
from pathlib import Path

exec(Path("repair_helpers.py").read_text())
with np.load("checkpoints/best_4.npz") as z:
    base = {n: z[n].copy() for n in NAMES}
q = with_surface_wait(base, strength=2)
apply_candidate(q)
checkpoint("checkpoints/guard1_surface2.npz")
print("Surface-wait output strength raised 1 -> 2; all other weights fixed.")
with open("notes.md", "a") as f:
    f.write("""
## Pass20: surface-wait1 causal read
Unsafe surface: fire .993, down .004, up .004 (previous down .517).
Row1 immediate/two-step danger: fire ~1. Clear descent and urgent surfacing unchanged.
Deep-row pursuit down .550 (small inactive-branch offset).
Now test surface-wait2 to reduce repeated-wait leak; saved guard1_surface2.npz.
""")
```
