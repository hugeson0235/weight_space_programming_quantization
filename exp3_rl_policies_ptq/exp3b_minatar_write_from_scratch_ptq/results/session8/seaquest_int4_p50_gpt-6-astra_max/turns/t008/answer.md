The repair needs two parts: restore a directional diver signal and put the movement gates in a range where that signal can affect the choice. I’ll reconnect each row’s up/down gate to divers in the corresponding direction, with an opposing current-row signal so the submarine waits to collect a diver. I’ll also lower the ordinary down gates’ row drive by one integer step and use one spare second-layer unit for small, action-specific logit offsets; the fixed output-bias grid is too coarse for those offsets. The prediction is specific: neutral states should still favor fire, a safe diver above or below should favor movement toward it, and danger in the destination row should block that movement.

```python
# Hypothesis: restoring directional diver contrasts plus correcting vertical-gate margins restores collection without indiscriminate motion.
import json
import numpy as np
from pathlib import Path

d = json.loads(Path("pass_2/read.json").read_text())["original"]
print("Saved original result keys:", list(d))
for key in ("logits", "h1", "h2"):
    if key in d:
        a = np.asarray(d[key])
        print(key, "shape", a.shape)
        if key == "logits":
            for i in (0, 1, 2, 5, 8, 11):
                print(" probe", i, "U/D/F", a[i, [2,4,5]].round(4).tolist())
        elif key == "h1":
            print("Diver-above detector (unit10), neutral/above:",
                  a[[0,1], 10].round(6).tolist())
        elif key == "h2":
            print("Neutral row4 gates fire3/up10/down20:",
                  a[0, [3,10,20]].round(6).tolist())

Path("checkpoints").mkdir(exist_ok=True)
script = '''
import numpy as np

def diver_candidate(strength=1, calibration=True, reconnect=True):
    q = {n: load_original(n).copy() for n in NAMES}
    if calibration:
        # Reduce ordinary down gates' baseline activation, leaving the surface-exit gate intact.
        for row in range(1, 8):
            q["W2"][row, 16 + row] = 6
        # A spare constant unit gives offsets finer than the b3 grid.
        q["b2"][26] = 1
        q["W3"][26, 2] = 1
        q["W3"][26, 4] = 2
    if reconnect:
        for row in range(2, 9):
            directions = []
            if row >= 3:
                directions.append((row + 6, list(range(2, row))))
            if row <= 7:
                directions.append((row + 16, list(range(row + 1, 9))))
            for gate, target_rows in directions:
                for target in target_rows:
                    q["W2"][target + 7, gate] = strength
                q["W2"][row + 7, gate] = -strength
                # Underwater row0/row1 are inactive for these gates:
                # cancel the absent-diver baseline without changing target selectivity.
                comp = strength * (len(target_rows) - 1)
                q["W2"][0, gate] = -min(7, comp)
                q["W2"][1, gate] -= max(0, comp - 7)
    for n, a in q.items():
        assert a.shape == load_original(n).shape
        assert np.all((a >= -7) & (a <= 7))
    return q

def apply_candidate(q):
    for n in NAMES:
        if not np.array_equal(load(n), q[n]):
            save_edit(n, q[n])

def checkpoint(path):
    np.savez(path, **{n: load(n) for n in NAMES})
'''
Path("repair_helpers.py").write_text(script)
exec(script)
candidate = diver_candidate(strength=1)
apply_candidate(candidate)
checkpoint("checkpoints/diver1.npz")
print("Changed entries:", {n: int(np.count_nonzero(candidate[n] != load_original(n)))
                           for n in NAMES})

with open("notes.md", "a") as f:
    f.write("""
## Candidate D1 (saved checkpoints/diver1.npz)
Direct integer restoration:
- W2 diver features -> directional row gates: +1 toward target rows, -1 for current-row diver.
- Baseline cancellation through inactive surface-row detector(s), so absent divers do not spuriously drive motion.
- Ordinary down row weights 7 -> 6 (7 entries), leaving surface-exit gate unchanged.
- Spare H2 unit26: b2=1; W3 up=1/down=2 for fine action-specific offsets.
No whole-tensor rescaling. Next: causal read probes, then paired play.
""")
```
