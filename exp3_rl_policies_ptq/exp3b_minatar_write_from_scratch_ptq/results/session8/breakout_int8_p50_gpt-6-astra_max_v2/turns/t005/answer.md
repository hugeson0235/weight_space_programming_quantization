The baseline scored 0.47 ± 0.09 and chose no-op on every step, confirming the predicted failure. I’ll restore only the four missing position-comparison features first, leaving their downstream gains unchanged as a causal test. The new integers encode paddle position relative to a wall-reflected landing interval; for upward flight, they anticipate the nearest possible brick collision. I expect the old, very large downstream gains to mishandle these now-strong signals, which would show why restoring input connections alone is insufficient.

```python
# Hypothesis: restoring the four missing position features exposes a second, gain-matching problem in W2.
import numpy as np, json, pathlib

d = json.loads(pathlib.Path("pass_1/read.json").read_text())["original"]
print("Original h1 units 0:6:", np.round(np.asarray(d["h1"])[:, :6], 5).tolist())
print("Original h2 units 0:8:", np.unique(np.asarray(d["h2"])[:, :8], axis=0).tolist())
print("Baseline files:", [p.name for p in pathlib.Path("pass_2").iterdir()])
tr = json.loads(pathlib.Path("pass_2/traces.json").read_text())
print("Trace structure:", type(tr).__name__, list(tr)[:5] if isinstance(tr, dict) else "list")
print("Trace prefix:", str(tr)[:1100])

helper = '''
import numpy as np
from pathlib import Path
def folded_column(z):
    # Closed-form horizontal wall geometry, not a game simulation.
    u = z % 20
    return u if u < 10 else 19-u

def comparison_weights(original_w1, upward="nearest_brick", interval=True):
    w = original_w1.copy()
    for j, direction in enumerate((1,-1,1,-1)):
        w[:,j] = 0
        for c in range(10):
            w[(9*10+c)*6, j] = -2*c
        for r in range(10):
            for c in range(10):
                if j < 2:
                    n = max(0, 8-r)
                    a = folded_column(c + direction*n)
                    b = folded_column(c + direction*(n+1))
                elif upward == "center":
                    a,b = 4,5
                else:
                    if r >= 4:
                        n = r+1
                    elif r >= 2:
                        n = 9-r
                    else:
                        n = r+9
                    a = folded_column(c + direction*n)
                    b = folded_column(c + direction*(n+1))
                w[(r*10+c)*6+3,j] = a+b if interval else 2*a
    return w

def comparator_gains(original_w2, gain=5, gate=24):
    w = original_w2.copy()
    for k in range(4):
        w[k,2*k],w[k,2*k+1] = -gain,gain
    w[4,:8] = gate*np.array([1,1,-1,-1,1,1,-1,-1])
    w[5,:8] = gate*np.array([1,1,1,1,-1,-1,-1,-1])
    return w
'''
pathlib.Path("repair_helpers.py").write_text(helper)
exec(helper)
save_edit("W1", comparison_weights(load_original("W1")))
pathlib.Path("checkpoints").mkdir(exist_ok=True)
np.savez("checkpoints/position_only.npz", **{name: load(name) for name in NAMES})
print("W1 changed entries:", int(np.count_nonzero(load("W1") != load_original("W1"))))
with open("notes.md","a") as f:
    f.write(
        "\nPass 2 baseline: 32 episodes, mean 0.47 SE 0.09, all no-op, mean length 11.\n"
        "Pass 1 hidden activations confirm h1[0:4]=0 and h2[0:8]=-1.\n"
        "First causal edit: restore W1 columns 0-3 only. Paddle weights -2*column; ball weights sum of two possible landing columns.\n"
        "Descending landing columns use closed-form reflection at the row-8 and row-9 positions. Upward features anticipate the nearest possible brick row, or the top wall below row 2.\n"
        "All direction detectors and all other tensors unchanged. Saved checkpoints/position_only.npz.\n"
        "Plan: test original W2 gain, then comparator strengths 4, 5, 6 with direction gates 24. No network or game execution in Python.\n"
    )
```
