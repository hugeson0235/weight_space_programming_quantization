The new traces show a consistent late-positioning failure: the paddle follows the rising ball to an edge, then a sticky action delays its reversal and it cannot catch the descending ball. For example, one episode ends with the paddle at column 6 while the ball is at column 4 on row 8, despite requesting left throughout the descent. I’ll replace only the two ascent targets with wall-reflected intercepts assuming the earliest possible brick reversal; as the ball passes gaps, the target updates from its observed row. This is a geometric reconstruction of the missing error signals, not a claim to recover their unavailable full-precision values.
```python
# Hypothesis: anticipatory ascent intercepts eliminate the late edge-to-edge chase seen in failure traces.
import numpy as np
from pathlib import Path

w1 = load("W1").copy()
before = w1.copy()
def reflect(z):
    u = int(z) % 20
    return min(u, 19-u)

distances = []
for r in range(10):
    # Earliest possible reversal: brick row 3 from below; then the next
    # brick row when already higher; otherwise the ceiling's held-row bounce.
    distance = r + 1 if r >= 4 else (9 - r if r >= 2 else r + 9)
    distances.append(distance)
    for c in range(10):
        idx = (r*10+c)*6+3
        w1[idx, 2] = reflect(c + distance)
        w1[idx, 3] = reflect(c - distance)
save_edit("W1", w1)
np.savez("candidate_C_anticipatory.npz", **{n: load(n) for n in NAMES})
print("Ascent projection distances by row:", distances)
print("Changed entries versus candidate B:", int(np.count_nonzero(w1 != before)))
print("Changed units:", np.flatnonzero(np.any(w1 != before, axis=0)).tolist())
print("Ascent-right targets at row 6:",
      [int(w1[(6*10+c)*6+3, 2]) for c in range(10)])
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Candidate B failure mechanism\n"
        "Recorded failures show edge-following on ascent followed by late reversal: "
        "pass9 ep3 t10 paddle9, ball(4,9); brick bounce then a sticky delay "
        "leaves paddle6 versus ball(8,4) at terminal t15. Other traces mirror this. "
        "Comparator requests are correct but leave no timing margin.\n"
        "\n## Candidate C: anticipatory ascent errors\n"
        "Only W1 projectile lookups for units 2/3 changed. Aim at a reflected "
        "row-8 intercept assuming earliest possible brick reversal: distance "
        "r+1 for r>=4, 9-r for r=2/3, r+9 for r=0/1. "
        "Descending targets and W2 gain4 unchanged. No brick/game rollout, "
        "just closed-form geometric weight construction. Saved candidate_C_anticipatory.npz.\n"
    )
```
