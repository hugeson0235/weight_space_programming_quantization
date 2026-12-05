The late-interval variant recovered a mean of 402.41 ± 19.25, with 59 episodes reaching the limit, so balancing bounce preference and catch margin helps. I will checkpoint it and test a more direct separation of those jobs: use the full safe interval while approaching, then prefer the original catch column only on the final descending row. That final move stays within the legal catch interval and determines the outgoing trajectory without creating an earlier sticky overshoot. Two small detectors will gate this final-step steering, and a constant output contribution will preserve the existing action confidence rather than globally rescaling anything.

```python
# Hypothesis: final-row-only steering preserves brick coverage without sacrificing the safe approach interval.
import numpy as np
from pathlib import Path

Path("best_402").mkdir(exist_ok=True)
for name in NAMES:
    np.save(Path("best_402") / (name + ".npy"), load(name))

q = {name: np.load(f"candidate_down_interval/{name}.npy").copy()
     for name in NAMES}
w1, w2, b2, w3 = q["W1"], q["W2"], q["b2"], q["W3"]

# New h1[8]: current ball column minus paddle column.
# New h1[9]: whether the ball is on row 8.
w1[:, 8:10] = 0
for p in range(10):
    w1[inp(9, p, 0), 8] = 4-p
for r in range(10):
    for c in range(10):
        w1[inp(r, c, 3), 8] = c-4
        w1[inp(r, c, 3), 9] = 1 if r == 8 else -1

# New h2[8:10]: directional steering, enabled only when descending on row 8.
w2[:, 8:10] = 0
w2[8, 8], w2[8, 9] = -2, 2
w2[9, 8:10] = 1
w2[5, 8:10] = 1
b2[8:10] = -7
w3[8, 1] = 7
w3[9, 3] = 7

# Balance the -30 inactive contribution of each added output unit.
# This leaves all pre-existing logits unchanged when steering is inactive.
b2[31] = 1
w3[31, 1] = 7
w3[31, 3] = 7

for name in NAMES:
    save_edit(name, q[name])
Path("candidate_final_steer").mkdir(exist_ok=True)
for name in NAMES:
    np.save(Path("candidate_final_steer") / (name + ".npy"), load(name))
print("Final-row steering changes versus full interval:",
      {name: int(np.count_nonzero(q[name] != np.load(f"candidate_down_interval/{name}.npy")))
       for name in NAMES})
print("Total edited entries versus original:",
      {name: int(np.count_nonzero(q[name] != load_original(name)))
       for name in NAMES})
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Pass 12: early point target, interval from row 6\n"
        "Paired PLAY 128: 402.41 +/-19.25 vs original 0.52; gain "
        "+401.88 +/-19.26. Mean length 6847, 59/128 at cap. "
        "Best measured checkpoint now best_402/.\n"
        "Pass-11 traces confirmed rewardless loops with 2--3 remaining bricks "
        "and repeated bottom trajectories.\n"
        "New causal repair candidate_final_steer/: return to full catch interval "
        "during approach, but steer toward current ball column on final "
        "descending row 8. h1[8] is ball-column minus paddle; h1[9] detects "
        "row 8. h2[8,9] AND error with row8 and descending gates. "
        "New W3 entries add normal-confidence movement only for this safe "
        "final steering. Constant h2[31]=+1 exactly compensates inactive "
        "new output units, preserving original logit baseline.\n"
        "Forward passes used: 12/50.\n"
    )
```
