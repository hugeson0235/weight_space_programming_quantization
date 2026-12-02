The gated repair scored 4.54 versus 0.52 for the original, a paired gain of 4.02 ± 0.32 standard error. That is a clear improvement, but the detector probes explain why it remains unreliable. I will replace the aliased motion codes with integer coordinate differences, using a positive tie bias and two boundary corrections: a repeated right-wall column means leftward motion, and a repeated bottom-row position after a catch means upward motion. I will keep the comparator gain at 2 for this test, so any further improvement can be attributed to the motion repair.

```python
# Hypothesis: removing coordinate aliases and decoding wall/paddle ties restores the correct direction gates.
import numpy as np
from pathlib import Path

Path("best_gated_aliases").mkdir(exist_ok=True)
for name in NAMES:
    np.save(Path("best_gated_aliases") / (name + ".npy"), load(name))

w1 = load("W1").copy()
b1 = load("b1").copy()
for r in range(10):
    for c in range(10):
        w1[inp(r, c, 3), 4] = c-4-int(c == 9)
        w1[inp(r, c, 4), 4] = 4-c
        w1[inp(r, c, 3), 5] = r-4-int(r == 8)
        w1[inp(r, c, 4), 5] = 4-r
b1[4] = 7
b1[5] = 7
save_edit("W1", w1)
save_edit("b1", b1)

Path("candidate_fixed_motion_g2").mkdir(exist_ok=True)
for name in NAMES:
    np.save(Path("candidate_fixed_motion_g2") / (name + ".npy"), load(name))
print("Changed entries relative to original:",
      {name: int(np.count_nonzero(load(name) != load_original(name)))
       for name in NAMES})
print("New horizontal projectile codes:",
      [int(w1[inp(5, c, 3), 4]) for c in range(10)])
print("New horizontal trail codes:",
      [int(w1[inp(5, c, 4), 4]) for c in range(10)])
print("New vertical projectile codes:",
      [int(w1[inp(r, 5, 3), 5]) for r in range(10)])

with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes 4--5: W2 comparator magnitude 2, original motion detectors\n"
        "READ corrected both opposite-direction errors and both central-target "
        "no-ops. Horizontal alias still gives left/right 50/50; upward row alias "
        "still selects downward target.\n"
        "Paired PLAY 128: edited 4.54 +/-0.32 SE vs original 0.52 +/-0.04; "
        "gain +4.02 +/-0.32. Saved as best_gated_aliases/.\n"
        "Now repaired W1 motion units with centered coordinate differences. "
        "b1[4]=7 resolves zero displacement positively; projectile col9 is "
        "offset -1 to decode a right-wall repeat negatively. Projectile row8 "
        "is offset -1 to decode the same-row paddle bounce upward; b1[5]=7 "
        "is retained. All moving adjacent-cell cases remain distinguishable.\n"
        "Comparator gain remains 2 to isolate detector repair. "
        "Candidate saved in candidate_fixed_motion_g2/.\n"
        "Forward passes used: 5/50.\n"
    )
```
