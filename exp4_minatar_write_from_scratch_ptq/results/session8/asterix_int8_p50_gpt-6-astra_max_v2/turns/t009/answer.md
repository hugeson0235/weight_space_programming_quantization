The danger-bias correction failed the paired test: it lost 6.82 points with a standard error of 2.31. I will revert it rather than retain an attractive-looking algebraic correction that makes play worse. Next I will repair the independently demonstrated treasure error by making the reward/trail ladder exactly 42, 84, 126 and matching the eight treasure biases to −126. This preserves the distance signals but should make every approaching treasure produce the same baseline signal, regardless of its horizontal position.
```python
# Hypothesis: exact reward/trail cancellation repairs the demonstrated position-dependent treasure-decoding error.
import numpy as np, json

save_edit("b2", load_original("b2"))
w = load_original("W1")
b = load_original("b1")
for r in range(1, 9):
    j = 23 + r
    for c in range(10):
        for ch in (2, 4):
            ix = inp(r, c, ch)
            q = int(w[ix, j])
            if abs(q) == 85:
                w[ix, j] = 84 if q > 0 else -84
            elif abs(q) == 127:
                w[ix, j] = 126 if q > 0 else -126
    b[j] = -126
save_edit("W1", w)
save_edit("b1", b)
np.savez("snapshots/treasure_exact.npz", **{n: load(n) for n in NAMES})

print("Current edit counts:", {n: int(np.count_nonzero(load(n) != load_original(n))) for n in NAMES})
print("Treasure row4 directional weight sums:")
for direction in (1,-1):
    nets=[]
    for c in range(10):
        back = c-direction
        q = int(w[inp(4,c,2),27])
        if 0 <= back < 10:
            q += int(w[inp(4,back,4),27])
        nets.append(q)
    print(direction, nets)
print("Treasure bias in W1 grid steps:", b[27] * SCALE["b1"] / SCALE["W1"])

d = json.load(open("pass_3/read.json"))
for who in ("original","edited"):
    h=np.array(d[who]["h2"])
    print("Pass3",who,"empty-board hazard h2:",np.round(h[0,:3],6).tolist())

with open("notes.md", "a") as f:
    f.write("\n## Passes 3-4: H39 rejected\n"
            "- READ: ordinary enemy avoidance preserved, but unsafe-up probability in wall-death probes\n"
            "  increased 0.548->0.761 and 0.865->0.944.\n"
            "- Paired PLAY n=128: original 50.90, H39 44.08; difference -6.82 (SE 2.31).\n"
            "- Reverted all three b2 changes. Do not retain H39.\n"
            "\n## Current trial T-exact (unvalidated)\n"
            "- Only treasure reward/trail magnitudes 85->84 and 127->126 in W1[*,24:32].\n"
            "- b1[24:32] -127->-126; 96 W1 entries and 8 biases changed.\n"
            "- Approaching treasure now contributes exactly q42, departing treasure q0.\n"
            "- Snapshot snapshots/treasure_exact.npz.\n"
            "Forward passes used: 4 / 50.\n")
```
