The weights reveal a structured controller: it stays in column 5, uses three groups of danger detectors to penalize up, down, and staying still, and uses the remaining units to pursue treasure. Two possible quantization failures stand out: the danger-pooling weights and biases no longer balance as intended, and the treasure/trail weights no longer cancel consistently across positions. I will first audit those relationships without running the network in the sandbox. Then I will use forward-pass probes to check whether these numerical discrepancies actually distort decisions before changing them.
```python
# Hypothesis: quantization disrupted the danger-pooling offsets and treasure/trail cancellation relationships.
import os, json
import numpy as np

print("Working files:", sorted(os.listdir(".")))
print("Tensor audit:")
for name in NAMES:
    a = load_original(name)
    print(name, "shape", a.shape, "nonzero", int(np.count_nonzero(a)),
          "range", (int(a.min()), int(a.max())), "scale", SCALE[name])

w1 = load_original("W1")
w2 = load_original("W2")
b1 = load_original("b1")
b2 = load_original("b2")
print("\nDanger-pool weight/bias relationships:")
for j in range(3):
    inds = np.flatnonzero(w2[:, j])
    print("unit", j, "sources", inds.tolist(),
          "incoming real-weight sum", round(float(w2[:, j].sum() * SCALE["W2"]), 6),
          "real bias", round(float(b2[j] * SCALE["b2"]), 6),
          "bias-minus-weight-sum", round(float(b2[j] * SCALE["b2"] -
                                                w2[:, j].sum() * SCALE["W2"]), 6))

print("\nTreasure directional net integer weights, representative row 4:")
r, j = 4, 27
for direction in (1, -1):
    entries = []
    for c in range(10):
        back = c - direction
        net = int(w1[inp(r, c, 2), j])
        if 0 <= back < 10:
            net += int(w1[inp(r, back, 4), j])
        entries.append(net)
    print("direction", direction, "net gold+trail q", entries)
print("Scale ratio W1/b1:", SCALE["W1"] / SCALE["b1"])
print("Candidate exact-cancellation ladder: 42,84,126; treasure bias q=-126.")
print("Danger-pool candidate bias offsets:")
for q in (38, 39, 40, 41):
    print("b2 q", q, "bias-minus-weight-sum",
          round(q * SCALE["b2"] - 40 * SCALE["W2"], 6))

os.makedirs("snapshots", exist_ok=True)
np.savez("snapshots/original.npz", **{n: load_original(n) for n in NAMES})
with open("notes.md", "w") as f:
    f.write("""# Quantized Asterix repair
## Budget
Forward passes used: 0 / 50. No edits saved.

## Static diagnosis
- Policy suppresses left, right, and fire with b3=-1000; player remains in column 5.
- h1[0:8], h1[8:16], h1[16:24] are rowwise danger detectors for up, down, and no-op.
- h2[0:3] pool these groups; q=5 gives real weight 0.944882.
  Their bias-minus-sum is -0.585827, rather than the apparent designed -1.
- h1[24:32] combine treasure direction and signed player-row distance.
  Incoming treasure/trail net weights vary between q=42 and q=43,
  whereas b1=-127 corresponds to -42 1/3 W1 grid steps.
- Proposed relational repair: gold ladder 42/84/126, matched negative trails,
  treasure b1=-126. This should remove position-dependent offsets without
  changing the player-distance weights.
- Need READ evidence and paired PLAY ablations before retaining any edit.

## Planned sequence
1. Baseline practice episodes and controlled READ probes.
2. Isolate danger-pool offset correction at several analytically motivated strengths.
3. Isolate treasure cancellation repair and compare combined effects.
4. Retain only gains clearly larger than paired standard errors; preserve snapshots.
""")
```
