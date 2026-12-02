Strength 6 made the required directional moves, but it also commanded right from one safe catch position and left from the other. That would cause needless oscillation and make sticky actions more dangerous. I’ll use the intermediate strength 5, which is intended to activate only when the paddle lies outside the catch interval. The upcoming probes should show movement outside, no-op inside, and no firing from unrelated direction branches.

```python
# Hypothesis: comparison strength 5 preserves both directional decisions and the two-cell safe interval.
import numpy as np, pathlib, json
exec(pathlib.Path("repair_helpers.py").read_text())
save_edit("W2", comparator_gains(load_original("W2"), gain=5, gate=24))
np.savez("checkpoints/interval_gain5.npz", **{name: load(name) for name in NAMES})
d = json.loads(pathlib.Path("pass_5/read.json").read_text())["edited"]
print("Strength 6 actions:", np.argmax(np.asarray(d["probs"] if "probs" in d else d["probabilities"]), axis=1).tolist()
      if ("probs" in d or "probabilities" in d) else "see pass_5")
print("Current edited tensors:", [name for name in NAMES if np.any(load(name) != load_original(name))])
with open("notes.md","a") as f:
    f.write(
        "\nPass 5: strength 6 makes correct necessary moves but moves right/left from the two safe positions, destroying the desired stopping interval.\n"
        "Installed intermediate strength 5; checkpoint checkpoints/interval_gain5.npz. W1 columns 0-3 and 24 entries of W2 are the only edits.\n"
        "Still no change to direction detectors, biases, or output layer. Next: confirm safe interval, then paired episodes.\n"
    )
```
