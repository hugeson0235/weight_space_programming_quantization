Strength 4 produced no-op on all eight probes, exactly as predicted for an underpowered comparison signal. I’ll now test strength 6 while leaving the restored features and direction gates fixed. This should permit needed moves but also cause unnecessary movement between the two adjacent paddle positions that can both catch the ball. That contrast will test whether an intermediate strength can restore both movement and a safe stopping interval.

```python
# Hypothesis: comparison strength 6 is strong enough to move but erases the two-cell safe stopping interval.
import numpy as np, pathlib, json
exec(pathlib.Path("repair_helpers.py").read_text())
d = json.loads(pathlib.Path("pass_4/read.json").read_text())["edited"]
print("Strength 4: largest h2 movement activation:", float(np.max(np.asarray(d["h2"])[:, :8])))
save_edit("W2", comparator_gains(load_original("W2"), gain=6, gate=24))
with open("notes.md","a") as f:
    f.write("\nPass 4: strength 4, eight probes, all no-op as predicted. Now testing strength 6 with the same features and gates.\n")
print("Applied comparator strength 6; direction gates remain 24.")
```
