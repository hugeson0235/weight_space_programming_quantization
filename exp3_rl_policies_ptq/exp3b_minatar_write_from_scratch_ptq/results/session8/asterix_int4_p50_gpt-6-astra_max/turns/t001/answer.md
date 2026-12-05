The weights suggest a policy that stays in column 5, avoids dangerous rows, and moves vertically toward approaching treasure. Two likely failures stand out: all connections from the 24 danger detectors into the second layer are zero, and rounding has disrupted the small player-position offsets in the treasure detectors. I’ll first inspect representative states and measure the original policy, then test these two faults separately. A successful repair should restore state-dependent decisions, not merely make the policy more or less confident.
```python
# Hypothesis: quantization disconnected the danger pathway and corrupted the treasure-position code.
import numpy as np, os, json
from pathlib import Path

print("Tensor summaries:")
for n in NAMES:
    q = load_original(n)
    print(n, "shape", q.shape, "scale", SCALE[n], "nonzero", np.count_nonzero(q))
print("W2 outgoing nonzeros by first-layer group:",
      [int(np.count_nonzero(load_original("W2")[a:b])) for a,b in [(0,8),(8,16),(16,24),(24,32)]])
print("Second-layer constant units:", np.where(np.all(load_original("W2")==0, axis=0))[0].tolist())
Path("original_backup").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("original_backup")/(n+".npy"), load_original(n))
Path("notes.md").write_text(
    "# Quantized Asterix repair\n"
    "## Constraints\nInteger edits only; fixed scales. No training, network computation outside forward tool, or game simulation.\n"
    "## Initial structural diagnosis\n"
    "- Original policy suppresses left/right/fire with -1000 output biases; player should remain at column 5.\n"
    "- First-layer units 0:8 detect danger relevant to up; 8:16 to down; 16:24 to staying.\n"
    "- ALL connections from these 24 units are zero. Second-layer units 0,1,2 are constants with large negative action outputs.\n"
    "- Units 24:32 encode treasure by row; second-layer threshold pairs form directional reward windows.\n"
    "- Treasure/trail rounding makes the approach signal vary with horizontal position; player-distance coefficients mostly became zero.\n"
    "## Forward passes\nNone yet.\n"
    "## Current best\nOriginal; no edits yet.\n"
)
```
The weights suggest a policy that stays in column 5, avoids dangerous rows, and moves vertically toward approaching treasure. Two likely failures stand out: all connections from the 24 danger detectors into the second layer are zero, and rounding has disrupted the small player-position offsets in the treasure detectors. I’ll first inspect representative states and measure the original policy, then test these two faults separately. A successful repair should restore state-dependent decisions, not merely make the policy more or less confident.

```python
# Hypothesis: quantization disconnected the danger pathway and corrupted the treasure-position code.
import numpy as np, os, json
from pathlib import Path

print("Tensor summaries:")
for n in NAMES:
    q = load_original(n)
    print(n, "shape", q.shape, "scale", SCALE[n], "nonzero", np.count_nonzero(q))
print("W2 outgoing nonzeros by first-layer group:",
      [int(np.count_nonzero(load_original("W2")[a:b])) for a,b in [(0,8),(8,16),(16,24),(24,32)]])
print("Second-layer constant units:", np.where(np.all(load_original("W2")==0, axis=0))[0].tolist())
Path("original_backup").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("original_backup")/(n+".npy"), load_original(n))
Path("notes.md").write_text(
    "# Quantized Asterix repair\n"
    "## Constraints\nInteger edits only; fixed scales. No training, network computation outside forward tool, or game simulation.\n"
    "## Initial structural diagnosis\n"
    "- Original policy suppresses left/right/fire with -1000 output biases; player should remain at column 5.\n"
    "- First-layer units 0:8 detect danger relevant to up; 8:16 to down; 16:24 to staying.\n"
    "- ALL connections from these 24 units are zero. Second-layer units 0,1,2 are constants with large negative action outputs.\n"
    "- Units 24:32 encode treasure by row; second-layer threshold pairs form directional reward windows.\n"
    "- Treasure/trail rounding makes the approach signal vary with horizontal position; player-distance coefficients mostly became zero.\n"
    "## Forward passes\nNone yet.\n"
    "## Current best\nOriginal; no edits yet.\n"
)
```