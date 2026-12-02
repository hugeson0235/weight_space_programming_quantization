The weights suggest a structured controller: row detectors feed separate fire, up, and down circuits, with additional diver, danger, and low-oxygen signals. A likely quantization vulnerability is cancellation: large output weights and biases must balance closely, so small rounding errors can materially change action preferences. I will first inspect that structure and collect unedited gameplay traces, rather than change weights based only on the score drop. The diagnosis will focus on whether comparable action circuits have acquired inconsistent thresholds, or whether a specific detector has stopped responding correctly.
```python
# Hypothesis: quantization disrupted cancellation and matched thresholds in the structured action circuits.
import os, json
import numpy as np
from pathlib import Path

Path("snapshots").mkdir(exist_ok=True)
original = {n: load_original(n) for n in NAMES}
np.savez("snapshots/original.npz", **original)
print("Tensors:", {n: {"shape": list(original[n].shape),
                       "scale": float(SCALE[n]),
                       "nonzero": int(np.count_nonzero(original[n]))} for n in NAMES})
print("Working files:", sorted(os.listdir("."))[:30])
w3 = original["W3"] * SCALE["W3"]
b3 = original["b3"] * SCALE["b3"]
print("Output coefficient sums:", np.round(w3.sum(axis=0), 5).tolist())
print("Output biases:", np.round(b3, 5).tolist())
print("Bias minus coefficient sum (static cancellation check):",
      np.round(b3-w3.sum(axis=0), 5).tolist())
print("Second-layer biases:", np.round(original["b2"]*SCALE["b2"], 5).tolist())
print("Second-layer column support:",
      [np.flatnonzero(original["W2"][:,j]).tolist() for j in [0,1,8,9,15,16,17,24,25]])

Path("notes.md").write_text("""# Integer-network repair notes
## Rules and budget
- No sandbox network execution, game simulation, training, gradients, or optimizers.
- Use forward tool for all activations/gameplay. Budget: 50 forward passes; 0 used.
- Only fixed-scale integer edits; no whole-tensor rescaling.
## Initial structural diagnosis
- First layer: row detectors 0–8; diver-minus-bullet row detectors 9–15;
  local danger detectors 16–23; low-oxygen-with-diver detector 24;
  left-side danger detectors 25–31.
- Second layer: fire alternatives 0–7, up 8–15, down 16–23;
  shallow-water/oxygen gates 24–25.
- Output uses large approximately 30/40 coefficients with cancelling biases.
  Hypothesis: rounding disturbs matched action thresholds and output offsets.
- No edits yet. Original saved in snapshots/original.npz.
## Plan
1. Collect original play traces and controlled READ probes.
2. Localize threshold/offset errors using matched situations.
3. Try several analytically motivated correction strengths.
4. Retain only improvements clearly exceeding paired standard error;
   validate a frozen candidate with independent paired batches.
""")
```
