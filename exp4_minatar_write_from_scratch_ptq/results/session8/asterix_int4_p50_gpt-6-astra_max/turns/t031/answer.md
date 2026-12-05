The offset-and-wait repair reaches 47.34 ± 2.22 points, with longer episodes and much less purposeless movement. Its gain over the original is clear, but I still need to establish which new components are responsible. I’ll save this candidate, inspect its remaining terminal states, and temporarily remove only the waiting preference. If performance drops, that will support the proposed tie-breaking mechanism rather than attributing the whole gain to the detector recoding.

```python
# Hypothesis: the small default-wait preference prevents unsafe ties and unnecessary movement, beyond the graded danger repair itself.
import numpy as np, json
from pathlib import Path

Path("best_47").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("best_47")/(n+".npy"),load(n))
tr=json.loads(Path("pass_18/traces.json").read_text())
for ep in tr["episodes"]:
    print("episode",ep["episode"],"score",ep["score"],"length",ep["length"])
    for s in ep["steps_kept"][-3:]:
        cells={ch:[] for ch in ["P","D","R","T"]}
        for r,row in enumerate(s["grid"]):
            for c,cell in enumerate(row.split("|")):
                for ch in cells:
                    if ch in cell:
                        cells[ch].append([r,c])
        print(" t",s["t"],"a",s["action"],"p(n,u,d)",
              np.round(np.asarray(s["probs"])[[0,2,4]],3).tolist(),"cells",cells)

w3=load("W3").copy()
w3[2,0]=0
save_edit("W3",w3)
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes17–18: offset_relative_wait1\n"
        "- READ: future veto survives intermediate treasure; passed gold ignored; boundary ties wait; urgent escape succeeds.\n"
        "- Upward treasure probability .881–.893; downward near1; same-row wait near1.\n"
        "- Paired PLAY128:47.34±2.22 vs .28±.05; gain47.05±2.21; length853, wait84.1%,up7.9%,down8.0%.\n"
        "- Saved best_47/. Strong gain vs original; incremental gain over43-point candidate is modest relative to uncertainty.\n"
        "\n## Current ablation\n"
        "- Remove only W3[2,no-op]=1 (set0), retaining the offset relative danger circuit.\n"
    )
```
