Earlier current-row warnings score 36.04 ± 2.12, which does not establish an improvement over the 38.27-point candidate. I won’t promote that change on this evidence. The remaining failures may instead involve moving into an enemy’s row, especially when a sticky action carries the player farther than intended. I’ll examine the final recorded states from both candidates before choosing the next safety edit.

```python
# Hypothesis: terminal traces distinguish late escape failures from unsafe vertical entry or sticky overshoot.
import json, numpy as np
from pathlib import Path

for p in [7,9]:
    tr=json.loads(Path(f"pass_{p}/traces.json").read_text())
    print("\nPASS",p,"network",tr.get("network"))
    for ep in tr["episodes"]:
        print("episode",ep["episode"],"score",ep["score"],"length",ep["length"])
        for s in ep["steps_kept"][-5:]:
            grid=s["grid"]
            print(" t",s["t"],"a",s["action"],"p(n,u,d)",
                  np.round(np.asarray(s["probs"])[[0,2,4]],3).tolist(),
                  "r",s["reward"],"terminal",s["terminal"],
                  "grid",grid)
        print()
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes8–9: early_stay not promoted\n"
        "- READ confirms earlier escape, passed enemies ignored, treasure behavior preserved.\n"
        "- Paired PLAY128:36.04±2.12 vs .27±.05; gain35.77±2.13; length681.\n"
        "- No established improvement over best_38 (38.27±2.30). Current established best remains best_38.\n"
    )
```
