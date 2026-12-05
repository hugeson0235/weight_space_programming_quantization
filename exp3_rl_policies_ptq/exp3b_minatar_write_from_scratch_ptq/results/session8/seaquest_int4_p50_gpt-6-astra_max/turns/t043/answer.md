The oxygen veto behaved as intended during ordinary pursuit, but failed the emergency control: with danger above and beside the submarine, it assigned 56% probability to moving upward into the danger. Healthy-oxygen escape was still reliable, so the new veto caused the regression; I won’t keep it. I’ll return to the supported checkpoint and examine the late evasions instead. The danger weights give enemies at column 7 only a small residual after reward-channel cancellation, which may explain why the policy waits until they reach column 6.
```python
# Hypothesis: danger/reward cancellation makes right-side enemies look safe until avoidance is too late.
import numpy as np, json
from pathlib import Path

base = np.load("checkpoints/best_5.npz")
for n in NAMES:
    save_edit(n, base[n])

d = json.load(open("pass_22/traces.json"))
ep0 = d["episodes"][0]
print("Episode fields:", list(ep0))
steps = ep0.get("steps", ep0.get("trace", []))
print("Step fields:", list(steps[0]) if steps else "no steps key")
for ep in d["episodes"]:
    steps = ep.get("steps", ep.get("trace", []))
    print("Episode", {k:v for k,v in ep.items() if k not in ["steps","trace"]})
    for s in steps[-5:]:
        cells = s.get("cells", {})
        if not cells:
            state = s.get("state", s.get("x", s.get("grid")))
            print(" state representation:", type(state).__name__, "step keys:",list(s))
            break
        r = cells["player"][0][0]
        danger = cells.get("danger", [])
        reward = cells.get("reward", [])
        print(" t", s.get("t",s.get("step")), "row",r,
              "nearby D", [p for p in danger if abs(p[0]-r)<=2],
              "nearby R", [p for p in reward if abs(p[0]-r)<=2],
              "a",s.get("action"),"terminal",s.get("terminal"))
print("Danger c7 channel weights, rows1:8:",
      [(int(load("W1")[inp(r,7,1),15+r]),int(load("W1")[inp(r,7,2),15+r])) for r in range(1,9)])
with open("notes.md","a") as f:
    f.write("\n## Pass23: oxygen1 causal rejection\nHealthy pursuit unchanged (.583 down), blocked urgent pursuit suppressed. However urgent current threat + hazard above chooses unsafe up .560 versus safe down .439; healthy control down1. Rejected before episode evaluation; restored best_5.\nNext hypothesis: right-side fish/sub danger is detected too late because c7 danger4 + reward(-3) leaves only1 grid unit.\n")
```
