Earlier warning did not improve episode performance: it scored 26.68, below the supported checkpoint’s 34.51, so I’ll revert it. The probes exposed another problem: when immediate danger blocks one direction and the two-step guard blocks the other, both movement gates nearly saturate shut, leaving little preference for the safer escape. I’ll test a current-row danger input that raises both movement gates during an emergency. The existing destination veto should remain stronger, allowing a safe first move without encouraging movement into immediate danger.
```python
# Hypothesis: current-row danger should reopen emergency movement gates without overriding immediate-destination vetoes.
import numpy as np, json
from pathlib import Path

def cells_from_grid(grid):
    return {name: [(r,c) for r,row in enumerate(grid) for c,v in enumerate(row.split("|")) if ch in v]
            for name,ch in dict(player="P",danger="D",reward="R",gauge="G").items()}

tr = json.load(open("pass_25/traces.json"))
for ep in tr["episodes"]:
    print("right_warning1 episode",ep["episode"],"score",ep["score"],"length",ep["length"])
    for s in ep["steps_kept"][-3:]:
        cell = cells_from_grid(s["grid"]); r=cell["player"][0][0]
        print(" t",s["t"],"row",r,"D",[p for p in cell["danger"] if abs(p[0]-r)<=2],
              "div",sorted(set(cell["reward"])-set(cell["danger"])),
              "G",[c for rr,c in cell["gauge"]],"pUDF",[s["probs"][a] for a in [2,4,5]],"a",s["action"])
base=np.load("checkpoints/best_5.npz")
for n in NAMES:
    save_edit(n,base[n])
w=load("W2")
for r in range(2,9):
    gate = r+6
    w[15+r,gate] += 1
    w[0,gate] -= 1
for r in range(1,8):
    gate = 16+r
    w[15+r,gate] += 1
    w[0,gate] -= 1
assert np.max(np.abs(w))<=QMAX
save_edit("W2",w)
np.savez("checkpoints/escape1.npz", **{n:load(n) for n in NAMES})
print("escape1 adds current-danger excitation and inactive-row baseline cancellation to 14 movement gates.")
print("Changes from best5", {n:int(np.count_nonzero(load(n)!=base[n])) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Pass24/25: right_warning1 rejected\nCausal read: c7 enemy triggers escape and blocks destination entry, left firing retained. Masking by diver c3 persists. Paired128: edited26.68(SE1.82), original2.43, gain24.25(SE1.93). Below best5 34.51; reverted.\n## Candidate escape1\nFrom best_5, W2 adds +1 current-row danger to up gates for rows2:8 and down gates for rows1:7, with -1 inactive row0 baseline. Intended to distinguish immediate-danger veto from weaker two-step veto during emergency escape, instead of both saturating shut.\n")
```
