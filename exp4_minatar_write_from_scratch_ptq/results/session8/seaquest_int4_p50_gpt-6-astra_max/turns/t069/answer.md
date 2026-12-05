The stronger unmasking edit scored 35.16, with a paired gain of 33.01 ± 1.91 over the original. That is well supported against the original, but its small lead over the 34.51 checkpoint is not statistically decisive. I’ll also measure the weaker paired edit, which retains more peripheral bullet warning. Comparing both strengths will help choose the safer basis for the final repair.
```python
# Hypothesis: unmask1 may retain useful early bullet warning that unmask2 sacrifices.
import numpy as np, json
np.savez("checkpoints/best_6.npz", **{n:load(n) for n in NAMES})
q=np.load("checkpoints/unmask1.npz")
for n in NAMES:
    save_edit(n,q[n])
tr=json.load(open("pass_39/traces.json"))
for ep in tr["episodes"]:
    s=ep["steps_kept"][-1]
    rows=[r for r,row in enumerate(s["grid"]) if "P" in row]
    print("unmask2 episode",ep["episode"],"score",ep["score"],"length",ep["length"],
          "last row",rows,"oxygen>=20?", "G" in s["grid"][9].split("|")[0],
          "last pUDF",[s["probs"][a] for a in [2,4,5]])
with open("notes.md","a") as f:
    f.write("\n## Pass38/39: unmask2 supported alternative\nCausal: masked immediate threats blocked, close bullets escaped; fish/sub responses preserved. Three-diver two-step hazard still attracts down.810. Paired128:35.16(SE1.88), original2.15, gain33.01(SE1.91), median39,max84,length2092. Saved best_6=unmask2; lead over best5 is NOT statistically clear. Now measure weaker unmask1 (already passed causal read37).\n")
print("Loaded unmask1 for paired strength comparison.")
```
