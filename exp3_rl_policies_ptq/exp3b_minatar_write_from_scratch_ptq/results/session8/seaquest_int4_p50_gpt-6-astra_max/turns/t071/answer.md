The weaker unmasking edit scored 32.53; neither strength clearly beats the other given the uncertainty, but the stronger one corrected more of the masking in the probes. I’ll now test it with the calibrated escape repair, which previously improved route selection but did not improve the overall score. The combination may help if unmasking gives that escape mechanism more reliable inputs. I’ll retain it only if the controls hold and the episode results support it.
```python
# Hypothesis: reliable danger inputs and calibrated current-danger escape excitation address complementary collision failures.
import numpy as np, json

escape=np.load("checkpoints/escape_cal1.npz")
unmask=np.load("checkpoints/unmask2.npz")
for n in NAMES:
    save_edit(n,unmask[n] if n=="W1" else escape[n])
np.savez("checkpoints/unmask_escape.npz", **{n:load(n) for n in NAMES})

tr=json.load(open("pass_39/traces.json"))
for ep in tr["episodes"]:
    print("unmask2 episode",ep["episode"],"score",ep["score"],"length",ep["length"])
    for s in ep["steps_kept"][-3:]:
        cell={name:[(r,c) for r,row in enumerate(s["grid"]) for c,v in enumerate(row.split("|")) if ch in v]
              for name,ch in dict(player="P",danger="D",reward="R",gauge="G").items()}
        r=cell["player"][0][0]
        print(" t",s["t"],"row",r,
              "Dnear",[p for p in cell["danger"] if abs(p[0]-r)<=2],
              "div",sorted(set(cell["reward"])-set(cell["danger"])),
              "pUDF",[s["probs"][a] for a in [2,4,5]],"a",s["action"])
with open("notes.md","a") as f:
    f.write("\n## Pass40: unmask1 measured\nPaired128:32.53(SE1.98), original2.53, gain30.00(SE2.04). Not clearly superior to unmask2 35.16 or best5 34.51.\n## Candidate unmask_escape\nCombine W1 from unmask2 with remaining tensors from escape_cal1 (danger bias-3, current-danger movement excitation, moderate pursuit calibration). Motivation: combine independently localized detector masking and saturated escape-choice failures. Pending causal read and paired play.\n")
print("Combined candidate saved; fallback best_6=unmask2.")
```
