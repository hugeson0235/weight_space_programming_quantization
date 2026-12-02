The stronger offset scored 27.16, confirming that it suppresses too much useful movement. I’ll restore the supported checkpoint rather than keep adjusting general movement probabilities. A more specific concern is the softened diver detector: two divers in one row may drive it much harder than one, undoing the balance with oxygen and danger signals. I’ll inspect the low-oxygen trace and then compare one-diver and two-diver inputs directly.
```python
# Hypothesis: multiple divers in one row overactivate the softened detector and can overwhelm oxygen or safety priorities.
import numpy as np, json

base=np.load("checkpoints/best_5.npz")
for n in NAMES:
    save_edit(n,base[n])
tr=json.load(open("pass_31/traces.json"))
ep=tr["episodes"][1]
print("Low-oxygen termination example: episode",ep["episode"],"score",ep["score"],"length",ep["length"])
for s in ep["steps_kept"][-8:]:
    cell={name:[(r,c) for r,row in enumerate(s["grid"]) for c,v in enumerate(row.split("|")) if ch in v]
          for name,ch in dict(player="P",danger="D",reward="R",gauge="G").items()}
    r=cell["player"][0][0]
    print("t",s["t"],"row",r,"div",sorted(set(cell["reward"])-set(cell["danger"])),
          "Dnear",[p for p in cell["danger"] if abs(p[0]-r)<=2],
          "G",[c for rr,c in cell["gauge"]],"pUDF",[s["probs"][a] for a in [2,4,5]],"a",s["action"])
with open("notes.md","a") as f:
    f.write("\n## Pass32/33: escape_cal2 rejected\nCausal pursuit only.167/.178, urgent ascent.941. Paired128:27.16(SE1.72), original2.44, gain24.72(SE1.80). Stronger suppression harms play. Restored best_5.\nNext diagnosis: softened diver H1 detectors may overrespond to multiple divers in a row, overpowering oxygen/current-row inhibition and safety. Probe multiplicity directly before more calibration.\n")
print("Restored best_5, 34.51(SE2.02); alternative escape_cal1 is34.15(SE1.99).")
```
