The scorer-consistency candidate scored 42.87, with a paired gain of 7.46 ± 4.10 over the original, but it did not improve on the stronger evidence for the saved local-profile repair. I will revert that extra calibration. The terminal traces also highlight close approaches from the submarine’s right, which it cannot shoot while facing left. I will test a much smaller warning adjustment than the previously rejected broad danger increase: one integer step at column 7 only, leaving left-side firing opportunities and all other danger weights unchanged.
```python
# Hypothesis: a one-grid-step increase at the right-side approach cell gives useful collision warning without broad over-evasion.
import numpy as np, json, pathlib
z=np.load("candidates/best_Hlocal.npz")
for n in NAMES: save_edit(n,z[n])
w1=load("W1")
for r in range(1,9):
    assert w1[inp(r,7,1),r+15]==19
    w1[inp(r,7,1),r+15]=20
save_edit("W1",w1)
np.savez("candidates/right_warning1_Hlocal.npz",**{n:load(n) for n in NAMES})
print("Right-side danger q19->20 in eight row detectors; enemy danger-minus-reward sum q7->8.")
d=json.loads(pathlib.Path("pass_22/read.json").read_text())
for i,xx in enumerate(d["inputs"]):
    x=np.asarray(xx).reshape(10,10,6)
    print("Recorded",i,
          "player",np.argwhere(x[:,:,0]).tolist(),
          "danger",np.argwhere(x[:,:,1]).tolist(),
          "reward",np.argwhere(x[:,:,2]).tolist(),
          "original p(up/down/fire)",np.round(np.asarray(d["original"]["probs"][i])[[2,4,5]],3).tolist())
with open("notes.md","a") as f:
    f.write("\n## Forward28: Jsync not retained\n"
            "- Paired128: original35.41, Jsync42.87; +7.46±4.10 SE. No evidence of improvement over Hlocal; reverted.\n"
            "## Current K1: minimal right-side warning\n"
            "- Base best_Hlocal; only W1 danger col7 q19->20 in all eight danger-row detectors.\n"
            "- Changes net fish contribution at col7 q7->8, without changing left-side shooting or other warning cells.\n"
            "- Earlier Gstrong increased col7 by12 plus cols6/8, and failed. This tests a genuinely small strength.\n")
```
