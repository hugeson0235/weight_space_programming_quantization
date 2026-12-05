The hidden activations localize the mismatch: row detectors are effectively identical, but empty-screen fire preactivations range from −0.729 to −0.826. The down circuits also sit about 0.074 above their same-target fire circuits in most rows, with a different error in the middle row. I will test a direct symmetry repair that brings ordinary action-unit thresholds near −0.80 while preserving all diver, danger, and oxygen connections. Because the bias grid is coarse, I will combine small bias increases with small reductions in each unit’s row-gating connection; the two fixed scales provide finer correction steps without weakening the row gate materially.
```python
# Hypothesis: equalizing ordinary action thresholds repairs row-dependent quantization errors while retaining feature priorities.
import json
from pathlib import Path
import numpy as np

raw=json.loads(Path("pass_2/read.json").read_text())["original"]
h1=np.asarray(raw["h1"]); h2=np.asarray(raw["h2"])
records=[]
for j in range(8):
    records.append((j,j+1,j+1,"fire"))
for j in range(9,15):
    records.append((j,j-6,j-6,"up"))
for j in range(16,24):
    records.append((j,j-16,j-16,"down"))

# Closed-form lattice correction; no optimization or network evaluation.
# (+1 bias, -1 gate) changes the threshold by about +0.0410.
# (+1 bias, -2 gate) changes it by about -0.0377.
def threshold_edit(strength, target=-0.80):
    w=load_original("W2").copy()
    b=load_original("b2").copy()
    summary=[]
    for j,probe,gate,kind in records:
        measured=float(np.arctanh(h2[probe,j]))
        requested=strength*(target-measured)
        on=float(h1[probe,gate])
        if requested>=0:
            step=SCALE["b2"]-SCALE["W2"]*on
            k=int(np.rint(requested/step))
            db,dw=k,-k
        else:
            step=2*SCALE["W2"]*on-SCALE["b2"]
            k=int(np.rint(-requested/step))
            db,dw=k,-2*k
        b[j]+=db
        w[gate,j]+=dw
        summary.append({"unit":j,"kind":kind,"row":probe,
                        "measured_z":round(measured,6),
                        "db":db,"dgate":dw,
                        "linear_correction":round(db*SCALE["b2"]+dw*SCALE["W2"]*on,6)})
    return w,b,summary

for strength in [0.5,1.0,1.5]:
    w,b,summary=threshold_edit(strength)
    tensors={n:load_original(n).copy() for n in NAMES}
    tensors["W2"]=w; tensors["b2"]=b
    tag=str(strength).replace(".","p")
    np.savez(f"snapshots/threshold_{tag}.npz",**tensors)
    Path(f"snapshots/threshold_{tag}.json").write_text(json.dumps(summary,indent=2))
    print("strength",strength,"edits W2/b2",np.count_nonzero(w!=load_original("W2")),
          np.count_nonzero(b!=load_original("b2")),
          "gate range",min(w[g,j] for j,p,g,k in records),
          max(w[g,j] for j,p,g,k in records))
w,b,summary=threshold_edit(1.0)
save_edit("W2",w)
save_edit("b2",b)
print("Full-strength corrections:",
      [(v["unit"],v["db"],v["dgate"],v["linear_correction"]) for v in summary if v["db"] or v["dgate"]])
Path("current_candidate.txt").write_text("threshold_1p0")
with Path("notes.md").open("a") as f:
    f.write("\n## First intervention — matched-threshold calibration\n"
            "- Pass-2 measured fire preactivations range -0.72870 to -0.82577; row detectors ~+/-0.999987.\n"
            "- Most down same-target circuits differ from fire by +0.07395; middle target differs by -0.04581.\n"
            "- Direct target: ordinary active-unit empty threshold -0.80; preserve all feature connections.\n"
            "- Bias/gate lattice: (+1,-1) ~+0.0410, (+1,-2) ~-0.0377; inactive row gates remain strong.\n"
            "- Prepared strengths 0.5, 1.0, 1.5 in snapshots; currently full strength, not yet validated.\n")
```
