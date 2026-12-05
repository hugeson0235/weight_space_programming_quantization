The traces confirm that the submarine stays at column 5 and that its first descent reaches row 2, where fire already has about 89% probability on an empty screen. That makes matched empty-row probes especially useful: they expose action-circuit calibration without enemies, divers, or oxygen urgency. I will summarize the recorded failures and prepare comparisons across rows, plus isolated diver, danger, and oxygen changes. Consistent responses to those features would exonerate the detectors and point instead to downstream threshold mismatches.
```python
# Hypothesis: the failure is in action calibration rather than broken row, diver, or oxygen detection.
import json
from collections import Counter
from pathlib import Path
import numpy as np

tr=json.loads(Path("pass_1/traces.json").read_text())
def cells_from_grid(grid):
    chars={"P":"player","D":"danger","R":"reward","J":"projectile","T":"trail","G":"gauge"}
    out={n:[] for n in chars.values()}
    for r,line in enumerate(grid):
        for c,cell in enumerate(line.split("|")):
            for ch,n in chars.items():
                if ch in cell: out[n].append([r,c])
    return out

for ep in tr["episodes"]:
    steps=ep["steps_kept"]
    rows=Counter()
    action_probs={}
    for st in steps:
        cs=cells_from_grid(st["grid"])
        if cs["player"]:
            row=cs["player"][0][0]
            rows[row]+=1
            action_probs.setdefault(row,[]).append(st["probs"])
    print(f"Episode {ep['episode']}: score={ep['score']}, length={ep['length']}, retained row counts={dict(sorted(rows.items()))}")
    print("  last steps:")
    for st in steps[-5:]:
        cs=cells_from_grid(st["grid"])
        print(" ",st["t"],"P",cs["player"],"D",cs["danger"],"diver-only",
              [v for v in cs["reward"] if v not in cs["danger"]],
              "G",[v[1] for v in cs["gauge"]],"p(U,D,F)",
              [st["probs"][k] for k in [2,4,5]],"a",st["action"],"terminal",st["terminal"])

labels=[f"empty_row_{r}" for r in range(9)]
labels += ["diver_above_r4","diver_same_r4","diver_below_r4",
           "fish_above_r4","fish_same_r4","fish_below_r4"]
labels += [f"low_oxygen_diver_row_{r}" for r in range(1,9)]
labels += ["low_oxygen_no_diver_r4"]
labels += [f"bullet_r4_c{c}" for c in [2,3,4,5,6,7,8]]
labels += ["fish_r4_c4","fish_r4_c7","diver_r4_c4","diver_r4_c7",
           "bullet_above_r4","bullet_below_r4"]
Path("probe_labels_2.json").write_text(json.dumps(labels))
print("Planned probe count:",len(labels))
with Path("notes.md").open("a") as f:
    f.write("- Trace inspection: fixed x=5; first descent reaches row 2, where empty-screen "
            "fire probability is 0.8912. Controlled probes will compare matched rows and isolate detector functions.\n")
```
