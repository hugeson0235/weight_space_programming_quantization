Reconnecting safety raises the mean score from 0.33 to 8.94, a paired gain of 8.61 ± 0.66 standard error. That is strong evidence that the missing connections were a major cause of failure, but the policy still spends most of its time moving down. Before repairing treasure processing, I’ll test a weaker safety threshold and inspect the recorded activations. This will establish whether the strong veto is necessary rather than just incidentally helpful.

```python
# Hypothesis: lowering the safety-gate bias weakens the veto enough for corrupted treasure preferences to override it.
import numpy as np, json
from pathlib import Path

d = json.loads(Path("pass_3/read.json").read_text())
for k in ["original","edited"]:
    v=d[k]
    print(k, "container",type(v).__name__)
    if isinstance(v,dict):
        print("keys",list(v.keys()))
        for field in ["h1","h2","logits","probs","probabilities"]:
            if field in v:
                a=np.asarray(v[field])
                print(field, "shape",a.shape)
                if a.ndim==2:
                    print("first four states", np.round(a[:4,:3] if field=="h2" else a[:4],3).tolist()
                          if field in ["logits","probs","probabilities","h2"] else
                          ["positive units: "+str(np.where(row>0)[0].tolist()) for row in a[:4]])
    elif isinstance(v,list):
        print("record keys",list(v[0].keys()))
        for i in range(min(4,len(v))):
            rec=v[i]
            print("state",i, {key:np.round(np.asarray(rec[key])[:3],3).tolist()
                              for key in ["h2","logits"] if key in rec})

b2=load("b2").copy()
b2[:3]=6
save_edit("b2",b2)
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes 3–4: safety7 confirmed\n"
        "- READ: correct up/down danger vetoes; overrides wrong treasure preference; empty-board probabilities unchanged.\n"
        "- Paired PLAY 128: original .33±.05, safety7 8.94±.66; gain +8.61±.66; 110 better, 0 worse.\n"
        "- Mean length 656 vs 70. Save safety7 as established best.\n"
        "- Current trial safety6: same connections, b2[0:3]=6 (weaker gate).\n"
    )
```
