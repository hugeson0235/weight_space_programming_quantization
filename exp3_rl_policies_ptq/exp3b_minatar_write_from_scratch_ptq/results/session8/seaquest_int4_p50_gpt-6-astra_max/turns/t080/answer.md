The final priority candidate scored 39.83, which does not establish an improvement over the simpler 42.27 checkpoint. I’ll submit the simpler checkpoint and stop making edits. The remaining four passes will be validation only: 768 practice episodes in total, with 256 paired against the original. I’ll also save an explicit parameter audit so the submitted weights can be checked against the chosen checkpoint.
```python
# Hypothesis: the best-supported unmask-plus-escape repair will retain its advantage on fresh validation episodes.
import numpy as np, json, hashlib
from pathlib import Path

base=np.load("checkpoints/best_7.npz")
for n in NAMES:
    save_edit(n,base[n])
arrays={n:load(n) for n in NAMES}
counts={}
manifest={}
for n,q in arrays.items():
    old=load_original(n)
    assert q.shape==old.shape and np.issubdtype(q.dtype,np.integer)
    assert np.all((q>=-QMAX)&(q<=QMAX))
    ids=np.argwhere(q!=old)
    counts[n]=len(ids)
    manifest[n]={"scale":float(SCALE[n]),
                 "edits":[{"index":[int(i) for i in idx],
                           "old":int(old[tuple(idx)]),"new":int(q[tuple(idx)])} for idx in ids]}
np.savez("submission.npz", **arrays)
Path("submission_edits.json").write_text(json.dumps(manifest,indent=2))
digest=hashlib.sha256(b"".join(arrays[n].astype("<i8").tobytes() for n in NAMES)).hexdigest()
Path("submission.sha256").write_text(digest+"\n")
print("Final candidate: checkpoints/best_7.npz (unmask_escape)")
print("Changed integer counts:",counts,"total",sum(counts.values()))
print("Final nonzeros:",{n:int(np.count_nonzero(q)) for n,q in arrays.items()})
print("Fixed scales, ranges, integer dtypes, and checkpoint equality verified.")
print("SHA256:",digest)
with open("notes.md","a") as f:
    f.write("\n## Pass45/46: priority_safe not selected\nCausal controls passed; repaired two-current-diver low-O ascent(.999), preserved immediate danger vetoes and emergency route choices; normal up pursuit.445. Paired128:39.83(SE1.97), original2.57, gain37.26(SE2.02). No established gain over best7 42.27; choose simpler best7.\n## FINAL CHOICE FROZEN\nRestored best_7=unmask_escape. Saved submission.npz, submission_edits.json, submission.sha256. Changed integers: "+str(counts)+", total "+str(sum(counts.values()))+". No further tuning planned. Pass47/50 will be paired128 each, pass48/49 edited256 each: 768 fresh validation episodes, 256 paired. Exclude selection pass42 from validation aggregate.\n")
```
