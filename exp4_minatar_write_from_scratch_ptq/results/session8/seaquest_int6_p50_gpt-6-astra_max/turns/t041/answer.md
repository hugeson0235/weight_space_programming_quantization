The earlier tests support a small output-balance correction, but neither stronger oxygen forcing nor broader danger sensitivity produced reliable gains. The current candidate instead removes the flat, long-distance part of the diver-attraction weights while preserving the original detectors and approximately preserving empty-row scores. I will first verify the saved candidate and inspect the existing diagnostic files, then test whether it restores nearby-diver pursuit without weakening emergency surfacing or bullet avoidance.
```python
# Hypothesis: the local diver-profile edit preserves empty-state baselines while restoring a useful near-diver gradient.
import numpy as np, json, pathlib
root = pathlib.Path(".")
print("Files:", sorted(p.name for p in root.iterdir()))
print("Current changes:", {n: int(np.count_nonzero(load(n) != load_original(n))) for n in NAMES})
print("Candidate files:", sorted(p.name for p in pathlib.Path("candidates").glob("*")))
p = pathlib.Path("mechanistic_edits.py")
if p.exists():
    print("Edit-construction helper:\n", p.read_text()[:10000])
p = pathlib.Path("pass_14/read.json")
d = json.loads(p.read_text())
print("READ file type:", type(d).__name__)
if isinstance(d, dict):
    print("READ keys:", list(d))
    for k, v in d.items():
        if isinstance(v, list) and v:
            print(k, "length", len(v), "first element keys/type",
                  list(v[0]) if isinstance(v[0],dict) else type(v[0]).__name__)
p = pathlib.Path("pass_18/episodes.json")
d = json.loads(p.read_text())
print("PLAY keys/type:", list(d) if isinstance(d,dict) else type(d).__name__)
with open("notes.md", "a") as f:
    f.write("\n## Continuation\n- Resumed with 27 forward passes remaining; Hlocal is saved but untested. E2 remains the validated fallback.\n")
```
