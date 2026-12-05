The traces expose a concrete failure near the bottom wall: in two recorded deaths, the policy assigned substantial probability to moving up into an occupied enemy cell after waiting too long at row 8. That does not prove the danger-pool offset is responsible, but it gives us a useful failure case to test. I will change only the three danger-pooling biases from 41 to 39, moving their baseline offset from −0.586 to −0.926. A successful correction should improve the relative danger penalties without disabling enemy avoidance, and it must also produce a clear paired score gain.
```python
# Hypothesis: correcting only b2[0:3] restores the danger pools' operating point and reduces distorted risk comparisons.
import json, numpy as np

d = json.load(open("pass_2/read.json"))
o = d["original"]
print("Returned activation keys:", list(o))
h1 = np.asarray(o["h1"])
h2 = np.asarray(o["h2"])
logits = np.asarray(o["logits"])
print("Selected original READ diagnostics:")
for k in (0, 3, 4, 9, 11, 13, 15, 17, 21, 25, 31):
    print("input", k,
          "hazard h2", np.round(h2[k,:3], 5).tolist(),
          "treasure4 h1", round(float(h1[k,27]), 6),
          "treasure4 h2", np.round(h2[k,14:18], 5).tolist(),
          "logits(n,u,d)", np.round(logits[k,[0,2,4]], 4).tolist())
json.dump(d["inputs"], open("diagnostic_inputs.json", "w"))

b = load_original("b2")
b[:3] = 39
save_edit("b2", b)
np.savez("snapshots/hazard39.npz", **{n: load(n) for n in NAMES})
print("\nSaved trial: b2[0:3] 41 -> 39; all other integers unchanged.")
print("Edit counts:", {n: int(np.count_nonzero(load(n) != load_original(n))) for n in NAMES})
with open("notes.md", "a") as f:
    f.write("\n## Causal trial H39 (unvalidated)\n"
            "Only b2[0:3] changed 41->39, offset -0.925984.\n"
            "Baseline traces include two bottom-wall deaths with up pointing into an occupied enemy cell.\n"
            "Snapshot snapshots/hazard39.npz. All other weights original.\n"
            "Next: READ paired original/edited, then paired PLAY.\n")
```
