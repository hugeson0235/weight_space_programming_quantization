The replication was stronger: 46.84 versus 31.39, a paired gain of 15.45 ± 3.82 standard error. Together, the two batches now provide clear evidence that the local diver-profile repair helps, so I will preserve it as the new best candidate. The remaining controlled weakness is emergency surfacing when a diver keeps the fire circuit strongly activated. Before changing that circuit, I will summarize the pooled evidence and inspect recorded activations and traces for whether this is still a meaningful limitation.
```python
# Hypothesis: local diver attraction is a reliable improvement, but saturated fire scoring can still delay emergency ascent.
import numpy as np, json, pathlib, shutil
np.savez("candidates/best_Hlocal.npz", **{n:load(n) for n in NAMES})
if pathlib.Path("best_Hlocal_state").exists():
    shutil.rmtree("best_Hlocal_state")
shutil.copytree("state", "best_Hlocal_state")
d = json.loads(pathlib.Path("pass_26/episodes.json").read_text())
for k,v in d.items():
    print("Episodes", k, type(v).__name__, "len", len(v))
    print("First record:", str(v[0] if isinstance(v,list) else list(v.items())[:1])[:700])
r=json.loads(pathlib.Path("pass_24/read.json").read_text())
for k in ("original","edited"):
    print(k, "data keys", list(r[k]))
    for i in (0,1,5,8,9,10,11):
        h2=np.asarray(r[k]["h2"][i])
        print(k,i,"h2 fire/up/down/oxygen",
              np.round(h2[[3,10,20,15,24,25]],4).tolist(),
              "logits",np.round(np.asarray(r[k]["logits"][i])[[2,4,5]],3).tolist())
t=json.loads(pathlib.Path("pass_26/traces.json").read_text())
print("Trace type/keys:", type(t).__name__, list(t) if isinstance(t,dict) else len(t))
if isinstance(t,dict):
    for k,v in t.items():
        print("Trace",k, "type/len",type(v).__name__,len(v))
        if isinstance(v,list) and v:
            print("First trace structure:", str(v[0])[:1200])
with open("notes.md","a") as f:
    f.write("\n## Forward24–26: Hlocal retained as new best\n"
            "- READ: two-row-away divers now attract movement ~100%; empty scores, bullet avoidance, and tested emergency behavior preserved relative to E2.\n"
            "- Paired128 pass25: original34.24, Hlocal41.73; +7.49±3.75 SE.\n"
            "- Independent paired128 pass26: original31.39, Hlocal46.84; +15.45±3.82 SE.\n"
            "- Approx pooled n256: original32.82, edited44.29, gain11.47±2.68 SE.\n"
            "- Saved candidates/best_Hlocal.npz and best_Hlocal_state. 101 W2 entries plus E2's four W3 entries changed.\n"
            "- 24 forward passes remain. Next inspect residual oxygen/fire saturation before a small conditional emergency repair.\n")
```
