The replication scored 46.20 versus 30.68, confirming a substantial gain over the original. Across both batches, the wider-gradient candidate is around 48.3, but its advantage over the earlier 45.5 candidate remains uncertain. I will preserve both and test one slightly weaker detector setting, keeping the same distance profile and negative clamp. This should reduce reward fixation and improve oxygen priority, at the possible cost of slower downward pursuit.
```python
# Hypothesis: slightly reducing the intermediate single-diver response trades some pursuit strength for safer emergency priority.
import numpy as np, json, pathlib, shutil
np.savez("candidates/best_N17.npz",**{n:load(n) for n in NAMES})
if pathlib.Path("best_N17_state").exists(): shutil.rmtree("best_N17_state")
shutil.copytree("state","best_N17_state")
o=[]; e=[]
for pn in (39,40):
    d=json.loads(pathlib.Path(f"pass_{pn}/episodes.json").read_text())
    o.extend(d["original"]["scores"]); e.extend(d["edited"]["scores"])
o=np.asarray(o); e=np.asarray(e); delta=e-o
print("N17 pooled n",len(o),"original",o.mean(),"edited",e.mean(),
      "gain",delta.mean(),"SE",delta.std(ddof=1)/np.sqrt(len(delta)))
d=json.loads(pathlib.Path("pass_38/read.json").read_text())
for i,label in [(0,"empty"),(1,"one diver"),(2,"two divers"),(3,"one bullet"),(4,"two bullets")]:
    print("Recorded detector",label,"original",d["original"]["h1"][i][11],
          "N17",d["edited"]["h1"][i][11])
w1=load("W1"); orig=load_original("W1")
for j in range(9,16):
    mask=orig[:,j]!=0
    w1[mask,j]=16*np.sign(orig[mask,j])
save_edit("W1",w1)
np.savez("candidates/rectified_wide16_K1.npz",**{n:load(n) for n in NAMES})
print("Current N16: only diver input magnitudes changed17->16; all biases/profile/other repairs unchanged.")
with open("notes.md","a") as f:
    f.write("\n## Forward38–40: N17 validated\n"
            "- READ: bullet-only avoidance preserved; pursuit extends to three rows. One-diver emergency up87.7%; two-diver same-row emergency only7.9% (tradeoff).\n"
            "- Paired128 pass39: original33.00, edited50.43; +17.43±3.84 SE.\n"
            "- Paired128 pass40: original30.68, edited46.20; +15.52±3.84 SE.\n"
            f"- Pooled n256 original{o.mean():.4f}, edited{e.mean():.4f}; gain{delta.mean():.4f}±{delta.std(ddof=1)/np.sqrt(len(delta)):.4f} SE.\n"
            "- Saved best_N17.npz and best_N17_state. Increment vs K1 is not yet statistically established; both retained.\n"
            "## Current N16 strength test\n"
            "- Same wider profile and strong original bias; only diver signed weights17->16. Predict weaker pursuit but stronger single-diver emergency priority.\n"
            "- 10 forward passes remain; reserve substantial final replication.\n")
```
