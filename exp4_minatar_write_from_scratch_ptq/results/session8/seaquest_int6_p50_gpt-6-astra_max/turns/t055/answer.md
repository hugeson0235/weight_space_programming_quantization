The warning candidate replicated at 44.64 versus 32.90, so its combined improvement over the original is now well supported across 256 episodes. I will save it, while keeping the simpler local-profile candidate because the added warning’s incremental benefit is still small. Next I will test a second one-step increase at the same location, not broaden the warning region. The next probes will also collect all empty-row scorer activations, which can reveal whether the remaining row preferences arise from mismatched compensation for the rounded diver weights.
```python
# Hypothesis: the right-warning benefit has a narrow useful strength, and residual neutral-row offsets deserve explicit measurement.
import numpy as np, json, pathlib, shutil
np.savez("candidates/best_K1.npz",**{n:load(n) for n in NAMES})
if pathlib.Path("best_K1_state").exists(): shutil.rmtree("best_K1_state")
shutil.copytree("state","best_K1_state")
o=[]; e=[]
for pn in (30,31):
    d=json.loads(pathlib.Path(f"pass_{pn}/episodes.json").read_text())
    o.extend(d["original"]["scores"]); e.extend(d["edited"]["scores"])
o=np.asarray(o); e=np.asarray(e); delta=e-o
print("K1 pooled n",len(o),"original",o.mean(),"edited",e.mean(),
      "gain",delta.mean(),"SE",delta.std(ddof=1)/np.sqrt(len(delta)))
w1=load("W1")
for r in range(1,9): w1[inp(r,7,1),r+15]=21
save_edit("W1",w1)
np.savez("candidates/right_warning2_Hlocal.npz",**{n:load(n) for n in NAMES})
print("Current K2: eight danger-column-7 entries q21; all other edits identical to K1.")
with open("notes.md","a") as f:
    f.write("\n## Forward29–31: K1 (small right warning) validated\n"
            "- READ: one-diver masking cases fire falls to13–15%; left shooting remains100%, normal/emergency controls unchanged from Hlocal.\n"
            "- Paired128 pass30: original29.27, edited46.38; +17.12±3.37 SE.\n"
            "- Paired128 pass31: original32.90, edited44.64; +11.74±3.62 SE.\n"
            f"- Pooled n256 original{o.mean():.4f}, edited{e.mean():.4f}; gain{delta.mean():.4f}±{delta.std(ddof=1)/np.sqrt(len(delta)):.4f} SE.\n"
            "- Saved best_K1.npz and best_K1_state. Increment above Hlocal remains uncertain; both backups retained.\n"
            "- Current K2 increases only the same eight W1 entries further to21 for a local strength test.\n")
```
