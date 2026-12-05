The traces contain terminal states, and several failures occur near the upper rows where movement decisions must be precise; they do not suggest that stronger unconditional ascent is the obvious answer. The weight structure shows a specific inconsistency: equivalent up-scorers receive about +0.17 extra preactivation, while down-scorers receive either about +0.32 or −0.17, solely from rounded background compensation. I will test a small bias-and-row-gate correction that aligns these copies with the corresponding fire scorer. This preserves their diver, danger, and oxygen connections and should remove spurious directional preferences without changing what each scorer detects.
```python
# Hypothesis: correcting duplicate-scorer background offsets removes quantization-induced directional preferences.
import numpy as np, json, pathlib
z=np.load("candidates/best_Hlocal.npz")
for n in NAMES: save_edit(n,z[n])
w2=load("W2"); b2=load("b2")
changes=[]
# Up scorers for destination rows 2..7: -one bias tick +one active-row gate tick.
for target in range(2,8):
    j=target+7
    current=target+1
    b2[j]-=1
    w2[current,j]+=1
    changes.append(("up",target,-SCALE["b2"]+SCALE["W2"]))
# Down scorers: compensate the extra safe-next-row input.
for target in range(1,8):
    j=target+15
    current=target-1
    w2[current,j]-=1
    db=1 if target in (1,4,5,6) else 0
    b2[j]+=db
    changes.append(("down",target,db*SCALE["b2"]-SCALE["W2"]))
save_edit("W2",w2); save_edit("b2",b2)
np.savez("candidates/scorer_sync_Hlocal.npz",**{n:load(n) for n in NAMES})
print("Designed active-gate/bias shifts:",[(a,r,round(float(s),5)) for a,r,s in changes])
print("Changes vs original:",{n:int(np.count_nonzero(load(n)!=load_original(n))) for n in NAMES})
d=json.loads(pathlib.Path("pass_2/read.json").read_text())
for i,xx in enumerate(d["inputs"]):
    x=np.asarray(xx).reshape(10,10,6)
    rr=np.where(x[:,:,0].any(axis=1))[0]
    if len(rr)!=1 or x[:,:,1:4].sum()!=0: continue
    y=int(rr[0]); h=np.asarray(d["original"]["h2"][i])
    ids=([y-1] if 1<=y<=8 else [])+([y+6] if 2<=y<=8 else [])+([y+16] if 0<=y<=7 else [])
    print("Recorded original empty",i,"row",y,"gauge",np.where(x[9,:,5])[0].tolist(),
          "ids",ids,"h2",np.round(h[ids],4).tolist())
with open("notes.md","a") as f:
    f.write("\n## Current Jsync: duplicate destination scorer calibration\n"
            "- Base Hlocal. Up target2..7 b2-=1, active row gate+=1 (net -0.16806).\n"
            "- Down target2,3,7 active row gate-=1 (net -0.32258).\n"
            "- Down target1,4,5,6 b2+=1, active row gate-=1 (net +0.16806).\n"
            "- Mechanism: rounded bias compensation makes nominally equivalent safe destination scorers differ by +0.169 (up), +0.321/-0.169 (down).\n"
            "- Preserve all feature weights and E2 output correction. This is a circuit-consistency hypothesis, not knowledge of missing full-precision weights.\n"
            "- Saved scorer_sync_Hlocal.npz; pending READ and paired play.\n")
```
