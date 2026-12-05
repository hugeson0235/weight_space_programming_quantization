The stronger warning scored 43.47, so there is no evidence that increasing it beyond one integer step helps; I will return to the saved smaller setting. The empty-row measurements suggest another specific error: the diver-weight sums changed substantially during quantization, but the compensating biases still leave different neutral scores for otherwise repeated row circuits. I will test equalizing those neutral scores to the existing row-4 fire scorer, without changing any diver or danger sensitivity. The surface and row-1 special cases will remain untouched, and the correction will use small integer bias/constant-input pairs.
```python
# Hypothesis: unequal neutral row scores are residual rounding offsets, not useful features, and can be corrected without changing detector gains.
import numpy as np, json, pathlib
z=np.load("candidates/best_K1.npz")
for n in NAMES: save_edit(n,z[n])
r=json.loads(pathlib.Path("pass_32/read.json").read_text())
print("Measured neutral preactivations from recorded h2 (not new network execution):")
for y in range(1,9):
    h=np.asarray(r["edited"]["h2"][y-1])
    ids=[y-1]+([y+6] if y>=2 else [])+([y+16] if y<=7 else [])
    print(" row",y,[(j,round(float(np.arctanh(h[j])),5)) for j in ids if abs(h[j])<0.99999])
w2=load("W2"); b2=load("b2")
# Each pair (db, dq) changes a submerged unit's constant background by db*b_scale-dq*w_scale.
# H1[0] is -1 off the surface; all these units retain their strong, separate current-row gates.
pairs={}
for j in (1,7): pairs[j]=(2,2)          # fire at rows2,8
for j in (2,6): pairs[j]=(1,1)          # fire at rows3,7
pairs[9]=(1,1)                          # up, destination row2
for j in (11,12,13): pairs[j]=(-1,-1)   # up, destinations rows4,5,6
for j in (18,22): pairs[j]=(1,2)        # down, destinations rows3,7
for j in (19,20,21): pairs[j]=(1,1)     # down, destinations rows4,5,6
pairs[23]=(2,2)                         # down, destination row8
for j,(db,dq) in pairs.items():
    b2[j]+=db
    w2[0,j]+=dq
save_edit("W2",w2); save_edit("b2",b2)
np.savez("candidates/neutral_row_calibration_K1.npz",**{n:load(n) for n in NAMES})
print("Direct grid-pair offsets:",[(j,db,dq,round(float(db*SCALE["b2"]-dq*SCALE["W2"]),5))
                                    for j,(db,dq) in sorted(pairs.items())])
print("Extra changes vs K1:",{n:int(np.count_nonzero(load(n)!=z[n])) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Forward32–33: K2 not retained\n"
            "- READ stronger warning preserves controls, but paired128 score43.47 vs original32.23 (+11.23±3.65 SE), no improvement over K1.\n"
            "- Restored K1 for next candidate.\n"
            "## Current Lneutral: compensate residual neutral-row offsets\n"
            "- Empty-row READ32 shows large neutral preferences with identical reward/threat features.\n"
            "- Set ordinary scorers' background near existing row4 fire baseline using hand-selected small bias/row0-indicator coefficient pairs.\n"
            "- Fire rows2,8: (db,dq)=(2,2); fire3,7:(1,1); up target2:(1,1); up targets4,5,6:(-1,-1);\n"
            "  down targets3,7:(1,2); down targets4,5,6:(1,1); down target8:(2,2).\n"
            "- H1 row0 is a near-constant -1 while submerged; strong current-row gates retained. No feature gain changes; row0/row1/surfacing special scorers untouched.\n"
            "- Saved neutral_row_calibration_K1.npz; pending causal READ/play.\n")
```
