The half-strength repair also failed to show a gain: −1.53 ± 3.30 points, so I’m setting both symmetry candidates aside. A more concrete failure appears in the first baseline death: the submarine chose down from row 6 with probability 0.533 even though row 8 was dangerous, and a sticky repeat then killed it. I’ll test stronger existing two-row danger penalties, compensating their offsets so safe-state movement preferences stay nearly unchanged.
```python
# Hypothesis: the existing two-row look-ahead penalties are too weak against attraction signals, allowing fatal sticky-action overshoots.
import json, numpy as np
orig={n:load_original(n) for n in NAMES}
p2=json.load(open("pass_2/read.json"))["original"]
p3=json.load(open("pass_3/read.json"))["original"]
empty_h1={r:np.asarray(p2["h1"][r-1]) for r in range(1,9)}
empty_h1[0]=np.asarray(p3["h1"][15])
guards=[(int(i+16),int(j)) for i,j in np.argwhere(orig["W2"][16:24,:]==-4)]
def guard_candidate(new_q):
    out={n:q.copy() for n,q in orig.items()}
    report=[]
    for danger,j in guards:
        row=int(np.flatnonzero(orig["W2"][:9,j]==127)[0])
        h=empty_h1[row]
        out["W2"][danger,j]=new_q
        compensation=-(new_q+4)*SCALE["W2"]*float(h[danger])
        # Deterministically encode the prescribed cancellation on the two fixed grids.
        gate_grid=np.arange(102,128,dtype=np.int64)
        gate_offset=(gate_grid-127)*SCALE["W2"]*float(h[row])
        db=np.rint((compensation-gate_offset)/SCALE["b2"]).astype(np.int64)
        residual=compensation-gate_offset-db*SCALE["b2"]
        k=int(np.lexsort((127-gate_grid,np.abs(residual)))[0])
        out["W2"][row,j]=gate_grid[k]
        out["b2"][j]+=db[k]
        report.append((danger,j,row,int(gate_grid[k]),int(db[k]),float(residual[k])))
    return out,report
for q,tag in [(-6,"guard6"),(-8,"guard8"),(-12,"guard12")]:
    out,report=guard_candidate(q)
    np.savez("snapshots/"+tag+".npz",**out)
    print(tag,"guard connections",len(guards),"total edited integers",
          sum(np.count_nonzero(out[n]!=orig[n]) for n in NAMES),
          "max neutral encoding residual",round(max(abs(t[-1]) for t in report),6))
out,report=guard_candidate(-8)
for n in NAMES:
    if np.any(load(n)!=out[n]): save_edit(n,out[n])
print("Guard locations (h1 input,h2 unit,player row):",[t[:3] for t in report])
with open("notes.md","a") as f:
    f.write("""
## Pass 5: half neutral correction rejected
128 paired: original 44.00, edited 42.47, delta -1.53 SE 3.30. Neither neutral correction is validated; fallback remains original.
## Candidate G: existing sticky-action look-ahead circuit
Baseline trace ep0 t105: row6, enemy at (8,5), diver (8,2), enemy (7,0); p(down)=.5332. Next row7 chose fire, but terminal occurred, consistent with sticky down into row8.
13 existing W2 entries q=-4 connect two-row-ahead danger to movement routes. Test q=-6,-8,-12, with row-gate/b2 compensation preserving tool-observed safe neutral offsets.
Saved guard6/8/12. Current candidate guard8. Passes used 5/50.
""")
```
