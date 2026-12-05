The calibration read shows that the revised detector still permits evasion with the original downstream weights. I’ll now use its measured empty-state activation to restore each row scorer’s original offset, then reconnect the same distance taper. The compensation uses biases and out-of-row player detectors, which are inactive whenever that scorer is relevant. This is a direct encoding of a known offset on the fixed grids—not a fit to episode rewards—and the next read will check both empty-state preservation and bullet safety.
```python
# Hypothesis: a partially rectified diver signal plus algebraically preserved empty-row offsets can restore distance gradients without suppressing bullet evasion.
import json
import numpy as np
from pathlib import Path

d=json.loads(Path("pass_9/read.json").read_text())
h_old=float(d["original"]["h1"][0][11])
h_new=float(d["edited"]["h1"][0][11])
h_row=float(d["original"]["h1"][0][0])
print("Observed H1[11] count responses:")
for i,label in enumerate(["empty","1 diver","2 divers","1 bullet","2 bullets","2 divers + fish","bullet col7"]):
    print(label,round(d["original"]["h1"][i][11],6),round(d["edited"]["h1"][i][11],6))
print("New increments:", {label:round(d["edited"]["h1"][i][11]-h_new,6)
                          for i,label in [(1,"1 diver"),(2,"2 divers"),(3,"1 bullet"),(4,"2 bullets")]})
w2=load_original("W2"); oldw2=w2.copy(); b2=load_original("b2")
profile=np.array([15,11,8,6,4,3,2,2],dtype=np.int64)
c=-h_row*SCALE["W2"]
e=2*SCALE["b2"]-3*c
errors=[]; records=[]
for j in list(range(8))+list(range(8,15))+list(range(16,24)):
    if j<8: current=target=j+1
    elif j<15: target=j-7; current=target+1
    else: target=j-15; current=target-1
    oldsum=int(oldw2[9:16,j].sum())
    newcoeff=np.array([profile[abs(r-target)] for r in range(2,9)],dtype=np.int64)
    w2[9:16,j]=newcoeff
    offset=SCALE["W2"]*(h_old*oldsum-h_new*int(newcoeff.sum()))
    base=int(np.floor(offset/c)); rem=offset-base*c
    # Closed-form encoding using the near 3:2 relationship of W2 and b2 scales.
    # Prefer even-bias or odd-bias representation according to the remainder.
    odd=int(rem>c/2)
    if odd:
        k=int(np.rint((rem-(SCALE["b2"]-c))/e))
        k=min(k,(31-int(b2[j])-1)//2,(base-1)//3)
        k=max(k,int(np.ceil((-31-int(b2[j])-1)/2)))
        db=2*k+1; amount=base-1-3*k
    else:
        k=int(np.rint(rem/e))
        k=min(k,(31-int(b2[j]))//2,base//3)
        k=max(k,int(np.ceil((-31-int(b2[j]))/2)))
        db=2*k; amount=base-3*k
    assert amount>=0 and -31<=int(b2[j])+db<=31
    b2[j]+=db
    remaining=amount
    for donor in range(9):
        if donor==current: continue
        take=min(31,remaining)
        w2[donor,j]-=take
        remaining-=take
        if remaining==0: break
    assert remaining==0
    residual=db*SCALE["b2"]+amount*c-offset
    errors.append(residual)
    records.append((j,target,db,amount,round(residual,5)))
save_edit("W2",w2); save_edit("b2",b2)
np.savez("candidates/diver_biased15.npz",**{n:load(n) for n in NAMES})
print("Offset encoding: max absolute preactivation residual",round(max(abs(x) for x in errors),6))
print("Offset records (unit,target,bias increment,compensating q sum,residual):",records[:8])
print("Changes:",{n:int(np.count_nonzero(load(n)!=load_original(n))) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Candidate D15: biased diver precision repair\n")
    f.write(f"- Observed original absent-diver activation {h_old:.8f}; revised W1 signed2/b1=-6 absent activation {h_new:.8f}.\n")
    f.write("- W2 distance profile [15,11,8,6,4,3,2,2]. Bias/out-of-row negative gate coefficients compensate the measured constant offset using closed-form grid arithmetic.\n")
    f.write(f"- Max encoded empty-row preactivation error {max(abs(x) for x in errors):.6f}. No optimizer, fitting, or sandbox forward computations.\n")
    f.write("- All original danger/oxygen/output paths unchanged. Pending READ safety and causal tests.\n")
```
