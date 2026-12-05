The distance repair gains 3.88 points in the paired test, but its 3.58-point standard error makes that inconclusive. The reads suggest a specific remaining weakness: the taper improved distant pursuit but made adjacent pursuit unnecessarily slow. I’ll test one steeper, hand-specified taper with a slightly stronger same-row peak, keeping the same detector and empty-state compensation. It should improve movement toward nearby divers without increasing movement when no diver is present.
```python
# Hypothesis: a steeper local diver-distance taper will improve both adjacent and two-row pursuit while leaving no-diver behavior and danger scoring intact.
import json
import numpy as np
from pathlib import Path

helper = '''
import json
import numpy as np
from pathlib import Path

def install_diver_profile(profile):
    # Direct circuit edit; constants are activations measured in forward pass 9.
    d=json.loads(Path("pass_9/read.json").read_text())
    h_old=float(d["original"]["h1"][0][11])
    h_new=float(d["edited"]["h1"][0][11])
    h_row=float(d["original"]["h1"][0][0])
    for name in NAMES:
        save_edit(name,load_original(name))
    w1=load_original("W1"); b1=load_original("b1")
    for j in range(9,16):
        mask=w1[:,j]!=0
        w1[mask,j]=2*np.sign(w1[mask,j])
    b1[9:16]=-6
    w2=load_original("W2"); oldw2=w2.copy(); b2=load_original("b2")
    c=-h_row*SCALE["W2"]
    e=2*SCALE["b2"]-3*c
    errors=[]
    for j in list(range(8))+list(range(8,15))+list(range(16,24)):
        if j<8: current=target=j+1
        elif j<15: target=j-7; current=target+1
        else: target=j-15; current=target-1
        oldsum=int(oldw2[9:16,j].sum())
        coeff=np.array([profile[abs(r-target)] for r in range(2,9)],dtype=np.int64)
        w2[9:16,j]=coeff
        offset=SCALE["W2"]*(h_old*oldsum-h_new*int(coeff.sum()))
        base=int(np.floor(offset/c)); rem=offset-base*c
        if rem>c/2:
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
        errors.append(db*SCALE["b2"]+amount*c-offset)
    for name,arr in [("W1",w1),("b1",b1),("W2",w2),("b2",b2)]:
        save_edit(name,arr)
    return max(abs(x) for x in errors)

def restore_candidate(path):
    z=np.load(path)
    for name in NAMES: save_edit(name,z[name])
'''
Path("mechanistic_edits.py").write_text(helper)
exec(helper)
profile=[17,11,7,4,2,1,0,0]
err=install_diver_profile(profile)
np.savez("candidates/diver_biased17.npz",**{n:load(n) for n in NAMES})
print("New distance profile:",profile)
print("Max empty-row offset encoding error:",round(err,6))
with open("notes.md","a") as f:
    f.write("""
## Forward 10–11: D15
- READ: empty-row behavior close; far pursuit improves; adjacent pursuit ~31–37% (too sluggish).
- Close bullet evasive movement 99.7%; two bullets 96.8%; two divers+fish also evade. Safer than C15.
- Paired 128: original 27.26, D15 31.13; +3.88 ±3.58 SE (not conclusive).
## Current D17
- Steeper hand taper [17,11,7,4,2,1,0,0], same biased detectors and direct constant-offset compensation.
- Predicted stronger adjacent and two-row pursuit without increased empty movement.
- Saved candidates/diver_biased17.npz. Helper mechanistic_edits.py contains deterministic edit construction and restore function; no network execution.
""")
```
