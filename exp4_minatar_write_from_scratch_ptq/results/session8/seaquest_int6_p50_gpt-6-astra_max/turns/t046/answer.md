The recorded activations show that low oxygen does reach the ascent circuit; the remaining conflict is between competing action scores, not a dead oxygen detector. I also see a more general quantization issue worth checking first: fire, up, and down contain separate copies of the same destination-row scorer, but their rounded biases compensate the background inputs differently. That can favor one direction even when the destination features are identical. I will compare those copies using already-recorded empty-water activations and inspect how much of each episode the trace files retain.
```python
# Hypothesis: independently rounded bias compensation gives duplicate destination-row scorers inconsistent neutral values.
import json, pathlib, numpy as np
for pn in (2,14,24):
    d=json.loads(pathlib.Path(f"pass_{pn}/read.json").read_text())
    print("Pass",pn)
    for i,xx in enumerate(d["inputs"]):
        x=np.asarray(xx).reshape(10,10,6)
        rr=np.where(x[:,:,0].any(axis=1))[0]
        if len(rr)!=1 or x[:,:,1:5].sum()!=0: continue
        y=int(rr[0])
        h=np.asarray(d["original"]["h2"][i])
        ids=([y-1] if 1<=y<=8 else [])+([y+6] if 2<=y<=8 else [])+([y+16] if 0<=y<=7 else [])
        print(" index",i,"row",y,"gauge",np.where(x[9,:,5])[0].tolist(),
              "active scorer IDs",ids,"h2",np.round(h[ids],5).tolist())
for pn in (25,26):
    d=json.loads(pathlib.Path(f"pass_{pn}/episodes.json").read_text())
    o=np.array(d["original"]["scores"]); e=np.array(d["edited"]["scores"])
    print("Paired",pn,len(o),round(float(o.mean()),4),round(float(e.mean()),4),
          "delta",round(float((e-o).mean()),4),"SE",round(float((e-o).std(ddof=1)/np.sqrt(len(o))),4))
for pn in (25,26):
    t=json.loads(pathlib.Path(f"pass_{pn}/traces.json").read_text())
    print("Traces",pn)
    for ep in t["episodes"]:
        ss=ep["steps_kept"]
        print(" episode",ep["episode"],"length",ep["length"],"retained",len(ss),
              "range", (ss[0]["t"],ss[-1]["t"]), "last terminal",ss[-1]["terminal"])
        if ss[-1]["terminal"]:
            print(" final",str(ss[-1])[:900])
```
