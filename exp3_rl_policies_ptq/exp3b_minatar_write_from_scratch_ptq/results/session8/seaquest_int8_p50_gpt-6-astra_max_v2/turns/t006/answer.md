The probes found a clear asymmetry: in otherwise empty middle rows, fire probability ranges from 0.510 to 0.798. Diver attraction and the low-oxygen switch still work strongly, so those circuits do not appear broken. I’ll inspect the reported hidden activations to separate output-bias drift from threshold errors in the repeated row-specific units.
```python
# Hypothesis: quantization gives nominally equivalent route units unequal neutral thresholds, amplified by their large output weights.
import json, numpy as np
d=json.load(open("pass_2/read.json"))
print("Read structure:", type(d).__name__)
if isinstance(d,dict):
    print("keys",list(d.keys()))
    for k,v in d.items():
        print(k,type(v).__name__,len(v) if hasattr(v,"__len__") else "")
        if isinstance(v,list) and v: print("first item keys/data",list(v[0].keys()) if isinstance(v[0],dict) else str(v[0])[:100])
    print("sample",str(d)[:1900])
else:
    print("first",str(d[0])[:1900])
# Static cancellation totals, not network evaluation.
w3=values("W3",original=True)
print("Output biases",np.round(values("b3",original=True),6))
print("Route weight totals F,U,D",np.round([w3[:8,5].sum(),w3[8:16,2].sum(),w3[16:24,4].sum()],6))
print("Bias grid step",SCALE["b3"],"route-unit bias step",SCALE["b2"])
with open("notes.md","a") as f:
    f.write("\n## Pass 2: original controlled probes\n34 probes. Empty rows 3:7 fire probabilities .510,.798,.779,.591,.644 despite repeated architecture. Diver attraction and low-O2-with-diver surfacing work. Strong row-dependent drift is a candidate quantization defect. Need inspect h2 neutral preactivations. Traces also show sticky two-row collisions; not yet attributed to quantization. Passes used 2/50.\n")
```
