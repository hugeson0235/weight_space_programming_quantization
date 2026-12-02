The steeper pursuit circuit does not improve the paired score: +0.24 ± 3.72 points. Better pursuit in isolated inputs is therefore not enough to justify retaining either distance repair. I’ll return to the original network and test a smaller output-layer correction: the eight fire weights and eight down weights each sum to 237.42 rather than the nearby round value 240. Raising two boundary-row weights in each group by one integer step restores that sum, correcting only 2.58 logit units of accumulated offset rather than the harmful 7.87-unit bias jump.
```python
# Hypothesis: accumulated rounding in the fire/down output sums biases them against up; a four-weight, 2.58-logit correction can repair balance without global wandering.
import numpy as np
from pathlib import Path
for n in NAMES:
    save_edit(n,load_original(n))
w3=load_original("W3")
for i,a in [(0,5),(7,5),(16,4),(23,4)]:
    w3[i,a]=24
save_edit("W3",w3)
np.savez("candidates/output_balance2.npz",**{n:load(n) for n in NAMES})
print("Changed W3 entries:",[(i,a,int(w3[i,a])) for i,a in [(0,5),(7,5),(16,4),(23,4)]])
print("Fire and down row-weight sums:",float(w3[:8,5].sum()*SCALE["W3"]),float(w3[16:24,4].sum()*SCALE["W3"]))
print("Original sums:",float(load_original("W3")[:8,5].sum()*SCALE["W3"]))
with open("notes.md","a") as f:
    f.write("""
## Forward 12–13: D17 not retained
- Causal reads confirm smooth pursuit: row4->diver row2 up81%; row6 down62.8%; adjacent up79.2%, down89.5%.
- Empty control unchanged; close bullet evasive movement99.6%.
- Paired 128: original30.34, D17 30.59; +0.24±3.72 SE. No demonstrated score benefit. Restore original.
## Candidate E2: output-sum correction
- Only W3[0,fire], W3[7,fire], W3[16,down], W3[23,down]: 23->24.
- Each eight-unit group sum goes from237.419 to240, the nearby round coefficient sum suggested by repeated ~30 weights.
- Mostly lowers fire and down logits together by2.58065, preserving their relative preference while releasing some up influence.
- Much smaller than rejected unconditional fire bias decrement7.87; not a whole-tensor scaling.
- Test hypothesized accumulated rounding, without claiming lost full-precision values are known.
""")
```
