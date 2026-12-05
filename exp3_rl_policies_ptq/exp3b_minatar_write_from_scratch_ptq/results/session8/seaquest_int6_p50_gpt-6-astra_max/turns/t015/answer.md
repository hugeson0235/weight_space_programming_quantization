The distance-gradient edit behaves as intended around divers, but the bullet controls refute it as a safe repair: an approaching bullet changes from almost certain evasion to roughly half firing. The newly linear detector assigns negative values to bullet-only rows, suppressing neighboring escape scores as well as the current row. I’ll reject that version before spending episodes on it. Next I’ll test a negatively biased, less-saturated detector that should retain a useful diver signal while reducing this negative response; the read will measure that response before I reconnect the row scores.
```python
# Hypothesis: a moderately negative diver-detector bias can provide finer positive-count resolution with much less harmful response to bullet-only rows.
import numpy as np
from pathlib import Path
for name in NAMES:
    save_edit(name,load_original(name))
w1=load_original("W1"); b1=load_original("b1")
for j in range(9,16):
    mask=w1[:,j]!=0
    w1[mask,j]=2*np.sign(w1[mask,j])
b1[9:16]=-6
save_edit("W1",w1); save_edit("b1",b1)
print("Calibration edit only: diver W1 signed 2; b1=-6. Original downstream weights, not a play candidate.")
with open("notes.md","a") as f:
    f.write("""
## Forward 8: C15 rejected at causal safety check, no play wasted
- Empty decisions preserved (typically <0.2 percentage point change).
- Far-diver pursuit improved: row4/diver row2 up 0.1% ->33.3%; row4/diver row6 down ~0% ->13.2%; row3/diver row6 down 2.0% ->71.1%.
- But adjacent pursuit weakened, and bullet-only rows became negative attractiveness sources that suppress escape rows.
- Bullet at current row col7: original evasive movement ~100%, edited fire 52.7%. Unsafe; not retained.
## Next detector calibration
- W1 diver signed 2, b1 diver -6, downstream ORIGINAL temporarily.
- Will measure empty, one/two diver and one/two bullet H1 responses through READ.
- Aim: partially rectify negative counts while retaining enough resolution for a tapered W2 profile; use observed constants for algebraic baseline compensation, not fitted optimization.
""")
```
