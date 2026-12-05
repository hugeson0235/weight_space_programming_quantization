Removing the waiting preference drops the score from 47.34 to 30.94, a difference much larger than the combined sampling error. I’ll restore it. For the next safety repair, I’ll distinguish far and near enemies in the horizontal filters and use different thresholds for movement and staying, so a nearby collision outranks a distant warning. I’ll also strengthen the relative comparison just enough that the weaker two-step warning still defeats treasure pursuit; the diagnostic states will check that balance before play.

```python
# Hypothesis: separate near/far threat levels and movement/stay thresholds restore urgency while preserving weak sticky-risk vetoes.
import numpy as np
from pathlib import Path

for n in NAMES:
    target=np.load(Path("best_47")/(n+".npy"))
    if not np.array_equal(load(n),target):
        save_edit(n,target)

w1=load("W1").copy()
b1=load("b1").copy()
w1[:,:24]=0
danger_profile=[0,0,2,2,5,5,5,2,2,0]
trail_profile=[0,0,0,-2,-2,-5,-2,-2,0,0]
for r in range(1,9):
    for u in [r-1,r+7,r+15]:
        for c in range(10):
            w1[inp(r,c,1),u]=danger_profile[c]
            w1[inp(r,c,4),u]=trail_profile[c]
    for p in range(1,9):
        up1,up2=max(1,p-1),max(1,p-2)
        dn1,dn2=min(8,p+1),min(8,p+2)
        w1[inp(p,5,0),r-1]=0 if up1==r else (-1 if up2==r else -3)
        w1[inp(p,5,0),r+7]=0 if dn1==r else (-1 if dn2==r else -3)
        w1[inp(p,5,0),r+15]=0 if p==r else -3
b1[:16]=-5
b1[16:24]=-7

w2=load("W2").copy()
w2[:,:2]=0
w2[0:8,0]=2
w2[16:24,0]=-2
w2[8:16,1]=2
w2[16:24,1]=-2
for n,a in [("W1",w1),("b1",b1),("W2",w2)]:
    save_edit(n,a)
Path("urgency2").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("urgency2")/(n+".npy"),load(n))
print("Threat signal: far=2, near=3; player: immediate0, future-1, unrelated-3.")
print("Movement detector b1=-5, stay b1=-7; relative W2 magnitude2; wait preference restored.")
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Pass19: waiting ablation rejected\n"
        "- No-wait version30.94±1.79 vs original.38±.07, length677.\n"
        "- Versus best_47, loss16.40 with combined SE≈2.85. Strong support for waiting tie-break.\n"
        "\n## Current trial urgency2\n"
        "- Restore wait preference and treasure circuit from best_47.\n"
        "- Hazard approach signals: far x2/3 or7/8 ->2; near x4/5 or5/6 ->3; passed0.\n"
        "- Player codes: immediate0, future-1, unrelated-3. Movement b1=-5; stay b1=-7.\n"
        "- Relative W2 magnitude2 ensures weak future/far warnings still compete with treasure while urgency differences remain distinguishable.\n"
        "- Motivated by pass18 terminal states: far-current vs near-future errors and near-current vs far-adjacent delayed escapes.\n"
    )
```
