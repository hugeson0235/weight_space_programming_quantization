The one-unit offset scored 34.15, essentially matching the earlier checkpoint rather than improving it. That supports the idea that moderate pursuit is preferable to the faster version, but it does not yet establish a benefit from the added escape circuitry. I’ll test the promised stronger offset and check whether urgent surfacing or threat escape becomes too hesitant. The episode test will determine whether additional caution helps or merely slows collection.
```python
# Hypothesis: a second unit of movement suppression may reduce risky pursuit, but must not impair oxygen recovery or escape.
import numpy as np, json

q=load("W3")
q[28,2]=2; q[28,4]=2
q[26,2]-=1; q[26,4]-=1
save_edit("W3",q)
np.savez("checkpoints/escape_cal2.npz", **{n:load(n) for n in NAMES})
tr=json.load(open("pass_31/traces.json"))
for ep in tr["episodes"]:
    steps=ep["steps_kept"]
    last=steps[-1]
    rows=[r for r,row in enumerate(last["grid"]) if "P" in row]
    print("episode",ep["episode"],"score",ep["score"],"length",ep["length"],
          "recorded",len(steps),"last row",rows,
          "oxygen>=20?", "G" in last["grid"][9].split("|")[0],
          "last pUDF",[last["probs"][a] for a in [2,4,5]])
with open("notes.md","a") as f:
    f.write("\n## Pass30/31: escape_cal1\nCausal: pursuit .587/.606, emergency route preference1, front-left fire.999, urgent-current-diver up.991. Paired128:34.15(SE1.99), original2.72, gain31.43(SE2.07). Similar to best5; save as alternative, not clear improvement.\n## Candidate escape_cal2\nDouble only the fine movement offset (W3 unit28 up/down2; unit26 up=-1,down=0). Test pursuit/oxygen/escape tradeoff.\n")
print("Fine movement offset strength2 saved.")
```
