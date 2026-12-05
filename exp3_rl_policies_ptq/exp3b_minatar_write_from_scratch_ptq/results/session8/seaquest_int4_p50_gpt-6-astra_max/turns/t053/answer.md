The calibrated escape candidate scored 30.43, again without improving on the supported checkpoint. Its safe-diver movement probabilities are also much higher than the checkpoint’s roughly 58%, so the escape repair has changed ordinary pursuit as well as emergencies. I’ll test a small downward adjustment to both movement logits in submerged states, while retaining the relative preference between escape routes. This uses a spare unit to provide a finer offset than the coarse output-bias grid allows.
```python
# Hypothesis: restoring moderate pursuit probabilities will retain the emergency-route repair without excess movement.
import numpy as np, json

tr=json.load(open("pass_29/traces.json"))
for ep in tr["episodes"]:
    s=ep["steps_kept"][-1]
    rows=[r for r,row in enumerate(s["grid"]) if "P" in row]
    print("episode",ep["episode"],"score",ep["score"],"length",ep["length"],
          "last row",rows,"last pUDF",[s["probs"][a] for a in [2,4,5]],"last action",s["action"])

w=load("W2"); b=load("b2"); out=load("W3")
w[0,28]=1
b[28]=1
out[28,2]=1; out[28,4]=1
out[26,2]-=1; out[26,4]-=1
save_edit("W2",w); save_edit("b2",b); save_edit("W3",out)
np.savez("checkpoints/escape_cal1.npz", **{n:load(n) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Pass28/29: escape1_danger3\nCausal: front-left firing .995 (restored), emergency directions1, masked target entry blocked, safe pursuit up.910/down.916. Paired128:30.43(SE1.90), original2.42; gain28.01(SE1.95). No improvement over best5.\n## Candidate escape_cal1\nOn escape1_danger3, spare H2 unit28: W2[0,28]=1,b2[28]=1,W3[28,up/down]=1; subtract1 from W3[26,up/down]. Small negative movement offset underwater, near cancellation at surface. Intended to restore moderate safe-pursuit probability while preserving emergency direction contrast. Plan strengths1 and2.\n")
print("Installed context-specific movement offset, strength1; no output biases changed.")
```
