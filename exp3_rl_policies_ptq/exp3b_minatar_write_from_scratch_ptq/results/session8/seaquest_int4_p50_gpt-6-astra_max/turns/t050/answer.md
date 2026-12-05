The escape-input candidate scored 32.27, so it has not clearly improved on the 34.51 checkpoint, although it remains far better than the original. The probe results suggest that firing opportunities may be lost when weak peripheral danger starts driving movement. I’ll move the danger-detector biases from −2 to −3 while retaining the escape connections. This should reduce responses to weak signals while leaving central threats strong enough to select a safe escape.
```python
# Hypothesis: a slightly stricter danger threshold retains emergency route selection without fleeing shootable peripheral enemies.
import numpy as np

q=load("b1")
q[16:24]=-3
save_edit("b1",q)
np.savez("checkpoints/escape1_danger3.npz", **{n:load(n) for n in NAMES})
with open("notes.md","a") as f:
    f.write("\n## Pass26/27: escape1\nMirrored immediate-vs-two-step danger probes choose safe first step with probability1; low-O emergency escape retained. But left enemy c3 fires only.514 and c7 right enemy now triggers escape. Paired128:32.27(SE1.89), original2.09, gain30.19(SE1.93). Not clearly better than best5. Checkpoint escape1.npz retained for analysis.\n## Candidate escape1_danger3\nEscape1 plus b1[16:24] -2 -> -3. Aim: preserve strong central-danger escape drive but remove peripheral c3/c7 overreaction; causal controls next.\n")
print("Changed only eight danger biases from escape1; best_5 remains supported fallback.")
```
