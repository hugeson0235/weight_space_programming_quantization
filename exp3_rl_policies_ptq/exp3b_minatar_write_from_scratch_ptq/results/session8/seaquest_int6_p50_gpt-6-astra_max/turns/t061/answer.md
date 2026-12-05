The neutral calibration failed the episode test: 33.75 versus 31.25, far below the saved candidate’s approximately 45.5 average. Removing the directional drift also reduced movement substantially, so that drift appears useful for searching or positioning even though its exact size reflects rounding. I will discard the calibration and restore the validated candidate. The next test is narrower: a small conditional oxygen bonus intended to resolve fire-versus-surface conflicts without changing ordinary movement.
```python
# Hypothesis: a weak conditional oxygen relay resolves residual emergency fire competition without erasing useful normal-row preferences.
import numpy as np
z=np.load("candidates/best_K1.npz")
for n in NAMES: save_edit(n,z[n])
w2=load("W2"); b2=load("b2"); w3=load("W3")
w2[24,26]=3
b2[26]=2
w3[26,2]=2
save_edit("W2",w2); save_edit("b2",b2); save_edit("W3",w3)
np.savez("candidates/oxygen2_K1.npz",**{n:load(n) for n in NAMES})
print("New relay: existing oxygen detector H1[24] -> H2[26] -> up.")
print("Integers: W2[24,26]=3, b2[26]=2, W3[26,up]=2.")
print("All normal row preferences restored from K1.")
with open("notes.md","a") as f:
    f.write("\n## Forward34–35: Lneutral rejected\n"
            "- READ confirmed uniform safe firing while preserving pursuit, boundary evasion, and surfacing controls.\n"
            "- Paired128: original31.25, edited33.75; +2.50±3.63 SE. Markedly below K1; action movement fell from~14% to~11%.\n"
            "- Conclusion: erasing the neutral drift is not beneficial; symmetry was not sufficient evidence of a useful repair. Restored K1.\n"
            "## Current M2: weak conditional oxygen relay on K1\n"
            "- W2[24,26]=3, b2[26]=2, W3[26,up]=2. Uses previously unused H2[26].\n"
            "- Earlier standalone relay4 was suggestive, relay8 failed. Here strength2 targets the residual same-row-diver emergency conflict, with minimal normal-state effect.\n"
            "- Saved oxygen2_K1.npz. 15 forward passes remain.\n")
```
