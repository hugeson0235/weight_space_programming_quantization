### Final edits
I changed **274 integer entries**, leaving every scale and bias unchanged:

- **Diver detection and pursuit:** changed the signed input weights of diver units 9–15 from ±31 to ±16, retaining their strongly negative biases. Replaced the flattened distance profile with **[3, 2, 1, 0, …]** and compensated its absent-diver offsets through row-gating connections. This restores distance ordering without making bullet-only rows produce large negative attraction signals.
- **Output balance:** increased four selected W3 entries from 23 to 24, correcting accumulated inactive-unit offsets that favored firing/downward movement over ascent.
- **Right-side warning:** increased eight danger weights at column 7 from 19 to 20, providing slightly earlier warning without disrupting left-side shooting.

No whole tensor was rescaled.

### Evidence
Controlled probes of the final network showed:
- Pursuit of a diver three rows below increased from essentially zero to **73.6%** in the tested row-4 state.
- With low oxygen and a same-row diver, ascent increased from **16.7% to 99.4%**.
- Close-bullet evasion remained essentially certain, and empty-water behavior was preserved.

The closest fully PLAY-tested predecessor—identical except for diver input magnitudes of 17 rather than 16—averaged **48.32 versus 31.84** over **256 matched practice episodes**, a paired gain of **16.48 ± 2.71 standard error**.

The final one-step weakening received controlled READ tests but no separate practice PLAY batch before the session reported that the edited network played well enough on the scoring episodes. No final numerical scoring mean was provided.

### Path to the repair
I rejected broad firing suppression, excessive danger sensitivity, strong oxygen forcing, and neutral-row equalization when their episode results failed to support them. Earlier softened diver detectors also exposed unsafe bullet interactions; preserving the original negative clamp avoided that failure.

The retained repair therefore targets three demonstrated problems: flattened diver-distance ordering, accumulated output offsets, and a narrowly localized warning weakness. The results support a substantial improvement, though the network still has difficult multi-diver masking and surfacing cases.