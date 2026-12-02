### Submitted edit
Changed **only two of 20,486 integers** in `W1`, both from **37 → 26**:
- Player at `(1,5)` → hidden unit **16**
- Player at `(8,5)` → hidden unit **23**

All scales and other parameters remain unchanged.

### Diagnosis and evidence
These units detect danger in the player’s current row at the top and bottom boundaries. Their excessive player contribution saturated the detectors, causing an approaching enemy to rank as more dangerous than moving directly into an adjacent enemy.

Baseline traces showed this fatal choice. Controlled probes confirmed it, and the final edit corrected the ranking:

| Boundary trap | Original safe no-op probability | Edited |
|---|---:|---:|
| Bottom edge | 15.7% | **99.3%** |
| Top edge | 11.0% | **99.0%** |

Interior controls were unchanged. Imminent same-row threats still triggered escape with probability approximately 1, and the tested treasure-holding behavior remained intact.

### How I arrived here
I inspected the danger and treasure circuits, examined baseline deaths, and reproduced the boundary failure with controlled inputs. A weaker **37 → 31** intervention changed the predicted behavior but showed **no established episode-score gain**: +0.05 ± 1.63 in 128 paired episodes. The stronger, localized reduction resolved the controlled failures much more decisively.

The tool then ended the session because the edited network met its scoring criterion. It stopped before a paired practice-play estimate for this exact final version, so I cannot report its numerical score gain. The causal evidence supports the repair: it preserves immediate-threat avoidance while preventing demonstrated, avoidable boundary deaths.