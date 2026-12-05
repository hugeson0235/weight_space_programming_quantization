**The final repair is saved and active.** It changes **419 of 20,486 integers (2.05%)**, with all scales and output biases unchanged. No training or whole-tensor rescaling was used.

### What I repaired
- **Disconnected diver features:** First-layer diver detectors had no surviving downstream connections. I reconnected them to directional gates and softened their activation so pursuit would not overwhelm oxygen-related ascent.
- **Shooting and movement balance:** Restored the left-side enemy-to-fire pathway and calibrated selected gates and small, context-dependent action offsets.
- **Danger masked by divers:** Adjusted paired danger/reward connections to reduce cancellation from nearby divers while preserving isolated fish/submarine signals.
- **Unsafe movement:** Added two-step hazard guards for sticky-action repeats, safer waiting near the surface, and current-danger signals that help distinguish escape directions.

Controlled probes established the intended effects. For example, safe diver-above/below states originally produced **99.6% fire**; the final repair instead chose **up 58.7%** or **down 60.6%**, respectively. Separate probes confirmed dangerous-destination vetoes and preserved shooting at suitable targets. I tested several strengths and rejected alternatives that harmed safety or episode performance.

### Fresh validation after freezing the weights
| Measurement | Result |
|---|---:|
| Edited mean, **768 episodes** | **38.58**, SE **0.81** |
| 95% confidence interval | **37.00–40.16** |
| Median score | **43** |
| Original / edited means, **256 matched episodes** | **2.67 / 38.42** |
| Paired improvement | **+35.75**, SE **1.39** |
| Edited better / worse / tied | **240 / 13 / 3** |

All development episodes were excluded from these validation statistics. The final audit confirmed that the active integers match `submission.npz` and the frozen `best_7` checkpoint.

This is substantial recovery, though still below the supplied full-precision score of 51.3. These measurements are practice-validation results; the unseen scoring result remains unknown.