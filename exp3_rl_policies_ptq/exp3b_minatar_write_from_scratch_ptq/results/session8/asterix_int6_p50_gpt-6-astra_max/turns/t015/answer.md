Submitted **105 targeted integer changes** out of 20,486 parameters. All scales remain unchanged.

### What I repaired
- **Excessive preference for no-op:** changed `W3[31,0]` from **6 to 10**. This bottom-row alignment detector is negative when inactive, so the change lowers the ordinary no-op advantage while preserving waiting for aligned bottom-row treasure.
- **Column-dependent treasure decoding:** in first-layer units 24–31, changed the reward/trail staircase from **10/21/31 to 10/20/30**, with matching biases **−31 → −30**. Approaching treasure now cancels its gate bias exactly, instead of incorrectly changing its encoded vertical direction as it moves horizontally.

### Evidence and path
The original policy chose no-op on **95.2%** of baseline steps. Controlled tests showed it usually ignored nearby treasure; some columns also made aligned treasure look above the player.

The **single-connection repair alone** scored **48.98 versus 18.79** over 128 paired episodes: **+30.20 points, SE 1.97**, winning 116 episodes. A weaker correction scored 40.54; a stronger one scored 49.49 but caused more movement. I retained the conservative setting.

After the additional cancellation repair, controlled tests showed **97.9–98.8% correct pursuit** of nearby treasure across both approach directions and the tested columns. Aligned treasure correctly produced waiting, departing treasure did not attract the player, and tested emergency escapes remained intact.

The session ended after that verification. The **48.98 measurement belongs to the offset-only checkpoint**, not a separate rollout of the final combined edit. The final changes address both demonstrated causes: suppressed pursuit and corrupted treasure-row decoding.