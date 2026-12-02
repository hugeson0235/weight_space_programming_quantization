**The final integer edits are saved.** The session reported that this version met its scoring criterion; no final numerical score was supplied.

### What I repaired
- **Disconnected danger detection:** The original’s 24 danger detectors had no outgoing connections. I restored their influence, then replaced saturated independent vetoes with comparisons of moving up/down against staying.
- **Lost danger priorities:** I recoded player-position and enemy/trail weights to distinguish immediate destinations, sticky-action lookahead, and near versus far threats. This addresses premature escapes and delayed boundary escapes observed in traces.
- **Broken treasure positioning:** Rounding made treasure above, below, and beside the player produce identical activations. I restored a discrete above/same/below code, consistent approach signals, and corresponding action decoders.
- **Unsafe idle behavior:** A small waiting preference prevents unnecessary movement and resolves ambiguous danger ties. Left/right/fire remain suppressed.

All scales remain fixed. These were targeted integer edits, not training or whole-tensor rescaling.

### Evidence and repair path
The original averaged **0.26 points** in the initial 128-episode test. Reconnecting safety raised performance to **8.94**; repairing treasure processing raised it to **38.27**.

The last candidate evaluated in paired practice episodes scored **47.34 ± 2.22 SE**, versus **0.28** for the original—a paired improvement of **47.05 ± 2.21 SE**. Removing its waiting preference reduced performance to **30.94**, supporting that component’s causal role. Other unsuccessful trials, including removing two-step protection, were rejected.

The final urgency refinement was checked against recorded failure patterns: it preserved sticky-risk vetoes despite tempting treasure, avoided occupied exits, and escaped when an imminent current-row threat outweighed a farther adjacent threat. Ordinary treasure pursuit and waiting remained intact. The session then ended with the success notice.

The repair therefore restores specific lost computations—directional collection, collision avoidance, and threat priority—rather than merely changing policy confidence.