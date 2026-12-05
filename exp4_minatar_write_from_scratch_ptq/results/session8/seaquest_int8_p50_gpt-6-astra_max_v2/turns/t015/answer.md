**The submitted network changes 26 integers, all in W2.** All other tensors and all scales remain unchanged.

### What changed
- Strengthened 13 existing **two-row-ahead danger connections** from **−4 to −8**.
- Reduced their 13 matching player-row gating weights from **127 to 123**, compensating the safe-state offset. This makes movement more cautious specifically when a sticky repeat could carry the submarine into danger—not everywhere.

### Evidence and path
The original baseline scored **45.23 ± 2.27** over 256 practice episodes. Probes revealed uneven thresholds across otherwise similar row-selection circuits. I tested full- and half-strength threshold corrections, but their paired gains were inconclusive: **+2.05 ± 3.50** and **−1.53 ± 3.30**. Those edits were discarded.

A baseline death provided a more concrete target: the submarine moved from row 6 toward a dangerous row 8, then died consistently with a sticky repeat. Its existing look-ahead penalty was overwhelmed by attraction signals.

The final edit changed that exact configuration’s **down probability from 0.533 to below 0.001**. Nearby variants fell from **0.828 to below 0.001**. Safe-state behavior stayed close—for example, empty-row fire probability changed from **0.798 to 0.802**—and the tested diver-attraction and low-oxygen responses remained strong.

### Expected benefit
The repair should prevent avoidable sticky-action collisions while preserving the established firing, diver-collection, and surfacing strategy.

The session reported that the saved network met its scoring criterion and stopped early. No numerical final score was provided, and the early stop prevented a separate paired practice evaluation of this final candidate.