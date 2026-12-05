Submitted **104 targeted, one-step integer edits**, with all scales unchanged:

- **W1, treasure units 24–31:** changed reward/trail magnitudes **85 → 84** and **127 → 126**, preserving signs.
- **b1, units 24–31:** changed **−127 → −126**.
- All other parameters remain original.

### Diagnosis and repair
The treasure detectors were designed to cancel reward and trail signals into a consistent “approaching treasure” signal. Quantization broke that relationship: the net contribution alternated between **42 and 43 integer steps**, depending on the treasure’s column, against a bias equivalent to **42⅓ steps**. This pushed activations across steep downstream thresholds and distorted pursuit.

The repaired ladder produces exactly **42 steps for approaching treasure and zero for departing treasure**, with a matching bias.

### Evidence and path
- Baseline practice score: **50.31 ± 2.01 SE** over 256 episodes.
- I first tested a separate danger-pooling bias correction. It **lost 6.82 ± 2.31 SE** in paired episodes, so I reverted it completely.
- Controlled treasure probes then confirmed the final repair’s predicted effect: for treasure three rows above, the original up probability varied from **99.9% to 92.4%** across columns; after repair, it was consistently **99.3%**. Ordinary danger responses remained unchanged.

The tool then reported that the edited network played well enough and ended the session. **No final mean score was disclosed.** The retained changes address a demonstrated numerical fault rather than rescaling tensors or broadly altering the policy.