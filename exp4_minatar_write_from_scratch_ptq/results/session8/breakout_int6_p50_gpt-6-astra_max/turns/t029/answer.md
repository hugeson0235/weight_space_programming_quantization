The final integer edits are saved. **All scales, biases, direction-detector weights, and output-layer weights remain unchanged.**

### What I repaired
- **Restored dead position-error units 0–3.** Their inputs had all rounded to zero. They now compare paddle position with wall-reflected catch targets, including anticipatory targets while the ball rises.
- **Repaired the comparator gains.** Magnitudes 31 and 14 overpowered the direction gates; magnitude 2 failed on weakened upward-direction activations. Magnitude **4** passed both direction-selection and alignment checks.
- **Added a narrow late-catch tolerance.** Two spare first-layer units provide separate lower-bound comparisons. On the final two descending rows, the network accepts either valid catch cell instead of making unnecessary corrections vulnerable to sticky actions.

### Evidence and progression
The original chose no-op throughout practice and scored **0.53 ± 0.06**. Restoring comparisons raised the mean to **3.55**; correcting their activation margins raised it to **16.99**. Anticipatory positioning then achieved **482.89 ± 25.38** over 128 practice episodes, with a paired improvement of **+482.37 ± 25.38** over the original. Every edited episode did better, and 37 reached the 10,000-step limit.

I also tested—and rejected—a centerward-target variant: it survived longer but stalled before clearing the first board, scoring only **27.28**. The final refinement instead preserves the successful targets and addresses late overshoot observed in recorded failures. All ten targeted interval probes behaved as predicted.

The **482.89** mean belongs to the checkpoint before that final refinement; I did not obtain a separate practice mean for the submitted version. After its diagnostic read, the session reported that the edited network played well enough on the scoring episodes and ended.