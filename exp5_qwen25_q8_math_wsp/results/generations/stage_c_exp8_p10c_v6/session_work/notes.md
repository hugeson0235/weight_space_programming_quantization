# Native Q8 math repair experiment

Constraints: no training, no surrogate model execution, no activation access; only internal native-Q8 weight edits. All final gains require held-out paired evidence.

Forward budget: 0/10 used. No edits.
Plan: stratified diagnostic generation; inspect failures and static weights; causal candidate tests at multiple strengths; independent paired confirmation.

## Pass 1: original diagnostic (128 problems x 2)
Accuracy 117/256 = 45.70%; GSM8K 83/128 = 64.84%; MATH 34/128 = 26.56%.
Mean 906.69 tokens; 134 wrong-answer, 2 finished without answer, 3 cutoffs (1.17%).
Thus repetition/nontermination is NOT the dominant observed failure; focus on wrong reasoning/calculation.
Forward budget: 1/10. Edits: none.

## Static localization hypothesis
Failure excerpts show mistaken quantity binding, discount/complement confusion, and incorrect propagation of intermediate conditions. Simple extracted arithmetic equalities are mostly correct (GSM correct 0/135 bad; wrong 1/74 flagged).
Static parameter-only OV contractions identify layer 21 head 9 as an outlier: centered digit-copy score -0.1640 versus word-copy -0.0493; next-most-negative digit head -0.0460. Layer 21 head 12 instead copies digits (+0.0443). No activation claims are made.
Hypothesis: excessive digit-specific copy suppression interferes with retaining/reusing exact quantities, potentially compounded by fixed presence penalty. Test only the digit-contrast output component of 21.9; preserve nonnumeric outputs and all other heads. Need causal token-level and generation tests.

## First causal intervention, pre-registered prediction
Teacher-forced requests (48 texts and reduced 16 texts) both failed filesystem-capacity validation, consuming zero passes; /work has only 1.37 GB free. Use paired generation instead.
Head 21.9 has negative contrast for all ten digits and nine nonzero negative digit-circuit eigenvalues. Its digit-output span is rank 9 and only 1.486% of that head's weight energy.
Candidate A(alpha): O[21][:,576:640] -= alpha * P_digit * O_original[21][:,576:640], P_digit the orthogonal projector onto centered final-norm-weighted digit embedding contrasts. No output-layer/norm edits; no tensor-wide scaling; no inference simulation.
First alpha=1.0 removes this head's digit-specific output, leaving the other 13 heads unchanged. Prediction: better reuse of correct quantities and improved paired math accuracy, not merely shorter answers. Subsequent strengths will test a dose response. Candidate information: {"alpha": 1.0, "relative_tensor_change": 0.02983361855149269, "relative_head_change": 0.12190987914800644, "outside_head_max_change": 0.0, "native_digit_copy_score": -3.469631248975702e-09}
Forward budget remains 1/10.

## Pass 2 (files gen_4): alpha=1.0 paired diagnostic
Original 117/256=45.70%; edited 109/256=42.58%; delta -3.125 pp, paired SE 2.337 pp; 13 rescued, 21 regressed. GSM -5.47 pp; MATH -0.78 pp. Mean tokens 906.69 -> 703.64; cutoffs 3 -> 2.
The initial beneficial-suppression-removal prediction is NOT supported; shorter output is not a gain. Candidate backed up for comparison, not accepted. Inspect reversals and test the opposite direction to establish whether this digit-suppression circuit is instead underpowered/useful.
Forward budget 2/10.

## Opposite-direction causal test (alpha=-1.0)
Ablation regressions include copying future age 25 into the current-age slot (25-25 instead of 25-12), omitting already-computed stages, and reusing intermediate rather than final quantities. Rescues also occur, so the mechanism is not yet established.
Test doubling the same rank-9 negative digit-copy component, all else fixed. Prediction: fewer incorrect operand substitutions / ignored changes and higher paired accuracy. This is a direct, pre-specified strength test, not loss fitting. {"alpha": -1.0, "relative_tensor_change": 0.02983361855149269, "relative_head_change": 0.12190988659858704, "outside_head_max_change": 0.0, "native_digit_copy_score": -0.32790255546569824}

## Pass 3 (files gen_5): alpha=-1.0 paired diagnostic
Edited 119/256=46.48%; delta +0.781 pp, SE 2.541 pp; 22 rescued, 20 regressed. GSM unchanged at 64.84%; MATH 28.13% (+1.56 pp). Mean length 564.36; one cutoff. The gain is much smaller than its SE: NOT evidence of improvement and NOT accepted.
Checkpoint /work/candidate_alpha_minus1 retained only as a candidate.
Next alpha=-3.0 multiplies this specific rank-9 component by four, testing a larger dose while preserving all other heads and orthogonal output directions. {"alpha": -3.0, "relative_tensor_change": 0.08950085192918777, "relative_head_change": 0.3657301664352417, "outside_head_max_change": 0.0, "native_digit_copy_score": -0.6558050513267517}
Forward budget: 3/10.

## Pass 4 (files gen_6): alpha=-3.0 paired diagnostic
Edited 109/256=42.58%; delta -3.125 pp, SE 2.814 pp; 25 rescued, 33 regressed. No reliable beneficial dose response: candidate family not established. All changes are still exploratory; no accepted edit.
Investigating whether constant value-bias leakage confounded the static copy interpretation before selecting a different circuit. Forward budget 4/10.

## Second circuit hypothesis: head 18.2 content retrieval
The digit-only 21.9 family did not yield a reliable gain at alpha +1, -1, -3; reverted it.
Value-bias analysis found <1% of those projected weights bias-dependent, so bias leakage does not adequately explain the failed hypothesis.
Failures involve relational qualifiers (current/future, total/each, increase/decrease, original/remaining), not mainly digit identity. Static OV contrasts over 12 such word pairs plus digits nominate layer 18 head 2: digit-copy +0.0378, relation-copy +0.0758, generic-word copy +0.0358. It ranks first on digit+relation-word copy among positive paths (0.0777 versus runner-up 0.0586).
New edit amplifies ONLY content-dependent output of head 18.2, preserving the constant value-bias contribution and all other heads: O_h += gain * O_h * (I - normalized_vbias*normalized_vbias.T). Start gain=0.5 (1.5x); test another strength before independent validation. Prediction: better retention/application of problem conditions, not early termination.
{"gain": 0.5, "nominal_content_multiplier": 1.5, "relative_tensor_change": 0.16755203902721405, "relative_head_change": 0.49875685572624207, "constant_value_bias_change_norm": 7.379662037010348e-08, "outside_head_max_change": 0.0}
No accepted edit. Forward budget 4/10.

## Pass 5 (files gen_7): head18.2 content x1.5
Edited 107/256=41.80%; delta -3.906 pp, SE 2.456 pp; 19 rescued, 29 regressed. GSM 64.06% (-0.78 pp); MATH 19.53% (-7.03 pp). Mean length 693.48, one cutoff. The proposed retrieval amplification is not supported. Test the opposite gain=-0.5 (half content contribution) to determine whether excessive copying is instead the failure mechanism. Keep constant value bias fixed; no other edits.
{"gain": -0.5, "nominal_content_multiplier": 0.5, "relative_tensor_change": 0.16755205392837524, "relative_head_change": 0.49875685572624207, "constant_value_bias_change_norm": 6.984572564761038e-08, "outside_head_max_change": 0.0}
Forward budget 5/10. No accepted edit.

## Pass 6 (files gen_8): head18.2 content x0.5
Edited 101/256=39.45%; delta -6.25 pp, SE 2.882 pp; 20 rescued, 36 regressed. GSM 53.91%; MATH 25.00%; mean tokens 1073.50; 5 cutoffs. Rejected.
Both head18.2 strength directions hurt, so there is no justification for changing this head.
Wrong-given-number answer proxy was rare (3/188 eligible original samples) and does not explain the broad error category; mechanistic claims must remain limited.

## Locked final validation plan (before any held-out generations)
Five exploratory candidates tested on the SAME 128 diagnostic problems / 256 samples. Only head21.9 rank-9 digit component x2 (alpha=-1) was nonnegative (+0.781 pp, SE 2.541), which is not sufficient evidence. Freeze it now, without further tuning, and use all four remaining passes for 1024 disjoint held-out problem pairs, 512 GSM + 512 MATH. Acceptance: pooled gain >2 paired SE and no statistically clear source-specific harm; otherwise submit no edit. Do not count diagnostic gains as confirmation or select based on interim held-out results.
{"candidate": "layer21_head9_digit_component_x2", "alpha": -1.0, "validation_splits": ["validation_a", "validation_b", "validation_c", "validation_d"], "total_unique_problem_pairs": 1024, "criterion": "Pooled paired accuracy gain > 2 standard errors; no statistically clear source-specific harm. Otherwise revert.", "hashes": {"model.layers.21.self_attn.o_proj.weight.npy": "b924b6d9f7fa3c0b0f731d9535339608abf39e077942421b38f87bc6a8666501"}}
Forward budget 6/10. Current edit is an unaccepted validation candidate only.

## Pass 7 (files gen_9): held-out A, frozen alpha=-1
Original 100/256=39.06%; edited 89/256=34.77%; delta -4.297 pp, paired SE 2.429 pp; 14 rescued, 25 regressed. GSM +0.781 pp; MATH -9.375 pp. This does not support keeping the edit. Continue the fixed 1024-pair protocol without retuning or replacing the candidate; final decision remains based on the pre-registered rule.
Candidate file hash verified unchanged. Forward budget 7/10.

## Pass 8 (files gen_10): held-out B, unchanged candidate
Original 118/256=46.09%; edited 112/256=43.75%; delta -2.344 pp, SE 2.819 pp; 23 rescued, 29 regressed. GSM unchanged; MATH -4.688 pp. A+B combined: original 218/512, edited 201/512, delta -3.320 pp. No retuning; complete the remaining two preselected batches. Forward budget 8/10.

## Pass 9 (files gen_11): held-out C, unchanged candidate
Both original and edited 109/256=42.58%; delta 0.000 pp, SE 2.596 pp; 22 rescued, 22 regressed. Both sources also unchanged in aggregate accuracy. A+B+C: original 327/768, edited 310/768; delta -2.214 pp. No evidence for acceptance; finish pre-registered batch D without any weight changes. Forward budget 9/10.
