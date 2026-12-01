# Reproducing Tool-Free Weight-Space Programming for PTQ with GPT-6.2 Astra

**Reference paper:** Steffen Urban, *"Can a Frontier LLM Repair a Quantized Network by Tool-Free Weight-Space Programming?"* ([arXiv:2611.33031](https://arxiv.org/abs/2611.33031), Nov 2026; upstream repository [`urbste/weight-space-programming-ptq`](https://github.com/urbste/weight-space-programming-ptq)).  
**Evaluated model:** `gpt-6.2-astra` (`reasoning.effort = "high"`, `tools = []`, via Letsur AI Gateway `/v1/responses`).

---

## Executive Summary

We reproduced all four core 4-bit post-training quantization (PTQ) protocols (**P1–P4**) of `arXiv:2611.33031` on the exact pretrained 20,280-parameter CIFAR-10 `SmallCNN` checkpoint (`FP32 = 81.42%`, per-channel symmetric int4 `RTN = 60.39%`) using **`gpt-6.2-astra`** with **all tools strictly disabled at the API level (`tools: []`)**, zero data, and zero forward passes.

**GPT-6.2 Astra outperforms every Claude model reported in `arXiv:2611.33031` across all four protocols — with zero re-emits, zero invalid edits, and `114/114` valid rows raw on both direct-quantization protocols — for a total API cost of \$25.40 across all four runs combined:**

1. **P2 (Layer-by-layer editing, 11 chunks): `80.06%` test (`+19.67 pp` vs. RTN, `92.22%` FP32 agreement)** — surpassing not only Claude Opus 5.5 P2 (`77.95%`, `+2.11 pp`), but also **exact kernel balancing in code** (`77.80%`, `+2.26 pp`), **SQuant-K+C** (`79.06%`, `+1.00 pp`), and **kernel balancing + oracle validation-mean bias correction** (`79.68%`, `+0.38 pp`), coming within **`0.65 pp` of calibrated AdaRound** (`80.71%`, trained on 1,024 CIFAR-10 images) and **`1.36 pp` of FP32** (`81.42%`).
2. **P1 (Whole network, single reply): `75.33%` test (`+14.94 pp` vs. RTN)** — beating the best Claude P1 result (Sonnet 5.5 `64.37%`) by **`+10.96 pp`** in a single tool-free response (`662/662` valid edits across `conv1`–`conv4` and `fc`).
3. **P3 (Raw float weights only, no RTN shown, no accuracy gap stated): `77.84%` test (`+17.45 pp` vs. RTN, `114/114` valid rows)** — overturning the paper's Section 7 conclusion that frontier LLMs only discover rounding corrections when shown RTN and told it fails. GPT-6.2 Astra spontaneously combined outlier scale clipping (`+8.65 pp`) with hand-executed kernel balancing and shift-invariant `fc` quantization (`+8.80 pp` on top) while writing all 20,280 int4 codes from scratch — beating Opus 5.5 P3 (`60.58%`) by **`+17.26 pp`** and matching exact kernel balancing (`77.80%`).
4. **P4 (Raw float weights + BatchNorm stats): `79.53%` test (`+19.14 pp` vs. RTN, `114/114` valid rows)** — beating Claude Fable 5.2 P4 (`69.97%`) by **`+9.56 pp`** and even surpassing SQuant-K+C (`79.06%`) purely from raw float weights, with rounding decisions contributing **`+13.26 pp`** above exact RTN at Astra's own scales (`66.27%`).

Beyond kernel balancing (SQuant-K), mechanistic diagnostics reveal **four distinct weight-space optimization techniques** invented and executed by hand by GPT-6.2 Astra:
- **Per-output-channel error balancing (SQuant-C)** in `conv1`–`conv4`, slashing `mean |E_ch|` on `conv3`/`conv4` by 2.4–2.5× below exact kernel balancing.
- **RGB cross-channel spatial error cancellation in `conv1`** (`rgb_corr_ratio = 0.588` in P2 vs. `1.076–1.106` for RTN/KB/SQuant/Opus), exploiting natural-image R/G/B correlation to push `conv1` output SNR to **`24.94 dB`** (`+4.66 dB` over Exact KB and Opus 5.5 P2) and cut `conv1` relative MSE by **3.2×**.
- **Logit shift-invariant `fc` requantization** (P1, P2, P3): subtracting a shared per-input-feature offset across all 10 class rows (mathematically `argmax`-invariant) to shrink `fc` scales and lift mean-centered `fc` isolated SNR to **`24.70 dB`** (P2) vs. `21.63 dB` (Exact KB / SQuant-K+C).
- **Cross-layer `ReLU + GAP` positive-homogeneity scale absorption** (P1): absorbing per-`fc`-column rescaling factors backward into `conv4`'s 48 scales and biases, shrinking `fc` step sizes to a median **`0.331×`** of RTN (~1.6 extra effective bits of resolution) for `+1.89 pp` on top of conv edits.

---

## 1. Setup & Verification

- **Network & Checkpoint:** Identical `SmallCNN` (`conv1` 3→8, `conv2` 8→16, `conv3` 16→32, `conv4` 32→48, `fc` 48→10; 20,280 weights, 114 output rows, BN folded) from `urbste/weight-space-programming-ptq` (`checkpoints/small_e500.npz`, `exports/rtn_int4.npz`, `exports/val_idx.npy`, `exports/fp32_test_preds.npy`).
- **Dataset:** CIFAR-10 (`cifar-10-python.tar.gz`, verified MD5 `c58f30108f718f92721af3b95e74349a`).
- **Level 1 Scorer Parity Check:** Scoring the upstream saved Claude replies via `llm/score.py` reproduced every paper Table 4 number to the hundredth of a percent: Opus P1 = `64.07%`, Opus P2 = `77.95%`, Opus P3 = `60.58%`, Fable P4 = `69.97%`.
- **API & Tool-Free Harness (`runner/run_letsur.py`):**
  - Endpoint: `https://gw.letsur.ai/v1/responses` (`stream: true`, `tools: []`, `reasoning: {"effort": "high", "summary": "auto"}`).
  - Prompts: Exact character-for-character match to upstream `llm/run_cli.sh` message-delivery format (removing the file-reading / "No tools" bullet since tools are disabled at the API level).
  - Multi-turn continuity: Single conversation per protocol via `previous_response_id` (retaining full server-side turn context and reasoning state, achieving 85–91% prompt-cache hit rates across P2–P4).
  - Recovery / Audit: Configured with 1× logged re-emit on missing/incomplete chunk blocks and P3/P4 missing-row follow-up (`request_missing_rows.py` rules), **neither of which ever needed to trigger** — all 56 API turns across P1–P4 completed cleanly on the first attempt with zero interventions and `114/114` valid rows raw on P3 and P4.

---

## 2. Main Results (Table 4 Reproduction)

![Table 4 Comparison](figures/table4_comparison.png)

| Protocol | Model / Method | Changed / Valid | Val (%) | Test (%) | Δ RTN (pp) | FP32 Agree (%) | What the model did |
|---|---|---:|---:|---:|---:|---:|---|
| **Reference** | FP32 | — | 82.14 | **81.42** | +21.03 | 100.00 | Unquantized baseline |
| *(code)* | AdaRound (1k train imgs) | 2,718 weights | — | **80.71** | +20.32 | — | Learned rounding with calibration data |
| *(code)* | GPTQ (1k train imgs) | — | — | **80.66** | +20.27 | — | Second-order calibrated rounding |
| *(code)* | KB + Bias Corr.† (val means) | 1,495 weights + bias | — | **79.68** | +19.29 | — | Exact KB + oracle validation-mean bias shift |
| *(code)* | SQuant-K+C (no data) | 1,490 weights | 79.24 | **79.06** | +18.67 | — | Kernel + channel balancing (data-free SOTA) |
| *(code)* | Exact Kernel Balancing | 1,495 weights | 78.32 | **77.80** | +17.41 | — | SQuant-K on conv + fc rows (no data) |
| *(code)* | RTN int4 | — | 60.38 | **60.39** | 0.00 | 64.86 | Per-channel symmetric round-to-nearest |
| **P1** | Claude Opus 5.5 | 11 weights | 63.98 | 64.07 | +3.68 | 69.13 | Kernel balancing, `conv1` only |
| *(whole net,* | Claude Sonnet 5.5 | 13 weights | — | 64.37 | +3.98 | — | Kernel balancing, `conv1` only |
| *1 answer)* | Claude Haiku 5.5 | `fc` rows | — | 62.18 | +1.79 | — | Balances `fc` row sums |
| | **GPT-6.2 Astra (`high`)** | **662 lines / 976 wts** *(0 invalid)* | **75.78** | **75.33** | **+14.94** | **83.90** | **Kernel bal. (`conv1–4`) + cross-layer `conv4↔fc` scale absorption + shift-invariant `fc`** |
| **P2** | Claude Opus 5.5 | 1,364 weights | 78.62 | 77.95 | +17.56 | 87.65 | Kernel balancing across all 2,200 conv kernels |
| *(11 chunks,* | Claude Sonnet 5.5 | 0 | 60.38 | 60.39 | ±0.00 | 64.86 | Declined edits |
| *edit RTN)* | Claude Haiku 5.5 | 74 wts, 11 scales | — | 59.90 | −0.49 | — | Rescaled 11 rows by 0.9× |
| | **GPT-6.2 Astra (`high`)** | **1,652 lines / 1,996 wts** *(0 invalid)* | **79.98** | **80.06** | **+19.67** | **92.22** | **Kernel + channel bal. + `conv1` RGB cancellation + residual biases + shift-invariant `fc`** |
| **P3** | Claude Opus 5.5 | 111 / 114 rows | 60.64 | 60.58 | +0.19 | 64.92 | Plain RTN + mild `conv4` clipping |
| *(float only,* | **GPT-6.2 Astra (`high`)** | **114 / 114 rows** *(0 fallback)* | **78.54** | **77.84** | **+17.45** | **88.21** | **Outlier scale clipping + spontaneous kernel bal. + `conv1` RGB cancel + shift-invariant `fc`** |
| *19 chunks)* | *(exact RTN at Astra P3 scales)* | — | *69.04* | *69.04* | *+8.65* | — | *Isolates scale gain (`+8.65 pp`) vs. rounding gain (`+8.80 pp`)* |
| **P4** | Claude Fable 5.2 | 114 / 114 rows | 69.92 | 69.97 | +9.58 | 74.59 | Mild row-wise outlier clipping, BN unused |
| *(float + BN,* | Claude Opus 5.5 | 108 / 114 rows | 62.16 | 63.26 | +2.87 | — | Clips `conv4` & `fc` outliers, BN unused |
| *19 chunks)* | Claude Sonnet 5.5 | 39 / 114 rows | — | 59.23 | −1.16 | — | Mostly invalid lengths / shifted codes |
| | Claude Haiku 5.5 | 19 / 114 rows | — | 59.96 | −0.43 | — | Mostly wrong lengths, else copies RTN |
| | **GPT-6.2 Astra (`high`)** | **114 / 114 rows** *(0 fallback)* | **79.82** | **79.53** | **+19.14** | **90.13** | **Stronger outlier clipping + full kernel bal. + `conv1` RGB cancel + row-balanced `fc`** |
| | *(exact RTN at Astra P4 scales)* | — | *66.70* | *66.27* | *+5.88* | — | *Isolates scale gain (`+5.88 pp`) vs. rounding gain (`+13.26 pp`)* |

---

## 3. Mechanistic Analysis: How GPT-6.2 Astra Beat Data-Free SOTA

### 3.1 P2 Cumulative Recovery, Layer-Wise SNR, and Error Sums

![P2 Recovery and SNR](figures/p2_recovery_and_snr.png)

![Kernel Error Sum Distributions](figures/kernel_error_sums.png)

Applying GPT-6.2 Astra's P2 edits cumulatively layer by layer produces the trajectory **`60.39 → 63.38 (conv1) → 68.70 (conv2) → 74.38 (conv3) → 79.24 (conv4) → 80.06% (fc)`**, pulling cleanly ahead of both exact kernel balancing (`77.80%`) and Claude Opus 5.5 P2 (`77.95%`) from `conv3` onward.

Because GPT-6.2 Astra uses logit shift-invariance on `fc` in P1–P3 (adding a uniform per-image constant across all 10 class logits, which leaves `argmax` and softmax mathematically identical), raw uncentered logit SNR is misleading; we report **shift-invariant mean-centered logit SNR** (`fc*`, subtracting the per-image mean logit) alongside per-layer conv SNR:

| Layer | RTN (acc / iso) | Exact KB (acc / iso) | SQuant-K+C (acc / iso) | Opus 5.5 P2 (acc / iso) | **Astra P2 (acc / iso)** | **Astra P3 (acc / iso)** | **Astra P4 (acc / iso)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `conv1` | 18.61 / 18.61 | 20.28 / 20.28 | 21.42 / 21.42 | 20.28 / 20.28 | **24.94 / 24.94** | 24.16 / 24.16 | 22.71 / 22.71 |
| `conv2` | 12.77 / 17.42 | 17.36 / 20.88 | 18.57 / 21.09 | 17.72 / 21.32 | **20.06 / 22.01** | 19.45 / 21.55 | 18.97 / 21.44 |
| `conv3` | 7.98 / 13.72 | 11.49 / 16.21 | 12.50 / 16.90 | 12.40 / 16.37 | **13.61 / 17.18** | 12.82 / 16.93 | 13.11 / 17.07 |
| `conv4` | 6.83 / 16.80 | 10.57 / 19.20 | 11.69 / 19.33 | 11.76 / 19.19 | **12.63 / 19.45** | 11.90 / 19.58 | 12.17 / **19.95** |
| `fc*` (centered) | 3.50 / 17.93 | 11.88 / 21.63 | 11.91 / 21.63 | 12.82 / 17.93 | **16.23 / 24.70** | 13.52 / 22.71 | 11.98 / 21.48 |

**Astra P2 achieves the highest accumulated AND isolated output SNR of all tested methods on every single layer** (`+3.41 dB` over Opus 5.5 P2 and `+4.32 dB` over SQuant-K+C at the final centered logits!).

---

### 3.2 Component Ablations & Four Algorithmic Discoveries (P1 & P2)

![P1 and P2 Component Ablation](figures/p1_p2_ablation.png)

Decomposing GPT-6.2 Astra's edits in P1 and P2 isolates the contribution of each mechanism:

| Variant | P1 Val / Test (%) | P1 Agree (%) | P2 Val / Test (%) | P2 Agree (%) |
|---|---:|---:|---:|---:|
| RTN int4 baseline | 60.38 / 60.39 | 64.86 | 60.38 / 60.39 | 64.86 |
| `fc` trick only (on RTN conv; incl. `conv4` S/B in P1) | 63.66 / 63.22 | 67.95 | 63.14 / 63.43 | 67.47 |
| Conv `Q` edits only (no bias/scale/`fc` changes) | 73.78 / 73.44 | 80.84 | 79.66 / **79.31** | 90.21 |
| Conv `Q` + Conv `B` only (no `fc`) | 61.14 / 61.95* | 65.12 | 79.40 / 79.24 | 89.83 |
| Conv `Q` + `fc` trick (no extra conv bias in P2) | 75.78 / **75.33** | 83.90 | 80.28 / **79.98** | 91.84 |
| **Full GPT-6.2 Astra** | **75.78 / 75.33** | **83.90** | **79.98 / 80.06** | **92.22** |

*\*In P1, `conv4`'s 48 bias/scale edits are mathematically paired with `fc`'s rescaled columns, so applying `conv4` biases without `fc` breaks scaling and drops to `61.95%`, confirming the cross-layer coupling.*

Why did Astra P2's **Conv `Q` edits alone (`79.31%`)** beat both Exact Kernel Balancing (`77.63%`) and SQuant-K+C (`79.06%`)?

1. **Kernel + Output-Channel Balancing (SQuant-K + SQuant-C):**  
   While Astra P2 matches exact kernel balancing on per-kernel error sums (`mean |E_ker| = 0.249–0.271`, with 1,248 of its 1,592 conv edits matching exact KB identically and only 102/2,200 kernels keeping `|E| > 0.5`), it **simultaneously cancels the output-channel sum `|∑_c E_oc|`** (`mean |E_ch|` drops from `1.01 → 0.40` on `conv3` and `1.30 → 0.54` on `conv4` vs. Exact KB), cutting predicted layer mean-shifts roughly in half (`conv3`: `0.0207 → 0.0132`; `conv4`: `0.0617 → 0.0351`).
2. **Better 3×3 Spatial Dipole Preservation (`conv2`–`conv4`):**  
   Exact KB and SQuant-K+C greedily flip whichever element is nearest a rounding boundary, which increases spatial gradient-moment errors (`[-1, 0, +1]` dipole moments) from `0.543 → 0.663` (`conv2`), `0.592 → 0.629` (`conv3`), and `0.573 → 0.634` (`conv4`). Astra P2 keeps dipole moment errors lower across all three layers (`0.574`, `0.576`, `0.593`), reducing total relative conv MSE (Table 6 metric) to **`0.00995`** vs. `0.01438` (Exact KB) and `0.01262` (SQuant-K+C).
3. **RGB Cross-Channel Spatial Error Cancellation in `conv1` (All Four Protocols!):**  
   Natural CIFAR-10 images have highly correlated R, G, and B channels at each pixel. Measuring `rgb_corr_ratio = RMS(e_R + e_G + e_B) / (√3 · RMS(e))` across the 72 `(o, kh, kw)` positions of `conv1` (`1.0` = independent errors, `< 1.0` = deliberate R+G+B cancellation):

   | Method | `conv1` RGB-sum RMS | Per-weight RMS | `rgb_corr_ratio` | `conv1` Total Rel. MSE | `conv1` SNR (dB) |
   |---|---:|---:|---:|---:|---:|
   | RTN int4 | 0.5256 | 0.2814 | 1.0785 | 0.02017 | 18.61 |
   | Exact KB | 0.5552 | 0.2897 | 1.1063 | 0.01675 | 20.28 |
   | SQuant-K+C | 0.5370 | 0.2883 | 1.0755 | 0.01244 | 21.42 |
   | Opus 5.5 P2 | 0.5552 | 0.2897 | 1.1063 | 0.01675 | 20.28 |
   | **Astra P1** | **0.4465** | 0.2958 | **0.8716** | **0.00999** | **22.31** |
   | **Astra P2** | **0.3329** | 0.3269 | **0.5879** | **0.00529** | **24.94** |
   | **Astra P3** | **0.3449** | 0.3016 | **0.6602** | **0.00649** | **24.16** |
   | **Astra P4** | **0.3284** | 0.2985 | **0.6351** | **0.00850** | **22.71** |

   In P2, Astra spent 30 edits in `conv1` (vs. 13 for KB) to trade a tiny rise in per-weight error (`0.281 → 0.327`) for massive negative cross-channel covariance (`off = -0.05189`), slashing `conv1` output MSE by **3.2×** over Exact KB!
4. **Shift-Invariant `fc` Requantization (P1, P2, P3) & Cross-Layer Scale Absorption (P1):**  
   - In **P2**, Astra subtracted a shared vector across all 10 `fc` rows (preserving `argmax`), shrinking `fc` scales to a median **`0.714×`** of RTN (`0.667×` min) and raising centered `fc*` isolated SNR to **`24.70 dB`** (`+0.67 pp` test accuracy on top of conv edits).
   - In **P1**, Astra went even further: it absorbed per-feature rescaling factors across `conv4`→`ReLU`→`GAP`→`fc` (`48 S` + `48 B` edits on `conv4`), shrinking `fc` scales to a median **`0.331×`** of RTN (`0.249×` min) and adding **`+1.89 pp`** (`73.44% → 75.33%`) in a single response!

---

### 3.3 P3 & P4 Diagnostics: Spontaneous Rounding Optimization from Raw Floats

![P3 and P4 Diagnostics](figures/p3_p4_diagnostics.png)

In `arXiv:2611.33031`, **none** of the four Claude models performed kernel balancing when given only raw float weights (P3) or float weights + BN stats (P4); every Claude gain in P3/P4 came solely from scale clipping (re-rounding at Fable 5.2's scales yielded `69.94%` vs. `69.97%` actual).

**GPT-6.2 Astra breaks this pattern completely in both P3 and P4:**

| Metric | Fable 5.2 P4 | Opus 5.5 P4 | **Astra P3 (float only)** | **Astra P4 (float + BN)** |
|---|---:|---:|---:|---:|
| Valid rows / 114 (raw) | 114 | 108 | **114** | **114** |
| Actual test accuracy (%) | 69.97 | 63.26 | **77.84** | **79.53** |
| Exact `round(w/s)` at LLM's own scales (%) | 69.94 | 63.07 | **69.04** | **66.27** |
| **Pure rounding gain above own scales (pp)** | **+0.03** | **+0.19** | **+8.80** | **+13.26** |
| Median scale ratio (`conv1 / 2 / 3 / 4 / fc`) | .99/.98/.97/.95/.97 | 1.0/1.0/1.0/.96/.97 | .99/.97/.92/.91/.83 | .99/.97/.92/.87/.96 |
| Corr(scale ratio, outlier ratio) `conv2 / 3 / 4 / fc` | −.87/−.71/−.85/−.90 | +.30/−.06/−.76/−.96 | **−.89/−.78/−.82/−.73** | **−.65/−.77/−.77/−.63** |
| `mean |E_ker|` (`conv1 / 2 / 3 / 4`) *(RTN: .59/.71/.68/.73)* | .67/.73/.72/.70 | .61/.70/.70/.70 | **.25/.25/.26/.28** | **.41/.25/.27/.27** |
| Single-layer swap Δ vs. RTN (`c1/c2/c3/c4/fc`, pp) | −2.7/+8.8/−2.0/+2.8/+0.3 | −0.4/+0.3/+0.1/+2.0/+1.5 | **+2.5/+5.7/+8.1/+5.8/+4.4** | **+1.5/+2.9/+7.5/+5.7/+1.9** |
| Without `conv1` rows (test %) | 72.11 | 64.21 | 75.45 | 76.51 |

Key P3/P4 findings:
- **Spontaneous joint scale + rounding optimization:** In both P3 and P4, GPT-6.2 Astra simultaneously clipped outlier rows (`corr = −0.63 to −0.89` across `conv2`–`fc`, reducing diagonal quantization error on `conv4` from `0.01542` to `0.01310` in P3 and `0.01245` in P4) **and** executed per-kernel balancing across all ~2,200 conv kernels by hand (`mean |E_ker| = 0.25–0.28`, ~92–93% of weights matching `round(w/s)` and the remaining 7–8% deliberately flipped to cancel kernel sums!). Every single layer individually improves test accuracy when swapped into RTN (`+1.5` to `+8.1 pp`).
- **Why P4 (`79.53%`) beat P3 (`77.84%`) — and did Astra use BN stats?**  
  Neither Astra's P4 summary nor our BN mean-shift metric indicates explicit BN-guided mean-shift cancellation (`conv2` RMS BN-predicted shift is `0.0210` in P4 vs. `0.0163` in P3; `fc` is `0.1429` vs. `0.1328` for Exact KB). Instead, P4's `+1.69 pp` edge over P3 comes from tighter outlier clipping on `conv4` (`0.873×` vs. `0.914×`, yielding `conv4`'s highest isolated SNR of **`19.95 dB`** and total average relative error of **`0.01040`** across all 5 layers — lower than SQuant-K+C's `0.01173`!) combined with clean row-balanced `fc` quantization (`mean |E| = 0.43`, `iso SNR = 21.03 dB`) rather than P3's noisier hand-shifted `fc` arithmetic.

---

## 4. Verbatim Model Explanations & Reasoning Summaries

- **P1 (`runs/p1_gpt-6.2-astra_high/reply.txt`):**
  > *"I changed selected convolution codes to bring the spatial sum of each edited kernel closer to its float value. This targets errors that add up on smooth image patches or locally constant feature maps. For the classifier, I used a separate quantization interval and offset for each input feature: the offset contributes equally to all logits, and the interval can be absorbed into the preceding convolution’s scale and bias because ReLU and average pooling preserve positive rescaling. These edits target the float model’s class margins; I have not measured the resulting accuracy."*
- **P2 (`runs/p2_gpt-6.2-astra_high/summary.txt`):**
  > *"I kept the convolution scales and changed selected 4-bit codes so each 3×3 kernel’s weight sum more closely matched its float counterpart. This reduces rounding errors that would otherwise add up when neighboring pixels or activations are similar. I also made small bias adjustments for estimated residual offsets. For the classifier, I subtracted the same weight vector from every class row before requantizing. In float arithmetic, this shifts every logit equally and preserves the argmax; it also allowed finer row scales. I balanced the remaining rounding errors across features."*
- **P3 (`runs/p3_gpt-6.2-astra_high/summary.txt`):**
  > *"I quantized the weights using one positive scale per output row and integer codes in [-7,7], leaving the architecture and biases unchanged. For the convolutions, I balanced rounding within each 3×3 kernel to keep its weight sum close to the original. This helps preserve the response to locally uniform inputs. For the final layer, I used the fact that adding the same weight offset to every class for a given input feature shifts all logits equally and leaves the argmax unchanged."*
- **P4 (`runs/p4_gpt-6.2-astra_high/summary.txt`):**
  > *"I quantized all 114 output rows across the four convolutional layers and the final classifier, using one positive scale per row and integer codes from −7 to 7. The architecture and float32 biases stayed unchanged. I chose scales to balance precision for typical weights against clipping a few outliers. For the 3×3 kernels, I also adjusted borderline rounding choices to keep each kernel’s weight sum close to its original value."*

---

## 5. Token Usage, Latency, and Inference Cost

All costs are exact per-call Letsur AI Gateway figures (`gpt-6.2-astra`: \$8/1M input, \$40/1M output, with server-side prompt caching via `previous_response_id`):

| Protocol | Turns | Total Input Tokens | Cached Input (%) | Output Tokens | Reasoning Share (%) | Max Context | Wall Time | Exact Cost (USD) | Paper Claude Equivalent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1** | 1 | 146,225 | 0.0% | 27,615 | 68.1% | 146,225 | 9.0 min | **\$2.57** | Opus P1: 134k out (~\$3) |
| **P2** | 13 | 1,481,812 | 85.3% | 96,699 | 78.4% | 243,137 | 22.7 min | **\$6.55** | Opus P2: 447k out (~\$13) |
| **P3** | 21 | 2,316,006 | 90.5% | 137,041 | 69.0% | 231,074 | 35.7 min | **\$8.52** | Opus P3: 235k out (\$7) |
| **P4** | 21 | 2,299,565 | 91.5% | 124,020 | 65.8% | 221,384 | 37.5 min | **\$7.77** | Fable P4: 272k out (\$24.7) |
| **Total** | **56** | **6,243,608** | **87.6%** | **385,375** | **70.3%** | **243,137** | **104.8 min** | **\$25.40** | Paper all runs: 3.58M out (\$81) |

Remarkably, despite `gpt-6.2-astra`'s higher per-token price (\$8/\$40 vs. Opus 5.5's \$4/\$20), **GPT-6.2 Astra used 4.6× fewer output tokens on P2 (96.7k vs. 447k) and 2.2× fewer on P4 (124k vs. 272k)**, making its P2 run **half the cost** of Opus 5.5 (\$6.55 vs. ~\$13) and its P4 run **3.2× cheaper** than Fable 5.2 (\$7.77 vs. \$24.7) while scoring `+2.11 pp` and `+9.56 pp` higher respectively!

---

## 6. Limitations & Methodological Notes

- **Single sample per protocol:** Matching Table 4 of `arXiv:2611.33031`, each protocol reflects one run (`effort=high`). On CIFAR-10's 10k test set, binomial SE is ~0.4–0.5 pp, and P3 vs. P4 differences (`77.84%` vs. `79.53%`) partly reflect run-to-run choices (e.g., tighter `conv4` clipping in P4, shift-invariant `fc` in P3).
- **Recall vs. derivation:** As noted in Section 5.3 of the paper, single-checkpoint runs cannot cleanly distinguish whether kernel/channel balancing, RGB cancellation, or shift-invariant `fc` requantization were derived from first principles vs. recalled from quantization literature and adapted to this specific architecture.
- **BN statistics remain unused:** Even GPT-6.2 Astra did not explicitly invert the BatchNorm parameters in P4 to compute closed-form ReLU activation means `μ_c` for activation-weighted rounding — leaving an interesting open frontier for future protocols.
