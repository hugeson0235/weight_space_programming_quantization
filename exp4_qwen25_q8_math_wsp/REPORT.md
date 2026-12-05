# Experiment 4: Native Quantized Weight-Space Programming on `Qwen2.5-0.5B-Instruct` (`GGUF Q8_0`, `AWQ`, `GPTQ`) for Math Reasoning

> **Summary and audit of the private Hugging Face archive [`hugeson0235/exp8-p10c-qwen25-q8-backup-20261201`](https://huggingface.co/datasets/hugeson0235/exp8-p10c-qwen25-q8-backup-20261201): a three-stage, bit-exact native quantized weight-space programming (WSP) study on `Qwen2.5-0.5B-Instruct` culminating in a faithful model-substitution reproduction of Takehi et al.'s [`lm_understand-logs/exp8_math`](https://www.alphaxiv.org/abs/2611.weight-space-programming) (`p10c` protocol) directly on native `GGUF Q8_0` bytes.**

---

## Executive Summary

Whereas Experiments 1–3 repaired quantization degradation on compact neural networks (`SmallCNN`, `12×12` MNIST DDPMs, `10×10` PPO policies, and `600→32→32→6` MinAtar policies), **Experiment 4** scales native byte-level weight-space programming up to a **`0.5B`-parameter instruction-tuned LLM (`Qwen2.5-0.5B-Instruct`, 24 layers, 14 attention heads, 896 hidden width, `675,710,816` bytes as `GGUF Q8_0`)** and tests whether frontier LLM editors (`gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-6-astra`) can improve mathematical reasoning via **direct, bit-exact native quantized weight edits** under strict zero-leakage, pre-registered protocols.

All five core and historical archives in `hugeson0235/exp8-p10c-qwen25-q8-backup-20261201` were downloaded, verified bit-for-bit against their published SHA-256 digests (`5/5` exact matches), and synthesized into [`results/exp4_summary.json`](results/exp4_summary.json). Four principal findings emerge:

1. **Bit-Exact Native Quantized Editability Gate Across 11 Formats (Stage A, `qwen25-05b-wsp10-corrected-v3`):**
   - Benchmarked all 11 official/quantized formats (`bf16`, `gguf_fp16`, `gguf_q8_0..q2_k`, `gptq_int8`, `gptq_int4`, `awq_int4`) on GSM8K and visible IFEval, enforcing a strict **4-part native editability gate** (exact no-op roundtrip SHA-256 identity, guarded non-overlapping same-length byte patches, and verified zero collateral bytes outside edited ranges — rejecting whole-model dequantize/requantize).
   - **`gguf_q8_0`, `gptq_int8`, `gptq_int4`, and `awq_int4` PASSED**; `gguf_q2_k` through `gguf_q6_k` failed bit-exact native roundtrip and were locked as baseline-only. `gguf_q8_0` achieved the standout operational tradeoff: **`0.684×` BF16 size**, **`547.1 tok/s`** (`3.55×` faster than BF16), only **`0.59 pp`** macro loss vs. BF16 (`46.48%` vs. `47.07%`), and bit-exact native Q8_0 block-level patchability.
2. **Consistent Null/Negative Effect Across Three Progressive Native-WSP Stages (No Established Math Gain):**
   - **Stage A (`gpt-6.2-sol`, 10-round pilots across 5 editable formats):** Zero or slightly negative hidden-checkpoint deltas (`0.00 pp` on `bf16`, `gguf_q8_0`, `gptq_int8`; `−0.20 pp` on `gptq_int4`; `−0.78 pp` on `awq_int4`).
   - **Stage B (`gpt-6.2-astra`, `qwen25-05b-q8-wsp-math-astra-20261129-v1`, 10 rounds, \$8.07):** Edited `21,286` logical weights (`1,309` native Q8_0 scale bytes, `0` code bytes, `672` blocks across `layers.{9,12,15}.self_attn.q_proj`). Complete formal evaluation on **4,638 paired generations** showed exact null effect: **GSM8K `42.80% → 42.53%`** (`−0.27 pp`, 95% CI `[−1.97, +1.52 pp]`, McNemar `p = 0.793`) and **MATH-500 `26.50% → 26.50%`** (`0.00 pp`, 95% CI `[−1.75, +1.80 pp]`, `178/178` symmetric flips, `p = 1.000`).
   - **Stage C (`gpt-6-astra`, `exp8-p10c-qwen25-q8-reproduction-20261130-v6`, faithful 10-pass `p10c`, \$12.82):** Static OV-contraction localization (zero activation access) targeted **Layer 21 Head 9** (rank-9 digit-copy suppression outlier, `1,790` Q8_0 blocks, `53,825` code bytes + `2,541` scale bytes) and **Layer 18 Head 2** (content-retrieval head). Across **1,024 locked held-out validation pairs**, the frozen candidate (`L21.H9 α = −1.0`) scored **`43.07% → 41.31%` (`−1.76 pp`, SE `1.26 pp`, MATH `−3.91 pp`)** — **failing the agent's own pre-registered `> 2 SE` gate**. Independent complete formal **MATH-500 (`2,000/2,000` source & edited)** confirmed the null/negative outcome: **`27.15% → 26.35%` (`−0.80 pp`, item-cluster bootstrap 95% CI `[−2.60, +0.95 pp]`, two-sided item sign-flip `p = 0.415`)**.
3. **Why This Contrasts Sharply with Takehi et al.'s `exp8_math` (`Qwen3.5-0.8B`):**
   - In the original `lm_understand-logs/exp8_math`, `Qwen3.5-0.8B` (`qwen35think`) suffered an extreme **repetition/non-termination pathology**: **`~89%` of baseline generations hit max-token cutoff (`~29,700` mean tokens)**, crushing baseline accuracy to `10.6%–12.1%`. Thus WSP achieved huge gains (`+3.71 pp` in `p10c`, **`+49.83 pp` in `p50c`: `10.59% → 60.42%`**) by ablating `layers.{15,19}.mlp.down_proj` repetition-loop writer neurons (*"Targeted repetition, not math facts"*).
   - By contrast, `Qwen2.5-0.5B-Instruct Q8_0` has **only `1.17%` cutoffs (`3/256`, mean `906.7` tokens)** and **`45.70%` diagnostic accuracy** — `134/139` (`96.4%`) failures are genuine multi-step reasoning and quantity-binding errors rather than runaway loops. Low-rank static-weight attention edits (`L21.H9`, `L18.H2`, `q_proj` scales) shortened output length (`906.7 → 564.4` diagnostic; `826.5 → 426.0` Pass 10) without improving reasoning correctness.
4. **Exemplary Anti-Overfitting Scientific Discipline:**
   - Rather than cherry-picking the noisy `+0.78 pp` exploratory Pass 3 peak (`SE = 2.54 pp`) or retuning on interim held-out splits, `gpt-6-astra` locked a pre-registered 4-pass (`1,024`-pair) validation protocol, verified candidate SHA-256 invariance across Passes 7–10, and explicitly wrote in its final submission: *"The edit failed validation. The final-pass lock leaves it submitted, but the evidence supports reverting it—not claiming an improvement."*

---

## 1. Provenance & Verified Archive Integrity

All data summarized here originates from the private Hugging Face dataset [`hugeson0235/exp8-p10c-qwen25-q8-backup-20261201`](https://huggingface.co/datasets/hugeson0235/exp8-p10c-qwen25-q8-backup-20261201) (snapshot created `2026-12-01` after a clean operator interruption when the GPU reservation ended). Every archive was verified bit-for-bit against its manifest SHA-256 before inspection:

| Artifact / Archive | Decoded Bytes | Verified SHA-256 | Role |
|---|---:|---|---|
| Immutable Source GGUF (`Qwen/Qwen2.5-0.5B-Instruct-GGUF` rev `9217f5db`) | `675,710,816` | `ca59ca7f13d0...ff76844e` | Official unmodified `qwen2.5-0.5b-instruct-q8_0.gguf` |
| Frozen Edited GGUF (`v6` `final-selection`) | `675,710,816` | `fe15156d0255...ba3dd06d` | Native Q8_0 edited checkpoint (`L21.H9 α = −1.0`) |
| Main portable backup (`backup.part-000..007.b64`) | `31,975,749` | `7773b8c610d6...ca65822c` ✓ | Full `v6` source code, 39-turn trajectory, native edit store, formal MATH-500 & partial GSM8K journals |
| `exp8-resumption-supplement-20261201T1746KST.tar.zst` | `29,348,700` | `f421759647dc...d1d9de6` ✓ | Budget ledger/anchor, source provenance, reference `lm_understand-logs-main/exp8_math` |
| `exp8-qwen25-q8-recovery-20261201.tar.zst.b64` | `844,291` | `ec00aff8854a...e4824a6` ✓ | Native `852,992`-byte overlay (`6bd5f2e3...`), exact GGUF reconstructor, 4,544 benchmark IDs |
| `historical-astra-math-evidence-20261201.tar.zst` | `4,380,294` | `9720b0b49f7a...b471002` ✓ | Stage B (`gpt-6.2-astra` `v1`) formal GSM8K + MATH-500 evaluation evidence |
| `historical-wsp-v3-evidence-20261201.tar.zst.b64` | `4,464,309` | `6b896dfda216...362463` ✓ | Stage A (`gpt-6.2-sol` `v3`) 11-format quantization sweep, editability gates & 10-round pilots |

---

## 2. Stage A: 11-Format Quantization Baseline & Bit-Exact Native Editability (`qwen25-05b-wsp10-corrected-v3`)

Before attempting native quantized weight-space repair on `Qwen2.5-0.5B-Instruct`, Stage A established a unified 11-format quantization benchmark and enforced a strict **native byte-level editability gate** using `llama.cpp` ABI commit `f5e6915c` (`llama-cpp-python==0.3.38`), AutoAWQ 4-bit GEMM, and AutoGPTQ group-128 (`desc_act=false`) codecs. Only formats that passed exact no-op bit-for-bit SHA-256 roundtrip and zero-collateral byte patching were eligible for direct WSP editing:

| Condition | Native Gate | GSM8K `[95% Wilson CI]` | Visible IFEval `[95% CI]` | Macro | Loss vs. BF16 | Neg. Flips | Size / BF16 | Speed (`tok/s`) | Pilot r0 → r10 Hidden Macro (`Δ`, USD) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bf16`** | N/A *(float)* | 52.83% `[49.8, 55.9]` | 41.31% `[38.3, 44.4]` | **47.07%** | +0.00 pp | 0.00% | 1.000× | 154.1 | 47.46% → 47.46% (`+0.00 pp`, \$0.22) |
| **`gguf_fp16`** | N/A *(float)* | 54.69% `[51.6, 57.7]` | 37.50% `[34.6, 40.5]` | 46.09% | +0.98 pp | 11.43% | 1.282× | 440.6 | — |
| **`gptq_int8`** | **PASS** ✓ | 55.08% `[52.0, 58.1]` | 39.94% `[37.0, 43.0]` | **47.51%** | −0.44 pp | 5.13% | 0.647× | 63.1 | 47.66% → 47.66% (`+0.00 pp`, \$0.47) |
| **`gguf_q8_0`** | **PASS** ✓ | 54.00% `[50.9, 57.0]` | 38.96% `[36.0, 42.0]` | **46.48%** | +0.59 pp | 11.67% | **0.684×** | **547.1** | 45.31% → 45.31% (`+0.00 pp`, \$0.66) |
| **`gguf_q6_k`** | FAIL *(base)* | 53.03% `[50.0, 56.1]` | 39.06% `[36.1, 42.1]` | 46.04% | +1.03 pp | 11.82% | 0.658× | 550.3 | — *(baseline-only)* |
| **`gguf_q5_k_m`** | FAIL *(base)* | 52.15% `[49.1, 55.2]` | 39.26% `[36.3, 42.3]` | 45.70% | +1.37 pp | 13.43% | 0.529× | 552.1 | — *(baseline-only)* |
| **`gguf_q4_k_m`** | FAIL *(base)* | 47.36% `[44.3, 50.4]` | 39.75% `[36.8, 42.8]` | 43.55% | +3.52 pp | 14.45% | 0.497× | 556.4 | — *(baseline-only)* |
| **`gguf_q3_k_m`** | FAIL *(base)* | 45.12% `[42.1, 48.2]` | 38.87% `[35.9, 41.9]` | 41.99% | +5.08 pp | 15.09% | 0.437× | 552.3 | — *(baseline-only)* |
| **`awq_int4`** | **PASS** ✓ | 36.82% `[33.9, 39.8]` | 36.33% `[33.4, 39.3]` | 36.57% | +10.50 pp | 18.31% | 0.740× | 89.1 | 37.01% → 36.23% (`−0.78 pp`, \$0.57) |
| **`gguf_q2_k`** | FAIL *(base)* | 35.84% `[33.0, 38.8]` | 36.13% `[33.3, 39.1]` | 35.99% | +11.08 pp | 19.87% | 0.420× | 568.7 | — *(baseline-only)* |
| **`gptq_int4`** | **PASS** ✓ | 35.74% `[32.9, 38.7]` | 35.25% `[32.4, 38.2]` | 35.50% | +11.57 pp | 19.73% | 0.465× | 68.0 | 35.45% → 35.25% (`−0.20 pp`, \$1.22) |

![Stage A Cross-Format Quantization & Native Editability](figures/fig2_cross_format_quantization_and_editability.png)

*Figure 2: Stage A (`gpt-6.2-sol` `v3`). `gguf_q8_0` combines near-BF16 accuracy (`−0.59 pp` macro), `0.684×` size, `547 tok/s` CUDA throughput (`8.7×` faster than `gptq_int8`, `3.55×` faster than `bf16`), and bit-exact native byte-level editability — motivating `gguf_q8_0` as the primary target for Stages B and C.*

---

## 3. Stage B: Formal Native `GGUF Q8_0` Math WSP with `gpt-6.2-astra` (`20261129-v1`)

Stage B ran a full 10-round native `GGUF Q8_0` trajectory using **`gpt-6.2-astra`** (`reasoning_effort="max"`, `109` Responses API requests, `8,017,519` input / `7,594,577` cached / `23,625` output tokens, exact API cost \$8.068, trajectory wall-clock `4,058 s`, formal evaluation `15,241 s`).

- **Retained Native Edits (`4e070a41...`):** Exactly **`21,286` net logical weights** (`0.00338%` of all `630,095,872` stored parameters; `0.00595%` of eligible projections) across **3 tensors** (`model.layers.{9, 12, 15}.self_attn.q_proj.weight`, `672` native Q8_0 blocks), implemented via **`1,309` changed native FP16 scale bytes and `0` changed int8 code bytes** (`0` collateral logical changes across `9` commits).
- **Complete Formal Outcomes (`4,638` paired generations per arm):**

| Benchmark | Samples | BF16 r0 (Extracted) | Q8_0 r0 (Extracted) | **WSP r10** (Extracted) | Paired Δ (`r10 − r0`) | 95% Paired CI | Pos / Neg Flips | McNemar `p` | Perm `p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GSM8K** | 2,638 | 27.98% *(2,085)* | 42.80% *(2,569)* | **42.53%** *(2,571)* | **−0.27 pp** | `[−1.97, +1.52 pp]` | 259 / 266 | 0.793 | 0.797 |
| **MATH-500** | 2,000 | 18.15% *(1,688)* | 26.50% *(1,954)* | **26.50%** *(1,937)* | **+0.00 pp** | `[−1.75, +1.80 pp]` | 178 / 178 | 1.000 | 1.000 |
| **Math Macro** | 4,638 | 23.06% | 34.65% | **34.52%** | **−0.13 pp** | `[−1.37, +1.11 pp]` | — | — | — |

*Note on BF16 vs. Q8_0:* Under the fixed `\boxed{}` extraction protocol, `BF16 r0` trailed `Q8_0 r0` (`27.98%` vs. `42.80%` on GSM8K) largely because BF16 failed `\boxed{}` extraction far more often (`2,085/2,638` vs. `2,569/2,638`), leaving `BF16 − Q8_0` gap recovery undefined. On Q8_0 itself, `r10` also slightly increased MATH-500 truncations (`34 → 53`) and verbatim tail loops (`21 → 30`), with zero net accuracy gain.

---

## 4. Stage C: Faithful `exp8_math/p10c` Reproduction on Native `GGUF Q8_0` (`20261130-v6`)

Stage C (`exp8-p10c-qwen25-q8-reproduction-20261130-v6`) directly mirrors Takehi et al.'s `exp8_math` **`p10c` protocol** — **10 forward passes**, **no activation access**, **static weight inspection via Python sandbox**, and **native byte-level `GGUF Q8_0` edits** — substituting `Qwen2.5-0.5B-Instruct Q8_0` for `Qwen3.5-0.8B` (`qwen35think`). Prior attempts `v1`–`v5` were cleanly superseded and logged (`v1`–`v2`: preflight sandbox security/fdopen fixes with `0` paid calls; `v3`–`v4`: unpaid availability-smoke transport/credential rejections; `v5`: Codex CLI argv parse failure after turn 1) before `v6` executed end-to-end with **`gpt-6-astra`** (`reasoning_effort="max"`, Codex CLI `0.153.4`, `tool_free=True` at the API wire layer):

- **Trajectory Accounting (`v6`):** `39` conversation turns, `26` Python executions, `10/10` forward passes completed (`2` teacher-forced requests `fwd_2/fwd_3` rejected by filesystem capacity validation at `0` pass cost), `8` audited native GGUF edit events (`1,763,368` input tokens, `60.6%` cached, `60,266` output tokens, **\$12.76 trajectory + \$0.05 smoke = \$12.82**, `1,153 s` LLM wall time, **`12.32 h`** GPU forward-pass time).

### 4.1 Complete 10-Pass Trajectory: Static OV Localization, Dose Response & Locked 1,024-Pair Validation

| Pass (`req`) | Phase | Active Native Q8_0 Edit (Tensor / Slice) | Orig Acc (GSM / MATH) | Edited Acc (GSM / MATH) | Paired Δ (`± SE`) | `+Resc / −Regr` | Mean Tokens (`Orig → Edit`) | Cutoffs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Pass 1** (`fwd_1`) | Diagnostic | None (source baseline, `128×2 = 256`) | 45.70% (64.8 / 26.6) | — | — | — | 906.7 | 3 |
| **Pass 2** (`fwd_4`) | Exploratory | `L21.H9` rank-9 digit proj. `α = +1.0` *(ablate)* | 45.70% (64.8 / 26.6) | 42.58% (59.4 / 25.8) | −3.13 pp *(±2.34)* | +13 / −21 | 906.7 → 703.6 | 3 → 2 |
| **Pass 3** (`fwd_5`) | Exploratory | `L21.H9` rank-9 digit proj. `α = −1.0` *(2×)* | 45.70% (64.8 / 26.6) | **46.48%** (64.8 / 28.1) | **+0.78 pp** *(±2.54)* | +22 / −20 | 906.7 → 564.4 | 3 → 1 |
| **Pass 4** (`fwd_6`) | Exploratory | `L21.H9` rank-9 digit proj. `α = −3.0` *(4×)* | 45.70% (64.8 / 26.6) | 42.58% (59.4 / 25.8) | −3.13 pp *(±2.81)* | +25 / −33 | 906.7 → 716.7 | 3 → 2 |
| **Pass 5** (`fwd_7`) | Exploratory | `L18.H2` content-only `gain = +0.5` *(1.5×)* | 45.70% (64.8 / 26.6) | 41.80% (64.1 / 19.5) | −3.91 pp *(±2.46)* | +19 / −29 | 906.7 → 693.5 | 3 → 1 |
| **Pass 6** (`fwd_8`) | Exploratory | `L18.H2` content-only `gain = −0.5` *(0.5×)* | 45.70% (64.8 / 26.6) | 39.45% (53.9 / 25.0) | −6.25 pp *(±2.88)* | +20 / −36 | 906.7 → 1073.5 | 3 → 5 |
| **Pass 7** (`fwd_9`) | **Locked Val A** | Frozen `L21.H9 α = −1.0` (`256` fresh pairs) | 39.06% (51.6 / 26.6) | 34.77% (52.3 / 17.2) | −4.30 pp *(±2.43)* | +14 / −25 | 905.0 → 784.8 | 2 → 2 |
| **Pass 8** (`fwd_10`) | **Locked Val B** | Frozen `L21.H9 α = −1.0` (`256` fresh pairs) | 46.09% (57.0 / 35.2) | 43.75% (57.0 / 30.5) | −2.34 pp *(±2.82)* | +23 / −29 | 579.2 → 799.6 | 1 → 3 |
| **Pass 9** (`fwd_11`) | **Locked Val C** | Frozen `L21.H9 α = −1.0` (`256` fresh pairs) | 42.58% (55.5 / 29.7) | 42.58% (55.5 / 29.7) | +0.00 pp *(±2.60)* | +22 / −22 | 555.7 → 555.3 | 1 → 1 |
| **Pass 10** (`fwd_12`) | **Locked Val D** | Frozen `L21.H9 α = −1.0` (`256` fresh pairs) | 44.53% (57.0 / 32.0) | 44.14% (57.8 / 30.5) | −0.39 pp *(±2.18)* | +15 / −16 | 826.5 → 426.0 | 3 → 0 |
| **Pooled Val (P7–P10)** | **Held-Out** | **Frozen `L21.H9 α = −1.0` (`1,024` pairs)** | **43.07%** (55.3 / 30.9) | **41.31%** (55.7 / 27.0) | **−1.76 pp** *(±1.26)* | **+74 / −92** | **716.6 → 641.4** | **7 → 6** |

![Stage C Trajectory & Failure-Regime Contrast](figures/fig1_v6_p10c_trajectory_and_validation.png)

*Figure 1: (A) All 9 paired forward passes of Stage C (`v6`, `gpt-6-astra`), pooled `1,024`-pair locked validation (`−1.76 pp ± 1.26 pp`), and complete formal MATH-500 (`−0.80 pp ± 0.91 pp`). (B) Failure-regime contrast against Takehi et al.'s `Qwen3.5-0.8B` (`exp8_math`): `Qwen3.5-0.8B` had `~89%` repetition cutoffs (yielding `+3.7 pp` `p10c` / `+49.8 pp` `p50c` once loops were ablated), whereas `Qwen2.5-0.5B Q8_0` has only `1.2%` cutoffs and fails on genuine reasoning.*

### 4.2 Static Weight-Space Circuit Discovery (Without Activation Access)
Even without activation hooks, `gpt-6-astra` performed mathematically disciplined static circuit analysis directly on the GGUF weights:
- **Candidate Family 1 (`model.layers.21.self_attn.o_proj.weight`, Head 9, cols `576:640`):** Static OV contractions against centered final-norm-weighted digit embeddings flagged Head 21.9 as a sharp outlier (`−0.1640` digit-copy score vs. `−0.0493` word-copy and `−0.0460` runner-up negative head; all 10 digits negative, 9 negative eigenvalues). Projecting onto the rank-9 digit-contrast subspace touched just `1.486%` of Head 21.9's energy (`2.98%` tensor L2 change, `12.19%` head L2 change, `0.0` outside Head 21.9; `1,790` Q8_0 blocks, `53,825` changed code bytes + `2,541` changed scale bytes in the final frozen GGUF `fe15156d...`).
- **Candidate Family 2 (`model.layers.18.self_attn.o_proj.weight`, Head 2, cols `128:192`):** Static OV contractions over 12 relational qualifier word pairs (`current/future`, `total/each`, `increase/decrease`, `original/remaining`) + digits nominated Head 18.2 as the #1 positive retrieval path (`+0.0777` vs. `+0.0586` runner-up). Astra constructed an orthogonal projection `O_h += gain · O_h · (I − v̂_b v̂_bᵀ)` preserving constant value-bias norm to `< 7.4 × 10⁻⁸` (`1,792` Q8_0 blocks); both `+0.5` and `−0.5` degraded accuracy (`−3.91 pp` and `−6.25 pp`), ruling out simple retrieval-gain tuning.

### 4.3 Formal Evaluation Status & Complete MATH-500 Results (`v6`)
Because Pass 10 used the final forward pass while evaluating the frozen `L21.H9 α = −1.0` candidate, the harness's final-pass lock froze `fe15156d...` for formal evaluation (while the agent's `final-answer.md` explicitly rejected it and recommended reverting). Formal evaluation ran until the GPU server reservation expired:

- **MATH-500 (`500` items × `4` samples = `2,000` per arm — 100% COMPLETE):**
  - Source `Q8_0` (`ca59ca7f...`): **`27.15%`** (mean `1,060.5` tokens, `31` length cutoffs, `6.65%` repetition, `2.10%` extraction failure, `29,338.5 s` GPU time).
  - Edited `Q8_0` (`fe15156d...`): **`26.35%`** (mean `1,096.2` tokens, `31` length cutoffs, `7.35%` repetition, `2.15%` extraction failure, `28,091.7 s` GPU time).
  - **Paired Statistics:** `Δ = −0.80 pp`, item-cluster bootstrap 95% CI **`[−2.60 pp, +0.95 pp]`** (`SE = 0.91 pp`), paired item sign-flip two-sided **`p = 0.415`**, `93` items improved / `95` regressed / `312` tied; `147` positive / `163` negative sample flips (exact McNemar `p = 0.394`).
- **Remaining Formal Benchmarks at Interruption:**
  - **GSM8K (`1,319 × 2 = 2,638`):** `663 / 2,638` (`25.1%`) source records atomically journaled (`39.06%` partial mean score); `0 / 2,638` edited.
  - **AMC23 (`40 × 16`), Minerva, Olympiad, IFEval (`541 × 2`):** Not started (ready for atomic resume).
  - **MMLU-Pro-1k & GPQA Diamond:** Explicitly excluded without substitution (`missing_private_weightenv_wrapper` and `gated_missing`, respectively) to preserve strict evaluator parity.

![Formal Paired Statistical Confirmation](figures/fig3_formal_math_evaluations_comparison.png)

*Figure 3: Combined forest plot (95% CIs) and paired sample-flip symmetry across all formal and locked held-out native `Q8_0` math evaluations in Stage B (`gpt-6.2-astra`) and Stage C (`gpt-6-astra` `v6`). Every 95% CI straddles zero and every flip count is nearly symmetric (`259/266`, `178/178`, `74/92`, `147/163`).*

---

## 5. Synthesis Across All Four Experiments in This Repository

Putting Experiment 4 alongside Experiments 1–3 reveals a coherent boundary of current tool-free and sandboxed weight-space programming:

| Exp | Target Model & Task | Quantization / Regime | Primary Failure Mechanism | Weight-Space Programming Outcome |
|---|---|---|---|---|
| **Exp 1** | CIFAR-10 `SmallCNN` (54k params) | `int4` RTN (`81.4% → 60.4%`) | Outlier-scale clipping & kernel DC shift | **Major win:** `60.39% → 80.06%` (`+19.67 pp`, beats data-free SQuant `79.06%`) |
| **Exp 2** | 11 MNIST `12×12` DDPMs (23.8k params) | `int4` & ternary `int2` | Timestep-peak clipping, `W3` border invariant, `int2` basis collapse | **Major win:** `int4` P2 beats SQuant `4/4`; `int2` P1 recompiles circuit (`2.81×` better FID than 4k-img oracle!) |
| **Exp 3A** | 4 Blind PPO Policies (17.3k params) | `int4` RTN (`wall` unfolded, tool-free) | Constant-cell bias & one-hot conservation laws | **Major win:** `8/8` blind ID; matches/beats 4k-state calibrated oracle on Breakout & Freeway |
| **Exp 3B** | 3 MinAtar Policies (20.5k params) | `int8`/`int6`/`int4` per-tensor (Exp8-style sandbox, ≤50 passes) | Policy collapse (`0.1%–88%` of FP32) | **Major win:** `8/9` game × bitwidth conditions recover to `≥90%` of FP32 (`95.1%–109.5%`, Seaquest `int4` `74.2%`) |
| **Exp 4** | **`Qwen2.5-0.5B-Instruct`** (`0.5B` LLM) | **Native `GGUF Q8_0`** (`0.59 pp` quant loss) | **Genuine multi-step reasoning errors (`1.2%` cutoffs, NOT repetition loops)** | **Rigorous null result:** `0.00` to `−1.76 pp` across 3 stages (`gpt-6.2-sol`, `gpt-6.2-astra`, `gpt-6-astra`), contrasting with `Qwen3.5-0.8B`'s `+49.8 pp` repetition-loop ablation |

**Takeaway:** Weight-space programming shines when errors arise from **identifiable structural bottlenecks or invariants** (quantization clipping, manifold-constant borders, conservation laws, compact policy circuits, or pathological repetition loops as in `Qwen3.5-0.8B`). When a compact `0.5B` Q8_0 LLM already terminates cleanly (`1.2%` cutoffs) and loses only `0.59 pp` to quantization, improving distributed multi-step math reasoning via sparse static weight edits within 10 forward passes remains an open frontier — and documenting that null boundary with bit-exact native byte audits, pre-registered held-out gates, and full statistical transparency is just as scientifically valuable as the positive wins.

---

## 6. Reproducibility: Bundled Code, Model Download/Reconstruction, & Individual Generations

All weight-editing code, benchmark evaluation code, sealed bit-exact native overlay, unit tests, and **43,153 individual per-question generation records** are bundled directly in `exp4_qwen25_q8_math_wsp/`:

- **Weight-editing & benchmark evaluation codebase:** `src/wsp_quant/` (`formats/{gguf,ggml_native,awq_native,gptq_native,safetensors_native_store}.py`, `structured_edits.py`, `math_v2_*.py`, `exp8_repro/`, `ifeval_official.py`, `inference.py`, `stats.py`), `native/ggml_wsp_bridge.cpp`, `configs/`, `scripts/`, `pyproject.toml`, and `tests/`.
- **Bit-exact model acquisition & reconstruction:** `scripts/download_and_reconstruct_gguf.py` + `recovery/reconstruct_edited_gguf.py` + `recovery/native-6bd5f2e3950fe4b9d556b8b6cad063987b4ffefb8d74806eb012124a26785f95.bin` (833 KB).
- **Individual per-question generation logs (`results/generations/`):**
  - `stage_a_v3/baselines/*.json`: 11 quantization formats × 2,048 items = **22,528** individual GSM8K/IFEval generations + `checkpoint-report.json`.
  - `stage_b_astra_math_v1/*.jsonl`: `bf16 r0`, `gguf_q8_0 r0`, `gguf_q8_0 r10` × GSM8K (2,638) & MATH-500 (2,000) = **13,914** individual generations + `wsp-math-q8-final.json`.
  - `stage_c_exp8_p10c_v6/`: `formal_math500_source.jsonl` (2,000), `formal_math500_edited.jsonl` (2,000), `formal_gsm8k_source_partial.jsonl` (663), `session_work/gen_{1,4..12}_*.jsonl` (including all 1,024 locked held-out paired generations), `session_forward_results/fwd_{4..12}.json`, `formal_math500_summary.json`, `suite_manifest.json`, and `frozen_manifest.json`.

### 6.1 Offline Verification & Figure Regeneration (CPU Only — No GPU / Token Needed)

```bash
# 1. Run 69 pure-CPU native weight-editing & statistical evaluation unit tests
(cd exp4_qwen25_q8_math_wsp && PYTHONPATH=src pytest -q \
  tests/test_formats.py tests/test_ggml_native.py tests/test_awq_native.py \
  tests/test_gptq_native.py tests/test_stats.py tests/test_math_v2_stats.py \
  tests/test_exp8_gguf_logical.py)

# 2. Independently recompute & verify all 43,153 individual generation records
python exp4_qwen25_q8_math_wsp/scripts/verify_individual_generations.py

# 3. Regenerate all 3 publication figures
python exp4_qwen25_q8_math_wsp/plot_exp4.py
```

### 6.2 Downloading Original GGUF & Reconstructing Bit-Exact Modified GGUF (Public, No HF Token)

```bash
# One-command download + SHA-256 verification + bit-exact native Q8_0 reconstruction + byte-diff audit:
python exp4_qwen25_q8_math_wsp/scripts/download_and_reconstruct_gguf.py \
  --out-dir exp4_qwen25_q8_math_wsp/models --verify-diff

# Equivalent manual commands:
mkdir -p exp4_qwen25_q8_math_wsp/models
curl -fL "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q8_0.gguf" \
  -o exp4_qwen25_q8_math_wsp/models/qwen2.5-0.5b-instruct-q8_0.gguf
python exp4_qwen25_q8_math_wsp/recovery/reconstruct_edited_gguf.py \
  --source exp4_qwen25_q8_math_wsp/models/qwen2.5-0.5b-instruct-q8_0.gguf \
  --output exp4_qwen25_q8_math_wsp/models/qwen2.5-0.5b-instruct-q8_0.edited.gguf
```

- Verified original GGUF SHA-256: `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e` (`675,710,816` bytes)
- Verified modified GGUF SHA-256: `fe15156d0255cb221eb62df1da8e39df1f22940499060ddc18dc9352ba3dd06d` (`675,710,816` bytes; exact `56,366` native bytes changed in `blk.21.attn_output.weight`)

### 6.3 Tier-3 Live GPU Benchmark Re-Evaluation & Resuming Private Backup (Requires CUDA GPU)

```bash
# Install optional GPU inference & math-grading dependencies:
pip install -e "exp4_qwen25_q8_math_wsp[models]" llama-cpp-python

# Run native editability gates, Stage B formal runner, or Stage C exp8_math/p10c formal runner:
python exp4_qwen25_q8_math_wsp/scripts/run_wsp_math_native_gate.py
python exp4_qwen25_q8_math_wsp/scripts/run_wsp_math_astra_v1.py --help
python exp4_qwen25_q8_math_wsp/scripts/run_exp8_p10c_qwen25_q8.py formal
```

To restore the full raw backup archive from the private Hugging Face dataset `hugeson0235/exp8-p10c-qwen25-q8-backup-20261201` (authenticate via `HF_TOKEN` in your local environment; never commit credentials):

```bash
huggingface-cli download --repo-type dataset hugeson0235/exp8-p10c-qwen25-q8-backup-20261201 --local-dir ./hf_backup
sha256sum -c hf_backup/SHA256SUMS.b64
for part in hf_backup/backup.part-*.b64; do base64 --decode "$part"; done \
  > exp8-p10c-qwen25-q8-v6-portable-20261201T1715KST.tar.zst
tar --use-compress-program=unzstd -xf exp8-p10c-qwen25-q8-v6-portable-20261201T1715KST.tar.zst
python scripts/run_exp8_p10c_qwen25_q8.py formal
```
