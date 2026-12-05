# Weight-Space Programming for Post-Training Quantization (`gpt-6.2-astra`)

Tool-free and sandboxed weight-space programming experiments using **`gpt-6.2-astra`**, **`gpt-6-astra`**, and **`gpt-6.2-sol`** across four distinct domains:

1. **[`exp1_smallcnn_ptq/`](exp1_smallcnn_ptq/)** — Complete `P1`–`P4` `int4` reproduction of Steffen Urban's *"Can a Frontier LLM Repair a Quantized Network by Tool-Free Weight-Space Programming?"* ([arXiv:2611.33031](https://arxiv.org/abs/2611.33031)) on CIFAR-10 `SmallCNN` via Letsur AI Gateway. See [`exp1_smallcnn_ptq/REPORT.md`](exp1_smallcnn_ptq/REPORT.md).
2. **[`exp2_mnist_ddpm_ptq/`](exp2_mnist_ddpm_ptq/)** — Experiment variation combining Takehi et al.'s [`lm_understand-logs/exp2_diffusion`](https://www.alphaxiv.org/abs/2611.weight-space-programming) (11 blind `12×12` MNIST x0-prediction DDPMs: `digit_0`–`digit_9` + unconditional `all_digits`) with tool-free `int4` and ternary `int2` (`{-1, 0, +1}`) weight-space quantization repair across 24 runs. See [`exp2_mnist_ddpm_ptq/REPORT.md`](exp2_mnist_ddpm_ptq/REPORT.md).
3. **[`exp3_rl_policies_ptq/`](exp3_rl_policies_ptq/)** — Quantized RL Policy Repair combining **Part 3A** ([`exp3a_ppo_which_game_ptq/`](exp3_rl_policies_ptq/exp3a_ppo_which_game_ptq/): 4 blind `10×10` grid PPO policies at `int4`, strictly tool-free WSP protocol ablation) and **Part 3B** ([`exp3b_minatar_write_from_scratch_ptq/`](exp3_rl_policies_ptq/exp3b_minatar_write_from_scratch_ptq/): 3 MinAtar policies across `int8`/`int6`/`int4` in an Exp8-style Python sandbox with ≤50 forward passes and no FP32 access). See [`exp3_rl_policies_ptq/REPORT.md`](exp3_rl_policies_ptq/REPORT.md).
4. **[`exp4_qwen25_q8_math_wsp/`](exp4_qwen25_q8_math_wsp/)** — Audit, full native weight-editing/evaluation codebase, bit-exact GGUF reconstruction overlay, and `43,153` individual generation records for the native quantized LLM weight-space programming study on `Qwen2.5-0.5B-Instruct` (`GGUF Q8_0`, `AWQ`, `GPTQ`, `BF16`) backed up at [`hugeson0235/exp8-p10c-qwen25-q8-backup-20261201`](https://huggingface.co/datasets/hugeson0235/exp8-p10c-qwen25-q8-backup-20261201). See [`exp4_qwen25_q8_math_wsp/REPORT.md`](exp4_qwen25_q8_math_wsp/REPORT.md).

## Key Takeaways

| Exp | Core Takeaway | Supporting Evidence |
|---|---|---|
| **Exp 1** | **Astra can both repair quantized weights (`P1`/`P2`) and directly quantize float weights (`P3`/`P4`).** | Tool-free repair lifts RTN `int4` from `60.39% → 80.06%` (`P2`, beating SQuant `79.06%`); tool-free direct quantization from FP32 reaches `77.84%` (`P3`) and `79.53%` (`P4`, `114/114` valid kernels). |
| **Exp 2** | **Whole-network `P1` outperforms chunked `P2` when global cross-layer coordination is critical (especially at ternary `int2`).** | At `int2`, seeing all layers jointly in `P1` recompiles a brand-new circuit (`mini-FID 88.9`, `IS 5.23`, `2.81×` better than a 4k-image oracle), whereas chunked `P2` collapses (`FID 379.3`). *(At `int4`, `P1` wins generative FID on sensitive digits `digit_2`/`digit_3`, while `P2` excels at basis-preserving 1-step SNR refinement.)* |
| **Exp 3** | **Astra can repair quantized weights across various bit-widths (`int8`/`int6`/`int4`) and WSP protocols.** | Combines tool-free `int4` protocol ablation (`Part 3A`: `8/8` blind game ID, matching/beating a 4k-state oracle on Breakout & Freeway) with an `int8`/`int6`/`int4` sandboxed bit-width sweep (`Part 3B`: `8/9` conditions recovered to `≥90%` of FP32, `95.1%–109.5%`, without FP32 access). |
| **Exp 4** | **Current WSP does not yet scale to general reasoning improvements on `0.5B`-parameter LLMs.** | Despite passing bit-exact native byte-level editability gates (`GGUF Q8_0`, `AWQ`, `GPTQ`), editing sparse slices (`<0.01%` of `500M` params) yields a null/negative effect on genuine multi-step math (`−0.27` to `−1.76 pp`; formal MATH-500 `−0.80 pp`, `p = 0.415`) once no localized loop pathology exists. |

---

## Experiment 1: CIFAR-10 `SmallCNN` `int4` Reproduction ([`exp1_smallcnn_ptq/`](exp1_smallcnn_ptq/))

| Protocol | Paper Best Claude (`arXiv:2611.33031`) | **GPT-6.2 Astra (`high`)** | Δ vs. RTN (`60.39%`) | Valid / Invalid | Cost (USD) |
|---|---:|---:|---:|---:|---:|
| **P1** (whole net, 1 turn) | 64.37 *(Sonnet 5.5)* | **75.33** | +14.94 pp | 662 / 0 invalid | \$2.57 |
| **P2** (11 chunks, edit RTN) | 77.95 *(Opus 5.5)* | **80.06** | +19.67 pp | 1,652 / 0 invalid | \$6.55 |
| **P3** (19 chunks, float only) | 60.58 *(Opus 5.5, 111/114)* | **77.84** | +17.45 pp | **114 / 114** | \$8.52 |
| **P4** (19 chunks, float + BN) | 69.97 *(Fable 5.2, 114/114)* | **79.53** | +19.14 pp | **114 / 114** | \$7.77 |

*Reference baselines (test %): FP32 **81.42**, AdaRound (1k images) **80.71**, GPTQ (1k images) **80.66**, SQuant-K+C (no data) **79.06**, Exact Kernel Balancing (no data) **77.80**, RTN int4 **60.39**.*

![SmallCNN Table 4 Comparison](exp1_smallcnn_ptq/figures/table4_comparison.png)

---

## Experiment 2: Blind MNIST DDPM `int4` & Ternary `int2` Repair ([`exp2_mnist_ddpm_ptq/`](exp2_mnist_ddpm_ptq/))

Eleven `12×12` x0-prediction DDPMs (`160 → 64 → 64 → 144`, ReLU, `23,824` params, `T=1000` steps: 10 single-digit models `digit_0`–`digit_9` + unconditional `all_digits`) repaired strictly tool-free across **24 runs** (`24/24` `tool_free=True`, `19/19` = `100%` blind digit/distribution ID across all 11 models, `24,815 / 24,820` = `99.98%` valid edits):

### Core 4-Model `int4` Scaling & Ternary `int2` (`{-1, 0, +1}`) Highlights

| Bitwidth & Model | Method | 1-Step SNR ↑ | Hidden `z1` SNR | 1,000-Step MSE ↓ | Acc% or Ent / IS | `mini-FID` ↓ |
|---|---|---:|---:|---:|---:|---:|
| **`int4` `all_digits`** | `rtn` → `squant_balanced` | 15.88 → 18.91 dB | +12.8 → +14.1 dB | 0.448 → 0.229 | E 0.78 → 1.67 | 208.8 → 132.9 |
| | **Astra `P1 Blind` → `P2 Blind`** | 17.32 → **19.80 dB** | +11.2 → +12.1 dB | 0.481 → **0.223** | E 1.05 → 1.46 | 204.1 → 158.0 |
| **`int4` `digit_0`** | `rtn` → `squant_balanced` | 19.49 → 20.61 dB | +13.1 → +13.8 dB | 0.151 → 0.157 | 100% → 99.0% | 38.4 → 45.5 |
| | **Astra `P1 Blind` → `P2 Blind`** | 19.60 → **20.74 dB** | +14.3 → **+15.0 dB** | 0.234 → **0.155** | 40.0% → **100.0%** | 243.9 → **42.8** |
| **`int4` `digit_2`** | `rtn` → `squant_balanced` | 17.52 → 19.29 dB | +12.3 → +13.7 dB | 0.274 → 0.184 | **12.0%** → 100% | 352.6 → 114.2 |
| | **Astra `P1 Blind` / `P2 Blind`** | 18.54 / **20.27 dB** | +12.2 / +11.2 dB | 0.225 / 0.228 | **84.0%** / 67.0% | **108.0** / 236.6 |
| **`int4` `digit_3`** | `rtn` → `squant_balanced` | 18.80 → 20.09 dB | +12.5 → +13.9 dB | 0.216 → 0.138 | 99.4% → 100% | 106.1 → 112.6 |
| | **Astra `P1 Blind` / `P2 Blind`** | 18.84 / **20.31 dB** | +11.9 / **+16.1 dB** | 0.237 / 0.200 | 83.2% / 94.0% | **84.1** / 100.2 |
| **`int2` `all_digits`** | `rtn` → `squant` → `4k Oracle` | 5.88 → 10.25 → 14.95 | +4.6 → +5.7 → +8.8 | 0.450 → 0.208 → 0.126 | E 0.00 / 0.00 / 0.18 | 350.2 / 314.4 / 250.2 |
| | **Astra `P1 Blind`** *(new circuit!)* | **12.29 dB** | **−1.70 dB** | 0.305 | **E 2.07 / IS 5.23** | **88.9** *(2.8× < Oracle!)* |
| **`int2` `digit_0`** | `rtn` → `squant` → `4k Oracle` | 7.17 → 11.51 → 16.78 | +4.4 → +5.9 → +9.0 | 0.362 → 0.188 → 0.121 | 0% → 100% → 100% | 413.1 / 234.5 / 46.9 |
| | **Astra `P1 Blind`** *(new circuit!)* | **12.37 dB** | **−0.81 dB** | 0.249 | **85.6%** | **56.0** |

![Exp 2 Visual Coupled-Noise Samples (int4 & int2)](exp2_mnist_ddpm_ptq/figures/fig4_visual_samples_int4_and_int2.png)

---

## Experiment 3: Quantized RL Policies ([`exp3_rl_policies_ptq/`](exp3_rl_policies_ptq/))

### Part 3A: Blind PPO Policy `int4` Repair — WSP Method Comparison ([`exp3a_ppo_which_game_ptq/`](exp3_rl_policies_ptq/exp3a_ppo_which_game_ptq/))

Four PPO actor networks (`500 → 32 → 32 → 5`, `tanh`, 17,253 weights) quantized with raw unfolded per-unit symmetric `int4` RTN and repaired strictly tool-free (`12/12` runs `tool_free=True`, `8/8` blind game identification, `6,133 / 6,134` valid edits):

| Game | Method | Rollout Agree | Rollout KL ↓ | Centered SNR ↑ | Greedy Return (200 eps) | Sampled Return (200 eps) |
|---|---|---:|---:|---:|---:|---:|
| **Breakout** | `rtn_int4` → `wall_folded_squant` | 35.0% → 62.1% | 4.259 → 0.727 | −0.6 → +7.1 dB | −0.35 → 11.54 | −0.35 → 11.80 |
| | **Astra `P1 Blind` → `P2 Blind`** | 66.3% → **72.9%** | 0.493 → **0.141** | +7.9 → **+12.8 dB** | 11.04 → **17.82** | 9.63 → **15.75** |
| | *`rollout_calibrated_oracle` / `fp32`* | *75.2% / 100%* | *0.150 / 0* | *+12.6 dB / ∞* | *16.09 / 16.36* | *13.13 / 14.21* |
| **Pong** | `rtn_int4` → `wall_folded_squant` | 28.7% → 66.8% | 5.456 → 0.131 | −7.8 → +8.6 dB | 4.25 → 4.80 | 3.81 → 4.21 |
| | **Astra `P1 Blind` / `P1 Inf.` / `P2 Blind`** | 72.9% / **76.4%** / 64.5%\* | 0.041 / **0.031** / **0.031** | +12.8 / **+14.3** / +14.1 dB | **4.66** / 4.45 / 4.06 | 3.27 / **3.39** / 3.29 |
| | *`rollout_calibrated_oracle` / `fp32`* | *70.9% / 100%* | *0.016 / 0* | *+18.0 dB / ∞* | *4.71 / 4.58* | *3.77 / 3.67* |
| **Pac-Man** | `rtn_int4` → `wall_folded_squant` | 61.5% → 83.7% | 3.034 → 0.537 | +2.4 → +9.5 dB | 16.25 → 35.91 | 15.33 → 34.98 |
| | **Astra `P1 Blind` → `P2 Blind`** | 79.3% → **87.1%** | 0.729 → **0.353** | +8.6 → **+11.6 dB** | 34.15 → **39.68** | 34.15 → **38.93** |
| | *`rollout_calibrated_oracle` / `fp32`* | *89.6% / 100%* | *0.210 / 0* | *+13.4 dB / ∞* | *40.92 / 43.59* | *42.07 / 43.30* |
| **Freeway** | `rtn_int4` → `wall_folded_squant` | 11.5% → 90.3% | 9.818 → 0.295 | −1.9 → +10.4 dB | 0.00 → 18.93 | 0.00 → 20.68 |
| | **Astra `P1 Blind` → `P2 Blind`** | 93.9% → **95.6%** | 0.125 → **0.059** | +14.0 → **+16.4 dB** | 21.23 → **22.09** | 21.91 → **22.67** |
| | *`rollout_calibrated_oracle` / `fp32`* | *96.1% / 100%* | *0.060 / 0* | *+16.5 dB / ∞* | *22.40 / 21.64* | *22.55 / 22.68* |

*\*On Pong's non-tie decision states (`margin > 0.5`), `P2 Blind` achieves **93.1%** agreement (vs. `88.3%` `P1 Blind`) and `W1` `z1` SNR **+29.76 dB**.*

![PPO 4-Game Overview](exp3_rl_policies_ptq/exp3a_ppo_which_game_ptq/figures/fig1_overview_4games.png)

### Part 3B: MinAtar Policy `int8`/`int6`/`int4` Bit-Width Sweep, Exp8-Style Session ([`exp3b_minatar_write_from_scratch_ptq/`](exp3_rl_policies_ptq/exp3b_minatar_write_from_scratch_ptq/))

Recovery as a percentage of the fp32 network's score (1,000 episodes, seed 0, sticky actions `0.1`, zero FP32 weight access, ≤50 forward passes; stops once a separate validation set confirms `≥90%`):

| Game | Bits | Quantized | **Astra repaired** | Forward passes | Cost (USD) |
|---|---|---:|---:|---:|---:|
| Breakout | int8 / int6 / int4 | 0.1% / 0.1% / 0.1% | **101.8% / 101.2% / 97.6%** | 6 / 14 / 13 | 1.15 / 2.81 / 2.37 |
| Seaquest | int8 / int6 / int4 | 87% / 63% / 4% | **102.9% / 99.4%** / 74.2% | 6 / 41 / 50 | 2.18 / 10.88 / 13.65 |
| Asterix | int8 / int6 / int4 | 88% / 35% / 0.6% | **97.7% / 95.1% / 109.5%** | 5 / 7 / 20 | 1.19 / 1.35 / 4.36 |

---

## Experiment 4: Native Quantized `Qwen2.5-0.5B-Instruct` (`GGUF Q8_0`, `AWQ`, `GPTQ`) Math WSP ([`exp4_qwen25_q8_math_wsp/`](exp4_qwen25_q8_math_wsp/))

Audit, full native weight-editing/evaluation codebase, bit-exact `Q8_0` reconstruction overlay, and `43,153` individual per-question generation logs scaling native quantized WSP to `Qwen2.5-0.5B-Instruct` (`675.7 MB` `GGUF Q8_0`) across three progressive stages:

| Stage & Study | Editor Model | Target & Native Byte Edits | Evaluation | Source → Edited | Paired Δ (95% CI / SE) | Verdict |
|---|---|---|---|---:|---:|---|
| **Stage A** (`wsp10-corrected-v3`) | `gpt-6.2-sol` (`max`) | 11 quant formats; bit-exact native gates PASS on `gguf_q8_0`, `gptq_int8`, `gptq_int4`, `awq_int4` (`q2_k..q6_k` fail roundtrip) | 10-round hidden pilots (GSM8K + IFEval) | `gguf_q8_0`: 45.31% → 45.31% (`awq_int4`: −0.78 pp) | `0.00` to `−0.78 pp` | No established gain; `gguf_q8_0` selected (`0.68×` size, `547 tok/s`, `−0.59 pp` vs BF16) |
| **Stage B** (`wsp-math-astra-v1`) | `gpt-6.2-astra` (`max`) | Native `GGUF Q8_0`: `21,286` weights (`1,309` scale bytes, `0` code bytes) across `L{9,12,15}.q_proj` (\$8.07) | Formal GSM8K (`2,638`) & MATH-500 (`2,000`) | GSM8K: 42.80% → 42.53% · MATH-500: 26.50% → 26.50% | −0.27 pp (`p=0.793`) · +0.00 pp (`p=1.000`) | Exact null effect (`178/178` MATH-500 flips) |
| **Stage C** (`exp8-p10c-v6`) | `gpt-6-astra` (`max`) | Faithful 10-pass `p10c` (no activations, `39` turns, \$12.82); `L21.H9` rank-9 digit proj. `α = −1.0` (`53,825` code + `2,541` scale bytes) | Locked held-out (`1,024`) & Formal MATH-500 (`2,000`)\* | Held-out: 43.07% → 41.31% · MATH-500: 27.15% → 26.35% | −1.76 pp *(±1.26)* · −0.80 pp `[−2.60, +0.95]` (`p=0.415`) | **Failed validation** (agent honestly rejected edit & recommended revert) |

*\*Formal GSM8K paused cleanly at `663/2,638` source generations when the GPU reservation ended; MATH-500 is 100% complete (`2,000/2,000` per arm).*

![Exp 4 Trajectory and Failure-Regime Contrast](exp4_qwen25_q8_math_wsp/figures/fig1_v6_p10c_trajectory_and_validation.png)

---

## Google Colab Free Tier Notebooks & Submission Archive (CPU Only)

All 5 notebooks run end-to-end on **Google Colab Free Tier (CPU only — no GPU and no API key / HF token required)** with pinned `!pip install` in Cell 1:

| Notebook | Scope | Colab Free CPU Time | Open in Colab |
|---|---|---:|---|
| [`reproduce_all_colab.ipynb`](reproduce_all_colab.ipynb) | Master all-in-one verification (Experiments 1–4) | ~4 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hugeson0235/weight_space_programming_quantization/blob/main/reproduce_all_colab.ipynb) |
| [`notebooks/exp1_smallcnn_ptq_colab.ipynb`](notebooks/exp1_smallcnn_ptq_colab.ipynb) | Exp 1: CIFAR-10 `SmallCNN` `int4` (`P1`–`P4`) | ~2.6 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hugeson0235/weight_space_programming_quantization/blob/main/notebooks/exp1_smallcnn_ptq_colab.ipynb) |
| [`notebooks/exp2_mnist_ddpm_ptq_colab.ipynb`](notebooks/exp2_mnist_ddpm_ptq_colab.ipynb) | Exp 2: 11 Blind MNIST DDPMs (`int4` & ternary `int2`) | ~2.3 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hugeson0235/weight_space_programming_quantization/blob/main/notebooks/exp2_mnist_ddpm_ptq_colab.ipynb) |
| [`notebooks/exp3_rl_policies_ptq_colab.ipynb`](notebooks/exp3_rl_policies_ptq_colab.ipynb) | Exp 3: RL Policies (Part 3A PPO `200 eps` + Part 3B MinAtar `pytest` & live rollouts) | ~2.5 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hugeson0235/weight_space_programming_quantization/blob/main/notebooks/exp3_rl_policies_ptq_colab.ipynb) |
| [`notebooks/exp4_qwen25_q8_math_wsp_colab.ipynb`](notebooks/exp4_qwen25_q8_math_wsp_colab.ipynb) | Exp 4: `Qwen2.5-0.5B Q8_0` Tier 1 (69 Tests + 43,153 Gens) & Tier 2 (GGUF Reconstruct) | ~45 s – 2 min *(~8 s w/o download)* | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hugeson0235/weight_space_programming_quantization/blob/main/notebooks/exp4_qwen25_q8_math_wsp_colab.ipynb) |

- **KAIST AIC.30300 Course Project Submission Zip (37 MB):** [`20210557_SeunghoJang_project.zip`](20210557_SeunghoJang_project.zip) *(Tier-3 full GPU benchmark re-inference for Exp 4 requires a separate NVIDIA CUDA GPU environment; see [`exp4_qwen25_q8_math_wsp/REPORT.md`](exp4_qwen25_q8_math_wsp/REPORT.md).)*

---

## Setup & Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps minatar==1.0.15

# --- Experiment 1 (SmallCNN CIFAR-10) ---
mkdir -p exp1_smallcnn_ptq/data
curl -fsSL https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz | tar xz -C exp1_smallcnn_ptq/data
python exp1_smallcnn_ptq/llm/score.py p2 runs/p2_gpt-6.2-astra_high/reply.txt

# --- Experiment 2 (11 Blind MNIST DDPMs, int4 & ternary int2) ---
python exp2_mnist_ddpm_ptq/data.py             # download MNIST & build 12x12 cache
python exp2_mnist_ddpm_ptq/quant.py            # baselines + 4k-image oracle (int4 & int2)
python exp2_mnist_ddpm_ptq/analyze_and_plot.py # score all 24 runs + regenerate figures

# --- Experiment 3A (4 Blind PPO Policies) ---
python exp3_rl_policies_ptq/exp3a_ppo_which_game_ptq/quant.py            # baselines + 4k-state oracle
python exp3_rl_policies_ptq/exp3a_ppo_which_game_ptq/analyze_and_plot.py # score all 12 runs + figures

# --- Experiment 3B (MinAtar Policies, int8/int6/int4 Exp8-style session) ---
(cd exp3_rl_policies_ptq/exp3b_minatar_write_from_scratch_ptq && pytest) # run unit tests (see REPORT.md)

# --- Experiment 4 (Qwen2.5-0.5B-Instruct Native GGUF Q8_0, AWQ, GPTQ) ---
# Tier 1: Run 69 pure-CPU native weight-editing & statistical evaluation unit tests:
(cd exp4_qwen25_q8_math_wsp && PYTHONPATH=src pytest -q \
  tests/test_formats.py tests/test_ggml_native.py tests/test_awq_native.py \
  tests/test_gptq_native.py tests/test_stats.py tests/test_math_v2_stats.py \
  tests/test_exp8_gguf_logical.py)
# Tier 1: Verify all 43,153 bundled individual per-question generations & regenerate figures:
python exp4_qwen25_q8_math_wsp/scripts/verify_individual_generations.py
python exp4_qwen25_q8_math_wsp/plot_exp4.py
# Tier 2: Download official original GGUF (ca59ca7f...) & bit-exact reconstruct modified GGUF (fe15156d...):
python exp4_qwen25_q8_math_wsp/scripts/download_and_reconstruct_gguf.py \
  --out-dir exp4_qwen25_q8_math_wsp/models --verify-diff
```

To run new LLM inference or access private HF backups, store credentials in a gitignored `.env` at the repository root (`LETSUR_API_KEY`, `OPENAI_API_KEY`, and/or `HF_TOKEN`).

## Attribution & License

- `exp1_smallcnn_ptq/` vendors checkpoints, exports, prompts, reference implementations, and saved Claude baseline replies from [`urbste/weight-space-programming-ptq`](https://github.com/urbste/weight-space-programming-ptq) under the MIT License ([`LICENSE-upstream-MIT`](LICENSE-upstream-MIT)).
- `exp2_mnist_ddpm_ptq/` adapts the exact `12×12` x0-prediction DDPM architecture and blind weight-inspection framing from [`RikiyaT/lm_understand-logs`](https://github.com/RikiyaT/lm_understand-logs) (`exp2_diffusion`) to official MNIST digits.
- `exp3_rl_policies_ptq/exp3a_ppo_which_game_ptq/networks/` uses the 4 trained PPO policy checkpoints and `description.txt` released in [`RikiyaT/lm_understand-logs`](https://github.com/RikiyaT/lm_understand-logs) (`exp1_which_game`).
- `exp3_rl_policies_ptq/exp3b_minatar_write_from_scratch_ptq/` builds on the three MinAtar policy networks released in [`RikiyaT/lm_understand-logs`](https://github.com/RikiyaT/lm_understand-logs) (`exp5_write_from_scratch`).
- `exp4_qwen25_q8_math_wsp/` summarizes and bundles code, bit-exact native overlay, and individual generations from [`hugeson0235/exp8-p10c-qwen25-q8-backup-20261201`](https://huggingface.co/datasets/hugeson0235/exp8-p10c-qwen25-q8-backup-20261201) adapting [`RikiyaT/lm_understand-logs`](https://github.com/RikiyaT/lm_understand-logs) (`exp8_math`) to official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (`q8_0`).
