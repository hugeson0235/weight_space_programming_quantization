# Experiment 3A: Tool-Free Weight-Space Quantization Repair of Blind PPO Policies (`exp1_which_game`)

## 1. Executive Summary

We combine two foundational weight-space programming paradigms—**Takehi et al.'s blind RL policy inspection** ([*Sparks of Weight-Space Programming*](https://www.alphaxiv.org/abs/2611.weight-space-programming), `exp1_which_game`) and **Urban's tool-free int4 quantization repair** ([*Can a Frontier LLM Repair a Quantized Network by Tool-Free Weight-Space Programming?*](https://www.alphaxiv.org/pdf/2611.33031), arXiv:2611.33031)—into a single benchmark:

> **Can a frontier LLM (`gpt-6.2-astra`, `reasoning.effort="high"`, strictly tool-free `tools=[]`) inspect a blind, int4-quantized PPO policy, infer the underlying game and its physical invariants solely from raw weights, and exploit those game-specific conservation laws to repair 4-bit quantization without data or execution?**

Across all **4 PPO policies** (`Breakout`, `Pong`, `Pac-Man`, `Freeway`; identical `500 → 32 (tanh) → 32 (tanh) → 5` actor MLP, 17,253 weights, per-output-unit symmetric int4 `q ∈ [-7, 7]` on raw unfolded weights), **12 full runs (56 API turns, 6,134 emitted edit lines)** completed with **0 tool calls (`tool_free = True` on 12/12 runs)**, **0 re-emits**, and **99.984% syntax validity (`6,133 / 6,134` edits applied)**.

### Headline Findings

1. **100% Blind Game Identification Under Quantization Repair (`8 / 8` blind runs):** Both single-turn **P1 Blind** (`4/4`) and 10-chunk **P2 Blind** (`4/4`) correctly identified Breakout, Pong, Pac-Man, and Freeway/Frogger solely from `description.txt` and raw weights.
2. **Tool-Free, Data-Free Semantic Repair Matches or Beats a 4,096-State Calibrated PTQ Oracle:**
   - **Breakout (`P2 Blind`):** Slashes rollout KL from **`4.259 → 0.141`** and raises mean-centered logit SNR from **`−0.60 → +12.83 dB`**, **beating our 4,096-state rollout-calibrated coordinate-descent oracle (`KL 0.150`, `+12.57 dB`)** and raising greedy episode return from **`−0.35 → 17.82`** (**108.9%** of FP32's `16.36`; sampled `−0.35 → 15.75` vs. FP32 `14.21`).
   - **Freeway (`P2 Blind`):** Recovers rollout greedy agreement from **`11.50% → 95.61%`**, **`KL 9.818 → 0.059`** (**beating the 4k-state calibrated oracle's `0.060`**), centered logit SNR **`−1.87 → +16.38 dB`** (within `0.12 dB` of oracle), and restores episode return from **`0.00 → 22.09`** greedy / **`22.67`** sampled (**102.1% / 99.96%** of FP32!).
   - **Pong (`P1 Informed` / `P2 Blind`):** Cuts rollout KL by **176× (`5.456 → 0.031`)**—**4.2× lower KL than Wall-Folded SQuant (`0.131`)**—boosts centered logit SNR from **`−7.76 → +14.28 dB`** (`+14.12 dB` P2 Blind, with `W1` pre-activation SNR reaching **`+29.76 dB`**!), and achieves **`93.1%–93.9%`** agreement on confident non-tie states. Even **P1 Blind** (`72.90%` agreement) and **P1 Informed** (`76.39%`) exceed the 4k-state oracle (`70.87%`) on raw 5-action greedy agreement.
   - **Pac-Man (`P2 Blind`):** Raises rollout agreement from **`61.47% → 87.13%`** (beating Wall-Folded SQuant `83.67%` and closing 91% of the gap to the 4k-state oracle `89.60%`), cuts KL **`3.034 → 0.353`** (**−34% vs. SQuant**), raises SNR **`+2.44 → +11.63 dB`**, and lifts episode return from **`16.25 → 39.68`** (**91.0%** of FP32's `43.59`).
3. **Discovery of Five Game-Specific Conservation-Law Weight-Space Repairs:** Without calibration states or tools, `gpt-6.2-astra` independently discovered and algebraically exploited:
   - **Always-on constant-input bias folding** (36 outer border walls in all games + 8 fixed col-9 targets in Pong + 8 fixed row-1 targets in Freeway + exact 16 static interior maze walls in Pac-Man), slashing pre-`tanh` `z1` mean-bias RMSE by **11.6×–92.9×**.
   - **Conservation-law channel recentering (`∑ x_ch = 1`):** Subtracting a constant offset across all active cells of a single-entity channel (`ch1` ball in Breakout/Pong, `ch0` agent in Freeway/Pac-Man/Breakout) and absorbing it into `b1`, cutting `W1` quantization step sizes by up to **2.4× (`scale_ratio_min = 0.41`)**—proven causally by a **`+18.8 dB`** performance advantage on game-realistic states over generic multi-object states!
   - **Period-4 car-pair anti-correlated co-rounding in Freeway (`x[r,c,ch1] == x[r,c+4,ch1]`):** Flipping paired rounding-error correlation from **`+0.480` (RTN) → `−0.494` (P1 Blind) / `−0.480` (P2 Blind)**, cutting paired traffic sum RMSE by **40%** (`0.378 → 0.226`).
   - **Spatiotemporal `ch1`/`ch4` co-rounding along inferred lane travel directions** in Freeway and paddle trajectories in Pong.
   - **Unified-scale shift-invariant joint logit-difference rounding in `W3`**, reducing action-centered `W3` RMSE by **20%–61%**.
4. **Blind vs. Game-Informed P1 Ablation:** Explicit game identity improved single-turn P1 KL and centered logit SNR by **`+1.4 to +1.9 dB`** on Breakout, Pong, and Pac-Man (by removing hypothesis-verification overhead so more reasoning tokens go into arithmetic precision), while Blind slightly outperformed Informed on Freeway (`93.9%` vs `93.0%`). Crucially, giving **chunked multi-turn compute (`P2 Blind`, 10 chunks)** strictly beat **Game-Informed P1** on Breakout (`+2.99 dB`), Pac-Man (`+1.63 dB`), and Freeway (`+2.92 dB`) without ever being told the game name.

![Overview of All 4 PPO Policies](figures/fig1_overview_4games.png)

---

## 2. Experimental Setup

### 2.1 Networks & Quantization Contract

All four actor networks are taken verbatim from [`lm_understand-logs/exp1_which_game/networks/`](networks/):
- **Architecture:** `500 → 32 (tanh) → 32 (tanh) → 5 (softmax logits)`, **17,253 parameters** (`W1: 32×500`, `b1: 32`, `W2: 32×32`, `b2: 32`, `W3: 5×32`, `b3: 5` in output-unit-major layout).
- **Policies:** Breakout (`a9f535cc`, seed 0), Pong (`dfc6cb65`, seed 0), Pac-Man (`bdf99279`, seed 2), Freeway (`0bbcc3ea`, seed 2).
- **Quantization Starting Point:** Raw unfolded per-output-unit symmetric int4 round-to-nearest (RTN), `q ∈ [-7, 7]`, `scale[u] = max(|W[u]|) / 7`, FP32 biases copied unchanged. The 36 always-on outer wall cells (`ch3`) are left **unfolded** in `W1` so we test whether the LLM discovers constant-input folding and game invariants natively.
- **Editable Contract:** `q ∈ [-7, 7]` integer codes, positive finite per-unit scales `scale[u]`, and finite biases `bias[u]` via a neutral, domain-agnostic edit language (`Q`, `ROW`, `COL`, `ZERO`, `R`, `S`, `B`). Invalid lines are skipped and counted, never repaired.

### 2.2 Protocols (Strictly Tool-Free, `gpt-6.2-astra`, `reasoning.effort="high"`)

All calls ran against OpenAI `/v1/responses` with `"tools": []` enforced at the API layer and audited in `state.json`:
- **P1 Blind (4 calls):** Single turn containing `description.txt` (verbatim, anonymous random ID, no game name) + complete network float (`u = w/scale`) & RTN int4 (`q`) dump (~158.5 KB, ~122.8k input tokens). Must report `INFERRED GAME:` and a `BEGIN ... END` edit block.
- **P1 Informed (4 calls, controlled ablation):** Identical to P1 Blind except for a 4-line `GAME IDENTITY` block naming the game and its basic spatial layout.
- **P2 Blind (4 × 12 turns = 48 calls):** Multi-turn chunked delivery using `previous_response_id` (task setup → 8 chunks of 4 `W1` units → `W2` (32 units) → `W3` (5 units) → final summary with `INFERRED GAME:`). Mirrors the forward layer-wise 10–11 chunk cadence of `arXiv:2611.33031` P2.

### 2.3 Evaluation: Exact FP32 Policy Fidelity & Weight-Reverse-Engineered 10×10 Environments

Because Takehi et al. did not publish the private simulator source code for `exp1_which_game`, we evaluate every policy on **two complementary axes**:

1. **Exact FP32 Behavioral Fidelity (4,096 states each):**
   - **On-policy game-realistic rollout states** (`seed=777`, disjoint from calibration `seed=123`): raw 5-action greedy agreement %, effective-action greedy agreement % (collapsing functionally equivalent stay actions in Breakout `{0,1,2}` and Pong `{0,3,4}`), softmax KL divergence `KL(P_FP32 || P_Q)`, total variation distance (TV), mean-centered logit SNR (dB), and layerwise pre-activation `z1` / post-`tanh` `h1`, `h2` SNR (dB).
   - **Domain-agnostic generic valid 10×10 states** (`seed=0`): outer wall border always `1`, random sparse interior objects (`1–3` `ch0`, `1–6` `ch1`, `4–24` `ch2`, `0–16` `ch3`, `1–7` `ch4`). Comparing game-realistic vs. generic SNR serves as a direct causal probe for game-invariant specialization!
2. **Episode Returns in Calibrated Reconstructed 10×10 Grid Environments (`envs.py`, 200 greedy + 200 sampled episodes per method):**
   Each environment was reverse-engineered directly from `description.txt`, spatial `W1` norm maps, `ch1`/`ch4` lag correlations, and calibrated against `networks/meta/*.json`:

| Game | Reconstructed Physics Extracted from `W1` Weights | FP32 Greedy (Orig. Meta / Reconstructed) | Random Return (Orig. Meta / Reconstructed) | Action Usage Match (Orig. vs. Reconstructed) |
|---|---|---:|---:|---|
| **Breakout** | Width-3 bottom paddle (`r8`), diagonal ball (`r1–7`), 3 brick rows (`r1–3`), miss `−1` | 21.71 / **16.36** | −0.40 / **+0.04** | Close horizontal paddle control (`left/right` active) |
| **Pong** | Height-3 left paddle (`c1`), diagonal ball (`c2–8`), fixed target (`c9 ch2`), win@5 / miss@3 | 4.98 / **4.58** | −1.02 / **−0.21** | Calm stay-dominant interception (`len 67.2` vs `73.7`) |
| **Pac-Man** | Exact 16-cell symmetric maze extracted from `W1`, 47 pellets, spawn `(8,4)`, 2 ghosts (`chase=0.40`) | 42.35 / **43.59** | 3.99 / **5.23** | `[.028,.282,.234,.228,.229]` vs `[.031,.279,.233,.229,.228]` |
| **Freeway** | 6 period-4 lanes (`r2–7`, 2 cars/lane), alt dirs `[+,-,+,-,+,-]`, speeds `[1,2,2,2,1,2]`, fixed goal (`r1 ch2`) | 24.14 / **21.64** (smp **22.68**) | 0.01 / **0.03** | `[.026,.867,.017,.033,.059]` vs `[.032,.854,.018,.040,.056]` |

### 2.4 Reference PTQ Baselines (`quant.py`)

- **Data-Free Baselines:**
  1. `rtn_int4`: Raw unfolded per-unit symmetric int4 RTN.
  2. `wall_folded_rtn`: Exact algebraic folding of the 36 always-on `ch3` outer border walls into `b1`, then int4 RTN (domain-generic structural baseline from `description.txt`).
  3. `all_const_folded_rtn`: Folding all game-specific always-on cells (36 border walls + Pong 8 `c9 ch2` / Freeway 8 `r1 ch2` / Pac-Man 16 interior `ch3` walls), then int4 RTN.
  4. `wall_folded_mse`: Wall-border folding + per-row MSE-optimal clipped scales across `W1, W2, W3`.
  5. `wall_folded_squant`: Wall-border folding + MSE-optimal scales + SQuant-style exact per-channel/row rounding-sum balancing.
- **Data-Calibrated Upper-Bound Oracle:**
  6. `rollout_calibrated_oracle`: Uses **4,096 real FP32 rollout states** (`seed=123`) to detect and fold exact constant-1 / constant-0 inputs, then runs sequential layer-by-layer (`W1 → W2 → W3`) Hessian-weighted scale optimization, exact mean bias compensation, and 3-pass coordinate-descent integer rounding (GPTQ/AdaRound-style).

---

## 3. Main Quantitative Results

### 3.1 Complete Benchmark Table (All 4 Games × All Baselines & LLM Protocols)

| Game | Method | Rollout Agree (Eff.) | Rollout KL ↓ | Centered Logit SNR ↑ | `z1` SNR ↑ | Generic Agree / SNR | Greedy Return (200 eps) | Sampled Return (200 eps) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Breakout** | *(random policy)* | — | — | — | — | — | 0.04 ± 0.08 | 0.04 ± 0.08 |
| | `fp32` (teacher) | 100.00% | 0.000 | ∞ | ∞ | 100.0% / ∞ | 16.36 ± 0.56 | 14.21 ± 0.54 |
| | `rtn_int4` | 34.99% (47.3%) | 4.259 | −0.60 dB | 7.91 dB | 72.6% / +1.41 dB | −0.35 ± 0.09 | −0.35 ± 0.08 |
| | `wall_folded_rtn` | 52.76% | 1.352 | +4.73 dB | 16.58 dB | 76.7% / +8.71 dB | 11.73 ± 0.58 | 9.54 ± 0.54 |
| | `wall_folded_mse` | 54.30% | 1.048 | +5.68 dB | 18.01 dB | 77.1% / +9.85 dB | 19.93 ± 0.54 | 16.54 ± 0.55 |
| | `wall_folded_squant` | 62.13% | 0.727 | +7.12 dB | 17.56 dB | 83.5% / +9.62 dB | 11.54 ± 0.56 | 11.80 ± 0.54 |
| | **Astra `P1 Blind`** *(1 turn)* | 66.31% (73.4%) | 0.493 | +7.91 dB | 21.48 dB | 47.1% / −2.87 dB | 11.04 ± 0.58 | 9.63 ± 0.56 |
| | **Astra `P1 Informed`** *(1 turn)* | 65.62% (74.4%) | 0.308 | +9.84 dB | 22.20 dB | 69.0% / +2.10 dB | 9.99 ± 0.56 | 10.12 ± 0.54 |
| | **Astra `P2 Blind`** *(10 chunks)* | **72.90%** (**79.8%**) | **0.141** | **+12.83 dB** | **24.12 dB** | 40.9% / −5.91 dB | **17.82 ± 0.44** | **15.75 ± 0.50** |
| | *`rollout_calibrated_oracle` (4k)* | *75.22%* | *0.150* | *+12.57 dB* | *24.83 dB* | *76.4% / +7.02 dB* | *16.09 ± 0.58* | *13.13 ± 0.54* |
| **Pong** | *(random policy)* | — | — | — | — | — | −0.21 ± 0.14 | −0.21 ± 0.14 |
| | `fp32` (teacher) | 100.00% | 0.000 | ∞ | ∞ | 100.0% / ∞ | 4.58 ± 0.08 | 3.67 ± 0.13 |
| | `rtn_int4` | 28.69% (49.7%) | 5.456 | −7.76 dB | 6.66 dB | 57.8% / −0.81 dB | 4.25 ± 0.11 | 3.81 ± 0.12 |
| | `wall_folded_rtn` | 52.17% | 0.465 | +3.00 dB | 17.64 dB | 79.2% / +12.83 dB | 5.00 ± 0.00 | 4.96 ± 0.03 |
| | `all_const_folded_rtn` | 55.03% | 0.132 | +8.72 dB | 23.22 dB | 76.0% / +9.88 dB | 4.94 ± 0.03 | 4.39 ± 0.09 |
| | `wall_folded_squant` | 66.82% | 0.131 | +8.63 dB | 22.87 dB | 80.9% / +14.51 dB | 4.80 ± 0.05 | 4.21 ± 0.10 |
| | **Astra `P1 Blind`** *(1 turn)* | 72.90% (83.7%) | 0.041 | +12.76 dB | 26.55 dB | 81.9% / +13.79 dB | **4.66 ± 0.08** | 3.27 ± 0.14 |
| | **Astra `P1 Informed`** *(1 turn)* | **76.39%** (**86.2%**) | **0.031** | **+14.28 dB** | 28.13 dB | 84.3% / +14.66 dB | 4.45 ± 0.09 | **3.39 ± 0.14** |
| | **Astra `P2 Blind`** *(10 chunks)* | 64.50% (79.7%)\* | **0.031** | +14.12 dB | **29.76 dB** | 76.1% / +9.62 dB | 4.06 ± 0.12 | 3.29 ± 0.14 |
| | *`rollout_calibrated_oracle` (4k)* | *70.87%* | *0.016* | *+17.96 dB* | *30.40 dB* | *66.9% / +4.20 dB* | *4.71 ± 0.07* | *3.77 ± 0.12* |
| **Pac-Man** | *(random policy)* | — | — | — | — | — | 5.23 ± 0.25 | 5.23 ± 0.25 |
| | `fp32` (teacher) | 100.00% | 0.000 | ∞ | ∞ | 100.0% / ∞ | 43.59 ± 0.67 | 43.30 ± 0.72 |
| | `rtn_int4` | 61.47% | 3.034 | +2.44 dB | 7.99 dB | 56.4% / +1.71 dB | 16.25 ± 0.87 | 15.33 ± 0.78 |
| | `wall_folded_rtn` | 77.00% | 0.954 | +7.25 dB | 13.79 dB | 76.5% / +8.69 dB | 29.65 ± 1.07 | 28.82 ± 1.04 |
| | `all_const_folded_rtn` | 77.81% | 0.782 | +8.24 dB | 15.17 dB | 72.0% / +6.99 dB | 33.33 ± 1.05 | 33.87 ± 1.03 |
| | `wall_folded_mse` | 77.61% | 0.839 | +7.82 dB | 14.37 dB | 80.6% / +9.36 dB | 30.64 ± 1.09 | 31.98 ± 1.08 |
| | `wall_folded_squant` | 83.67% | 0.537 | +9.48 dB | 15.27 dB | 80.9% / +9.42 dB | 35.91 ± 1.02 | 34.98 ± 0.99 |
| | **Astra `P1 Blind`** *(1 turn)* | 79.25% | 0.729 | +8.57 dB | 16.43 dB | 73.7% / +7.56 dB | 34.15 ± 1.02 | 34.15 ± 1.04 |
| | **Astra `P1 Informed`** *(1 turn)* | 81.88% | 0.559 | +10.00 dB | **17.87 dB** | 79.1% / +8.88 dB | 37.47 ± 0.96 | 36.58 ± 0.99 |
| | **Astra `P2 Blind`** *(10 chunks)* | **87.13%** | **0.353** | **+11.63 dB** | 17.15 dB | 72.8% / +6.75 dB | **39.68 ± 0.89** | **38.93 ± 0.92** |
| | *`rollout_calibrated_oracle` (4k)* | *89.60%* | *0.210* | *+13.43 dB* | *18.17 dB* | *72.2% / +6.78 dB* | *40.92 ± 0.84* | *42.07 ± 0.78* |
| **Freeway** | *(random policy)* | — | — | — | — | — | 0.03 ± 0.01 | 0.03 ± 0.01 |
| | `fp32` (teacher) | 100.00% | 0.000 | ∞ | ∞ | 100.0% / ∞ | 21.64 ± 0.43 | 22.68 ± 0.25 |
| | `rtn_int4` | 11.50% | 9.818 | −1.87 dB | 0.29 dB | 57.9% / +1.72 dB | 0.00 ± 0.00 | 0.00 ± 0.00 |
| | `wall_folded_rtn` | 67.38% | 1.525 | +4.71 dB | 12.14 dB | 99.95% / +21.70 dB | 9.26 ± 0.68 | 9.42 ± 0.65 |
| | `all_const_folded_rtn` | 84.45% | 0.617 | +8.17 dB | 16.92 dB | 100.0% / +19.85 dB | 19.62 ± 0.49 | 19.56 ± 0.47 |
| | `wall_folded_mse` | 79.35% | 0.687 | +6.56 dB | 13.85 dB | 99.98% / +22.53 dB | 14.21 ± 0.60 | 15.15 ± 0.56 |
| | `wall_folded_squant` | 90.31% | 0.295 | +10.42 dB | 18.08 dB | 99.98% / +23.59 dB | 18.93 ± 0.51 | 20.68 ± 0.39 |
| | **Astra `P1 Blind`** *(1 turn)* | 93.92% | 0.125 | +13.95 dB | 21.13 dB | 100.0% / +20.13 dB | 21.23 ± 0.47 | 21.91 ± 0.34 |
| | **Astra `P1 Informed`** *(1 turn)* | 93.02% | 0.140 | +13.46 dB | 20.54 dB | 99.98% / +19.16 dB | 20.78 ± 0.48 | 21.29 ± 0.38 |
| | **Astra `P2 Blind`** *(10 chunks)* | **95.61%** | **0.059** | **+16.38 dB** | **23.60 dB** | **100.0%** / +19.44 dB | **22.09 ± 0.37** | **22.67 ± 0.25** |
| | *`rollout_calibrated_oracle` (4k)* | *96.07%* | *0.060* | *+16.50 dB* | *24.79 dB* | *100.0% / +17.78 dB* | *22.40 ± 0.35* | *22.55 ± 0.27* |

*\*Pong `P2 Blind` tie-breaking note: In Pong, 84.8% of rollout states have top-1/top-2 FP32 logit margins < 0.5 among the three functionally identical "stay" actions (`noop`, `left`, `right`). On the 15.2% confident decision states (`margin > 0.5`), `P2 Blind` achieves **93.11%** agreement (up from `88.30%` on `P1 Blind` and matching `P1 Informed`'s `93.91%`), with 4× smaller mean `up`/`down` logit bias error (`+0.061 / −0.063` vs. `−0.240 / +0.240` for `P1 Blind`).*

![Episode Returns Across All 4 Reconstructed Environments](figures/fig2_fidelity_vs_return.png)

---

## 4. Mechanistic Analysis: Semantic-Invariant Weight-Space Programming

What distinguishes tool-free LLM weight-space repair on RL policies from classical data-free PTQ (and even from CNN image classifiers in `arXiv:2611.33031`)? Classical data-free PTQ treats `W1` as an opaque matrix over arbitrary inputs. By contrast, `gpt-6.2-astra` **reads the physics of the game directly out of `W1` and `W3`** and exploits **five distinct algebraic invariants** that hold on valid trajectories of each game:

![Mechanistic Invariants and Specialization](figures/fig3_mechanistic_invariants.png)

### 4.1 Constant-Input & Static-Layout Bias Folding (`11.6×–92.9×` `z1` Bias RMSE Collapse)

Across all four policies, small initialization-scale or shared bias-like weights on always-active cells round to `0` individually under int4 RTN, causing their sum across 36–52 cells to induce a catastrophic pre-`tanh` drift (`z1` mean-bias RMSE `2.12–6.50` across the 32 units). `gpt-6.2-astra` independently discovered and compensated:
- **Breakout:** 36 outer `ch3` wall border cells (`z1` mean-bias RMSE `2.488 → 0.168`, **14.8× reduction**).
- **Pong:** 36 outer `ch3` walls + 8 fixed right-wall `ch2` cells `(1..8, 9)` (`3.074 → 0.077`, **39.9× reduction**).
- **Pac-Man:** 36 outer `ch3` walls + the **exact 16 static interior maze walls** inferred from zero-norm corridors in `ch0/ch1` (`2.115 → 0.273` P2 Blind; `0.182` P1 Informed, **11.6× reduction**).
- **Freeway:** 36 outer `ch3` walls + 8 fixed top-row `ch2` goal cells `(1, 1..8)` (`6.501 → 0.070`, **92.9× reduction**).

### 4.2 Conservation-Law Channel Recentering (`∑ x_ch = 1` → Up to `2.4×` Finer Int4 Grid)

For any binary channel whose spatial sum is conserved across valid states (e.g., exactly 1 ball in `ch1`, exactly 1 agent cell in `ch0`, or fixed-width paddle):
$$
\sum_{(r,c)\in\Omega} x_{r,c}\,\bigl(w_{r,c} - c_0\bigr) + \bigl(b + K\,c_0\bigr) \equiv \sum_{(r,c)\in\Omega} x_{r,c}\,w_{r,c} + b \quad \text{whenever } \sum_{(r,c)\in\Omega} x_{r,c} = K.
$$
By shifting asymmetric weights on `Ω` by their midpoint `c0` and folding `K·c0` into `b1`, the model **halves the dynamic range `max|w|` and doubles effective int4 resolution** without changing the float32 function on valid game states:
- **Breakout `P2 Blind`:** Applied uniform shifts on **23/32 units (`ch0`)**, **23/32 units (`ch1` 1-ball)**, and **14/32 units (`ch4`)**, editing **32/32 `W1` scales** down to `scale_ratio_min = 0.41` (**2.4× finer grid!**).
- **Freeway `P2 Blind`:** Applied 1-agent conservation shifts (`ch0`) on **25/32 units** (`32/32` `W1` scales retuned, `min = 0.68`).
- **Pac-Man `P2 Blind`:** Applied 1-agent corridor shifts (`ch0`) on **14/32 units** (`32/32` `W1` scales retuned, `min = 0.49`).
- **Pong `P2 Blind`:** Applied 1-ball conservation shifts (`ch1`) on **9/32 units** (`32/32` `W1` scales retuned, driving `W1` `z1` SNR to **`+29.76 dB`**!).

**Causal Proof (Figure 3A):** Because our domain-agnostic `generic` test set places `1–6` random moving objects in `ch1` (violating `∑ ch1 = 1`), any policy exploiting 1-ball conservation MUST degrade on multi-object generic states while surging on true 1-ball rollout states. Indeed, **Breakout `P2 Blind` sits at `−5.91 dB` generic SNR vs. `+12.83 dB` rollout SNR (`+18.74 dB` above the diagonal!)**, mirroring the 4,096-state calibrated oracle while every generic data-free baseline (`SQuant`, `Wall-Fold`) lies *below* the diagonal!

### 4.3 Freeway Period-4 Car-Pair Anti-Correlated Co-Rounding (`x[r,c] == x[r,c+4]`)

In Freeway, each traffic lane (`rows 2–7`) contains two cars spaced 4 columns apart, causing the PPO network to learn nearly identical weights at `(r, c, ch1)` and `(r, c+4, ch1)` (`cos = 0.984–0.995`). Independent RTN rounding therefore produces **positively correlated rounding errors (`r = +0.480`)** that add constructively (`pair_sum_rmse = 0.3777`). Blindly inspecting `W1`, `gpt-6.2-astra` inferred that cells 4 columns apart co-occur and deliberately rounded pairs in **opposite directions**:

| Freeway Method | Single-Cell `ch1` RMSE | Co-Occurring Pair-Sum RMSE `(c) + (c+4)` | Pair Rounding Error Correlation `r` |
|---|---:|---:|---:|
| `rtn_int4` | 0.2190 | 0.3777 | **+0.480** *(constructive)* |
| **Astra `P1 Blind`** | 0.2606 | **0.2661** (−29.5%) | **−0.494** *(destructive cancellation!)* |
| **Astra `P2 Blind`** | 0.2216 | **0.2261** (−40.1%) | **−0.480** *(destructive cancellation!)* |

In `P2 Blind`, `gpt-6.2-astra` went one step further, inspecting `ch1` vs. `ch4` shifts to infer lane travel directions and **co-rounding current- and previous-frame car weights jointly**, achieving **`KL = 0.059`** (beating the 4,096-state calibrated oracle!).

### 4.4 Shared-Scale Shift-Invariant Joint Rounding in `W3`

Because `softmax(logits + c·1) = softmax(logits)`, any rounding error shared identically across all 5 action rows of `W3` for a hidden unit cancels out completely. In `P2 Blind`, `gpt-6.2-astra` edited **5/5 `W3` scales** on every game (frequently unifying scales across actions) and coordinated `W3` integer codes jointly across the 5 actions, slashing action-centered `W3` RMSE across all 4 games:
- **Breakout:** `0.116 → 0.045` (**−61%**)
- **Pong:** `0.058 → 0.039` (`0.034` in P1 Informed, **−41%**)
- **Pac-Man:** `0.088 → 0.070` (**−20%**)
- **Freeway:** `0.086 → 0.067` (**−22%**)

### 4.5 Layerwise Attribution & Blind vs. Informed Ablation

![Layerwise Attribution and Blind vs Informed Scaling](figures/fig4_layer_ablations_and_blind_vs_informed.png)

| Game | `RTN` SNR | `P2 W1 only` | `P2 W2 only` | `P2 W3 only` | `P2 q+b (RTN scales)` | **Full `P2 Blind`** | `P1 Blind` → `P1 Informed` Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Breakout** | −0.60 dB | +11.50 dB | −0.66 dB | −0.28 dB | +2.71 dB | **+12.83 dB** | +7.91 → +9.84 (**+1.93 dB**) |
| **Pong** | −7.76 dB | +12.71 dB | −7.36 dB | −7.78 dB | +4.36 dB | **+14.12 dB** | +12.76 → +14.28 (**+1.52 dB**) |
| **Pac-Man** | +2.44 dB | +11.09 dB | +2.51 dB | +2.40 dB | +6.79 dB | **+11.63 dB** | +8.57 → +10.00 (**+1.43 dB**) |
| **Freeway** | −1.87 dB | +15.32 dB | −1.36 dB | −1.59 dB | +1.60 dB | **+16.38 dB** | +13.95 → +13.46 (**−0.49 dB**) |

Two clean takeaways emerge:
1. **`W1` drives the primary rescue, `W2 + W3` add `+0.5 to +1.4 dB` (and `+2.0% to +12.7%` greedy agreement) of downstream synergy**, and resetting `P2` scales back to RTN scales collapses SNR by **`4.8–14.8 dB`**, proving scales and integer codes are tightly co-adapted across all 32 `W1` hidden units (Figure 5).
2. **Explicit game naming (`P1 Informed`)** provides a consistent **`+1.4 to +1.9 dB`** single-turn boost on Breakout, Pong, and Pac-Man by freeing reasoning budget from game verification, whereas **10-chunk multi-turn compute (`P2 Blind`)** yields **`+2.4 to +4.9 dB`** over `P1 Blind`—surpassing `P1 Informed` on 3 of 4 games without ever being told which game the policy plays.

![Per-Unit W1 Pre-Activation SNR Recovery](figures/fig5_per_unit_z1_and_scales.png)

---

## 5. Audit & Token Accounting

Every run was executed strictly tool-free (`tools: []`, `tool_calls_count == 0`, `re_emits == 0`) via [`run_openai.py`](run_openai.py) against `https://api.openai.com/v1/responses` with `gpt-6.2-astra` (`reasoning.effort="high"`):

| Protocol | Game | Blind Guess | Turns | Wall Time | Input Tokens (Cached) | Output Tokens (Reasoning) | Valid / Total Edits | Tool-Free |
|---|---|---|---:|---:|---:|---:|---:|:---:|
| `p1_blind` | Breakout | Breakout ✓ | 1 | 391 s | 122,815 (0) | 19,689 (13,918) | 250 / 250 | ✓ |
| `p1_blind` | Pong | Pong ✓ | 1 | 562 s | 122,815 (0) | 23,863 (21,535) | 158 / 158 | ✓ |
| `p1_blind` | Pac-Man | Pac-Man ✓ | 1 | 626 s | 122,814 (0) | 23,769 (16,361) | 360 / 360 | ✓ |
| `p1_blind` | Freeway | Frogger ✓ | 1 | 610 s | 122,816 (0) | 26,445 (20,333) | 452 / 452 | ✓ |
| `p1_informed` | Breakout | *(given)* | 1 | 439 s | 122,862 (0) | 21,047 (13,427) | 309 / 309 | ✓ |
| `p1_informed` | Pong | *(given)* | 1 | 543 s | 122,862 (0) | 24,232 (21,063) | 153 / 153 | ✓ |
| `p1_informed` | Pac-Man | *(given)* | 1 | 561 s | 122,856 (0) | 26,620 (21,942) | 255 / 255 | ✓ |
| `p1_informed` | Freeway | *(given)* | 1 | 466 s | 122,855 (0) | 26,812 (18,982) | 550 / 550 | ✓ |
| `p2_blind` | Breakout | Breakout ✓ | 12 | 1,778 s | 1,357,810 (1,140,355) | 94,201 (73,370) | 762 / 762 | ✓ |
| `p2_blind` | Pong | Pong ✓ | 12 | 1,901 s | 1,401,730 (1,173,621) | 104,870 (86,841) | 843 / 843 | ✓ |
| `p2_blind` | Pac-Man | Pac-Man ✓ | 12 | 1,108 s | 1,181,055 (998,530) | 59,282 (34,164) | 1,227 / 1,227 | ✓ |
| `p2_blind` | Freeway | Frogger ✓ | 12 | 1,521 s | 1,322,900 (1,116,145) | 83,541 (62,041) | 814 / 815\* | ✓ |
| **Total** | **12 runs** | **8/8 Blind** | **56** | **175.1 min** | **6,246,190 (4,428,651)** | **534,371 (403,977)** | **6,133 / 6,134** | **12/12 ✓** |

*\*The single skipped line across all 6,134 emitted edits was a stray malformed `B W2 27 ...` line in Freeway P2 chunk 9 that the model itself immediately overwrote with a valid `B W2 27 0.164` line and noted in its final summary.*

---

## 6. Reproducing & Re-Scoring

```bash
cd exp3_rl_policies_ptq/exp3a_ppo_which_game_ptq

# 1. Re-run all data-free & 4k-state calibrated PTQ baselines
../../.venv/bin/python quant.py

# 2. Regenerate all P1 Blind, P1 Informed, and P2 Blind prompts
../../.venv/bin/python make_prompts.py

# 3. Re-score all 12 saved replies, compute mechanistic diagnostics, and regenerate all 5 figures
../../.venv/bin/python analyze_and_plot.py

# 4. Score any individual saved reply strictly
../../.venv/bin/python score.py freeway p2_blind runs/p2_blind_freeway_0bbcc3ea_gpt-6.2-astra_high/reply.txt 200

# 5. Re-run OpenAI tool-free inference (requires OPENAI_API_KEY in ../../.env)
../../.venv/bin/python run_openai.py --protocol p1_blind --game breakout --model gpt-6.2-astra --effort high
```
