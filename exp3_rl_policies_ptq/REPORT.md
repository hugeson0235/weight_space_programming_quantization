# Experiment 3: Weight-Space Programming for Quantized RL Policies (Part 3A & Part 3B)

Experiment 3 investigates weight-space programming (WSP) on quantized reinforcement learning (RL) policy networks along **two complementary axes**:

- **Part 3A ([`exp3a_ppo_which_game_ptq/`](exp3a_ppo_which_game_ptq/REPORT.md)) — WSP Method Comparison (`int4`, Strictly Tool-Free):** Evaluates `P1 Blind`, `P1 Informed`, and 10-chunk `P2 Blind` (`gpt-6.2-astra`) on 4 blind `10×10` grid PPO policies (`Breakout`, `Pong`, `Pac-Man`, `Freeway`; `500→32→32→5`, `tanh`, 17,253 params). Demonstrates `8/8` blind game identification, semantic conservation-law discovery (constant wall folding, 1-ball/1-agent channel recentering), and parity with or gains over a 4,096-state rollout-calibrated PTQ oracle on Breakout and Freeway.
- **Part 3B ([`exp3b_minatar_write_from_scratch_ptq/`](exp3b_minatar_write_from_scratch_ptq/REPORT.md)) — Bit-Width Sweep (`int8`/`int6`/`int4`, Exp8-Style Interactive Sandbox, No FP32 Access):** Evaluates `gpt-6-astra` repairing the 3 MinAtar policies (`Breakout`, `Seaquest`, `Asterix`; `600→32→32→6`, `tanh`, 20,486 params) across `int8`, `int6`, and `int4` per-tensor PTQ using up to 50 forward passes without ever seeing FP32 weights. Recovers **`8/9`** game × bit-width conditions to **`≥90%`** of FP32 (`95.1%–109.5%`, Seaquest `int4` `74.2%`), illustrating outlier-driven collapse at `int8` (Breakout `0.1%`), functional compensation surpassing FP32 (Asterix `int4` `109.5%`), and the pass/cost scaling frontier across bit-widths.

## Combined Summary

| Part | Target Policies | Focus Axis | Protocol / Feedback | Headline Result |
|---|---|---|---|---|
| **3A** | 4 Blind Atari-Grid PPO Policies (`17.3k` params) | WSP protocol ablation (`P1 Blind`, `P1 Informed`, `P2 Blind`) at `int4` | Strictly tool-free (`tools: []`), FP32 + RTN weights visible | `8/8` blind ID; `P2 Blind` reaches `72.9% / 76.4% (P1 Inf) / 87.1% / 95.6%` agree; beats 4k-state oracle on Breakout (`17.82` vs `16.09`) |
| **3B** | 3 MinAtar Policies (`20.5k` params) | Bit-width sweep (`int8`, `int6`, `int4`) | Exp8-style Python sandbox (≤50 forward passes), **zero FP32 weight access** | **`8/9` conditions ≥90% FP32** (`95.1%–109.5%`; Seaquest `int4` `74.2%`); Asterix `int4` beats FP32 across all 4 seeds (`108%–110%`) |

See [`exp3a_ppo_which_game_ptq/REPORT.md`](exp3a_ppo_which_game_ptq/REPORT.md) and [`exp3b_minatar_write_from_scratch_ptq/REPORT.md`](exp3b_minatar_write_from_scratch_ptq/REPORT.md) for full quantitative tables, mechanistic analyses, and reproduction commands, or run the unified Colab notebook [`notebooks/exp3_rl_policies_ptq_colab.ipynb`](../notebooks/exp3_rl_policies_ptq_colab.ipynb).
