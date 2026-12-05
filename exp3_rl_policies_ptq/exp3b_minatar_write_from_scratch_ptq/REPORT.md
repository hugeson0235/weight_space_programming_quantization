# Experiment 3B: Repairing Quantized MinAtar Policies (`int8`/`int6`/`int4`) by Weight-Space Programming

**Question.** Post-training quantization breaks an existing game-playing policy network. Can an LLM bring it back by
editing the quantized integers directly, on the same integer grid, without ever seeing the fp32 weights?

**Networks.** The three networks Astra wrote in Takehi et al.'s
[`lm_understand-logs/exp5_write_from_scratch`](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp5_write_from_scratch):
MinAtar Breakout, Seaquest and Asterix, `600 -> 32 -> 32 -> 6`, tanh, 20,486 parameters (`networks/<game>/hand.npz`).

**Editor.** `gpt-6-astra` through the OpenAI Responses API.

All recovery percentages are of the fp32 network's score. Detailed notes, failed runs and every intermediate number
are in [`docs/02-exp5-results.md`](docs/02-exp5-results.md) (Korean).

## 1. Reproducing the paper's scores

Scoring follows the paper: mean score over 1,000 episodes of MinAtar 1.0.15, actions sampled from the softmax of the
logits, sticky actions 0.1, episodes cut at 10,000 steps. The paper does not state its evaluation seed, so we check
agreement within 2 standard errors. (The "seeds" in the paper are PPO training seeds of the baselines.)

| Game | Ours (seed 0) | Paper | Verdict |
|---|---:|---:|---|
| Breakout | 500.60 | 517.41 | reproduced |
| Seaquest | 51.34 | 53.11 | reproduced |
| Asterix | 54.82 | 53.18 | reproduced |

## 2. Quantization

Per-tensor symmetric post-training quantization of all six tensors (scale = max|w| / qmax).

| Game | fp32 | int16 | int8 | int6 | int5 | int4 | int3 | int2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout | 500.60 | 500.60 | 0.50 | 0.50 | 0.50 | 0.50 | 0.58 | 0.50 |
| Seaquest | 51.34 | 51.44 | 44.74 | 32.27 | 4.27 | 2.11 | 2.02 | 0.00 |
| Asterix | 54.82 | 54.81 | 48.15 | 19.40 | 3.68 | 0.34 | 0.29 | 0.47 |

Breakout already collapses at int8: one tensor mixes very large values (W2 up to 1000) with small ones (0.01 to 0.18),
and the small ones all round to 0.

## 3. Repair results

**Session condition (modelled on the paper's Exp8).**
- One continuing conversation, reasoning effort `max`, with an explanation required before every step.
- A Python sandbox: no network, no read access to the project (fp32 weights, keys), and no MinAtar installed.
- Up to 50 forward passes. A pass either plays the original or the edited network (or both on the same episodes), or
  reads logits and hidden activations on chosen inputs.
- Edits must stay on the quantized integer grid. Scaling a whole tensor by a constant is refused.

**Stop rule (ours).** The session stops when the edit reaches 90% of fp32 on a separate validation set (seed 101,
3,000 episodes). Both conditions must hold: the 95% lower bound is at least 90%, and the paired gain over the quantized
network is significant. The final edit is whatever was last saved; we never pick the best checkpoint.

**Test sets.** Final scores use seed 0 (1,000 episodes). Seeds 1 to 3 (1,000 episodes each) are an extra check.

| Game | Bits | Quantized | Repaired (seed 0) | Repaired (mean of seeds 0-3) | Forward passes | Cost (USD) |
|---|---|---:|---:|---:|---:|---:|
| Breakout | int8 | 0.1% | **101.8%** | 98.8% | 6 | 1.15 |
| Breakout | int6 | 0.1% | **101.2%** | 100.6% | 14 | 2.81 |
| Breakout | int4 | 0.1% | **97.6%** | 95.4% | 13 | 2.37 |
| Seaquest | int8 | 87% | **102.9%** | 100.8% | 6 | 2.18 |
| Seaquest | int6 | 63% | **99.4%** | 94.5% | 41 | 10.88 |
| Seaquest | int4 | 4% | 74.2% (passes used up) | 71.2% | 50 | 13.65 |
| Asterix | int8 | 88% | **97.7%** | 96.6% | 5 | 1.19 |
| Asterix | int6 | 35% | **95.1%** | 99.0% | 7 | 1.35 |
| Asterix | int4 | 0.6% | **109.5%** | 108.8% | 20 | 4.36 |

- **8 of 9 conditions recover to at least 90%.**
  - The paired gain over the quantized network, measured on the same episodes of seeds 1 to 3, is significant in every
    run. Every int6 and int4 run clears 10 standard errors. The int8 gains are smaller: Seaquest +8.3 to +8.8 and
    Asterix +2.7 to +5.8.
  - Seaquest int4 climbs from 4% to 74% but runs out of passes.
- **Asterix int4 ends above the original fp32 network** on all four seeds (108 to 110%).
- **Seaquest is the hardest game.** At int6 the score went up and down for 40 passes, and at one point fell below the
  quantized network.
- **One-shot baseline (paper's Exp5 conditions: no tools, no feedback, one reply, effort `xhigh`, int8).**
  - Breakout recovers to 100.9%.
  - Seaquest (87.9%) and Asterix (84.6%) do not.
- **The int8 edits compensate rather than restore.**
  - Seaquest changed 26 integers and Asterix only 2, mostly at weights that had almost no rounding error.
  - Breakout changed 440 integers, rebuilding four dead first-layer units as "paddle vs. landing column" detectors.
- **Total API spend:** $45.79, including the failed and abandoned runs.

## Layout

```
src/wsp_lab/quantwsp/   library: contracts.py (interfaces), settings.py (all defaults), quantize, evaluate,
                        edit language, sandbox, Exp8-style session, one-shot loop
scripts/exp5_*.py       fetch -> reproduce -> quant_sweep -> recover (one-shot) -> session (Exp8-style) -> score_net
tests/                  12 tests (quantization, edit language, observation, scripted session in the real sandbox)
docs/                   plan, full results, notes on the paper's Exp8 procedure (Korean)
results/                everything the runs wrote (copied from runs/exp5; sandbox work dirs and per-pass nets omitted)
  reproduce.json, quant/sweep_seed0.json
  recover/<game>_int8_gpt-6-astra_xhigh/round_00/      one-shot reply, edit report, scores
  session8/<game>_int<bits>_p50_gpt-6-astra_max*/      final.json, final_net.npz, quantized.npz, meta.json,
      hidden_evals.jsonl, checkpoints/, explanations.md, turns/ (every prompt and response),
      robustness_seeds123.json (key "quant" = quantized network, or "int8" in the int8 runs)
  spend.jsonl                                           cost ledger
  logs/
```

`session8/seaquest_int8_..._max` (no suffix) and `asterix_int8_..._v2` are failed runs that we kept. They led to the
current stop rule: the first stopped on the test set itself, and the second stopped on a lucky no-op. See the results
document.

## Running

Run every command from this folder. The scripts are named `exp5_*` because they follow the paper's Exp5.

```
python3 -m venv .venv && .venv/bin/pip install --no-deps minatar==1.0.15 && .venv/bin/pip install numpy openai pytest
python3 -m venv ~/.cache/wsp_exp5/sandbox-venv && ~/.cache/wsp_exp5/sandbox-venv/bin/pip install numpy scipy sympy pandas networkx scikit-learn
.venv/bin/python scripts/exp5_fetch.py                        # public weights, prompts, paper scores -> data/exp5
.venv/bin/python scripts/exp5_reproduce.py                    # 1. reproduce the paper's scores
.venv/bin/python scripts/exp5_quant_sweep.py                  # 2. bit-width sweep
.venv/bin/python scripts/exp5_recover.py --rounds 1           # 3a. one-shot repair
.venv/bin/python scripts/exp5_session.py --game seaquest --bits 8   # 3b. Exp8-style session
.venv/bin/pytest -q tests
```

**Setup.**
- `OPENAI_API_KEY` is read from the environment, then `./.env` (never commit it), then Colab Secrets.
- The sandbox uses macOS `sandbox-exec` or Linux `bwrap`. Its interpreter comes from `WSP_SANDBOX_PYTHON`.
- Output folders: `WSP_EXP5_DATA` (default `data/exp5`) and `WSP_EXP5_RUNS` (default `runs/exp5`).

**Differences from the paper's Exp8.**
- The Python kernel is a fresh process per run, and only files in the work folder persist.
- The model is called through the Responses API instead of the Codex CLI.
- The 90% stop rule is ours; the paper used up the whole pass budget.
