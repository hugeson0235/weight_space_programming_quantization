# Weight-Space Programming for PTQ — GPT-6.2 Astra Reproduction

Self-contained reproduction of Steffen Urban's paper **"Can a Frontier LLM Repair a Quantized Network by Tool-Free Weight-Space Programming?"** ([arXiv:2611.33031](https://arxiv.org/abs/2611.33031)) using **`gpt-6.2-astra`** (`reasoning.effort="high"`, strictly tool-free `tools: []`) via Letsur AI Gateway (`/v1/responses`).

See **[REPORT.md](REPORT.md)** for full mechanistic diagnostics, ablations, SNR tables, verbatim model explanations, and plots.

## Headline Results (CIFAR-10 `SmallCNN`, int4 Test Accuracy %)

| Protocol | Paper Best Claude (`arXiv:2611.33031`) | **GPT-6.2 Astra (`high`)** | Δ vs. RTN (`60.39%`) | Valid / Invalid | Cost (USD) |
|---|---:|---:|---:|---:|---:|
| **P1** (whole net, 1 turn) | 64.37 *(Sonnet 5.5)* | **75.33** | +14.94 pp | 662 / 0 invalid | \$2.57 |
| **P2** (11 chunks, edit RTN) | 77.95 *(Opus 5.5)* | **80.06** | +19.67 pp | 1,652 / 0 invalid | \$6.55 |
| **P3** (19 chunks, float only) | 60.58 *(Opus 5.5, 111/114)* | **77.84** | +17.45 pp | **114 / 114** | \$8.52 |
| **P4** (19 chunks, float + BN) | 69.97 *(Fable 5.2, 114/114)* | **79.53** | +19.14 pp | **114 / 114** | \$7.77 |

*Reference baselines (test %): FP32 **81.42**, AdaRound (1k images) **80.71**, GPTQ (1k images) **80.66**, Exact KB + Val-Mean Bias Corr. **79.68**, SQuant-K+C (no data) **79.06**, Exact Kernel Balancing (no data) **77.80**, RTN int4 **60.39**.*

![Table 4 Comparison](figures/table4_comparison.png)

## Setup & Re-Scoring Saved Replies

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Download CIFAR-10 (fast verified mirror; MD5 c58f30108f718f92721af3b95e74349a)
mkdir -p data
curl -fsSL https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz | tar xz -C data

# Score GPT-6.2 Astra saved replies (exact upstream scorer rules)
python llm/score.py p1 runs/p1_gpt-6.2-astra_high/reply.txt   # 75.33%
python llm/score.py p2 runs/p2_gpt-6.2-astra_high/reply.txt   # 80.06%
python llm/score.py p3 runs/p3_gpt-6.2-astra_high/reply.txt   # 77.84%
python llm/score.py p4 runs/p4_gpt-6.2-astra_high/reply.txt   # 79.53%

# Recompute all diagnostics and figures
python analysis/eval_astra.py gpt-6.2-astra_high
python analysis/polish_figures.py
```

## Running New Experiments via Letsur AI Gateway

Create a gitignored `.env` file in the repository root:

```bash
LETSUR_API_KEY=<your-letsur-api-key>
LETSUR_BASE_URL=https://gw.letsur.ai/v1
```

Then run any protocol (resumable per turn, strictly `tools: []`, streaming SSE):

```bash
python runner/run_letsur.py --protocol p1 --model gpt-6.2-astra --effort high
python runner/run_letsur.py --protocol p2 --model gpt-6.2-astra --effort high
python runner/run_letsur.py --protocol p3 --model gpt-6.2-astra --effort high
python runner/run_letsur.py --protocol p4 --model gpt-6.2-astra --effort high
```

## Repository Structure

| Path | Description |
|---|---|
| `runner/run_letsur.py` | Streaming tool-free Letsur `/v1/responses` harness with per-turn checkpointing, reasoning summary capture, and exact `run_cli.sh` prompt parity |
| `runs/p{1..4}_gpt-6.2-astra_high/` | Full saved turns, raw JSON responses, audit logs (`events.jsonl`), `reply.txt`, summaries, and `score_raw.json` |
| `analysis/eval_astra.py`, `analysis/polish_figures.py` | Full paper-style diagnostics (ablations, SNR, kernel/channel sums, RGB cancellation, P3/P4 scale vs. rounding attribution) and plotting |
| `results/astra_analysis.json` | Complete quantitative metrics JSON |
| `figures/` | Publication-ready comparison figures (`.png` and `.svg`) |
| `REPORT.md` | Full scientific report and mechanistic breakdown |
| `checkpoints/`, `exports/`, `llm/`, `*.py` | Vendored MIT-licensed `SmallCNN` checkpoint, exports, prompts, reference implementations, and saved Claude baseline replies from [`urbste/weight-space-programming-ptq`](https://github.com/urbste/weight-space-programming-ptq) (`LICENSE-upstream-MIT`) |

## Attribution & License

Core `SmallCNN` checkpoints, exports, P1–P4 prompts, reference PTQ implementations, and evaluation scripts are vendored from [`urbste/weight-space-programming-ptq`](https://github.com/urbste/weight-space-programming-ptq) under the MIT License (preserved in [`LICENSE-upstream-MIT`](LICENSE-upstream-MIT)).
