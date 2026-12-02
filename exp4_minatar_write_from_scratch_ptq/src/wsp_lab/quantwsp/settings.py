"""The one place for Exp5 defaults. Paths come from env vars so another machine can run this as is."""

from __future__ import annotations

import os
from pathlib import Path

GAMES: tuple[str, ...] = ("breakout", "seaquest", "asterix")

# Paper scoring protocol (exp5 README, "Scoring").
PAPER_EPISODES = 1000
STICKY_ACTION_PROB = 0.1
MAX_EPISODE_STEPS = 10_000

# Reproduction passes when |ours - paper| <= REPRO_SE_MULTIPLE * combined SE.
REPRO_SE_MULTIPLE = 2.0

# Quantization sweep (per-tensor symmetric PTQ).
SWEEP_BITS: tuple[int, ...] = (8, 4, 2)

# Recovery loop.
ROUNDS = 50
ROUND_EVAL_EPISODES = 100
RECOVERY_TARGET = 0.90  # fraction of the full-precision score
EDITOR_MODEL = "gpt-6-astra"
EDITOR_EFFORT = "xhigh"  # paper Exp5 effort
EDITOR_MAX_OUTPUT_TOKENS = 64_000

# Exp8-style session (one conversation, forward-pass budget, Python sandbox).
SESSION_PASSES = 50  # upper bound; the session ends earlier at RECOVERY_TARGET
SESSION_PYTHON_RUNS = 300  # Exp8
SESSION_RUN_TIMEOUT_S = 900  # Exp8
SESSION_MAX_TURNS = 400  # safety stop; Exp8 p50c used 158 turns
SESSION_HANDOFF_EVERY_TURNS = 40  # Exp8: a fresh conversation every 40 turns
SESSION_CHECKPOINT_EVERY = 5  # score the edit on the hidden eval every N passes
SESSION_EFFORT = "max"  # Exp8
SESSION_BUDGET_USD = 40.0  # per run
STOP_EVAL_SEED = 101  # validation set for early stopping (test = seed 0)
STOP_EVAL_EPISODES = 3000
STOP_Z = 1.96  # early stop needs the validation lower bound (mean - z*se) above the target

# Editor price, USD per 1M tokens (the rate used in research/01: input 10, cached 1, output 50).
PRICE_PER_M = {"input": 10.0, "cached_input": 1.0, "output": 50.0}
BUDGET_USD = 45.0

# Source of the released networks and prompts.
RELEASE_BASE_URL = "https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/main/exp5_write_from_scratch"

PACKAGE_DIR = Path(__file__).resolve().parent
CHANNEL_MAP_PATH = PACKAGE_DIR / "data" / "channel_map.json"


def data_dir() -> Path:
    """Where downloaded release files live. Override with WSP_EXP5_DATA."""

    return Path(os.environ.get("WSP_EXP5_DATA", "data/exp5"))


def runs_dir() -> Path:
    """Where results are written. Override with WSP_EXP5_RUNS."""

    return Path(os.environ.get("WSP_EXP5_RUNS", "runs/exp5"))


def default_workers() -> int:
    return int(os.environ.get("WSP_EXP5_WORKERS", str(max(1, (os.cpu_count() or 2) - 1))))
