"""API spend ledger. The truth is an append-only JSONL file; totals are recomputed on every read."""

from __future__ import annotations

import fcntl
import json
import time
from pathlib import Path

from wsp_lab.quantwsp.contracts import EditorReply


def cost_usd(reply: EditorReply, price_per_m: dict[str, float]) -> float:
    uncached = max(0, reply.input_tokens - reply.cached_input_tokens)
    return (uncached * price_per_m["input"] + reply.cached_input_tokens * price_per_m["cached_input"]
            + reply.output_tokens * price_per_m["output"]) / 1e6


def record(ledger: Path, tag: str, reply: EditorReply, usd: float) -> None:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"t": time.time(), "tag": tag, "model": reply.model, "effort": reply.effort,
                       "input": reply.input_tokens, "cached": reply.cached_input_tokens,
                       "output": reply.output_tokens, "reasoning": reply.reasoning_tokens,
                       "seconds": round(reply.seconds, 1), "usd": round(usd, 4)})
    with open(ledger, "a") as f:  # cross-process safe append
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def spent(ledger: Path, prefix: str = "") -> float:
    """Total USD in the ledger; with `prefix`, only entries whose tag starts with it (one run)."""

    if not ledger.exists():
        return 0.0
    rows = (json.loads(l) for l in ledger.read_text().splitlines() if l.strip())
    return sum(r["usd"] for r in rows if r["tag"].startswith(prefix))
