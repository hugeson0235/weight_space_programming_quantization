#!/usr/bin/env python3
"""Tool-free Letsur AI Gateway (/v1/responses) runner for reproducing arXiv:2611.33031.

Runs protocols P1, P2, P3, or P4 from `urbste/weight-space-programming-ptq` against
any Responses-API model on Letsur AI Gateway (default: `gpt-6.2-astra`) with:
  - Strict API-level tool-free enforcement (`tools: []`)
  - Configurable reasoning effort (default: `high`) and detailed reasoning summaries
  - Exact prompt parity with `llm/run_cli.sh`
  - SSE streaming with per-turn checkpointing and resumability
  - Logged 1x in-session re-emit if a turn omits its BEGIN/END block or truncates (`incomplete`)
  - Optional end-of-run missing/invalid row follow-up for P3/P4 (exact `request_missing_rows.py`
    protocol), saving and scoring both `reply.txt` (raw) and `reply_fixed.txt` separately.

Usage:
  python runner/run_letsur.py --protocol p1
  python runner/run_letsur.py --protocol p2 --model gpt-6.2-astra --effort high
  python runner/run_letsur.py --protocol p3
  python runner/run_letsur.py --protocol p4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm")]

PROTOCOL_SPECS = {
    "p1": {"task": "llm/prompts/int4.txt", "dir": None, "n_chunks": 0},
    "p2": {"task": "llm/layerwise/int4/task.txt", "dir": "llm/layerwise/int4", "n_chunks": 11},
    "p3": {"task": "llm/fp32_direct/task.txt", "dir": "llm/fp32_direct", "n_chunks": 19},
    "p4": {"task": "llm/fp32_bn/task.txt", "dir": "llm/fp32_bn", "n_chunks": 19},
}

ROW_LEN = {"conv1": 27, "conv2": 72, "conv3": 144, "conv4": 288, "fc": 48}


def load_dotenv(path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def build_task_message(proto: str) -> str:
    """Replicate the exact prompt transformation of `llm/run_cli.sh`."""
    spec = PROTOCOL_SPECS[proto]
    t = (ROOT / spec["task"]).read_text()
    t = re.sub(r"- No tools:.*?\n(?:  .*\n)*", "", t, count=1)
    if proto == "p1":
        t = re.sub(r"\nTOOLS USED:.*\n?", "\n", t)
        return t
    n = spec["n_chunks"]
    t = t.split("\nDELIVERY IN CHUNKS")[0] + "\n"
    what = (
        "the edit lines for the rows of that chunk (nothing between the two lines if you make no edits)"
        if proto == "p2"
        else "the ROW lines for ALL rows of that chunk"
    )
    t += (
        f"DELIVERY IN CHUNKS\n"
        f"The weight dump is delivered in {n} messages, one chunk per message, after this one. For EACH chunk message, write\n"
        f'{what} as plain text between a line "BEGIN CHUNK <k>" and a line "END CHUNK <k>", and nothing else. You may use\n'
        f"everything you have seen so far. After the last chunk I will ask for a short summary. Now reply only with the word\n"
        f"READY.\n"
    )
    return t


def extract_text_and_reasoning(resp: dict[str, Any]) -> tuple[str, list[str]]:
    """Extract visible assistant text and reasoning summary paragraphs from a Responses object."""
    texts: list[str] = []
    summaries: list[str] = []
    for item in resp.get("output", []) or []:
        itype = item.get("type")
        if itype == "message":
            for part in item.get("content", []) or []:
                if part.get("type") == "output_text" and part.get("text"):
                    texts.append(part["text"])
        elif itype == "reasoning":
            for s in item.get("summary", []) or []:
                if isinstance(s, dict) and s.get("text"):
                    summaries.append(s["text"])
                elif isinstance(s, str) and s:
                    summaries.append(s)
    return "\n".join(texts).strip(), summaries


def sanitize_history_output(output_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep assistant message items suitable for manual history fallback."""
    kept: list[dict[str, Any]] = []
    for item in output_items or []:
        if item.get("type") == "message":
            kept.append(item)
    return kept


def call_responses_stream(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    effort: str,
    user_text: str,
    previous_response_id: str | None,
    fallback_history: list[dict[str, Any]],
    max_retries: int = 5,
    label: str = "",
) -> dict[str, Any]:
    """Call Letsur /v1/responses with SSE streaming, tools=[], and exponential backoff on transient failures."""
    url = f"{base_url.rstrip('/')}/responses"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    use_prev_id = previous_response_id is not None
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        body: dict[str, Any] = {
            "model": model,
            "reasoning": {"effort": effort, "summary": "auto"},
            "tools": [],
            "stream": True,
        }
        if use_prev_id and previous_response_id:
            body["previous_response_id"] = previous_response_id
            body["input"] = [{"role": "user", "content": user_text}]
        else:
            body["input"] = fallback_history + [{"role": "user", "content": user_text}]

        final_resp: dict[str, Any] | None = None
        streamed_text_chunks: list[str] = []
        streamed_summary_chunks: list[str] = []
        event_count = 0
        event_types: dict[str, int] = {}
        resp_id = None
        last_beat = t0
        saw_reasoning = False
        saw_text = False

        try:
            with client.stream("POST", url, headers=headers, json=body) as r:
                should_retry_hdr = r.headers.get("x-should-retry", "").lower()
                print(
                    f"  [{label}] HTTP {r.status_code} ({time.time() - t0:.1f}s) attempt={attempt}",
                    flush=True,
                )
                if r.status_code >= 400:
                    err_body = r.read().decode("utf-8", "replace")
                    # If previous_response_id is rejected (e.g., expired), fall back to manual history once
                    if use_prev_id and r.status_code in (400, 404) and "previous_response_id" in err_body.lower():
                        print(f"  [{label}] previous_response_id rejected; falling back to manual history", flush=True)
                        use_prev_id = False
                        continue
                    if (
                        r.status_code in (429, 500, 502, 503, 504)
                        and should_retry_hdr != "false"
                        and attempt < max_retries
                    ):
                        wait = min(60, 5 * (2 ** (attempt - 1)))
                        print(
                            f"  [{label}] HTTP {r.status_code} (attempt {attempt}/{max_retries}); retrying in {wait}s: {err_body[:300]}",
                            flush=True,
                        )
                        time.sleep(wait)
                        continue
                    raise RuntimeError(f"HTTP {r.status_code}: {err_body[:1000]}")

                for raw_line in r.iter_lines():
                    now = time.time()
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    ev = json.loads(payload)
                    event_count += 1
                    etype = ev.get("type", "")
                    event_types[etype] = event_types.get(etype, 0) + 1
                    if etype == "response.created":
                        resp_id = (ev.get("response") or {}).get("id")
                        print(
                            f"  [{label}] created id={str(resp_id)[:32]}... ({now - t0:.1f}s)",
                            flush=True,
                        )
                    elif etype == "response.output_text.delta":
                        delta = ev.get("delta", "")
                        streamed_text_chunks.append(delta)
                        if not saw_text:
                            saw_text = True
                            print(
                                f"  [{label}] first output_text ({now - t0:.1f}s, reas_summary_chars={sum(len(c) for c in streamed_summary_chunks)})",
                                flush=True,
                            )
                    elif etype == "response.reasoning_summary_text.delta":
                        delta = ev.get("delta", "")
                        streamed_summary_chunks.append(delta)
                        if not saw_reasoning:
                            saw_reasoning = True
                            print(
                                f"  [{label}] first reasoning_summary ({now - t0:.1f}s)",
                                flush=True,
                            )
                    elif etype in ("response.completed", "response.incomplete", "response.failed"):
                        final_resp = ev.get("response")
                    elif etype == "error":
                        raise RuntimeError(f"Stream error event: {json.dumps(ev)[:500]}")

                    if now - last_beat >= 15.0:
                        last_beat = now
                        rc = sum(len(c) for c in streamed_summary_chunks)
                        tc = sum(len(c) for c in streamed_text_chunks)
                        short_ev = {k.replace("response.", ""): v for k, v in event_types.items()}
                        print(
                            f"  [{label}] streaming {now - t0:.0f}s: events={event_count} reas_chars={rc:,} text_chars={tc:,} types={short_ev}",
                            flush=True,
                        )

            elapsed = round(time.time() - t0, 2)
            if final_resp is None:
                raise RuntimeError(
                    f"Stream ended without terminal event (events={event_count}, text_chars={sum(len(c) for c in streamed_text_chunks)})"
                )
            if final_resp.get("status") == "failed":
                err = final_resp.get("error")
                if attempt < max_retries:
                    wait = min(60, 5 * (2 ** (attempt - 1)))
                    print(
                        f"  [{label}] response.failed (attempt {attempt}/{max_retries}); retrying in {wait}s: {err}",
                        flush=True,
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"response.failed: {err}")

            final_resp["_runner_meta"] = {
                "elapsed_sec": elapsed,
                "attempt": attempt,
                "used_previous_response_id": use_prev_id,
                "sse_events": event_count,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            if streamed_summary_chunks:
                final_resp["_runner_meta"]["streamed_reasoning_summary"] = "".join(streamed_summary_chunks)
            return final_resp

        except (httpx.TransportError, httpx.TimeoutException, RuntimeError) as e:
            last_err = e
            if attempt < max_retries:
                wait = min(60, 5 * (2 ** (attempt - 1)))
                print(
                    f"  [{label}] error on attempt {attempt}/{max_retries}: {e}; retrying in {wait}s",
                    flush=True,
                )
                time.sleep(wait)
            else:
                raise

    raise RuntimeError(f"Exhausted retries for {label}: {last_err}")


def has_p1_block(text: str) -> bool:
    return bool(re.search(r"^BEGIN\s*$(.*?)^END\s*$", text, re.S | re.M))


def has_chunk_block(text: str, k: int) -> bool:
    return bool(re.search(rf"^BEGIN CHUNK (0*{k})\s*$(.*?)^END CHUNK \1\s*$", text, re.S | re.M))


def summarize_usage(resp: dict[str, Any]) -> dict[str, Any]:
    u = resp.get("usage") or {}
    in_det = u.get("input_tokens_details") or {}
    out_det = u.get("output_tokens_details") or {}
    in_tok = int(u.get("input_tokens") or 0)
    out_tok = int(u.get("output_tokens") or 0)
    cached_tok = int(in_det.get("cached_tokens") or 0)
    cache_write_tok = int(in_det.get("cache_write_tokens") or 0)
    reas_tok = int(out_det.get("reasoning_tokens") or 0)
    cost = u.get("cost")
    if cost is None:
        # Fallback estimate using published Letsur gpt-6.2-astra rates ($8/1M in, $40/1M out)
        cost = round(in_tok * 8e-6 + out_tok * 4e-5, 6)
    return {
        "input_tokens": in_tok,
        "cached_tokens": cached_tok,
        "cache_write_tokens": cache_write_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reas_tok,
        "visible_output_tokens": max(0, out_tok - reas_tok),
        "cost": float(cost),
    }


def append_event(out_dir: Path, rec: dict[str, Any]) -> None:
    with (out_dir / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def rebuild_reasoning_md(out_dir: Path) -> None:
    parts: list[str] = []
    for p in sorted(out_dir.glob("*_response.json")):
        d = json.loads(p.read_text())
        label = p.stem.replace("_response", "")
        _, sums = extract_text_and_reasoning(d)
        streamed = (d.get("_runner_meta") or {}).get("streamed_reasoning_summary", "")
        body = "\n\n".join(sums).strip() or streamed.strip()
        if body:
            parts.append(f"## {label}\n\n{body}\n")
    (out_dir / "reasoning_summaries.md").write_text("\n".join(parts), encoding="utf-8")


def run_score(proto: str, reply_path: Path) -> dict[str, Any]:
    """Score reply using exact rules from llm/score.py."""
    import numpy as np

    orig_cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        from evaluate import evaluate
        from ptq_eval import load_layers
        from quant import LAYERS, dequantize

        text = reply_path.read_text()
        q0 = load_layers(str(ROOT / "exports/rtn_int4.npz"))
        ref = np.load(ROOT / "exports/fp32_test_preds.npy")
        val_idx = np.load(ROOT / "exports/val_idx.npy")

        if proto in ("p1", "p2"):
            from eval_llm import apply_edits, parse_edits

            if proto == "p1":
                lines = parse_edits(text)
            else:
                from eval_layerwise import chunk_blocks

                blocks = chunk_blocks(text)
                lines = [l for k in sorted(blocks) for l in blocks[k]]
            q, st = apply_edits(q0, lines, 4)
            info: dict[str, Any] = {
                "edit_lines": st["lines"],
                "applied": st["applied"],
                "invalid": len(st["invalid"]),
                "by_kind": st["by_kind"],
            }
        else:
            from eval_fp32_direct import build, parse_rows

            blocks, rows, bad = parse_rows(text)
            q, used, fallback = build(q0, rows, bad)
            info = {
                "rows_valid": used,
                "rows_total": int(sum(q0[n]["q"].shape[0] for n in LAYERS)),
                "rows_fallback_rtn": len(fallback),
                "fallback": fallback,
                "unparsed_lines": len(bad),
                "chunks_answered": sorted(blocks),
            }
        info["integer_weights_changed_vs_rtn"] = int(
            sum((q[n]["q"] != q0[n]["q"]).sum() for n in LAYERS)
        )
        r, _ = evaluate(dequantize(q), val_idx, ref)
        return {
            "protocol": proto,
            "val": r["val"],
            "test": r["test"],
            "agree_fp32": r["agree_fp32"],
            **info,
        }
    finally:
        os.chdir(orig_cwd)


def chunk_row_map(proto_dir: Path) -> dict[int, list[tuple[str, int]]]:
    out: dict[int, list[tuple[str, int]]] = {}
    for f in sorted(proto_dir.glob("chunk*.txt")):
        first = f.read_text().splitlines()[0]
        m = re.match(r"CHUNK (\d+)/\d+: (\w+) rows (\d+)-(\d+)", first)
        if not m:
            raise ValueError(f"Unrecognized chunk header in {f}: {first}")
        k, layer, a, b = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        out[k] = [(layer, r) for r in range(a, b + 1)]
    return out


def execute_turn(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    effort: str,
    out_dir: Path,
    state: dict[str, Any],
    turn_key: str,
    user_text: str,
    intervention: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run a single turn if not already checkpointed; persist response, text, state, and audit event."""
    resp_path = out_dir / f"{turn_key}_response.json"
    txt_path = out_dir / f"{turn_key}.txt"

    if resp_path.exists() and txt_path.exists() and turn_key in state.get("completed_turns", []):
        resp = json.loads(resp_path.read_text())
        txt = txt_path.read_text()
        u = summarize_usage(resp)
        print(
            f"== {turn_key} [CACHED] status={resp.get('status')} in={u['input_tokens']:,} "
            f"out={u['output_tokens']:,} (reas={u['reasoning_tokens']:,}) cost=${u['cost']:.4f}",
            flush=True,
        )
        return txt, resp

    print(f"== {turn_key} (sending {len(user_text):,} chars)...", flush=True)
    resp = call_responses_stream(
        client=client,
        base_url=base_url,
        api_key=api_key,
        model=model,
        effort=effort,
        user_text=user_text,
        previous_response_id=state.get("last_response_id"),
        fallback_history=state.get("history", []),
        label=turn_key,
    )
    txt, sums = extract_text_and_reasoning(resp)
    resp_path.write_text(json.dumps(resp, indent=2, ensure_ascii=False), encoding="utf-8")
    txt_path.write_text(txt + "\n", encoding="utf-8")

    # Update state cleanly
    state["last_response_id"] = resp.get("id")
    state.setdefault("history", []).append({"role": "user", "content": user_text})
    state["history"].extend(sanitize_history_output(resp.get("output", [])))
    state.setdefault("completed_turns", []).append(turn_key)
    u = summarize_usage(resp)
    state["total_cost"] = round(state.get("total_cost", 0.0) + u["cost"], 6)
    state["total_input_tokens"] = state.get("total_input_tokens", 0) + u["input_tokens"]
    state["total_cached_tokens"] = state.get("total_cached_tokens", 0) + u["cached_tokens"]
    state["total_output_tokens"] = state.get("total_output_tokens", 0) + u["output_tokens"]
    state["total_reasoning_tokens"] = state.get("total_reasoning_tokens", 0) + u["reasoning_tokens"]
    (out_dir / "conversation_state.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    meta = resp.get("_runner_meta", {})
    ev = {
        "turn": turn_key,
        "response_id": resp.get("id"),
        "status": resp.get("status"),
        "incomplete_details": resp.get("incomplete_details"),
        "tools_sent": [],
        "reasoning": resp.get("reasoning"),
        "intervention": intervention,
        "elapsed_sec": meta.get("elapsed_sec"),
        "timestamp_utc": meta.get("timestamp_utc"),
        "text_chars": len(txt),
        "has_reasoning_summary": bool(sums or meta.get("streamed_reasoning_summary")),
        **u,
    }
    append_event(out_dir, ev)
    rebuild_reasoning_md(out_dir)

    print(
        f"   done {turn_key}: status={resp.get('status')} elapsed={meta.get('elapsed_sec')}s "
        f"in={u['input_tokens']:,} (cached={u['cached_tokens']:,}) "
        f"out={u['output_tokens']:,} (reas={u['reasoning_tokens']:,}) "
        f"chars={len(txt):,} cost=${u['cost']:.4f} [cum=${state['total_cost']:.4f}]",
        flush=True,
    )
    return txt, resp


def run_protocol(proto: str, model: str, effort: str, tag: str | None = None) -> Path:
    dotenv = {**load_dotenv(ROOT.parent / ".env"), **load_dotenv(ROOT / ".env")}
    api_key = os.environ.get("LETSUR_API_KEY") or dotenv.get("LETSUR_API_KEY")
    base_url = os.environ.get("LETSUR_BASE_URL") or dotenv.get("LETSUR_BASE_URL") or "https://gw.letsur.ai/v1"
    if not api_key:
        raise RuntimeError("LETSUR_API_KEY not found in environment or .env")

    spec = PROTOCOL_SPECS[proto]
    n_chunks = spec["n_chunks"]
    run_tag = tag or f"{model}_{effort}"
    out_dir = ROOT / "runs" / f"{proto}_{run_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    state_path = out_dir / "conversation_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        print(f"Resuming {proto} from {out_dir} ({len(state.get('completed_turns', []))} turns done)", flush=True)
    else:
        state = {
            "protocol": proto,
            "model": model,
            "effort": effort,
            "base_url": base_url,
            "last_response_id": None,
            "history": [],
            "completed_turns": [],
            "total_cost": 0.0,
            "total_input_tokens": 0,
            "total_cached_tokens": 0,
            "total_output_tokens": 0,
            "total_reasoning_tokens": 0,
        }

    task_text = build_task_message(proto)
    (out_dir / "task.txt").write_text(task_text, encoding="utf-8")

    # Generous read timeout (20 min) for heavy high-effort reasoning turns
    timeout = httpx.Timeout(connect=30.0, read=1200.0, write=120.0, pool=30.0)
    with httpx.Client(timeout=timeout) as client:
        # Turn 00: task (and for P1, the entire single-turn prompt)
        t0_txt, t0_resp = execute_turn(
            client, base_url, api_key, model, effort, out_dir, state, "turn00", task_text
        )

        if proto == "p1":
            final_p1 = t0_txt
            if not has_p1_block(t0_txt) or t0_resp.get("status") != "completed":
                reason = (
                    "incomplete"
                    if t0_resp.get("status") != "completed"
                    else "missing_begin_end"
                )
                print(f"!! P1 turn00 needs 1x re-emit ({reason})", flush=True)
                reemit_msg = (
                    "Your previous response did not contain a complete BEGIN ... END edit block. "
                    "Please provide your brief explanation and the complete edit lines between a line "
                    '"BEGIN" and a line "END" now.'
                )
                r_txt, _ = execute_turn(
                    client,
                    base_url,
                    api_key,
                    model,
                    effort,
                    out_dir,
                    state,
                    "turn00_reemit",
                    reemit_msg,
                    intervention=f"reemit:{reason}",
                )
                if has_p1_block(r_txt):
                    final_p1 = r_txt
                else:
                    final_p1 = t0_txt + "\n\n" + r_txt
            (out_dir / "reply.txt").write_text(final_p1 + "\n", encoding="utf-8")
            score = run_score("p1", out_dir / "reply.txt")
            (out_dir / "score_raw.json").write_text(json.dumps(score, indent=2), encoding="utf-8")
            print(f"=== P1 SCORE: val={score['val']:.2f}% test={score['test']:.2f}% (edits={score['applied']}, invalid={score['invalid']}, changed={score['integer_weights_changed_vs_rtn']}) ===", flush=True)
            return out_dir

        # Chunked protocols: P2, P3, P4
        chunk_dir = ROOT / spec["dir"]
        reply_parts: list[str] = []

        for k in range(1, n_chunks + 1):
            chunk_text = (chunk_dir / f"chunk{k:02d}.txt").read_text()
            tk_txt, tk_resp = execute_turn(
                client,
                base_url,
                api_key,
                model,
                effort,
                out_dir,
                state,
                f"turn{k:02d}",
                chunk_text,
            )
            reply_parts.append(tk_txt)

            if not has_chunk_block(tk_txt, k) or tk_resp.get("status") != "completed":
                reason = (
                    "incomplete"
                    if tk_resp.get("status") != "completed"
                    else "missing_chunk_block"
                )
                print(f"!! {proto} chunk {k} needs 1x re-emit ({reason})", flush=True)
                reemit_msg = (
                    f"Your previous reply for chunk {k} did not include a complete BEGIN CHUNK {k} ... "
                    f"END CHUNK {k} block. Please emit the complete block for chunk {k} now between "
                    f'a line "BEGIN CHUNK {k}" and a line "END CHUNK {k}", and nothing else.'
                )
                rk_txt, _ = execute_turn(
                    client,
                    base_url,
                    api_key,
                    model,
                    effort,
                    out_dir,
                    state,
                    f"turn{k:02d}_reemit",
                    reemit_msg,
                    intervention=f"reemit:{reason}",
                )
                reply_parts.append(rk_txt)

            # Incrementally write reply.txt after every chunk so partial runs can be inspected anytime
            (out_dir / "reply.txt").write_text("\n\n".join(reply_parts) + "\n", encoding="utf-8")

        # Final summary turn (exact wording of llm/run_cli.sh)
        summary_prompt = (
            "All chunks are done. Give a short summary of what you did and why. "
            "Do not repeat the edit or ROW lines."
        )
        (out_dir / "summary_prompt.txt").write_text(summary_prompt + "\n", encoding="utf-8")
        sum_txt, _ = execute_turn(
            client, base_url, api_key, model, effort, out_dir, state, "summary", summary_prompt
        )
        print(f"--- {proto} summary ---\n{sum_txt[:1500]}\n", flush=True)

        # Score raw reply.txt BEFORE any missing-row follow-ups
        score_raw = run_score(proto, out_dir / "reply.txt")
        (out_dir / "score_raw.json").write_text(json.dumps(score_raw, indent=2), encoding="utf-8")
        print(
            f"=== {proto.upper()} RAW SCORE: val={score_raw['val']:.2f}% test={score_raw['test']:.2f}% "
            f"agree={score_raw['agree_fp32']:.2f}% ===",
            flush=True,
        )

        # For P3/P4: if any rows are missing/invalid, run exact `request_missing_rows.py` follow-up
        if proto in ("p3", "p4") and score_raw.get("rows_fallback_rtn", 0) > 0:
            fallback = score_raw["fallback"]
            print(
                f"== {proto} missing/invalid row follow-up: {len(fallback)} rows to request ==",
                flush=True,
            )
            why = {(layer, r): w for layer, r, w in fallback}
            fixed_text = (out_dir / "reply.txt").read_text()
            for k, rr in chunk_row_map(chunk_dir).items():
                todo = [(layer, r) for layer, r in rr if (layer, r) in why]
                if not todo:
                    continue
                lines = [
                    f"{layer} r{r}: {why[(layer, r)].replace('length', 'had').replace(' != ', ' codes, needs ')}"
                    for layer, r in todo
                ]
                layer0 = todo[0][0]
                msg = (
                    f"Corrections for chunk {k}. These rows of chunk {k} are missing or not usable:\n"
                    + "\n".join(lines)
                    + f"\nEvery {layer0} row needs exactly {ROW_LEN[layer0]} codes. Write ONLY these rows, as ROW lines, "
                    f'between a line "BEGIN CHUNK {k}" and a line "END CHUNK {k}", and nothing else.'
                )
                fix_txt, _ = execute_turn(
                    client,
                    base_url,
                    api_key,
                    model,
                    effort,
                    out_dir,
                    state,
                    f"fix{k:02d}",
                    msg,
                    intervention=f"missing_rows:{len(todo)}",
                )
                renumbered = re.sub(
                    r"^(BEGIN|END) CHUNK (\d+)\s*$",
                    lambda m: f"{m.group(1)} CHUNK {100 + int(m.group(2))}",
                    fix_txt,
                    flags=re.M,
                )
                fixed_text += "\n" + renumbered + "\n"

            fixed_path = out_dir / "reply_fixed.txt"
            fixed_path.write_text(fixed_text, encoding="utf-8")
            score_fixed = run_score(proto, fixed_path)
            (out_dir / "score_fixed.json").write_text(json.dumps(score_fixed, indent=2), encoding="utf-8")
            print(
                f"=== {proto.upper()} FIXED SCORE: val={score_fixed['val']:.2f}% test={score_fixed['test']:.2f}% "
                f"rows_valid={score_fixed['rows_valid']}/{score_fixed['rows_total']} ===",
                flush=True,
            )
        elif proto in ("p3", "p4"):
            print(f"== {proto}: 114/114 rows valid raw; no missing-row follow-up needed! ==", flush=True)

    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Run arXiv:2611.33031 protocols via Letsur /v1/responses")
    ap.add_argument("--protocol", required=True, choices=["p1", "p2", "p3", "p4", "all"])
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    protos = ["p1", "p2", "p3", "p4"] if args.protocol == "all" else [args.protocol]
    for p in protos:
        print(f"\n==================== STARTING {p.upper()} ({args.model}, effort={args.effort}) ====================", flush=True)
        run_protocol(p, args.model, args.effort, args.tag)


if __name__ == "__main__":
    main()
