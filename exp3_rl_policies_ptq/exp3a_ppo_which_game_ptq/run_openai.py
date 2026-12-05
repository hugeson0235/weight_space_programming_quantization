#!/usr/bin/env python3
"""Tool-free OpenAI Responses API (/v1/responses) runner for exp3_ppo_which_game_ptq.

Runs P1 Blind, P1 Informed, or P2 Blind (10-chunk multi-turn) across the 4 PPO policies
(breakout, pong, pacman, freeway) using `gpt-6.2-astra` (default) with:
  - Strict API-level tool-free enforcement (`tools: []`) + full event audit
  - Configurable reasoning effort (default: `high`) and reasoning summary capture
  - SSE streaming with 15s heartbeats and exponential backoff on transient errors
  - Per-turn checkpointing & seamless resumability (`state.json` + `turns/*.json`)
  - Logged 1x in-session re-emit if a turn omits BEGIN/END or truncates (`incomplete`)

Usage:
  python run_openai.py --protocol p1_blind --game breakout
  python run_openai.py --protocol p1_informed --game all
  python run_openai.py --protocol p2_blind --game pong --model gpt-6.2-astra --effort high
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

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from envs import GAME_TO_ID, GAMES  # noqa: E402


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


def get_openai_key() -> tuple[str, str]:
    dotenv = {**load_dotenv(ROOT.parent / ".env"), **load_dotenv(ROOT / ".env")}
    api_key = os.environ.get("OPENAI_API_KEY") or dotenv.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL") or dotenv.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not found in environment or .env")
    return api_key, base_url


def extract_text_and_reasoning(resp: dict[str, Any]) -> tuple[str, list[str], list[dict[str, Any]]]:
    """Extract visible assistant text, reasoning summaries, and any tool-call items (must be empty)."""
    texts: list[str] = []
    summaries: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for item in resp.get("output", []) or []:
        itype = item.get("type", "")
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
        elif "call" in itype or "tool" in itype:
            tool_calls.append(item)
    return "\n".join(texts).strip(), summaries, tool_calls


def sanitize_history_output(output_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in (output_items or []) if item.get("type") == "message"]


def call_responses_stream(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    effort: str,
    user_text: str,
    previous_response_id: str | None,
    fallback_history: list[dict[str, Any]],
    max_retries: int = 6,
    label: str = "",
) -> dict[str, Any]:
    """Call OpenAI /v1/responses with SSE streaming, strict tools=[], and exponential backoff."""
    url = f"{base_url.rstrip('/')}/responses"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    use_prev_id = previous_response_id is not None
    include_summary = True
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        t0 = time.time()
        reasoning_cfg: dict[str, Any] = {"effort": effort}
        if include_summary:
            reasoning_cfg["summary"] = "auto"

        body: dict[str, Any] = {
            "model": model,
            "reasoning": reasoning_cfg,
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
                    if include_summary and r.status_code == 400 and "summary" in err_body.lower():
                        print(f"  [{label}] reasoning.summary not supported; retrying without summary", flush=True)
                        include_summary = False
                        continue
                    if use_prev_id and r.status_code in (400, 404) and "previous_response_id" in err_body.lower():
                        print(f"  [{label}] previous_response_id rejected; falling back to manual history", flush=True)
                        use_prev_id = False
                        continue
                    if (
                        r.status_code in (429, 500, 502, 503, 504)
                        and should_retry_hdr != "false"
                        and attempt < max_retries
                    ):
                        wait = min(90, 5 * (2 ** (attempt - 1)))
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
                        print(f"  [{label}] created id={str(resp_id)[:32]}... ({now - t0:.1f}s)", flush=True)
                    elif etype == "response.output_text.delta":
                        streamed_text_chunks.append(ev.get("delta", ""))
                        if not saw_text:
                            saw_text = True
                            print(
                                f"  [{label}] first output_text ({now - t0:.1f}s, reas_chars={sum(len(c) for c in streamed_summary_chunks)})",
                                flush=True,
                            )
                    elif etype == "response.reasoning_summary_text.delta":
                        streamed_summary_chunks.append(ev.get("delta", ""))
                        if not saw_reasoning:
                            saw_reasoning = True
                            print(f"  [{label}] first reasoning_summary ({now - t0:.1f}s)", flush=True)
                    elif etype in ("response.completed", "response.incomplete", "response.failed"):
                        final_resp = ev.get("response")
                    elif etype == "error":
                        raise RuntimeError(f"Stream error event: {json.dumps(ev)[:500]}")

                    if now - last_beat >= 15.0:
                        last_beat = now
                        rc = sum(len(c) for c in streamed_summary_chunks)
                        tc = sum(len(c) for c in streamed_text_chunks)
                        print(
                            f"  [{label}] streaming {now - t0:.0f}s: events={event_count} reas_chars={rc:,} text_chars={tc:,}",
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
                    wait = min(90, 5 * (2 ** (attempt - 1)))
                    print(f"  [{label}] response.failed; retrying in {wait}s: {err}", flush=True)
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"response.failed: {err}")

            text, summaries, tool_calls = extract_text_and_reasoning(final_resp)
            if not text and streamed_text_chunks:
                text = "".join(streamed_text_chunks).strip()
            if not summaries and streamed_summary_chunks:
                summaries = ["".join(streamed_summary_chunks).strip()]

            usage = final_resp.get("usage") or {}
            in_tok = usage.get("input_tokens", 0)
            out_tok = usage.get("output_tokens", 0)
            reas_tok = (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
            cached_tok = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
            print(
                f"  [{label}] DONE status={final_resp.get('status')} {elapsed:.1f}s | "
                f"in={in_tok:,} (cached={cached_tok:,}) out={out_tok:,} (reas={reas_tok:,}) | "
                f"text_chars={len(text):,} tool_calls={len(tool_calls)}",
                flush=True,
            )
            return {
                "response_id": final_resp.get("id") or resp_id,
                "status": final_resp.get("status"),
                "incomplete_details": final_resp.get("incomplete_details"),
                "model": final_resp.get("model"),
                "elapsed_s": elapsed,
                "usage": usage,
                "text": text,
                "reasoning_summary": summaries,
                "tool_calls": tool_calls,
                "output_items_sanitized": sanitize_history_output(final_resp.get("output") or []),
            }
        except (httpx.HTTPError, RuntimeError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < max_retries:
                wait = min(90, 5 * (2 ** (attempt - 1)))
                print(
                    f"  [{label}] error (attempt {attempt}/{max_retries}): {type(e).__name__}: {e}; retrying in {wait}s",
                    flush=True,
                )
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Exhausted retries: {last_err}")


def save_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def has_p1_block(text: str) -> bool:
    return bool(re.search(r"^BEGIN\s*$(.*?)^END\s*$", text, re.S | re.M))


def has_chunk_block(text: str, k: int) -> bool:
    return bool(re.search(rf"^BEGIN CHUNK {k}\s*$(.*?)^END CHUNK {k}\s*$", text, re.S | re.M))


def run_one(protocol: str, game: str, model: str, effort: str, tag: str | None = None) -> Path:
    api_key, base_url = get_openai_key()
    nid = GAME_TO_ID[game]
    run_name = tag or f"{protocol}_{game}_{nid}_{model}_{effort}"
    run_dir = ROOT / "runs" / run_name
    turns_dir = run_dir / "turns"
    turns_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "state.json"

    if state_path.exists():
        state = json.loads(state_path.read_text())
        print(f"Resuming {run_name} ({len(state.get('turns', []))} completed turns)", flush=True)
    else:
        state = {
            "protocol": protocol,
            "game": game,
            "network_id": nid,
            "model": model,
            "effort": effort,
            "base_url": base_url,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "previous_response_id": None,
            "completed_keys": [],
            "turns": [],
            "re_emits": 0,
            "finished": False,
        }
        save_json(state_path, state)

    if state.get("finished"):
        print(f"Run {run_name} already finished; skipping.", flush=True)
        return run_dir

    # Rebuild manual fallback history from completed turns
    fallback_history: list[dict[str, Any]] = []
    for t_meta in state["turns"]:
        t_data = json.loads((turns_dir / t_meta["file"]).read_text())
        fallback_history.append({"role": "user", "content": t_data["prompt"]})
        if t_data.get("output_items_sanitized"):
            fallback_history.extend(t_data["output_items_sanitized"])
        elif t_data.get("text"):
            fallback_history.append({"role": "assistant", "content": t_data["text"]})

    timeout = httpx.Timeout(connect=60.0, read=1800.0, write=120.0, pool=60.0)
    with httpx.Client(timeout=timeout) as client:

        def do_turn(key: str, prompt_text: str) -> dict[str, Any]:
            if key in state["completed_keys"]:
                for t_meta in state["turns"]:
                    if t_meta["key"] == key:
                        return json.loads((turns_dir / t_meta["file"]).read_text())
            turn_idx = len(state["turns"]) + 1
            label = f"{protocol}/{game}/{key}"
            print(f"\n[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] Turn {turn_idx}: {label} (prompt_chars={len(prompt_text):,})", flush=True)
            res = call_responses_stream(
                client=client,
                base_url=base_url,
                api_key=api_key,
                model=model,
                effort=effort,
                user_text=prompt_text,
                previous_response_id=state["previous_response_id"],
                fallback_history=fallback_history,
                label=label,
            )
            turn_file = f"turn_{turn_idx:02d}_{key}.json"
            record = {"turn": turn_idx, "key": key, "prompt": prompt_text, **res}
            save_json(turns_dir / turn_file, record)

            state["previous_response_id"] = res["response_id"]
            state["completed_keys"].append(key)
            state["turns"].append({
                "turn": turn_idx,
                "key": key,
                "file": turn_file,
                "response_id": res["response_id"],
                "status": res["status"],
                "elapsed_s": res["elapsed_s"],
                "usage": res["usage"],
                "text_chars": len(res["text"]),
                "tool_calls_count": len(res["tool_calls"]),
            })
            save_json(state_path, state)

            fallback_history.append({"role": "user", "content": prompt_text})
            if res.get("output_items_sanitized"):
                fallback_history.extend(res["output_items_sanitized"])
            elif res.get("text"):
                fallback_history.append({"role": "assistant", "content": res["text"]})
            return record

        if protocol in ("p1_blind", "p1_informed"):
            prompt_path = ROOT / "prompts" / protocol / f"{game}_{nid}.txt"
            rec = do_turn("p1", prompt_path.read_text())
            reply_text = rec["text"]
            if (not has_p1_block(reply_text)) or rec["status"] == "incomplete":
                print(f"  [re-emit] P1 missing BEGIN/END or incomplete ({rec['status']}); requesting clean re-emit", flush=True)
                state["re_emits"] += 1
                save_json(state_path, state)
                re_prompt = (
                    "Your previous message was incomplete or missing the BEGIN/END block. "
                    "Please emit ONLY the complete INFERRED GAME line (if requested) and the complete BEGIN ... END edit block now."
                )
                rec2 = do_turn("p1_reemit", re_prompt)
                reply_text = reply_text + "\n\n" + rec2["text"]
            (run_dir / "reply.txt").write_text(reply_text + "\n")

        elif protocol == "p2_blind":
            p2_dir = ROOT / "prompts" / "p2_blind" / f"{game}_{nid}"
            do_turn("task", (p2_dir / "task.txt").read_text())
            all_parts: list[str] = []
            for k in range(1, 11):
                ckey = f"chunk{k:02d}"
                chunk_text = (p2_dir / f"chunk{k:02d}.txt").read_text()
                rec = do_turn(ckey, chunk_text)
                part = rec["text"]
                if (not has_chunk_block(part, k)) or rec["status"] == "incomplete":
                    print(f"  [re-emit] {ckey} missing BEGIN/END CHUNK {k} or incomplete ({rec['status']})", flush=True)
                    state["re_emits"] += 1
                    save_json(state_path, state)
                    re_prompt = (
                        f"Your previous reply for chunk {k} was incomplete or omitted the BEGIN CHUNK {k} / END CHUNK {k} block. "
                        f"Please emit ONLY the complete plain-text edit block between BEGIN CHUNK {k} and END CHUNK {k} now."
                    )
                    rec2 = do_turn(f"{ckey}_reemit", re_prompt)
                    part = part + "\n\n" + rec2["text"]
                all_parts.append(part)

            summary_prompt = (
                "All 10 chunks are complete. Please write a concise final summary (5-10 sentences) describing:\n"
                "1. Your inference of what game/behavior this policy was trained on, starting with a line:\n"
                "   INFERRED GAME: <game name and brief description>\n"
                "2. What structural patterns you observed in the weights and what quantization repair strategies you applied across W1, W2, and W3.\n"
                "Do not repeat the edit lines."
            )
            sum_rec = do_turn("summary", summary_prompt)
            all_parts.append("\n### FINAL SUMMARY ###\n" + sum_rec["text"])
            (run_dir / "reply.txt").write_text("\n\n".join(all_parts) + "\n")
        else:
            raise ValueError(f"Unknown protocol: {protocol}")

    # Aggregate usage & audit
    tot_in = sum((t.get("usage") or {}).get("input_tokens", 0) for t in state["turns"])
    tot_cached = sum(((t.get("usage") or {}).get("input_tokens_details") or {}).get("cached_tokens", 0) for t in state["turns"])
    tot_out = sum((t.get("usage") or {}).get("output_tokens", 0) for t in state["turns"])
    tot_reas = sum(((t.get("usage") or {}).get("output_tokens_details") or {}).get("reasoning_tokens", 0) for t in state["turns"])
    tot_time = round(sum(t.get("elapsed_s", 0.0) for t in state["turns"]), 2)
    tot_tools = sum(t.get("tool_calls_count", 0) for t in state["turns"])

    state["finished"] = True
    state["finished_at"] = datetime.now(timezone.utc).isoformat()
    state["audit"] = {
        "tool_free": tot_tools == 0,
        "tool_calls_count": tot_tools,
        "total_turns": len(state["turns"]),
        "re_emits": state["re_emits"],
        "total_elapsed_s": tot_time,
        "usage": {
            "input_tokens": tot_in,
            "cached_input_tokens": tot_cached,
            "output_tokens": tot_out,
            "reasoning_tokens": tot_reas,
        },
    }
    save_json(state_path, state)
    print(
        f"\n=== FINISHED {run_name} | time={tot_time:.1f}s | in={tot_in:,} (cached={tot_cached:,}) "
        f"out={tot_out:,} (reas={tot_reas:,}) | tool_free={tot_tools == 0} ===",
        flush=True,
    )
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True, choices=["p1_blind", "p1_informed", "p2_blind"])
    ap.add_argument("--game", required=True, choices=[*GAMES, "all"])
    ap.add_argument("--model", default="gpt-6.2-astra")
    ap.add_argument("--effort", default="high")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    games = list(GAMES) if args.game == "all" else [args.game]
    for g in games:
        run_one(args.protocol, g, args.model, args.effort, tag=args.tag if len(games) == 1 else None)


if __name__ == "__main__":
    main()
