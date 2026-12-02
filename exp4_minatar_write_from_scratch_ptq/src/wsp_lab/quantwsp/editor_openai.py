"""Editor implementation: one OpenAI Responses API call per reply, no tools. The client is injected."""

from __future__ import annotations

import time

from wsp_lab.quantwsp.contracts import EditorReply

# A one-line neutral system instruction, as in the paper's harness/instructions.md.
SYSTEM_INSTRUCTIONS = "You are a helpful assistant."
RETRIES = 3
RETRY_WAIT_S = 30


class OpenAIResponsesEditor:
    def __init__(self, client: object, model: str, effort: str | None, max_output_tokens: int) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        self._max_output_tokens = max_output_tokens
        self.last_raw: dict | None = None

    def reply(self, prompt: str) -> EditorReply:
        payload: dict = {
            "model": self._model,
            "instructions": SYSTEM_INSTRUCTIONS,
            "input": prompt,
            "max_output_tokens": self._max_output_tokens,
        }
        if self._effort:
            payload["reasoning"] = {"effort": self._effort, "summary": "auto"}
        err: Exception | None = None
        for attempt in range(RETRIES):
            t0 = time.time()
            try:
                r = self._client.responses.create(**payload)  # type: ignore[attr-defined]
            except Exception as exc:  # network / 5xx: retry, then give up loudly
                err = exc
                time.sleep(RETRY_WAIT_S * (attempt + 1))
                continue
            self.last_raw = r.model_dump() if hasattr(r, "model_dump") else None
            u = r.usage
            return EditorReply(
                text=r.output_text or "",
                input_tokens=int(u.input_tokens),
                cached_input_tokens=int(getattr(u.input_tokens_details, "cached_tokens", 0) or 0),
                output_tokens=int(u.output_tokens),
                reasoning_tokens=int(getattr(u.output_tokens_details, "reasoning_tokens", 0) or 0),
                seconds=time.time() - t0,
                model=self._model,
                effort=self._effort,
            )
        raise RuntimeError(f"editor call failed after {RETRIES} tries: {err}")
