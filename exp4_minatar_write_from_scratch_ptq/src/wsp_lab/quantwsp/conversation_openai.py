"""Conversation implementation: OpenAI Responses API threads (previous_response_id), no tools."""

from __future__ import annotations

import time

from wsp_lab.quantwsp.contracts import EditorReply
from wsp_lab.quantwsp.editor_openai import RETRIES, RETRY_WAIT_S, SYSTEM_INSTRUCTIONS


class OpenAIConversation:
    def __init__(self, client: object, model: str, effort: str | None, max_output_tokens: int,
                 previous_response_id: str | None = None) -> None:
        self._client = client
        self._model = model
        self._effort = effort
        self._max_output_tokens = max_output_tokens
        self.previous_response_id = previous_response_id  # persisted by the caller for resume
        self.last_raw: dict | None = None

    def restart(self) -> None:
        self.previous_response_id = None

    def send(self, message: str) -> EditorReply:
        payload: dict = {
            "model": self._model,
            "instructions": SYSTEM_INSTRUCTIONS,
            "input": message,
            "max_output_tokens": self._max_output_tokens,
            "store": True,
        }
        if self._effort:
            payload["reasoning"] = {"effort": self._effort, "summary": "auto"}
        if self.previous_response_id:
            payload["previous_response_id"] = self.previous_response_id
        err: Exception | None = None
        for attempt in range(RETRIES):
            t0 = time.time()
            try:
                r = self._client.responses.create(**payload)  # type: ignore[attr-defined]
            except Exception as exc:
                err = exc
                time.sleep(RETRY_WAIT_S * (attempt + 1))
                continue
            self.previous_response_id = r.id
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
