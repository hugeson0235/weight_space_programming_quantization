from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_quant.budget import ASTRA_MODEL, BudgetManager, TokenUsage, calculate_cost
from wsp_quant.harness import RecoverableToolRejection
from wsp_quant.openai_editor import (
    EditorAuthenticationError,
    EditorContinuation,
    InputEstimateError,
    OpenAIEditor,
    OpenAIEditorError,
    OpenAIRateLimitError,
    OpenAIRequestError,
    ToolExecutionError,
    ToolProtocolError,
    ToolRoundLimitError,
)
from wsp_quant.secrets import CredentialSource, load_openai_credentials

PRIMARY = "unit-test-primary"
COURSE = "unit-test-course"

TOOLS = [
    {
        "type": "function",
        "name": "inspect_tensor",
        "description": "Inspect a named tensor.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        },
        "strict": True,
    }
]

PROBE_TOOL = {
    "type": "function",
    "name": "probe_visible_dev",
    "description": "Run one visible-development probe pass.",
    "parameters": {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    },
    "strict": True,
}

FINALIZER_TOOL = {
    "type": "function",
    "name": "finalize_best_observed_state",
    "description": "Finalize one already observed state.",
    "parameters": {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "enum": ["keep_active", "restore_last_commit"],
            }
        },
        "required": ["decision"],
        "additionalProperties": False,
    },
    "strict": True,
}


class AuthenticationError(Exception):
    status_code = 401


class RateLimitError(Exception):
    status_code = 429

    def __init__(self, retry_after: str = "2") -> None:
        super().__init__("rate limited")
        self.headers = {"retry-after": retry_after}


class FakeResponses:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.responses = FakeResponses(outcomes)


def _response(
    response_id: str,
    *,
    output: list[Any] | None = None,
    output_text: str = "",
    input_tokens: int = 100,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    output_tokens: int = 20,
) -> Any:
    return SimpleNamespace(
        id=response_id,
        output=output or [],
        output_text=output_text,
        usage=SimpleNamespace(
            input_tokens=input_tokens,
            input_tokens_details=SimpleNamespace(
                cached_tokens=cached_tokens,
                cache_write_tokens=cache_write_tokens,
            ),
            output_tokens=output_tokens,
        ),
    )


def _credentials(tmp_path: Path, include_course: bool = True):
    env_file = tmp_path / "openai.env"
    text = f"OPENAI_API_KEY={PRIMARY}\n"
    if include_course:
        text += f"OPENAI_COURSE_API_KEY={COURSE}\n"
    env_file.write_text(text, encoding="utf-8")
    env_file.chmod(0o600)
    return load_openai_credentials(env_file)


def _factory(clients: dict[str, FakeClient], constructed: list[str]):
    def build(raw: str) -> FakeClient:
        source = "primary" if raw == PRIMARY else "course"
        constructed.append(source)
        return clients[source]

    return build


def test_default_model_reasoning_usage_and_budget_capture(tmp_path: Path) -> None:
    response = _response(
        "resp_success",
        output_text="finished",
        input_tokens=1_000,
        cached_tokens=400,
        cache_write_tokens=100,
        output_tokens=250,
    )
    primary = FakeClient([response])
    constructed: list[str] = []
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, constructed),
    )

    result = editor.run(
        "Inspect the model.",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": lambda arguments: {"ok": True}},
    )

    assert result.output_text == "finished"
    assert result.credential_source is CredentialSource.PRIMARY
    assert result.usage == TokenUsage(1_000, 400, 100, 250)
    assert result.cost_usd == calculate_cost(result.usage)
    assert constructed == ["primary"]
    request = primary.responses.calls[0]
    assert request["model"] == "gpt-6.2-sol"
    assert request["reasoning"] == {"effort": "max"}
    assert request["service_tier"] == "default"
    assert request["tools"] == TOOLS
    assert "temperature" not in request


def test_astra_uses_max_reasoning_stable_prefix_cache_and_model_pricing(
    tmp_path: Path,
) -> None:
    call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_astra",
        arguments='{"name":"layers.0.mlp"}',
    )
    first_response = _response(
        "resp_astra_tool",
        output=[call],
        input_tokens=1_000,
        cached_tokens=400,
        cache_write_tokens=100,
        output_tokens=250,
    )
    final_response = _response(
        "resp_astra_final",
        output_text="finished",
        input_tokens=1_200,
        cached_tokens=900,
        output_tokens=100,
    )
    primary = FakeClient([first_response, final_response])
    ledger = tmp_path / "ledger.jsonl"
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(ledger, experiment_id="astra-math-v1"),
        model=ASTRA_MODEL,
        reasoning_effort="max",
        prompt_cache_key="astra-math-stable-v1",
        stable_prompt_prefix="stable scientific protocol",
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    result = editor.run(
        "Inspect the model.",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": lambda arguments: {"ok": True}},
        instructions="condition-specific immutable instructions",
    )

    request = primary.responses.calls[0]
    assert request["model"] == ASTRA_MODEL
    assert request["reasoning"] == {"effort": "max"}
    assert request["prompt_cache_key"] == "astra-math-stable-v1"
    assert request["prompt_cache_retention"] == "24h"
    assert request["instructions"] == (
        "stable scientific protocol\n\ncondition-specific immutable instructions"
    )
    assert request["extra_headers"]["Idempotency-Key"].startswith("rsv_")
    assert result.cost_usd == calculate_cost(result.usage, model=ASTRA_MODEL)
    continuation_request = primary.responses.calls[1]
    assert continuation_request["instructions"] == request["instructions"]
    assert continuation_request["prompt_cache_key"] == request["prompt_cache_key"]
    assert continuation_request["prompt_cache_retention"] == request["prompt_cache_retention"]
    assert (
        continuation_request["extra_headers"]["Idempotency-Key"]
        != request["extra_headers"]["Idempotency-Key"]
    )
    events = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert events[0]["idempotency_key"] == request["extra_headers"]["Idempotency-Key"]
    assert all(event["model"] == ASTRA_MODEL for event in events)


def test_astra_rejects_nonmax_reasoning_before_constructing_client(tmp_path: Path) -> None:
    with pytest.raises(OpenAIEditorError, match="requires reasoning effort max"):
        OpenAIEditor(
            _credentials(tmp_path),
            BudgetManager(tmp_path / "ledger.jsonl", experiment_id="astra-math-v1"),
            model=ASTRA_MODEL,
            reasoning_effort="high",
        )


def test_astra_rejects_budget_without_experiment_scope(tmp_path: Path) -> None:
    with pytest.raises(OpenAIEditorError, match="experiment-scoped budget cap"):
        OpenAIEditor(
            _credentials(tmp_path),
            BudgetManager(tmp_path / "ledger.jsonl"),
            model=ASTRA_MODEL,
            reasoning_effort="max",
        )


def test_course_client_is_lazy_and_used_only_after_explicit_auth_error(
    tmp_path: Path,
) -> None:
    primary = FakeClient([AuthenticationError()])
    course = FakeClient([_response("resp_course", output_text="fallback worked")])
    constructed: list[str] = []
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": course}, constructed),
    )

    result = editor.run(
        "work",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": lambda arguments: {}},
    )

    assert result.credential_source is CredentialSource.COURSE
    assert constructed == ["primary", "course"]
    assert len(primary.responses.calls) == 1
    assert len(course.responses.calls) == 1


def test_ambiguous_non_auth_error_never_uses_course_and_retains_reservation(
    tmp_path: Path,
) -> None:
    primary = FakeClient([RuntimeError("ambiguous transport failure")])
    course = FakeClient([_response("must_not_run")])
    constructed: list[str] = []
    budget = BudgetManager(tmp_path / "ledger.jsonl")
    editor = OpenAIEditor(
        _credentials(tmp_path),
        budget,
        client_factory=_factory({"primary": primary, "course": course}, constructed),
    )

    with pytest.raises(OpenAIRequestError, match="reservation retained"):
        editor.run(
            "work",
            tools=TOOLS,
            tool_handlers={"inspect_tensor": lambda arguments: {}},
        )

    assert constructed == ["primary"]
    assert course.responses.calls == []
    assert budget.snapshot().active_reservations == 1


def test_explicit_429_voids_then_retries_after_bounded_wait(tmp_path: Path) -> None:
    primary = FakeClient(
        [RateLimitError("2.5"), _response("resp_after_limit", output_text="ok")]
    )
    waits: list[float] = []
    events: list[dict[str, Any]] = []
    budget = BudgetManager(tmp_path / "ledger.jsonl")
    editor = OpenAIEditor(
        _credentials(tmp_path),
        budget,
        client_factory=_factory({"primary": primary}, []),
        rate_limit_max_retries=2,
        rate_limit_max_total_wait_seconds=10,
        sleep_function=waits.append,
    )

    result = editor.run(
        "work",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": lambda arguments: {}},
        event_sink=events.append,
    )

    assert result.response_id == "resp_after_limit"
    assert waits == [2.5]
    assert len(primary.responses.calls) == 2
    assert budget.snapshot().active_reservations == 0
    rate_event = next(item for item in events if item["type"] == "rate_limit_wait")
    assert rate_event == {
        "type": "rate_limit_wait",
        "attempt": 1,
        "retry_after_seconds": 2.5,
        "bounded_wait_seconds": 2.5,
        "will_retry": True,
        "reservation_voided": True,
    }


def test_explicit_429_exhaustion_leaves_no_reservation(tmp_path: Path) -> None:
    primary = FakeClient([RateLimitError(), RateLimitError()])
    budget = BudgetManager(tmp_path / "ledger.jsonl")
    editor = OpenAIEditor(
        _credentials(tmp_path),
        budget,
        client_factory=_factory({"primary": primary}, []),
        rate_limit_max_retries=1,
        sleep_function=lambda seconds: None,
    )

    with pytest.raises(OpenAIRateLimitError, match="bounded retry"):
        editor.run(
            "work",
            tools=TOOLS,
            tool_handlers={"inspect_tensor": lambda arguments: {}},
        )

    assert budget.snapshot().active_reservations == 0


def test_auth_failure_without_course_is_sanitized_and_voids_reservation(
    tmp_path: Path,
) -> None:
    primary = FakeClient([AuthenticationError("do not propagate details")])
    constructed: list[str] = []
    budget = BudgetManager(tmp_path / "ledger.jsonl")
    editor = OpenAIEditor(
        _credentials(tmp_path, include_course=False),
        budget,
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, constructed),
    )

    with pytest.raises(EditorAuthenticationError) as caught:
        editor.run(
            "work",
            tools=TOOLS,
            tool_handlers={"inspect_tensor": lambda arguments: {}},
        )
    assert "do not propagate" not in str(caught.value)
    assert budget.snapshot().active_reservations == 0


def test_function_tool_loop_uses_previous_response_id(tmp_path: Path) -> None:
    call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_1",
        arguments='{"name":"layers.0.mlp"}',
    )
    primary = FakeClient(
        [
            _response("resp_tool", output=[call], input_tokens=200, output_tokens=30),
            _response("resp_final", output_text="done", input_tokens=280, output_tokens=40),
        ]
    )
    seen: list[dict[str, Any]] = []
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    result = editor.run(
        "work",
        tools=TOOLS,
        tool_handlers={
            "inspect_tensor": lambda arguments: seen.append(dict(arguments)) or {"mean": 0.0}
        },
    )

    assert result.requests == 2
    assert result.tool_rounds == 1
    assert seen == [{"name": "layers.0.mlp"}]
    continuation = primary.responses.calls[1]
    assert continuation["previous_response_id"] == "resp_tool"
    assert continuation["input"] == [
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"mean":0.0}',
        }
    ]


def test_recoverable_tool_rejection_is_returned_to_model(tmp_path: Path) -> None:
    rejected_call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_rejected_arguments",
        arguments='{"name":"bad-shape"}',
    )
    corrected_call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_corrected_arguments",
        arguments='{"name":"layers.0.mlp"}',
    )
    primary = FakeClient(
        [
            _response("resp_rejected_arguments", output=[rejected_call]),
            _response("resp_corrected_arguments", output=[corrected_call]),
            _response("resp_after_correction", output_text="done"),
        ]
    )
    events: list[dict[str, Any]] = []
    accepted: list[str] = []

    def inspect(arguments: dict[str, Any]) -> dict[str, bool]:
        if arguments["name"] == "bad-shape":
            raise RecoverableToolRejection(
                "indices and deltas must be nonempty and have equal length"
            )
        accepted.append(str(arguments["name"]))
        return {"ok": True}

    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )
    result = editor.run(
        "work",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": inspect},
        event_sink=events.append,
    )

    assert result.requests == 3
    assert result.tool_rounds == 2
    assert accepted == ["layers.0.mlp"]
    retry = primary.responses.calls[1]
    assert retry["previous_response_id"] == "resp_rejected_arguments"
    assert retry["input"] == [
        {
            "type": "function_call_output",
            "call_id": "call_rejected_arguments",
            "output": (
                '{"error":"recoverable_tool_rejection",'
                '"instruction":"Correct the rejected arguments or resolve the stated '
                'tool state, then retry.",'
                '"message":"indices and deltas must be nonempty and have equal length",'
                '"state_changed":false}'
            ),
        }
    ]
    rejection = next(event for event in events if event["type"] == "tool_rejection")
    assert rejection == {
        "type": "tool_rejection",
        "response_id": "resp_rejected_arguments",
        "name": "inspect_tensor",
        "call_id": "call_rejected_arguments",
        "error": "recoverable_tool_rejection",
        "message": "indices and deltas must be nonempty and have equal length",
        "state_changed": False,
    }


def test_state_changing_unclassified_tool_failure_stays_fatal(tmp_path: Path) -> None:
    call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_fatal_handler",
        arguments='{"name":"layers.0.mlp"}',
    )
    primary = FakeClient([_response("resp_fatal_handler", output=[call])])
    state: list[str] = []

    def fail_after_mutation(arguments: dict[str, Any]) -> dict[str, bool]:
        state.append(str(arguments["name"]))
        raise RuntimeError("private backend detail")

    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )
    with pytest.raises(ToolExecutionError) as caught:
        editor.run(
            "work",
            tools=TOOLS,
            tool_handlers={"inspect_tensor": fail_after_mutation},
        )

    assert state == ["layers.0.mlp"]
    assert len(primary.responses.calls) == 1
    assert "private backend detail" not in str(caught.value)


def test_recoverable_rejection_from_finalizer_stays_fatal(tmp_path: Path) -> None:
    probe_call = SimpleNamespace(
        type="function_call",
        name="probe_visible_dev",
        call_id="call_probe_before_bad_finalizer",
        arguments="{}",
    )
    finalizer_call = SimpleNamespace(
        type="function_call",
        name="finalize_best_observed_state",
        call_id="call_bad_finalizer",
        arguments='{"decision":"keep_active"}',
    )
    primary = FakeClient(
        [
            _response("resp_probe_before_bad_finalizer", output=[probe_call]),
            _response("resp_bad_finalizer", output=[finalizer_call]),
        ]
    )
    completed = False

    def probe(_: dict[str, Any]) -> dict[str, bool]:
        nonlocal completed
        completed = True
        return {"ok": True}

    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )
    with pytest.raises(ToolExecutionError):
        editor.run(
            "work",
            tools=[PROBE_TOOL],
            tool_handlers={"probe_visible_dev": probe},
            max_tool_rounds=2,
            completion_guard=lambda: None if completed else "One probe remains.",
            finalizer_tool=FINALIZER_TOOL,
            finalizer_handler=lambda arguments: (_ for _ in ()).throw(
                RecoverableToolRejection("finalizer rejection must not be retried")
            ),
        )

    assert len(primary.responses.calls) == 2


def test_event_sink_captures_reproducible_sanitized_transcript(
    tmp_path: Path,
) -> None:
    call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_event_1",
        arguments='{"name":"layers.1.self_attn"}',
    )
    primary = FakeClient(
        [
            _response("resp_event_tool", output=[call]),
            _response("resp_event_final", output_text="edit accepted"),
        ]
    )
    events: list[dict[str, Any]] = []
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    editor.run(
        "work",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": lambda arguments: {"scale": 0.875}},
        event_sink=events.append,
    )

    assert [event["type"] for event in events] == [
        "response_usage",
        "tool_call",
        "tool_result",
        "response_usage",
    ]
    assert events[1] == {
        "type": "tool_call",
        "response_id": "resp_event_tool",
        "name": "inspect_tensor",
        "call_id": "call_event_1",
        "arguments": {"name": "layers.1.self_attn"},
    }
    assert events[2]["result"] == '{"scale":0.875}'
    assert events[3]["final_text"] == "edit accepted"
    serialized = json.dumps(events, sort_keys=True)
    assert PRIMARY not in serialized
    assert COURSE not in serialized


def test_oversized_estimate_stops_before_client_or_paid_call(tmp_path: Path) -> None:
    primary = FakeClient([_response("must_not_run")])
    constructed: list[str] = []
    budget = BudgetManager(tmp_path / "ledger.jsonl")
    editor = OpenAIEditor(
        _credentials(tmp_path),
        budget,
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, constructed),
    )

    with pytest.raises(InputEstimateError, match="below 250k"):
        editor.run(
            "x" * 250_000,
            tools=TOOLS,
            tool_handlers={"inspect_tensor": lambda arguments: {}},
        )

    assert constructed == []
    assert primary.responses.calls == []
    assert budget.snapshot().active_reservations == 0


def test_authoritative_usage_replaces_an_obsolete_large_request_estimate(
    tmp_path: Path,
) -> None:
    call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_after_large_estimate",
        arguments='{"name":"layers.0.mlp"}',
    )
    primary = FakeClient(
        [
            _response(
                "resp_large_estimate",
                output=[call],
                input_tokens=42_138,
                cached_tokens=40_443,
                output_tokens=100,
            ),
            _response(
                "resp_after_reset",
                output_text="done",
                input_tokens=45_000,
                cached_tokens=42_000,
                output_tokens=25,
            ),
        ]
    )
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    result = editor.run(
        "work",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": lambda arguments: {"ok": True}},
        estimated_input_tokens=249_000,
    )

    assert len(primary.responses.calls) == 2
    assert primary.responses.calls[1]["previous_response_id"] == "resp_large_estimate"
    assert result.continuation.history_estimate == 45_025


def test_authoritative_near_limit_usage_blocks_next_request_before_paid_call(
    tmp_path: Path,
) -> None:
    call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_near_context_limit",
        arguments='{"name":"layers.0.mlp"}',
    )
    primary = FakeClient(
        [
            _response(
                "resp_near_context_limit",
                output=[call],
                input_tokens=249_000,
                output_tokens=100,
            ),
            _response("must_not_run"),
        ]
    )
    budget = BudgetManager(tmp_path / "ledger.jsonl")
    editor = OpenAIEditor(
        _credentials(tmp_path),
        budget,
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    with pytest.raises(InputEstimateError, match="below 250k"):
        editor.run(
            "work",
            tools=TOOLS,
            tool_handlers={"inspect_tensor": lambda arguments: {"ok": True}},
        )

    assert len(primary.responses.calls) == 1
    assert budget.snapshot().active_reservations == 0


def test_terminal_checkpoint_resumes_exact_lineage_and_resends_instructions(
    tmp_path: Path,
) -> None:
    primary = FakeClient(
        [
            _response("resp_checkpoint", output_text="pause", input_tokens=120, output_tokens=10),
            _response("resp_extended", output_text="extended", input_tokens=190, output_tokens=20),
        ]
    )
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )
    first = editor.run(
        "start",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": lambda arguments: {}},
        instructions="stable editor rules",
    )
    serialized = first.continuation.as_dict()
    restored = EditorContinuation.from_mapping(json.loads(json.dumps(serialized)))
    second = editor.run(
        "continue",
        tools=TOOLS,
        tool_handlers={"inspect_tensor": lambda arguments: {}},
        instructions="stable editor rules",
        continuation=restored,
    )

    continuation_request = primary.responses.calls[1]
    assert continuation_request["previous_response_id"] == "resp_checkpoint"
    assert continuation_request["instructions"] == "stable editor rules"
    assert second.continuation.root_response_id == "resp_checkpoint"
    assert second.continuation.previous_response_id == "resp_extended"
    assert second.continuation.cumulative_usage == first.usage + second.usage
    assert second.continuation.cumulative_requests == 2
    assert second.continuation.history_estimate == 190 + 20


def test_horizon_overflow_is_safely_terminalized_and_billed(tmp_path: Path) -> None:
    first_call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_allowed",
        arguments='{"name":"layers.0.mlp"}',
    )
    rejected_call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_rejected",
        arguments='{"name":"layers.1.mlp"}',
    )
    primary = FakeClient(
        [
            _response("resp_allowed", output=[first_call], input_tokens=100, output_tokens=10),
            _response("resp_overflow", output=[rejected_call], input_tokens=140, output_tokens=10),
            _response("resp_terminal", output_text="stopped", input_tokens=180, output_tokens=20),
        ]
    )
    dispatched: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    result = editor.run(
        "work",
        tools=TOOLS,
        tool_handlers={
            "inspect_tensor": lambda arguments: dispatched.append(dict(arguments)) or {"ok": True}
        },
        instructions="always present",
        max_tool_rounds=1,
        event_sink=events.append,
    )

    assert dispatched == [{"name": "layers.0.mlp"}]
    assert result.requests == 3
    assert result.tool_rounds == 1
    assert result.usage == TokenUsage(420, 0, 0, 40)
    final_request = primary.responses.calls[2]
    assert final_request["previous_response_id"] == "resp_overflow"
    assert final_request["tool_choice"] == "none"
    assert final_request["instructions"] == "always present"
    assert final_request["input"] == [
        {
            "type": "function_call_output",
            "call_id": "call_rejected",
            "output": (
                '{"error":"editor_horizon_reached",'
                '"instruction":"Do not call more tools; summarize and stop."}'
            ),
        }
    ]
    assert any(event["type"] == "tool_call_rejected_at_horizon" for event in events)


def test_premature_terminal_is_rejected_until_completion_guard_is_satisfied(
    tmp_path: Path,
) -> None:
    call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_complete",
        arguments='{"name":"layers.0.mlp"}',
    )
    primary = FakeClient(
        [
            _response("resp_too_early", output_text="done early"),
            _response("resp_tool_after_nudge", output=[call]),
            _response("resp_guarded_final", output_text="properly done"),
        ]
    )
    completed: list[str] = []
    events: list[dict[str, Any]] = []
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    result = editor.run(
        "work",
        tools=TOOLS,
        tool_handlers={
            "inspect_tensor": lambda arguments: (
                completed.append(str(arguments["name"])) or {"ok": True}
            )
        },
        max_tool_rounds=10,
        completion_guard=lambda: None if completed else "One required pass remains.",
        event_sink=events.append,
    )

    assert result.output_text == "properly done"
    assert result.requests == 3
    assert result.tool_rounds == 1
    assert primary.responses.calls[1]["previous_response_id"] == "resp_too_early"
    assert primary.responses.calls[1]["input"] == "One required pass remains."
    assert primary.responses.calls[2]["tool_choice"] == "none"
    assert any(event["type"] == "terminal_response_rejected_before_completion" for event in events)


def test_tool_horizon_cannot_masquerade_as_completed_probe_horizon(tmp_path: Path) -> None:
    first_call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_only",
        arguments='{"name":"layers.0.mlp"}',
    )
    overflow_call = SimpleNamespace(
        type="function_call",
        name="inspect_tensor",
        call_id="call_overflow",
        arguments='{"name":"layers.1.mlp"}',
    )
    primary = FakeClient(
        [
            _response("resp_only", output=[first_call]),
            _response("resp_overflow_guard", output=[overflow_call]),
            _response("resp_forced_incomplete", output_text="stopped"),
        ]
    )
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    with pytest.raises(ToolRoundLimitError, match="before the required probe horizon"):
        editor.run(
            "work",
            tools=TOOLS,
            tool_handlers={"inspect_tensor": lambda arguments: {"ok": True}},
            max_tool_rounds=1,
            completion_guard=lambda: "Required probes remain.",
        )


def test_completion_forces_one_reserved_finalizer_then_no_tool_summary(
    tmp_path: Path,
) -> None:
    probe_call = SimpleNamespace(
        type="function_call",
        name="probe_visible_dev",
        call_id="call_probe_10",
        arguments="{}",
    )
    finalizer_call = SimpleNamespace(
        type="function_call",
        name="finalize_best_observed_state",
        call_id="call_finalize",
        arguments='{"decision":"restore_last_commit"}',
    )
    primary = FakeClient(
        [
            _response("resp_probe_10", output=[probe_call]),
            _response("resp_finalize", output=[finalizer_call]),
            _response("resp_summary", output_text="restored and sealed"),
        ]
    )
    completed = 9
    decisions: list[str] = []
    events: list[dict[str, Any]] = []

    def probe(_: dict[str, Any]) -> dict[str, bool]:
        nonlocal completed
        completed += 1
        return {"ok": True}

    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )
    result = editor.run(
        "finish pass 10",
        tools=[PROBE_TOOL],
        tool_handlers={"probe_visible_dev": probe},
        max_tool_rounds=2,
        completion_guard=lambda: None if completed == 10 else "One probe remains.",
        finalizer_tool=FINALIZER_TOOL,
        finalizer_handler=lambda arguments: (
            decisions.append(str(arguments["decision"])) or {"receipt": "sealed"}
        ),
        event_sink=events.append,
    )

    assert result.output_text == "restored and sealed"
    assert result.requests == 3
    assert result.tool_rounds == 2
    assert completed == 10
    assert decisions == ["restore_last_commit"]
    assert primary.responses.calls[0]["tools"] == [PROBE_TOOL]
    assert primary.responses.calls[0]["tool_choice"] == "auto"
    assert primary.responses.calls[1]["tools"] == [FINALIZER_TOOL]
    assert primary.responses.calls[1]["tool_choice"] == {
        "type": "function",
        "name": "finalize_best_observed_state",
    }
    assert primary.responses.calls[2]["tools"] == [FINALIZER_TOOL]
    assert primary.responses.calls[2]["tool_choice"] == "none"
    assert any(event["type"] == "finalization_required" for event in events)


def test_finalization_schema_prevents_an_eleventh_probe_dispatch(tmp_path: Path) -> None:
    final_probe = SimpleNamespace(
        type="function_call",
        name="probe_visible_dev",
        call_id="call_probe_10",
        arguments="{}",
    )
    forbidden_probe = SimpleNamespace(
        type="function_call",
        name="probe_visible_dev",
        call_id="call_probe_11",
        arguments="{}",
    )
    primary = FakeClient(
        [
            _response("resp_probe_10", output=[final_probe]),
            _response("resp_illegal_probe_11", output=[forbidden_probe]),
        ]
    )
    completed = 9

    def probe(_: dict[str, Any]) -> dict[str, bool]:
        nonlocal completed
        completed += 1
        return {"ok": True}

    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )
    with pytest.raises(ToolProtocolError, match="non-finalizer after completion"):
        editor.run(
            "finish pass 10",
            tools=[PROBE_TOOL],
            tool_handlers={"probe_visible_dev": probe},
            max_tool_rounds=3,
            completion_guard=lambda: None if completed == 10 else "One probe remains.",
            finalizer_tool=FINALIZER_TOOL,
            finalizer_handler=lambda arguments: {"unused": arguments},
        )

    assert completed == 10
    assert primary.responses.calls[1]["tools"] == [FINALIZER_TOOL]


def test_finalizer_interaction_is_reserved_inside_the_total_tool_cap(tmp_path: Path) -> None:
    probe_call = SimpleNamespace(
        type="function_call",
        name="probe_visible_dev",
        call_id="call_no_reserved_room",
        arguments="{}",
    )
    primary = FakeClient(
        [
            _response("resp_rejected_probe", output=[probe_call]),
            _response("resp_forced_incomplete", output_text="stopped"),
        ]
    )
    dispatched: list[str] = []
    editor = OpenAIEditor(
        _credentials(tmp_path),
        BudgetManager(tmp_path / "ledger.jsonl"),
        client_factory=_factory({"primary": primary, "course": FakeClient([])}, []),
    )

    with pytest.raises(ToolRoundLimitError, match="before the required probe horizon"):
        editor.run(
            "work",
            tools=[PROBE_TOOL],
            tool_handlers={
                "probe_visible_dev": lambda arguments: dispatched.append(str(arguments)) or {}
            },
            max_tool_rounds=1,
            completion_guard=lambda: "One probe remains.",
            finalizer_tool=FINALIZER_TOOL,
            finalizer_handler=lambda arguments: {"unused": arguments},
        )

    assert dispatched == []
    assert primary.responses.calls[1]["tool_choice"] == "none"
