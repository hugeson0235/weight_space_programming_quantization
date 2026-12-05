"""Budgeted Responses API tool loop for weight-space editing."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from .budget import (
    ASTRA_MODEL,
    MAX_ESTIMATED_INPUT_TOKENS,
    MODEL,
    SUPPORTED_MODELS,
    BudgetManager,
    BudgetPhase,
    TokenUsage,
    UsageError,
)
from .harness import RecoverableToolRejection
from .secrets import CredentialSource, OpenAICredentials

ToolHandler = Callable[[Mapping[str, Any]], Any]
ClientFactory = Callable[[str], Any]
EventSink = Callable[[Mapping[str, Any]], None]
CompletionGuard = Callable[[], str | None]
_SAFE_RESPONSE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_SAFE_CACHE_KEY = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_DEFAULT_ASTRA_CACHE_KEY = "wsp-math-astra-v1"
_DEFAULT_ASTRA_PROMPT_PREFIX = (
    "Weight-space programming editor protocol v2. Follow the experiment "
    "instructions and use only the declared local tools."
)


class OpenAIEditorError(RuntimeError):
    """Base class for sanitized editor failures."""


class EditorAuthenticationError(OpenAIEditorError):
    """Neither an authorized primary client nor an authorized fallback is usable."""


class OpenAIRequestError(OpenAIEditorError):
    """An API request failed without a confirmed non-billable disposition."""


class OpenAIRateLimitError(OpenAIEditorError):
    """Confirmed non-billable HTTP 429 retries exhausted their bounded wait."""


class ToolProtocolError(OpenAIEditorError):
    """The model emitted an invalid or unauthorized tool call."""


class ToolExecutionError(OpenAIEditorError):
    """A local function tool failed."""


class ToolRoundLimitError(OpenAIEditorError):
    """The model exhausted the configured function-call round limit."""


class InputEstimateError(OpenAIEditorError):
    """A request cannot be shown to remain below the 250k planning guard."""


class EventSinkError(OpenAIEditorError):
    """The local reproducibility-event consumer failed."""


@dataclass(frozen=True)
class EditorResult:
    output_text: str
    response_id: str
    usage: TokenUsage
    cost_usd: Decimal
    credential_source: CredentialSource
    requests: int
    tool_rounds: int
    continuation: EditorContinuation


@dataclass(frozen=True, slots=True)
class EditorContinuation:
    """Durable state needed to extend one exact Responses API trajectory.

    ``previous_response_id`` identifies the terminal response at the checkpoint.
    The history estimate retains the latest server-accounted input and output because
    the server-side chain is billed again on every continuation request.  Cumulative
    counters are evidence; actual spend remains enforced independently by
    :class:`BudgetManager`.
    """

    previous_response_id: str
    root_response_id: str
    history_estimate: int
    cumulative_usage: TokenUsage
    cumulative_cost_usd: Decimal
    cumulative_requests: int
    cumulative_tool_rounds: int

    def __post_init__(self) -> None:
        if not isinstance(self.cumulative_usage, TokenUsage):
            raise OpenAIEditorError("invalid continuation cumulative usage")
        for name in ("previous_response_id", "root_response_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or _SAFE_RESPONSE_ID.fullmatch(value) is None:
                raise OpenAIEditorError(f"invalid continuation {name}")
        for name in (
            "history_estimate",
            "cumulative_requests",
            "cumulative_tool_rounds",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise OpenAIEditorError(f"invalid continuation {name}")
        if self.cumulative_requests < 1:
            raise OpenAIEditorError("continuation must contain at least one request")
        try:
            cost = Decimal(str(self.cumulative_cost_usd))
        except (InvalidOperation, ValueError) as exc:
            raise OpenAIEditorError("invalid continuation cumulative cost") from exc
        if not cost.is_finite() or cost < 0:
            raise OpenAIEditorError("invalid continuation cumulative cost")
        object.__setattr__(self, "cumulative_cost_usd", cost)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "state_method": "previous_response_id",
            "previous_response_id": self.previous_response_id,
            "root_response_id": self.root_response_id,
            "history_estimate": self.history_estimate,
            "cumulative_usage": self.cumulative_usage.as_dict(),
            "cumulative_cost_usd": str(self.cumulative_cost_usd),
            "cumulative_requests": self.cumulative_requests,
            "cumulative_tool_rounds": self.cumulative_tool_rounds,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> EditorContinuation:
        if not isinstance(value, Mapping):
            raise OpenAIEditorError("continuation must be an object")
        if set(value) != {
            "schema_version",
            "state_method",
            "previous_response_id",
            "root_response_id",
            "history_estimate",
            "cumulative_usage",
            "cumulative_cost_usd",
            "cumulative_requests",
            "cumulative_tool_rounds",
        }:
            raise OpenAIEditorError("continuation schema is incomplete")
        if value.get("schema_version") != 1:
            raise OpenAIEditorError("unsupported continuation schema")
        if value.get("state_method") != "previous_response_id":
            raise OpenAIEditorError("unsupported continuation state method")
        raw_usage = value.get("cumulative_usage")
        if not isinstance(raw_usage, Mapping) or set(raw_usage) != {
            "input_tokens",
            "cached_input_tokens",
            "cache_write_tokens",
            "output_tokens",
        }:
            raise OpenAIEditorError("continuation cumulative usage must be an object")
        try:
            usage = TokenUsage(
                input_tokens=raw_usage.get("input_tokens"),
                cached_input_tokens=raw_usage.get("cached_input_tokens", 0),
                cache_write_tokens=raw_usage.get("cache_write_tokens", 0),
                output_tokens=raw_usage.get("output_tokens", 0),
            )
            return cls(
                previous_response_id=value.get("previous_response_id"),
                root_response_id=value.get("root_response_id"),
                history_estimate=value.get("history_estimate"),
                cumulative_usage=usage,
                cumulative_cost_usd=Decimal(str(value.get("cumulative_cost_usd"))),
                cumulative_requests=value.get("cumulative_requests"),
                cumulative_tool_rounds=value.get("cumulative_tool_rounds"),
            )
        except (InvalidOperation, TypeError, ValueError, UsageError) as exc:
            raise OpenAIEditorError("invalid continuation state") from exc


def _default_client_factory(api_key: str) -> Any:
    # Imported lazily so offline tests do not require the OpenAI package.
    from openai import OpenAI

    return OpenAI(api_key=api_key)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _json_bytes(value: Any) -> int:
    try:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InputEstimateError("request input must be JSON serializable") from exc
    return len(encoded)


def estimate_request_input_tokens(
    request_input: Any,
    tools: Sequence[Mapping[str, Any]],
    instructions: str | None = None,
) -> int:
    """Return a deliberately conservative, tokenizer-free request estimate.

    Counting every UTF-8 byte as a token plus fixed protocol overhead errs toward
    rejecting requests early.  Server-side conversation history is added by the
    caller for continuation requests.
    """

    total = _json_bytes(request_input) + _json_bytes(list(tools)) + 1_024
    if instructions is not None:
        total += len(instructions.encode("utf-8"))
    return total


def _authoritative_history_estimate(usage: TokenUsage) -> int:
    """Anchor the next continuation estimate to the latest API token accounting.

    Responses API ``input_tokens`` already accounts for the full context reached via
    ``previous_response_id`` (including cached input).  Only this response's output
    and the next locally supplied payload remain to be added.  Carrying forward a
    larger pre-request byte estimate would repeatedly compound an obsolete upper
    bound even after the service supplied authoritative usage.
    """

    return usage.input_tokens + usage.output_tokens


def _validate_tools(tools: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    normalized: list[dict[str, Any]] = []
    names: set[str] = set()
    for tool in tools:
        if not isinstance(tool, Mapping) or tool.get("type") != "function":
            raise ToolProtocolError("only function tools are permitted")
        name = tool.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ToolProtocolError("function tool names must be unique non-empty strings")
        parameters = tool.get("parameters")
        if not isinstance(parameters, Mapping):
            raise ToolProtocolError("function tools require a JSON Schema parameters object")
        names.add(name)
        normalized.append(dict(tool))
    return tuple(normalized)


def _is_explicit_authentication_error(error: BaseException) -> bool:
    status = getattr(error, "status_code", None)
    if status == 401:
        return True
    return error.__class__.__name__ == "AuthenticationError" and status in (None, 401)


class _AuthenticationFailure(Exception):
    pass


class _RequestFailure(Exception):
    pass


class _RateLimitFailure(Exception):
    def __init__(self, retry_after_seconds: float | None) -> None:
        super().__init__()
        self.retry_after_seconds = retry_after_seconds


def _retry_after_seconds(error: BaseException) -> float | None:
    """Parse provider Retry-After metadata without retaining response content."""

    if getattr(error, "status_code", None) != 429:
        return None
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or getattr(error, "headers", None)
    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    raw_ms = getter("retry-after-ms")
    raw_seconds = getter("retry-after")
    try:
        if raw_ms is not None:
            value = float(raw_ms) / 1000.0
        elif raw_seconds is not None:
            value = float(raw_seconds)
        else:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= value <= 86_400):
        return None
    return value


class OpenAIEditor:
    """Run an auditable Responses API conversation with local function tools."""

    def __init__(
        self,
        credentials: OpenAICredentials,
        budget: BudgetManager,
        *,
        phase: BudgetPhase | str = BudgetPhase.PILOT,
        model: str = MODEL,
        reasoning_effort: str = "max",
        max_request_input_tokens: int = MAX_ESTIMATED_INPUT_TOKENS,
        prompt_cache_key: str | None = None,
        prompt_cache_retention: str | None = None,
        stable_prompt_prefix: str | None = None,
        client_factory: ClientFactory | None = None,
        rate_limit_max_retries: int = 6,
        rate_limit_max_total_wait_seconds: float = 300.0,
        sleep_function: Callable[[float], None] | None = None,
    ) -> None:
        if model not in SUPPORTED_MODELS:
            raise OpenAIEditorError("unsupported budgeted editor model")
        if model == ASTRA_MODEL and budget.experiment_id is None:
            raise OpenAIEditorError("gpt-6.2-astra requires an experiment-scoped budget cap")
        if reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise OpenAIEditorError("unsupported reasoning effort")
        if model == ASTRA_MODEL and reasoning_effort != "max":
            raise OpenAIEditorError("gpt-6.2-astra requires reasoning effort max")
        if (
            not isinstance(max_request_input_tokens, int)
            or isinstance(max_request_input_tokens, bool)
            or max_request_input_tokens <= 0
            or max_request_input_tokens > MAX_ESTIMATED_INPUT_TOKENS
        ):
            raise OpenAIEditorError("invalid request input-token guard")
        if prompt_cache_key is None and model == ASTRA_MODEL:
            prompt_cache_key = _DEFAULT_ASTRA_CACHE_KEY
        if prompt_cache_key is not None and (
            not isinstance(prompt_cache_key, str)
            or _SAFE_CACHE_KEY.fullmatch(prompt_cache_key) is None
        ):
            raise OpenAIEditorError("invalid prompt cache key")
        if prompt_cache_retention is None and model == ASTRA_MODEL:
            prompt_cache_retention = "24h"
        if prompt_cache_retention not in {None, "in-memory", "24h"}:
            raise OpenAIEditorError("invalid prompt cache retention")
        if stable_prompt_prefix is None and model == ASTRA_MODEL:
            stable_prompt_prefix = _DEFAULT_ASTRA_PROMPT_PREFIX
        if stable_prompt_prefix is not None and (
            not isinstance(stable_prompt_prefix, str) or not stable_prompt_prefix.strip()
        ):
            raise OpenAIEditorError("stable prompt prefix must be non-empty text")
        if (
            not isinstance(rate_limit_max_retries, int)
            or isinstance(rate_limit_max_retries, bool)
            or rate_limit_max_retries < 0
            or rate_limit_max_retries > 100
        ):
            raise OpenAIEditorError("invalid rate-limit retry cap")
        if (
            isinstance(rate_limit_max_total_wait_seconds, bool)
            or not isinstance(rate_limit_max_total_wait_seconds, (int, float))
            or rate_limit_max_total_wait_seconds < 0
            or rate_limit_max_total_wait_seconds > 3_600
        ):
            raise OpenAIEditorError("invalid rate-limit wait cap")
        try:
            self.phase = BudgetPhase(phase)
        except ValueError as exc:
            raise OpenAIEditorError("unknown experiment phase") from exc
        self.credentials = credentials
        self.budget = budget
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.max_request_input_tokens = max_request_input_tokens
        self.prompt_cache_key = prompt_cache_key
        self.prompt_cache_retention = prompt_cache_retention
        self.stable_prompt_prefix = stable_prompt_prefix
        self.rate_limit_max_retries = rate_limit_max_retries
        self.rate_limit_max_total_wait_seconds = float(rate_limit_max_total_wait_seconds)
        self._sleep = sleep_function or time.sleep
        self._client_factory = client_factory or _default_client_factory
        self._clients: dict[CredentialSource, Any] = {}
        self._active_source = CredentialSource.PRIMARY

    def _client(self, source: CredentialSource) -> Any:
        if source not in self._clients:
            self._clients[source] = self.credentials.make_client(self._client_factory, source)
        return self._clients[source]

    def _create_response(self, request: dict[str, Any]) -> tuple[Any, CredentialSource]:
        source = self._active_source
        try:
            response = self._client(source).responses.create(**request)
            return response, source
        except Exception as error:  # noqa: BLE001 - normalize SDK/client failures.
            if getattr(error, "status_code", None) == 429:
                raise _RateLimitFailure(_retry_after_seconds(error)) from None
            if not _is_explicit_authentication_error(error):
                raise _RequestFailure from None

        if source is not CredentialSource.PRIMARY or not self.credentials.has_course:
            raise _AuthenticationFailure from None

        # The course credential is constructed and tried only after an explicit
        # primary 401/AuthenticationError.  It is never a generic retry path.
        try:
            response = self._client(CredentialSource.COURSE).responses.create(**request)
        except Exception as error:  # noqa: BLE001 - normalize SDK/client failures.
            if getattr(error, "status_code", None) == 429:
                raise _RateLimitFailure(_retry_after_seconds(error)) from None
            if _is_explicit_authentication_error(error):
                raise _AuthenticationFailure from None
            raise _RequestFailure from None
        self._active_source = CredentialSource.COURSE
        return response, CredentialSource.COURSE

    @staticmethod
    def _function_calls(response: Any) -> list[Any]:
        output = _field(response, "output", []) or []
        return [item for item in output if _field(item, "type") == "function_call"]

    @staticmethod
    def _output_text(response: Any) -> str:
        direct = _field(response, "output_text", None)
        if isinstance(direct, str):
            return direct
        fragments: list[str] = []
        for item in _field(response, "output", []) or []:
            if _field(item, "type") != "message":
                continue
            for content in _field(item, "content", []) or []:
                if _field(content, "type") == "output_text":
                    text = _field(content, "text", "")
                    if isinstance(text, str):
                        fragments.append(text)
        return "".join(fragments)

    @staticmethod
    def _emit_event(event_sink: EventSink | None, event: Mapping[str, Any]) -> None:
        if event_sink is None:
            return
        try:
            # A JSON round trip both enforces a persistable event format and keeps
            # callback mutation from changing parsed tool arguments used below.
            detached = json.loads(
                json.dumps(
                    event,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            )
            event_sink(detached)
        except Exception:  # noqa: BLE001 - callback failures must be sanitized.
            raise EventSinkError("editor event sink failed") from None

    @staticmethod
    def _tool_outputs(
        calls: Sequence[Any],
        handlers: Mapping[str, ToolHandler],
        *,
        response_id: str,
        event_sink: EventSink | None,
        allow_recoverable_rejections: bool = True,
    ) -> list[dict[str, str]]:
        outputs: list[dict[str, str]] = []
        for call in calls:
            name = _field(call, "name")
            call_id = _field(call, "call_id")
            arguments = _field(call, "arguments")
            if not isinstance(name, str) or name not in handlers:
                raise ToolProtocolError("model requested an unknown function tool")
            if not isinstance(call_id, str) or not call_id:
                raise ToolProtocolError("function call is missing its call_id")
            if not isinstance(arguments, str):
                raise ToolProtocolError("function arguments must be JSON text")
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ToolProtocolError("function arguments are invalid JSON") from exc
            if not isinstance(parsed, Mapping):
                raise ToolProtocolError("function arguments must decode to an object")
            OpenAIEditor._emit_event(
                event_sink,
                {
                    "type": "tool_call",
                    "response_id": response_id,
                    "name": name,
                    "call_id": call_id,
                    "arguments": parsed,
                },
            )
            rejection: RecoverableToolRejection | None = None
            try:
                result = handlers[name](parsed)
            except RecoverableToolRejection as exc:
                if not allow_recoverable_rejections:
                    raise ToolExecutionError(f"local function tool {name!r} failed") from None
                rejection = exc
                result = {
                    "error": "recoverable_tool_rejection",
                    "instruction": (
                        "Correct the rejected arguments or resolve the stated tool "
                        "state, then retry."
                    ),
                    "message": str(exc),
                    "state_changed": False,
                }
            except Exception:  # noqa: BLE001 - tool failures must be sanitized.
                raise ToolExecutionError(f"local function tool {name!r} failed") from None
            if isinstance(result, str):
                rendered = result
            else:
                try:
                    rendered = json.dumps(
                        result, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                    )
                except (TypeError, ValueError):
                    raise ToolExecutionError(
                        f"local function tool {name!r} returned non-JSON data"
                    ) from None
            if rejection is not None:
                OpenAIEditor._emit_event(
                    event_sink,
                    {
                        "type": "tool_rejection",
                        "response_id": response_id,
                        "name": name,
                        "call_id": call_id,
                        "error": "recoverable_tool_rejection",
                        "message": str(rejection),
                        "state_changed": False,
                    },
                )
            OpenAIEditor._emit_event(
                event_sink,
                {
                    "type": "tool_result",
                    "response_id": response_id,
                    "name": name,
                    "call_id": call_id,
                    "result": rendered,
                },
            )
            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": rendered,
                }
            )
        return outputs

    def run(
        self,
        initial_input: Any,
        *,
        tools: Sequence[Mapping[str, Any]],
        tool_handlers: Mapping[str, ToolHandler],
        instructions: str | None = None,
        max_output_tokens: int = 8_192,
        max_tool_rounds: int = 50,
        estimated_input_tokens: int | None = None,
        event_sink: EventSink | None = None,
        continuation: EditorContinuation | Mapping[str, Any] | None = None,
        completion_guard: CompletionGuard | None = None,
        max_incomplete_terminals: int = 3,
        finalizer_tool: Mapping[str, Any] | None = None,
        finalizer_handler: ToolHandler | None = None,
    ) -> EditorResult:
        """Execute function calls until the model returns a terminal response.

        ``max_tool_rounds`` is segment-local.  Supplying a continuation therefore
        adds that many possible function-call rounds to the already completed
        trajectory rather than resetting its cumulative evidence.  When a finalizer
        is supplied, exactly one interaction is reserved from that same limit.  At
        completion only that tool is exposed and forced, after which a no-tool
        terminal summary is required.
        """

        normalized_tools = _validate_tools(tools)
        declared_names = {tool["name"] for tool in normalized_tools}
        if not declared_names.issubset(tool_handlers):
            raise ToolProtocolError("every declared function requires a local handler")
        if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool):
            raise OpenAIEditorError("max_output_tokens must be an integer")
        if max_output_tokens <= 0 or max_output_tokens > 128_000:
            raise OpenAIEditorError("max_output_tokens is outside the model limit")
        if not isinstance(max_tool_rounds, int) or max_tool_rounds < 0:
            raise OpenAIEditorError("max_tool_rounds must be non-negative")
        if completion_guard is not None and not callable(completion_guard):
            raise OpenAIEditorError("completion_guard must be callable")
        if (finalizer_tool is None) != (finalizer_handler is None):
            raise OpenAIEditorError("finalizer tool and handler must be supplied together")
        if finalizer_tool is not None:
            if completion_guard is None:
                raise OpenAIEditorError("a finalizer requires a completion guard")
            if max_tool_rounds < 1:
                raise OpenAIEditorError("a finalizer requires one reserved tool interaction")
            normalized_finalizer = _validate_tools((finalizer_tool,))
            finalizer_name = str(normalized_finalizer[0]["name"])
            if finalizer_name in declared_names:
                raise ToolProtocolError("finalizer must be distinct from normal tools")
        else:
            normalized_finalizer = ()
            finalizer_name = None
        if (
            not isinstance(max_incomplete_terminals, int)
            or isinstance(max_incomplete_terminals, bool)
            or max_incomplete_terminals < 0
        ):
            raise OpenAIEditorError("max_incomplete_terminals must be non-negative")
        if estimated_input_tokens is not None and (
            not isinstance(estimated_input_tokens, int)
            or isinstance(estimated_input_tokens, bool)
            or estimated_input_tokens < 0
        ):
            raise InputEstimateError("estimated_input_tokens must be non-negative")

        if continuation is None:
            prior: EditorContinuation | None = None
        elif isinstance(continuation, EditorContinuation):
            prior = continuation
        elif isinstance(continuation, Mapping):
            prior = EditorContinuation.from_mapping(continuation)
        else:
            raise OpenAIEditorError("continuation must be an EditorContinuation or object")

        effective_instructions = instructions
        if self.stable_prompt_prefix is not None:
            effective_instructions = self.stable_prompt_prefix
            if instructions is not None:
                effective_instructions = f"{self.stable_prompt_prefix}\n\n{instructions}"

        request_input = initial_input
        previous_response_id = None if prior is None else prior.previous_response_id
        history_estimate = 0 if prior is None else prior.history_estimate
        total_usage = TokenUsage(0, 0, 0, 0)
        total_cost = Decimal(0)
        request_count = 0
        tool_rounds = 0
        last_source = self._active_source
        root_response_id = None if prior is None else prior.root_response_id
        force_terminal = False
        horizon_exhausted = False
        incomplete_terminals = 0
        finalization_pending = False
        finalization_completed = False
        consecutive_rate_limits = 0
        cumulative_rate_limit_wait = 0.0
        normal_tool_round_limit = max_tool_rounds - (1 if normalized_finalizer else 0)

        def incomplete_message() -> str | None:
            if completion_guard is None:
                return None
            try:
                message = completion_guard()
            except Exception:  # noqa: BLE001 - keep callback failures sanitized.
                raise ToolProtocolError("editor completion guard failed") from None
            if message is not None and (not isinstance(message, str) or not message.strip()):
                raise ToolProtocolError(
                    "editor completion guard must return a non-empty string or None"
                )
            return message

        while True:
            active_tools = (
                normalized_finalizer
                if finalization_pending or finalization_completed
                else normalized_tools
            )
            payload_estimate = estimate_request_input_tokens(
                request_input, active_tools, effective_instructions
            )
            if previous_response_id is None:
                request_estimate = max(payload_estimate, estimated_input_tokens or 0)
            else:
                request_estimate = history_estimate + payload_estimate
            if request_estimate >= self.max_request_input_tokens:
                raise InputEstimateError(
                    "estimated request input must remain below 250k tokens and the "
                    "configured planning guard"
                )

            # Cache writes are the most expensive input category at the specified
            # Standard rates, so reserving the whole estimate as writes is safely
            # conservative.  Actual categories replace it after the response.
            estimated_usage = TokenUsage(
                input_tokens=request_estimate,
                cache_write_tokens=request_estimate,
                output_tokens=max_output_tokens,
            )
            reservation = self.budget.preflight(self.phase, estimated_usage, model=self.model)
            request: dict[str, Any] = {
                "model": self.model,
                "input": request_input,
                "tools": list(active_tools),
                "tool_choice": (
                    "none"
                    if force_terminal
                    else (
                        {"type": "function", "name": finalizer_name}
                        if finalization_pending
                        else "auto"
                    )
                ),
                "parallel_tool_calls": False,
                "reasoning": {"effort": self.reasoning_effort},
                "max_output_tokens": max_output_tokens,
                "service_tier": "default",
                "store": True,
                # If the transport outcome is ambiguous, this key makes an exact
                # replay of this reserved request idempotent at the API boundary.
                "extra_headers": {"Idempotency-Key": reservation.idempotency_key},
            }
            if self.prompt_cache_key is not None:
                request["prompt_cache_key"] = self.prompt_cache_key
            if self.prompt_cache_retention is not None:
                request["prompt_cache_retention"] = self.prompt_cache_retention
            if effective_instructions is not None:
                request["instructions"] = effective_instructions
            if previous_response_id is not None:
                request["previous_response_id"] = previous_response_id

            try:
                response, last_source = self._create_response(request)
            except _AuthenticationFailure:
                self.budget.void(reservation, reason="authentication_failed")
                raise EditorAuthenticationError("OpenAI authentication failed") from None
            except _RateLimitFailure as failure:
                # A provider HTTP 429 is an explicit rejection before inference and
                # therefore has a confirmed non-billable disposition.  Void the
                # reservation before any wait/retry; transport errors and 5xx still
                # retain their reservations below.
                self.budget.void(reservation, reason="rate_limited_nonbillable")
                consecutive_rate_limits += 1
                suggested = failure.retry_after_seconds
                wait = 1.0 if suggested is None else suggested
                wait = min(wait, 60.0)
                remaining_wait = self.rate_limit_max_total_wait_seconds - cumulative_rate_limit_wait
                will_retry = (
                    consecutive_rate_limits <= self.rate_limit_max_retries
                    and wait <= remaining_wait
                )
                self._emit_event(
                    event_sink,
                    {
                        "type": "rate_limit_wait",
                        "attempt": consecutive_rate_limits,
                        "retry_after_seconds": suggested,
                        "bounded_wait_seconds": wait if will_retry else 0.0,
                        "will_retry": will_retry,
                        "reservation_voided": True,
                    },
                )
                if not will_retry:
                    raise OpenAIRateLimitError(
                        "OpenAI rate limit persisted beyond the bounded retry policy"
                    ) from None
                self._sleep(wait)
                cumulative_rate_limit_wait += wait
                continue
            except _RequestFailure:
                # Billing is ambiguous for transport/service failures.  Keeping the
                # reservation active prevents unsafe additional spend.
                raise OpenAIRequestError("OpenAI request failed; reservation retained") from None

            consecutive_rate_limits = 0

            usage = TokenUsage.from_api(_field(response, "usage", None))
            response_id_value = _field(response, "id", None)
            response_id = (
                response_id_value
                if isinstance(response_id_value, str)
                and _SAFE_RESPONSE_ID.fullmatch(response_id_value)
                else None
            )
            charge = self.budget.postcharge(reservation, usage, response_id=response_id)
            request_count += 1
            total_usage = total_usage + usage
            total_cost += charge.actual_usd

            if response_id is None:
                raise OpenAIRequestError("OpenAI response did not include an id")
            if root_response_id is None:
                root_response_id = response_id
            calls = self._function_calls(response)
            if len(calls) > 1:
                raise ToolProtocolError(
                    "model emitted multiple function calls despite serial tool mode"
                )
            if force_terminal and calls:
                raise ToolProtocolError(
                    "model emitted a function call during forced horizon finalization"
                )
            output_text = self._output_text(response) if not calls else ""
            response_event: dict[str, Any] = {
                "type": "response_usage",
                "response_id": response_id,
                "request_index": request_count,
                "model": self.model,
                "credential_source": last_source.value,
                "usage": usage.as_dict(),
                "cost_usd": str(charge.actual_usd),
            }
            if not calls:
                response_event["final_text"] = output_text
            self._emit_event(event_sink, response_event)
            if not calls:
                if finalization_pending:
                    raise ToolProtocolError("model omitted the mandatory finalization tool")
                remaining_message = incomplete_message()
                if remaining_message is not None:
                    if horizon_exhausted:
                        raise ToolRoundLimitError(
                            "tool-interaction cap reached before the required probe horizon"
                        )
                    incomplete_terminals += 1
                    self._emit_event(
                        event_sink,
                        {
                            "type": "terminal_response_rejected_before_completion",
                            "response_id": response_id,
                            "attempt": incomplete_terminals,
                        },
                    )
                    if incomplete_terminals > max_incomplete_terminals:
                        raise ToolProtocolError(
                            "model repeatedly terminated before the required probe horizon"
                        )
                    request_input = remaining_message
                    previous_response_id = response_id
                    history_estimate = _authoritative_history_estimate(usage)
                    continue
                if normalized_finalizer and not finalization_completed:
                    raise ToolProtocolError("completion was reached without mandatory finalization")
                next_history_estimate = _authoritative_history_estimate(usage)
                cumulative_usage = total_usage
                cumulative_cost = total_cost
                cumulative_requests = request_count
                cumulative_tool_rounds = tool_rounds
                if prior is not None:
                    cumulative_usage = prior.cumulative_usage + total_usage
                    cumulative_cost = prior.cumulative_cost_usd + total_cost
                    cumulative_requests += prior.cumulative_requests
                    cumulative_tool_rounds += prior.cumulative_tool_rounds
                return EditorResult(
                    output_text=output_text,
                    response_id=response_id,
                    usage=total_usage,
                    cost_usd=total_cost,
                    credential_source=last_source,
                    requests=request_count,
                    tool_rounds=tool_rounds,
                    continuation=EditorContinuation(
                        previous_response_id=response_id,
                        root_response_id=root_response_id,
                        history_estimate=next_history_estimate,
                        cumulative_usage=cumulative_usage,
                        cumulative_cost_usd=cumulative_cost,
                        cumulative_requests=cumulative_requests,
                        cumulative_tool_rounds=cumulative_tool_rounds,
                    ),
                )
            if finalization_pending:
                call = calls[0]
                if _field(call, "name") != finalizer_name:
                    raise ToolProtocolError("model requested a non-finalizer after completion")
                if tool_rounds >= max_tool_rounds:
                    raise ToolRoundLimitError("reserved finalization interaction was not available")
                if finalizer_handler is None or finalizer_name is None:
                    raise OpenAIEditorError("finalizer state is inconsistent")
                request_input = self._tool_outputs(
                    calls,
                    {finalizer_name: finalizer_handler},
                    response_id=response_id,
                    event_sink=event_sink,
                    allow_recoverable_rejections=False,
                )
                previous_response_id = response_id
                history_estimate = _authoritative_history_estimate(usage)
                tool_rounds += 1
                finalization_pending = False
                finalization_completed = True
                force_terminal = True
                continue
            if tool_rounds >= normal_tool_round_limit:
                horizon_outputs: list[dict[str, str]] = []
                for call in calls:
                    call_id = _field(call, "call_id")
                    name = _field(call, "name")
                    if not isinstance(call_id, str) or not call_id:
                        raise ToolProtocolError("function call is missing its call_id")
                    self._emit_event(
                        event_sink,
                        {
                            "type": "tool_call_rejected_at_horizon",
                            "response_id": response_id,
                            "name": name if isinstance(name, str) else "<invalid>",
                            "call_id": call_id,
                        },
                    )
                    horizon_outputs.append(
                        {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": (
                                '{"error":"editor_horizon_reached",'
                                '"instruction":"Do not call more tools; summarize and stop."}'
                            ),
                        }
                    )
                request_input = horizon_outputs
                previous_response_id = response_id
                history_estimate = _authoritative_history_estimate(usage)
                force_terminal = True
                horizon_exhausted = True
                continue

            request_input = self._tool_outputs(
                calls,
                tool_handlers,
                response_id=response_id,
                event_sink=event_sink,
            )
            previous_response_id = response_id
            # Replace the pre-request upper bound with authoritative service usage.
            # The following iteration adds its new local payload conservatively.
            history_estimate = _authoritative_history_estimate(usage)
            tool_rounds += 1
            if incomplete_message() is None and completion_guard is not None:
                if normalized_finalizer:
                    finalization_pending = True
                    self._emit_event(
                        event_sink,
                        {
                            "type": "finalization_required",
                            "after_response_id": response_id,
                            "tool_round": tool_rounds,
                            "finalizer": finalizer_name,
                        },
                    )
                else:
                    force_terminal = True


__all__ = [
    "EditorAuthenticationError",
    "EditorContinuation",
    "EditorResult",
    "CompletionGuard",
    "EventSinkError",
    "InputEstimateError",
    "OpenAIEditor",
    "OpenAIEditorError",
    "OpenAIRequestError",
    "OpenAIRateLimitError",
    "ToolExecutionError",
    "ToolProtocolError",
    "ToolRoundLimitError",
    "estimate_request_input_tokens",
]
