"""Tool-free Codex CLI turn driver for the p10c model-substitution run.

The CLI is used only as the editor conversation transport.  It receives no
ordinary Codex tools; Python and forward actions are fenced text parsed and
executed by the experiment harness.  API keys enter only the subprocess
environment through :class:`~wsp_quant.secrets.OpenAICredentials` and are never
returned, logged, or persisted by this module.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import signal
import stat
import subprocess
import tempfile
import threading
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import urlsplit

from wsp_quant.budget import (
    GPT6_ASTRA_MODEL,
    MAX_ESTIMATED_INPUT_TOKENS,
    BudgetManager,
    BudgetPhase,
    TokenUsage,
    UsageError,
    calculate_cost,
)
from wsp_quant.secrets import CredentialSource, OpenAICredentials

from .reference_spec import (
    EDITOR_CREDENTIAL_SOURCE,
    EDITOR_MODEL,
    EDITOR_REASONING_EFFORT,
    intervention_for_turn,
)

MAX_PYTHON_EXECUTIONS: Final[int] = 300
REQUIRED_SUCCESSFUL_PASSES: Final[int] = 10
HANDOFF_AFTER_TURNS: Final[int] = 40
PINNED_CODEX_CLI_VERSION: Final[str] = "0.153.4"
# The pinned CLI's reserved ``openai`` provider hard-codes transport retries.
# This isolated provider uses the same official endpoint, env-key authentication,
# Responses wire API, and model catalog while making both retry counts zero.
EDITOR_PROVIDER: Final[str] = "openai_no_retry"
EDITOR_PROVIDER_NAME: Final[str] = "Official OpenAI Responses (no retries)"
EDITOR_PROVIDER_BASE_URL: Final[str] = "https://api.openai.com/v1"
EDITOR_SERVICE_TIER: Final[str] = "default"
# The API model's ordinary context window is 272k.  Never opt into its larger
# extended window for this experiment, and compact before the 250k request
# guard if a handoff invariant is ever violated.
CLI_CONTEXT_WINDOW: Final[int] = 272_000
CLI_AUTO_COMPACT_LIMIT: Final[int] = 249_000
REQUEST_INPUT_GUARD: Final[int] = MAX_ESTIMATED_INPUT_TOKENS
# Codex 0.153.4 does not put ``max_output_tokens`` on ordinary turn requests,
# but the pinned gpt-6-astra model has an exact 128k server output maximum.
# Input, reasoning, and visible output still share the ordinary 272k context;
# ``estimate_next_usage`` maximizes cost inside both constraints rather than
# summing impossible independent maxima.
RESPONSE_OUTPUT_RESERVATION: Final[int] = 128_000
SMOKE_OUTPUT_RESERVATION: Final[int] = RESPONSE_OUTPUT_RESERVATION
CLI_TIMEOUT_SECONDS: Final[int] = 1_800
PROCESS_GROUP_TERM_GRACE_SECONDS: Final[float] = 5.0
MAX_PROXY_URL_BYTES: Final[int] = 2_048
MAX_NO_PROXY_BYTES: Final[int] = 4_096
_PROXY_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("HTTP_PROXY", "http_proxy"),
    ("HTTPS_PROXY", "https_proxy"),
    ("ALL_PROXY", "all_proxy"),
    ("NO_PROXY", "no_proxy"),
)
_PROXY_URL_NAMES: Final[frozenset[str]] = frozenset(
    name for pair in _PROXY_PAIRS[:3] for name in pair
)
_BLOCK_RE = re.compile(r"```(?P<kind>python|forward)\n(?P<body>.*?)\n```", re.DOTALL)
_ANY_FENCE_RE = re.compile(r"```", re.DOTALL)
_SAFE_THREAD_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")
_SAFE_RESPONSE_ID = re.compile(r"^resp_[A-Za-z0-9_-]{1,190}$")
_SAFE_TURN_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,200}$")
_FORBIDDEN_EDITOR_TEXT = (
    "lm_understand-logs-main",
    "/runs/qwen25-05b-q8-wsp-math-astra-20261129-v1",
    "/runs/qwen25-05b-wsp10",
    "exp8_math/runs/p10c",
    "REFERENCE_TOOL_CALLS_SHA256",
)
_DISABLED_FEATURES: Final[tuple[str, ...]] = (
    "apps",
    "auth_elicitation",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "code_mode",
    "code_mode_host",
    "code_mode_only",
    "computer_use",
    "default_mode_request_user_input",
    "goals",
    "hooks",
    "image_generation",
    "multi_agent",
    "multi_agent_v2",
    "plugin_sharing",
    "plugins",
    "remote_plugin",
    "request_permissions_tool",
    "shell_tool",
    "shell_snapshot",
    "shell_snapshot_v2",
    "skill_mcp_dependency_install",
    "skill_search",
    "sleep_tool",
    "standalone_web_search",
    "tool_call_mcp_elicitation",
    "tool_suggest",
    "unbounded_connection_retries",
    "unified_exec",
    "view_image",
    "workspace_dependencies",
)


class CodexDriverError(RuntimeError):
    """A turn, CLI audit, or trajectory invariant failed closed."""


class EditorProtocolError(CodexDriverError):
    """The editor response did not follow the p10c fenced-block protocol."""


class CodexUsageError(CodexDriverError):
    """Exact per-request CLI usage could not be recovered."""


class CodexCredentialExposure(CodexDriverError):
    """A subprocess artifact contained a raw credential or proxy value."""


@dataclass(frozen=True, slots=True)
class EditorAction:
    kind: Literal["python", "forward", "final"]
    body: str
    explanation: str = ""


@dataclass(frozen=True, slots=True)
class CodexTurnResult:
    turn: int
    thread_id: str
    answer: str
    events: tuple[Mapping[str, Any], ...]
    usage: TokenUsage
    cost_usd: str
    wall_seconds: float
    turn_directory: Path
    response_id: str
    rollout_path: Path


@dataclass(frozen=True, slots=True)
class CatalogEvidence:
    cli_version: str
    model: str
    supported_in_api: bool
    reasoning_efforts: tuple[str, ...]
    context_window: int
    catalog_sha256: str


@dataclass(frozen=True, slots=True)
class MeteredResponse:
    usage: TokenUsage
    response_id: str
    thread_id: str
    turn_id: str
    rollout_path: Path


@dataclass(frozen=True, slots=True)
class RolloutAudit:
    metered: MeteredResponse
    cli_version: str
    model_provider: str
    model: str
    reasoning_effort: str
    service_tier: str
    service_tier_evidence: str
    dynamic_tool_count: int


@dataclass(frozen=True, slots=True)
class AuditedCliEvents:
    thread_id: str
    answer: str
    fail_closed_diagnostic_count: int


@dataclass(frozen=True, slots=True)
class RequestShapeEvidence:
    """Unpaid observation of the request built by the pinned CLI."""

    cli_version: str
    model: str
    reasoning_effort: str
    service_tier: str
    service_tier_wire_value: str | None
    service_tier_evidence: str
    model_visible_tool_count: int
    tool_choice: str
    max_output_tokens_wire_value: int | None
    request_max_retries: int
    stream_max_retries: int
    supports_websockets: bool
    websocket_attempt_count: int
    http_post_count: int
    request_path: str
    request_sha256: str
    configuration_sha256: str


@dataclass(frozen=True, slots=True)
class UsageMarker:
    sizes: Mapping[Path, int]


def _sentence_count(text: str) -> int:
    # An approximate enforcement of the reference's "about 3 to 8 sentences".
    return len(re.findall(r"(?:[.!?](?:\s|$))", text.strip()))


def parse_editor_action(
    answer: str,
    *,
    turn: int,
    successful_passes: int,
    enforce_explanation: bool = True,
) -> EditorAction:
    if not isinstance(answer, str) or not answer.strip():
        raise EditorProtocolError("editor answer is empty")
    blocks = list(_BLOCK_RE.finditer(answer))
    if successful_passes == REQUIRED_SUCCESSFUL_PASSES:
        if blocks or _ANY_FENCE_RE.search(answer):
            raise EditorProtocolError("no code or forward block is allowed after pass ten")
        return EditorAction(kind="final", body=answer.strip())
    if len(blocks) != 1 or len(_ANY_FENCE_RE.findall(answer)) != 2:
        raise EditorProtocolError("editor must return exactly one python or forward block")
    block = blocks[0]
    before = answer[: block.start()].strip()
    after = answer[block.end() :].strip()
    if after:
        raise EditorProtocolError("text after the action block is not permitted")
    if turn < 52 and before:
        raise EditorProtocolError("prose before the action block is not permitted before turn 52")
    if turn >= 52:
        count = _sentence_count(before)
        if (enforce_explanation and not before) or (before and not 3 <= count <= 8):
            raise EditorProtocolError(
                "turns 52 onward require about 3 to 8 explanatory sentences before the block"
            )
    body = block.group("body").strip()
    if not body:
        raise EditorProtocolError("action block is empty")
    return EditorAction(kind=block.group("kind"), body=body, explanation=before)


def compose_turn_prompt(*, turn: int, last_result: str | None, initial_task: str) -> str:
    if turn <= 0:
        raise ValueError("turn must be positive")
    pieces: list[str] = []
    if turn == 1:
        pieces.append(initial_task.rstrip())
    elif last_result is not None:
        pieces.append(last_result.rstrip())
    intervention = intervention_for_turn(turn)
    if intervention is not None:
        pieces.append(intervention)
    prompt = "\n\n".join(piece for piece in pieces if piece).rstrip() + "\n"
    assert_editor_input_is_leakage_free(prompt)
    return prompt


def build_handoff_prompt(
    *,
    initial_task: str,
    edited_names: Sequence[str],
    work_files: Sequence[str],
    notebook_tail: str,
    variable_names: Sequence[str],
    last_result: str,
    successful_passes: int,
    python_executions: int,
) -> str:
    if not 0 <= successful_passes < REQUIRED_SUCCESSFUL_PASSES:
        raise CodexDriverError("handoff pass count is invalid")
    if not 0 <= python_executions <= MAX_PYTHON_EXECUTIONS:
        raise CodexDriverError("handoff Python count is invalid")
    payload = {
        "successful_forward_passes": successful_passes,
        "python_executions": python_executions,
        "edited_tensor_names": sorted(set(edited_names)),
        "work_files": sorted(set(work_files)),
        "persistent_variable_names": sorted(set(variable_names)),
    }
    prompt = (
        initial_task.rstrip()
        + "\n\nFRESH HANDOFF. Continue the same new trajectory. This handoff contains only "
        "state produced by this trajectory; it is not a reference-run transcript.\n"
        + json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True)
        + "\n\nLAST 8,000 CHARACTERS OF THIS TRAJECTORY'S NOTEBOOK:\n"
        + notebook_tail[-8000:]
        + "\n\nPRECEDING HARNESS RESULT:\n"
        + last_result.rstrip()
        + "\n"
    )
    assert_editor_input_is_leakage_free(prompt)
    return prompt


def assert_editor_input_is_leakage_free(text: str) -> None:
    found = [needle for needle in _FORBIDDEN_EDITOR_TEXT if needle in text]
    if found:
        raise CodexDriverError("editor input contains a forbidden historical reference")


def validate_bundled_catalog(raw: str, *, cli_version: str) -> CatalogEvidence:
    """Validate the exact bundled catalog entry used by the paid driver.

    A substring match is not sufficient: it can accept a similarly named model,
    a duplicate entry, or a catalog entry that is not API-enabled.  This parser
    deliberately checks the structured entry and pins the client version whose
    rollout schema is audited below.
    """

    if cli_version != PINNED_CODEX_CLI_VERSION:
        raise CodexDriverError(f"Codex CLI version must be exactly {PINNED_CODEX_CLI_VERSION}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise CodexDriverError("Codex bundled model catalog is not valid JSON") from exc
    if not isinstance(value, Mapping) or not isinstance(value.get("models"), list):
        raise CodexDriverError("Codex bundled model catalog has an unexpected schema")
    matches = [
        item
        for item in value["models"]
        if isinstance(item, Mapping) and item.get("slug") == EDITOR_MODEL
    ]
    if len(matches) != 1:
        raise CodexDriverError("bundled catalog must contain exactly one gpt-6-astra entry")
    model = matches[0]
    if model.get("supported_in_api") is not True:
        raise CodexDriverError("bundled gpt-6-astra is not API-enabled")
    levels = model.get("supported_reasoning_levels")
    if not isinstance(levels, list):
        raise CodexDriverError("bundled gpt-6-astra reasoning levels are absent")
    efforts: list[str] = []
    for level in levels:
        if not isinstance(level, Mapping) or not isinstance(level.get("effort"), str):
            raise CodexDriverError("bundled gpt-6-astra reasoning levels are malformed")
        efforts.append(str(level["effort"]))
    if len(set(efforts)) != len(efforts) or EDITOR_REASONING_EFFORT not in efforts:
        raise CodexDriverError("bundled gpt-6-astra does not uniquely support max effort")
    context_window = model.get("context_window")
    if context_window != CLI_CONTEXT_WINDOW:
        raise CodexDriverError("bundled gpt-6-astra ordinary context window changed")
    return CatalogEvidence(
        cli_version=cli_version,
        model=EDITOR_MODEL,
        supported_in_api=True,
        reasoning_efforts=tuple(efforts),
        context_window=context_window,
        catalog_sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    )


def _parse_cli_version(stdout: str) -> str:
    match = re.fullmatch(r"codex-cli ([0-9]+\.[0-9]+\.[0-9]+)\s*", stdout)
    if match is None:
        raise CodexDriverError("Codex CLI emitted an unexpected version string")
    return match.group(1)


def inspect_local_codex_catalog(*, cwd: Path) -> CatalogEvidence:
    """Perform the deterministic, unpaid CLI/catalog gate."""

    environment = _minimal_environment(raw_key=None, codex_home=None, home=cwd)
    version = subprocess.run(
        ("codex", "--version"),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=environment,
        timeout=30,
        check=False,
    )
    if version.returncode != 0 or version.stderr.strip():
        raise CodexDriverError("could not verify the pinned Codex CLI version")
    parsed_version = _parse_cli_version(version.stdout)
    catalog = subprocess.run(
        ("codex", "debug", "models", "--bundled"),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=environment,
        timeout=30,
        check=False,
    )
    if catalog.returncode != 0 or catalog.stderr.strip():
        raise CodexDriverError("could not read the bundled Codex model catalog")
    return validate_bundled_catalog(catalog.stdout, cli_version=parsed_version)


def build_codex_command(
    *,
    instructions_path: Path,
    answer_path: Path,
    thread_id: str | None,
    output_token_ceiling: int = RESPONSE_OUTPUT_RESERVATION,
) -> tuple[str, ...]:
    del answer_path  # The answer is extracted from buffered JSON after secret scanning.
    if thread_id is not None and _SAFE_THREAD_ID.fullmatch(thread_id) is None:
        raise CodexDriverError("unsafe Codex thread id")
    if not 1 <= output_token_ceiling <= RESPONSE_OUTPUT_RESERVATION:
        raise CodexDriverError("invalid editor output-token ceiling")
    rollout_units = output_token_ceiling * 10
    reminders = [rollout_units // 2, rollout_units // 4, max(1, rollout_units // 16)]
    command: list[str] = ["codex", "exec"]
    if thread_id is not None:
        # ``--sandbox`` belongs to ``codex exec`` rather than its ``resume``
        # subcommand in the pinned CLI. Keep fresh-thread argv unchanged while
        # placing this exec-level option before ``resume`` for resumed turns.
        command.extend(("--sandbox", "read-only", "resume"))
    command.extend(
        [
            "--strict-config",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "--ignore-rules",
            "--json",
            *(["--sandbox", "read-only"] if thread_id is None else []),
            "-m",
            EDITOR_MODEL,
            "-c",
            f'model_provider="{EDITOR_PROVIDER}"',
            "-c",
            f'model_providers.{EDITOR_PROVIDER}.name="{EDITOR_PROVIDER_NAME}"',
            "-c",
            f'model_providers.{EDITOR_PROVIDER}.base_url="{EDITOR_PROVIDER_BASE_URL}"',
            "-c",
            f'model_providers.{EDITOR_PROVIDER}.env_key="OPENAI_API_KEY"',
            "-c",
            f'model_providers.{EDITOR_PROVIDER}.wire_api="responses"',
            "-c",
            f"model_providers.{EDITOR_PROVIDER}.request_max_retries=0",
            "-c",
            f"model_providers.{EDITOR_PROVIDER}.stream_max_retries=0",
            "-c",
            f"model_providers.{EDITOR_PROVIDER}.supports_websockets=false",
            "-c",
            f"model_providers.{EDITOR_PROVIDER}.requires_openai_auth=false",
            "-c",
            f'model_reasoning_effort="{EDITOR_REASONING_EFFORT}"',
            "-c",
            'model_reasoning_summary="none"',
            "-c",
            f'service_tier="{EDITOR_SERVICE_TIER}"',
            "-c",
            f"model_context_window={CLI_CONTEXT_WINDOW}",
            "-c",
            f"model_auto_compact_token_limit={CLI_AUTO_COMPACT_LIMIT}",
            "-c",
            f'model_instructions_file="{instructions_path}"',
            "-c",
            'web_search="disabled"',
            "-c",
            "project_doc_max_bytes=0",
            "-c",
            'shell_environment_policy.inherit="none"',
            "-c",
            "tools.experimental_request_user_input.enabled=false",
            "-c",
            "tools.update_plan.enabled=false",
            "-c",
            "orchestrator.skills.enabled=false",
            "-c",
            "skills.include_instructions=false",
            "-c",
            "include_apps_instructions=false",
            "-c",
            "include_collaboration_mode_instructions=false",
            "-c",
            "check_for_update_on_startup=false",
            "-c",
            "suppress_unstable_features_warning=true",
            "-c",
            "features.skip_host_skill_discovery=true",
            "-c",
            "features.rollout_budget.enabled=true",
            "-c",
            f"features.rollout_budget.limit_tokens={rollout_units}",
            "-c",
            "features.rollout_budget.prefill_token_weight=0.0",
            "-c",
            "features.rollout_budget.sampling_token_weight=10.0",
            "-c",
            "features.rollout_budget.reminder_at_remaining_tokens="
            + json.dumps(reminders, separators=(",", ":")),
        ]
    )
    for feature in _DISABLED_FEATURES:
        command.extend(("--disable", feature))
    if thread_id is not None:
        command.append(thread_id)
    command.append("-")
    return tuple(command)


def _json_events(stdout: str) -> tuple[Mapping[str, Any], ...]:
    events: list[Mapping[str, Any]] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CodexDriverError("Codex CLI emitted non-JSON output") from exc
        if not isinstance(value, Mapping):
            raise CodexDriverError("Codex CLI event is not an object")
        events.append(dict(value))
    if not events:
        raise CodexDriverError("Codex CLI emitted no events")
    return tuple(events)


def _audit_cli_events(events: Sequence[Mapping[str, Any]]) -> AuditedCliEvents:
    thread_ids = {
        value
        for event in events
        if event.get("type") == "thread.started"
        and isinstance((value := event.get("thread_id")), str)
    }
    if len(thread_ids) != 1:
        raise CodexDriverError("Codex turn has no unique thread id")
    agent_messages = 0
    answer: str | None = None
    completed = False
    fail_closed_diagnostics = 0
    for event in events:
        event_type = event.get("type")
        if event_type in {"error", "model_reroute", "model.rerouted"}:
            raise CodexDriverError("Codex emitted an error or model-reroute event")
        if event_type in {"item.started", "item.completed"}:
            item = event.get("item")
            item_type = item.get("type") if isinstance(item, Mapping) else None
            message = item.get("message") if isinstance(item, Mapping) else None
            if (
                event_type == "item.completed"
                and item_type == "error"
                and isinstance(message, str)
                and message.startswith(
                    "Code Mode is unavailable because code-mode host is disabled."
                )
            ):
                fail_closed_diagnostics += 1
                continue
            if item_type != "agent_message":
                raise CodexDriverError("Codex exposed or used an ordinary tool")
            if event_type == "item.completed":
                agent_messages += 1
                text = item.get("text") if isinstance(item, Mapping) else None
                if not isinstance(text, str) or not text:
                    raise CodexDriverError("Codex agent message is absent")
                answer = text
        elif event_type == "turn.completed":
            if completed:
                raise CodexDriverError("Codex emitted more than one turn completion")
            completed = True
    if not completed or agent_messages != 1:
        raise CodexDriverError("Codex turn did not complete with one agent message")
    assert answer is not None
    if fail_closed_diagnostics > 1:
        raise CodexDriverError("Codex emitted duplicate fail-closed tool diagnostics")
    return AuditedCliEvents(
        thread_id=next(iter(thread_ids)),
        answer=answer,
        fail_closed_diagnostic_count=fail_closed_diagnostics,
    )


def audit_tool_free_events(events: Sequence[Mapping[str, Any]]) -> str:
    """Compatibility wrapper returning the uniquely audited thread id."""

    return _audit_cli_events(events).thread_id


def capture_usage_marker(codex_home: Path) -> UsageMarker:
    sizes: dict[Path, int] = {}
    if codex_home.exists():
        for path in codex_home.rglob("*.jsonl"):
            try:
                if path.is_file() and not path.is_symlink():
                    sizes[path] = path.stat().st_size
            except OSError:
                continue
    return UsageMarker(sizes=sizes)


def _usage_mapping(value: Any) -> TokenUsage:
    if not isinstance(value, Mapping):
        raise CodexUsageError("Codex rollout usage is absent")
    return TokenUsage(
        input_tokens=value.get("input_tokens"),
        cached_input_tokens=value.get("cached_input_tokens", 0) or 0,
        cache_write_tokens=value.get("cache_write_input_tokens", 0) or 0,
        output_tokens=value.get("output_tokens"),
    )


def _new_rollout_records(
    codex_home: Path, marker: UsageMarker
) -> tuple[tuple[Path, Mapping[str, Any]], ...]:
    records: list[tuple[Path, Mapping[str, Any]]] = []
    for path in sorted(codex_home.rglob("*.jsonl")):
        if not path.is_file() or path.is_symlink():
            continue
        start = marker.sizes.get(path, 0)
        current_size = path.stat().st_size
        if current_size < start:
            raise CodexUsageError("Codex rollout log was truncated during a request")
        with path.open("rb") as handle:
            handle.seek(start)
            for raw in handle:
                try:
                    event = json.loads(raw)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise CodexUsageError("Codex rollout log is malformed") from exc
                if not isinstance(event, Mapping):
                    raise CodexUsageError("Codex rollout record is not an object")
                records.append((path, dict(event)))
    return tuple(records)


def read_exact_new_response(codex_home: Path, marker: UsageMarker) -> MeteredResponse:
    """Read exactly one durable Responses completion from newly appended records.

    Token-count notifications are advisory and can repeat.  The pinned client
    writes one ``token_usage_record`` per provider response, carrying the real
    ``resp_...`` id and request-local usage.  Repeated equal usage values are not
    deduplicated: two response ids are two billable calls.
    """

    found: list[MeteredResponse] = []
    for path, event in _new_rollout_records(codex_home, marker):
        if event.get("type") != "token_usage_record":
            continue
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            raise CodexUsageError("Codex token usage record is malformed")
        response_id = payload.get("response_id")
        thread_id = payload.get("thread_id")
        turn_id = payload.get("turn_id")
        if not isinstance(response_id, str) or _SAFE_RESPONSE_ID.fullmatch(response_id) is None:
            raise CodexUsageError("Codex response id is absent or unsafe")
        if not isinstance(thread_id, str) or _SAFE_THREAD_ID.fullmatch(thread_id) is None:
            raise CodexUsageError("Codex usage thread id is absent or unsafe")
        if not isinstance(turn_id, str) or _SAFE_TURN_ID.fullmatch(turn_id) is None:
            raise CodexUsageError("Codex usage turn id is absent or unsafe")
        found.append(
            MeteredResponse(
                usage=_usage_mapping(payload.get("usage")),
                response_id=response_id,
                thread_id=thread_id,
                turn_id=turn_id,
                rollout_path=path,
            )
        )
    if len(found) != 1:
        raise CodexUsageError(
            f"expected exactly one metered provider response, observed {len(found)}"
        )
    return found[0]


def read_exact_new_usage(codex_home: Path, marker: UsageMarker) -> TokenUsage:
    """Compatibility wrapper for callers that need only request-local usage."""

    return read_exact_new_response(codex_home, marker).usage


def _all_records(path: Path) -> tuple[Mapping[str, Any], ...]:
    records: list[Mapping[str, Any]] = []
    with path.open("rb") as handle:
        for raw in handle:
            try:
                value = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CodexDriverError("Codex rollout log is malformed") from exc
            if not isinstance(value, Mapping):
                raise CodexDriverError("Codex rollout record is not an object")
            records.append(dict(value))
    return tuple(records)


def audit_new_rollout(
    codex_home: Path,
    marker: UsageMarker,
    *,
    metered: MeteredResponse,
    expected_thread_id: str | None,
) -> RolloutAudit:
    new_records = _new_rollout_records(codex_home, marker)
    for _, record in new_records:
        payload = record.get("payload")
        if record.get("type") in {"model_reroute", "model.rerouted"} or (
            record.get("type") == "event_msg"
            and isinstance(payload, Mapping)
            and payload.get("type") in {"model_reroute", "model.rerouted"}
        ):
            raise CodexDriverError("Codex rerouted the required editor model")

    all_records = _all_records(metered.rollout_path)
    session_meta = [r.get("payload") for r in all_records if r.get("type") == "session_meta"]
    if not session_meta or any(not isinstance(item, Mapping) for item in session_meta):
        raise CodexDriverError("Codex rollout has no valid session metadata")
    for item in session_meta:
        assert isinstance(item, Mapping)
        if item.get("model_provider") != EDITOR_PROVIDER:
            raise CodexDriverError("Codex rollout used the wrong model provider")
        if item.get("cli_version") != PINNED_CODEX_CLI_VERSION:
            raise CodexDriverError("Codex rollout used an unpinned CLI version")
        session_thread = item.get("id")
        if session_thread is not None and session_thread != metered.thread_id:
            raise CodexDriverError("Codex session metadata thread does not match usage")
        dynamic_tools = item.get("dynamic_tools", [])
        if dynamic_tools != []:
            raise CodexDriverError("Codex exposed dynamic tools to the editor")

    contexts = []
    for _, record in new_records:
        if record.get("type") != "turn_context":
            continue
        payload = record.get("payload")
        if isinstance(payload, Mapping) and payload.get("turn_id") == metered.turn_id:
            contexts.append(payload)
    if len(contexts) != 1:
        raise CodexDriverError("Codex rollout lacks one matching turn context")
    context = contexts[0]
    if context.get("model") != EDITOR_MODEL:
        raise CodexDriverError("Codex rollout used the wrong editor model")
    if context.get("effort") != EDITOR_REASONING_EFFORT:
        raise CodexDriverError("Codex rollout used the wrong reasoning effort")
    sandbox_policy = context.get("sandbox_policy")
    if not isinstance(sandbox_policy, Mapping) or sandbox_policy.get("type") != "read-only":
        raise CodexDriverError("Codex rollout did not use the read-only sandbox")
    if expected_thread_id is not None and metered.thread_id != expected_thread_id:
        raise CodexDriverError("Codex resumed a different thread")

    # Exec JSON in CLI 0.153.4 does not persist SessionConfiguredEvent in the
    # rollout.  If that event appears, audit it.  Otherwise the explicit strict
    # config is the available service-tier evidence and is called out as such in
    # the receipt instead of being mislabeled as provider-returned metadata.
    configured_tiers: list[str] = []
    for _, record in new_records:
        payload = record.get("payload")
        if record.get("type") == "event_msg" and isinstance(payload, Mapping):
            if payload.get("type") == "session_configured":
                tier = payload.get("service_tier")
                if isinstance(tier, str):
                    configured_tiers.append(tier)
    if configured_tiers:
        if set(configured_tiers) != {EDITOR_SERVICE_TIER}:
            raise CodexDriverError("Codex configured an unexpected service tier")
        service_evidence = "rollout_session_configured"
    else:
        service_evidence = "strict_cli_config_not_persisted_by_cli_0.153.4"

    return RolloutAudit(
        metered=metered,
        cli_version=PINNED_CODEX_CLI_VERSION,
        model_provider=EDITOR_PROVIDER,
        model=EDITOR_MODEL,
        reasoning_effort=EDITOR_REASONING_EFFORT,
        service_tier=EDITOR_SERVICE_TIER,
        service_tier_evidence=service_evidence,
        dynamic_tool_count=0,
    )


def estimate_next_usage(
    *,
    prompt: str,
    instructions: str,
    previous_request_input_tokens: int = 0,
    previous_request_output_tokens: int = 0,
    output_token_ceiling: int = RESPONSE_OUTPUT_RESERVATION,
) -> TokenUsage:
    if previous_request_input_tokens < 0:
        raise ValueError("previous request input tokens cannot be negative")
    if previous_request_output_tokens < 0:
        raise ValueError("previous request output tokens cannot be negative")
    # One UTF-8 byte per token is deliberately conservative.  A resumed request
    # carries both the preceding request input and its newly appended assistant
    # output.  Counting both prevents a long answer from disappearing from the
    # pre-request context guard.
    input_estimate = (
        previous_request_input_tokens
        + previous_request_output_tokens
        + len(prompt.encode("utf-8"))
        + len(instructions.encode("utf-8"))
        + 8_192
    )
    if input_estimate >= REQUEST_INPUT_GUARD:
        raise CodexUsageError("next editor request cannot be shown below the 250k guard")
    if not 1 <= output_token_ceiling <= RESPONSE_OUTPUT_RESERVATION:
        raise ValueError("invalid output-token ceiling")
    # Reserve the greatest charge possible under the *joint* ordinary context
    # bound. Reasoning tokens are billed output tokens and count inside this
    # bound. GPT-6 Astra output ($50/M) is dearer than even cache-write input
    # ($12.50/M), so the maximizing allocation uses all allowed output first,
    # then fills any remaining context with the priciest input category. Do not
    # add independent maxima: 249,999 input + 272,000 output is mechanically
    # impossible with the explicitly selected non-extended 272k context.
    worst_output = min(output_token_ceiling, CLI_CONTEXT_WINDOW)
    worst_input = min(
        REQUEST_INPUT_GUARD - 1,
        CLI_CONTEXT_WINDOW - worst_output,
    )
    return TokenUsage(
        input_tokens=worst_input,
        cache_write_tokens=worst_input,
        output_tokens=worst_output,
    )


def _has_control_character(value: str) -> bool:
    return any(unicodedata.category(character).startswith("C") for character in value)


def _valid_proxy_hostname(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        if hostname and all(character.isdigit() or character == "." for character in hostname):
            return False
        try:
            encoded = hostname.encode("ascii")
        except UnicodeEncodeError:
            return False
        if not encoded or len(encoded) > 253:
            return False
        candidate = hostname[:-1] if hostname.endswith(".") else hostname
        if not candidate:
            return False
        labels = candidate.split(".")
        return all(
            1 <= len(label) <= 63
            and label[0].isalnum()
            and label[-1].isalnum()
            and all(character.isalnum() or character == "-" for character in label)
            for label in labels
        )
    return True


def _validate_proxy_url(name: str, value: str) -> None:
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CodexDriverError(f"{name} is not valid UTF-8") from exc
    if not encoded or len(encoded) > MAX_PROXY_URL_BYTES:
        raise CodexDriverError(f"{name} has an invalid length")
    if _has_control_character(value) or any(character.isspace() for character in value):
        raise CodexDriverError(f"{name} contains forbidden characters")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise CodexDriverError(f"{name} is not a valid proxy URL") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise CodexDriverError(f"{name} must use http or https")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise CodexDriverError(f"{name} must not contain user information")
    if "?" in value or "#" in value or parsed.query or parsed.fragment:
        raise CodexDriverError(f"{name} must not contain a query or fragment")
    if parsed.hostname is None or not _valid_proxy_hostname(parsed.hostname):
        raise CodexDriverError(f"{name} does not contain a valid hostname")
    if port is None or not 1 <= port <= 65_535:
        raise CodexDriverError(f"{name} does not contain a valid port")


def _validate_no_proxy(name: str, value: str) -> None:
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CodexDriverError(f"{name} is not valid UTF-8") from exc
    if len(encoded) > MAX_NO_PROXY_BYTES:
        raise CodexDriverError(f"{name} has an invalid length")
    if _has_control_character(value):
        raise CodexDriverError(f"{name} contains forbidden control characters")


def _validated_proxy_environment(host_environment: Mapping[str, str]) -> dict[str, str]:
    """Return only strictly validated proxy variables from a host snapshot.

    Values are kept in memory for the paid subprocess only. Error messages name
    the offending variable but never include its value.
    """

    inherited: dict[str, str] = {}
    for upper, lower in _PROXY_PAIRS:
        upper_value = host_environment.get(upper)
        lower_value = host_environment.get(lower)
        if upper_value is not None and not isinstance(upper_value, str):
            raise CodexDriverError(f"{upper} is not text")
        if lower_value is not None and not isinstance(lower_value, str):
            raise CodexDriverError(f"{lower} is not text")
        if upper_value is not None and lower_value is not None and upper_value != lower_value:
            raise CodexDriverError(f"{upper} and {lower} disagree")
        for name, value in ((upper, upper_value), (lower, lower_value)):
            if value is None:
                continue
            if name in _PROXY_URL_NAMES:
                _validate_proxy_url(name, value)
            else:
                _validate_no_proxy(name, value)
            inherited[name] = value
    return inherited


def _minimal_environment(
    *,
    raw_key: str | None,
    codex_home: Path | None,
    home: Path,
    proxy_environment: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return the fixed environment plus an explicitly validated proxy snapshot."""

    environment = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "TERM": "dumb",
        "NO_COLOR": "1",
    }
    if codex_home is not None:
        environment["CODEX_HOME"] = str(codex_home)
    if raw_key is not None:
        environment["OPENAI_API_KEY"] = raw_key
    if proxy_environment is not None:
        environment.update(_validated_proxy_environment(proxy_environment))
    return environment


def _assert_secret_absent(raw_key: str, *values: str) -> None:
    if any(raw_key in value for value in values):
        raise CodexCredentialExposure(
            "Codex subprocess output contained the API credential; output was not persisted"
        )


def _sensitive_values(raw_key: str, proxy_environment: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys((raw_key, *(value for value in proxy_environment.values() if value))))


def _assert_sensitive_values_absent(
    raw_key: str, proxy_environment: Mapping[str, str], *values: str
) -> None:
    for sensitive in _sensitive_values(raw_key, proxy_environment):
        if any(sensitive in value for value in values):
            raise CodexCredentialExposure(
                "Codex subprocess output contained a sensitive environment value; "
                "output was not persisted"
            )


def _new_rollout_contains_sensitive_value(
    codex_home: Path,
    marker: UsageMarker,
    raw_key: str,
    proxy_environment: Mapping[str, str],
) -> bool:
    return any(
        _new_rollout_contains_secret(codex_home, marker, sensitive)
        for sensitive in _sensitive_values(raw_key, proxy_environment)
    )


def _new_rollout_contains_secret(codex_home: Path, marker: UsageMarker, raw_key: str) -> bool:
    needle = raw_key.encode("utf-8")
    if not needle:
        raise CodexCredentialExposure("empty API credential cannot be audited")
    for path in codex_home.rglob("*.jsonl"):
        if not path.is_file() or path.is_symlink():
            continue
        start = marker.sizes.get(path, 0)
        with path.open("rb") as handle:
            handle.seek(start)
            overlap = b""
            while chunk := handle.read(1024 * 1024):
                combined = overlap + chunk
                if needle in combined:
                    return True
                overlap = combined[-(len(needle) - 1) :] if len(needle) > 1 else b""
    return False


def _run_process_group(
    command: Sequence[str],
    *,
    prompt: str,
    cwd: Path,
    environment: Mapping[str, str],
    timeout_seconds: int,
) -> subprocess.CompletedProcess[str]:
    """Run Codex in its own session and reap the wrapper and native child."""

    process = subprocess.Popen(
        tuple(command),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=dict(environment),
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(input=prompt, timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=PROCESS_GROUP_TERM_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        # Drain already-buffered output only after every process holding the pipe
        # has been terminated. The caller intentionally does not persist it.
        try:
            process.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        raise exc
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=PROCESS_GROUP_TERM_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        raise
    return subprocess.CompletedProcess(tuple(command), process.returncode, stdout, stderr)


def _write_owner_only(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _read_owner_only_text(path: Path, *, max_bytes: int) -> str:
    """Read a bounded regular file without following links or broad permissions."""

    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise CodexDriverError("private driver artifact cannot be opened safely") from exc
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise CodexDriverError("private driver artifact is not a regular file")
        if metadata.st_uid != os.geteuid() or metadata.st_mode & 0o077:
            raise CodexDriverError("private driver artifact is not owner-only")
        if metadata.st_size > max_bytes:
            raise CodexDriverError("private driver artifact exceeds its size limit")
        with os.fdopen(descriptor, "r", encoding="utf-8") as handle:
            descriptor = -1
            value = handle.read(max_bytes + 1)
    except UnicodeDecodeError as exc:
        raise CodexDriverError("private driver artifact is not UTF-8") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if len(value.encode("utf-8")) > max_bytes:
        raise CodexDriverError("private driver artifact exceeds its size limit")
    return value


def _request_configuration_sha256() -> str:
    command = build_codex_command(
        instructions_path=Path("/PINNED/INSTRUCTIONS"),
        answer_path=Path("/IGNORED/ANSWER"),
        thread_id=None,
        output_token_ceiling=SMOKE_OUTPUT_RESERVATION,
    )
    return hashlib.sha256(json.dumps(command, separators=(",", ":")).encode("utf-8")).hexdigest()


def audit_responses_request_shape(
    raw: bytes,
    *,
    configuration_sha256: str,
    websocket_attempt_count: int,
    http_post_count: int,
    request_path: str,
) -> RequestShapeEvidence:
    """Audit the exact JSON body emitted by the pinned CLI to a loopback sink."""

    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CodexDriverError("Codex request-shape audit emitted invalid JSON") from exc
    if not isinstance(value, Mapping):
        raise CodexDriverError("Codex request-shape audit body is not an object")
    if value.get("model") != EDITOR_MODEL:
        raise CodexDriverError("Codex request body used the wrong model")
    reasoning = value.get("reasoning")
    if not isinstance(reasoning, Mapping) or reasoning.get("effort") != EDITOR_REASONING_EFFORT:
        raise CodexDriverError("Codex request body used the wrong reasoning effort")

    tools = value.get("tools", [])
    if not isinstance(tools, list) or tools:
        raise CodexDriverError("Codex request body exposed model-visible tools")
    # With no tool definitions the API cannot dispatch a tool call.  The pinned
    # CLI currently emits ``auto`` rather than ``none``; bind that exact shape so
    # a future CLI change cannot silently broaden the request.
    if value.get("tool_choice") != "auto":
        raise CodexDriverError("Codex request body has an unexpected tool choice")

    wire_tier = value.get("service_tier")
    if wire_tier not in {None, EDITOR_SERVICE_TIER}:
        raise CodexDriverError("Codex request body selected a non-default service tier")
    service_evidence = (
        "wire_default"
        if wire_tier == EDITOR_SERVICE_TIER
        else "strict_config_default_omitted_on_wire"
    )
    wire_max_output = value.get("max_output_tokens")
    if wire_max_output is not None and (
        not isinstance(wire_max_output, int) or isinstance(wire_max_output, bool)
    ):
        raise CodexDriverError("Codex request body has an invalid output-token ceiling")
    if websocket_attempt_count != 0 or http_post_count != 1:
        raise CodexDriverError("Codex request-shape transport audit is ambiguous")
    if request_path != "/v1/responses":
        raise CodexDriverError("Codex request-shape audit did not use /v1/responses")
    return RequestShapeEvidence(
        cli_version=PINNED_CODEX_CLI_VERSION,
        model=EDITOR_MODEL,
        reasoning_effort=EDITOR_REASONING_EFFORT,
        service_tier=EDITOR_SERVICE_TIER,
        service_tier_wire_value=wire_tier,
        service_tier_evidence=service_evidence,
        model_visible_tool_count=0,
        tool_choice="auto",
        max_output_tokens_wire_value=wire_max_output,
        request_max_retries=0,
        stream_max_retries=0,
        supports_websockets=False,
        websocket_attempt_count=websocket_attempt_count,
        http_post_count=http_post_count,
        request_path=request_path,
        request_sha256=hashlib.sha256(raw).hexdigest(),
        configuration_sha256=configuration_sha256,
    )


def _request_shape_from_receipt(
    value: Any, *, configuration_sha256: str, catalog_sha256: str
) -> RequestShapeEvidence:
    if not isinstance(value, Mapping):
        raise CodexDriverError("request-shape receipt is not an object")
    required = {
        "schema_version": 1,
        "cli_version": PINNED_CODEX_CLI_VERSION,
        "catalog_sha256": catalog_sha256,
        "model": EDITOR_MODEL,
        "reasoning_effort": EDITOR_REASONING_EFFORT,
        "service_tier": EDITOR_SERVICE_TIER,
        "model_visible_tool_count": 0,
        "tool_choice": "auto",
        "request_max_retries": 0,
        "stream_max_retries": 0,
        "supports_websockets": False,
        "request_path": "/v1/responses",
        "configuration_sha256": configuration_sha256,
    }
    if any(value.get(name) != expected for name, expected in required.items()):
        raise CodexDriverError("request-shape receipt does not match the pinned configuration")
    nullable_strings = ("service_tier_wire_value",)
    if any(
        value.get(name) is not None and not isinstance(value.get(name), str)
        for name in nullable_strings
    ):
        raise CodexDriverError("request-shape receipt has malformed nullable fields")
    nullable_int = value.get("max_output_tokens_wire_value")
    if nullable_int is not None and (
        not isinstance(nullable_int, int) or isinstance(nullable_int, bool)
    ):
        raise CodexDriverError("request-shape receipt has malformed output ceiling")
    for name in ("websocket_attempt_count", "http_post_count"):
        item = value.get(name)
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise CodexDriverError("request-shape receipt has malformed transport counts")
    if value.get("http_post_count") != 1:
        raise CodexDriverError("request-shape receipt does not bind one HTTP request body")
    for name in ("request_sha256", "configuration_sha256"):
        item = value.get(name)
        if not isinstance(item, str) or re.fullmatch(r"[0-9a-f]{64}", item) is None:
            raise CodexDriverError("request-shape receipt has malformed hashes")
    evidence = RequestShapeEvidence(
        cli_version=str(value["cli_version"]),
        model=str(value["model"]),
        reasoning_effort=str(value["reasoning_effort"]),
        service_tier=str(value["service_tier"]),
        service_tier_wire_value=value.get("service_tier_wire_value"),
        service_tier_evidence=str(value.get("service_tier_evidence")),
        model_visible_tool_count=int(value["model_visible_tool_count"]),
        tool_choice=str(value["tool_choice"]),
        max_output_tokens_wire_value=nullable_int,
        request_max_retries=int(value["request_max_retries"]),
        stream_max_retries=int(value["stream_max_retries"]),
        supports_websockets=bool(value["supports_websockets"]),
        websocket_attempt_count=int(value["websocket_attempt_count"]),
        http_post_count=int(value["http_post_count"]),
        request_path=str(value["request_path"]),
        request_sha256=str(value["request_sha256"]),
        configuration_sha256=str(value["configuration_sha256"]),
    )
    if evidence.service_tier_evidence not in {
        "wire_default",
        "strict_config_default_omitted_on_wire",
    }:
        raise CodexDriverError("request-shape receipt has unknown service-tier evidence")
    return evidence


def inspect_local_codex_request_shape(
    *, private_root: Path, catalog_sha256: str
) -> RequestShapeEvidence:
    """Observe one real CLI-built request against a loopback-only fake endpoint.

    The endpoint always rejects the request, so this check cannot create a
    provider response or incur cost.  A fixed fake key is used and discarded.
    """

    configuration_sha256 = _request_configuration_sha256()
    receipt_path = private_root / "editor-request-shape-audit.json"
    if receipt_path.exists():
        try:
            stored = json.loads(_read_owner_only_text(receipt_path, max_bytes=128 * 1024))
        except json.JSONDecodeError as exc:
            raise CodexDriverError("request-shape receipt cannot be read") from exc
        return _request_shape_from_receipt(
            stored,
            configuration_sha256=configuration_sha256,
            catalog_sha256=catalog_sha256,
        )

    private_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    captured: list[bytes] = []
    captured_paths: list[str] = []
    websocket_attempts = 0

    class CaptureHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, _format: str, *args: object) -> None:
            del args

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            nonlocal websocket_attempts
            websocket_attempts += 1
            body = b"loopback request-shape audit does not accept websocket transport"
            self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            length_text = self.headers.get("Content-Length")
            try:
                length = int(length_text or "")
            except ValueError:
                length = -1
            if not 0 <= length <= 8 * 1024 * 1024:
                self.send_error(400)
                return
            captured.append(self.rfile.read(length))
            captured_paths.append(self.path)
            body = b'{"error":{"message":"local request-shape audit stop","type":"invalid_request_error"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler)
    server.daemon_threads = True
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    fake_key = "codex-local-request-shape-audit-key"
    try:
        with tempfile.TemporaryDirectory(prefix="codex-shape-", dir=private_root) as raw_tmp:
            temporary = Path(raw_tmp)
            codex_home = temporary / "codex-home"
            editor_home = temporary / "home"
            cwd = temporary / "cwd"
            for path in (codex_home, editor_home, cwd):
                path.mkdir(mode=0o700)
            instructions_path = temporary / "instructions.md"
            _write_owner_only(instructions_path, "Reply with exactly LOCAL_SHAPE_OK.\n")
            command = list(
                build_codex_command(
                    instructions_path=instructions_path,
                    answer_path=temporary / "unused-answer.md",
                    thread_id=None,
                    output_token_ceiling=SMOKE_OUTPUT_RESERVATION,
                )
            )
            command[-1:-1] = (
                "-c",
                f"model_providers.{EDITOR_PROVIDER}.base_url="
                f'"http://127.0.0.1:{server.server_port}/v1"',
            )
            completed = _run_process_group(
                command,
                prompt="Reply with exactly LOCAL_SHAPE_OK.\n",
                cwd=cwd,
                environment=_minimal_environment(
                    raw_key=fake_key, codex_home=codex_home, home=editor_home
                ),
                timeout_seconds=30,
            )
            _assert_secret_absent(fake_key, completed.stdout, completed.stderr)
            if completed.returncode == 0:
                raise CodexDriverError("loopback request-shape audit unexpectedly succeeded")
    except subprocess.TimeoutExpired as exc:
        raise CodexDriverError("loopback request-shape audit timed out") from exc
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
    if len(captured) != 1:
        raise CodexDriverError(
            f"request-shape audit expected one HTTP body, observed {len(captured)}"
        )
    if captured_paths != ["/v1/responses"]:
        raise CodexDriverError(
            "request-shape audit did not issue exactly one POST to /v1/responses"
        )
    evidence = audit_responses_request_shape(
        captured[0],
        configuration_sha256=configuration_sha256,
        websocket_attempt_count=websocket_attempts,
        http_post_count=len(captured),
        request_path=captured_paths[0],
    )
    receipt = {
        "schema_version": 1,
        "catalog_sha256": catalog_sha256,
        **{name: getattr(evidence, name) for name in evidence.__dataclass_fields__},
    }
    _write_owner_only(receipt_path, json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return evidence


_AVAILABILITY_PROMPT: Final[str] = "Reply with exactly OK and no other text.\n"
_REQUEST_INTENT_SCHEMA_VERSION: Final[int] = 2
_RESERVATION_RECEIPT_SCHEMA_VERSION: Final[int] = 2
_COMPLETED_RUN_SCHEMA_VERSION: Final[int] = 3
_AVAILABILITY_RECEIPT_SCHEMA_VERSION: Final[int] = 3


def _required_editor_credential_source() -> CredentialSource:
    """Resolve the preregistered source, failing closed on any identity drift."""

    try:
        source = CredentialSource(EDITOR_CREDENTIAL_SOURCE)
    except ValueError as exc:
        raise CodexDriverError("preregistered editor credential source is invalid") from exc
    if source is not CredentialSource.COURSE:
        raise CodexDriverError("editor credential source must be exactly course")
    return source


def _availability_receipt_from_completed_request(
    smoke_directory: Path, *, catalog_sha256: str
) -> dict[str, Any]:
    try:
        run_record = json.loads(
            _read_owner_only_text(smoke_directory / "run.json", max_bytes=1024 * 1024)
        )
        intent = json.loads(
            _read_owner_only_text(smoke_directory / "request-intent.json", max_bytes=1024 * 1024)
        )
        answer = _read_owner_only_text(smoke_directory / "answer.md", max_bytes=16 * 1024 * 1024)
        prompt = _read_owner_only_text(smoke_directory / "prompt.md", max_bytes=16 * 1024 * 1024)
    except json.JSONDecodeError as exc:
        raise CodexDriverError("availability smoke completion is incomplete") from exc
    if not isinstance(run_record, Mapping) or not isinstance(intent, Mapping):
        raise CodexDriverError("availability smoke run record is malformed")
    required = {
        "schema_version": _COMPLETED_RUN_SCHEMA_VERSION,
        "request_kind": "availability_smoke",
        "turn": 0,
        "model": EDITOR_MODEL,
        "model_provider": EDITOR_PROVIDER,
        "model_provider_base_url": EDITOR_PROVIDER_BASE_URL,
        "request_max_retries": 0,
        "stream_max_retries": 0,
        "supports_websockets": False,
        "reasoning_effort": EDITOR_REASONING_EFFORT,
        "service_tier": EDITOR_SERVICE_TIER,
        "cli_version": PINNED_CODEX_CLI_VERSION,
        "dynamic_tool_count": 0,
        "model_visible_tool_count": 0,
        "tool_free": True,
        "sandbox": "read-only",
        "client_output_token_ceiling": SMOKE_OUTPUT_RESERVATION,
        "catalog_sha256": catalog_sha256,
        "return_code": 0,
        "credential_source": CredentialSource.COURSE.value,
    }
    if any(run_record.get(name) != expected for name, expected in required.items()):
        raise CodexDriverError("availability smoke run does not match pinned configuration")
    if answer != "OK" or prompt != _AVAILABILITY_PROMPT:
        raise CodexDriverError("availability smoke did not answer exactly OK")
    answer_sha256 = hashlib.sha256(answer.encode("utf-8")).hexdigest()
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if (
        run_record.get("answer_sha256") != answer_sha256
        or run_record.get("prompt_sha256") != prompt_sha256
    ):
        raise CodexDriverError("availability smoke prompt/answer hash mismatch")
    required_intent = {
        "schema_version": _REQUEST_INTENT_SCHEMA_VERSION,
        "request_kind": "availability_smoke",
        "turn": 0,
        "model": EDITOR_MODEL,
        "model_provider": EDITOR_PROVIDER,
        "reasoning_effort": EDITOR_REASONING_EFFORT,
        "service_tier": EDITOR_SERVICE_TIER,
        "thread_id_requested": None,
        "prompt_sha256": prompt_sha256,
        "prompt_relative_path": "prompt.md",
        "previous_request_input_tokens": 0,
        "previous_request_output_tokens": 0,
        "output_token_ceiling": SMOKE_OUTPUT_RESERVATION,
        "catalog_sha256": catalog_sha256,
        "credential_source": CredentialSource.COURSE.value,
    }
    if any(intent.get(name) != expected for name, expected in required_intent.items()):
        raise CodexDriverError("availability smoke was not a fresh pinned request")
    if intent.get("command_sha256") != run_record.get("command_sha256"):
        raise CodexDriverError("availability smoke command hash mismatch")
    thread_id = run_record.get("thread_id")
    response_id = run_record.get("response_id")
    if not isinstance(thread_id, str) or _SAFE_THREAD_ID.fullmatch(thread_id) is None:
        raise CodexDriverError("availability smoke thread id is invalid")
    if not isinstance(response_id, str) or _SAFE_RESPONSE_ID.fullmatch(response_id) is None:
        raise CodexDriverError("availability smoke response id is invalid")
    raw_usage = run_record.get("usage")
    if not isinstance(raw_usage, Mapping):
        raise CodexDriverError("availability smoke usage is malformed")
    try:
        usage = TokenUsage(
            input_tokens=raw_usage.get("input_tokens"),
            cached_input_tokens=raw_usage.get("cached_input_tokens"),
            cache_write_tokens=raw_usage.get("cache_write_tokens"),
            output_tokens=raw_usage.get("output_tokens"),
        )
    except (TypeError, ValueError, UsageError) as exc:
        raise CodexDriverError("availability smoke usage is malformed") from exc
    if usage.input_tokens >= REQUEST_INPUT_GUARD:
        raise CodexDriverError("availability smoke crossed the input guard")
    if usage.output_tokens > SMOKE_OUTPUT_RESERVATION:
        raise CodexDriverError("availability smoke crossed the client output guard")
    expected_cost = str(calculate_cost(usage, model=GPT6_ASTRA_MODEL))
    if run_record.get("cost_usd") != expected_cost:
        raise CodexDriverError("availability smoke cost does not match exact usage")
    if run_record.get("service_tier_evidence") not in {
        "wire_default",
        "strict_config_default_omitted_on_wire",
    }:
        raise CodexDriverError("availability smoke has unknown service-tier evidence")
    if run_record.get("rollout_service_tier_evidence") not in {
        "rollout_session_configured",
        "strict_cli_config_not_persisted_by_cli_0.153.4",
    }:
        raise CodexDriverError("availability smoke has unknown rollout-tier evidence")
    return {
        "schema_version": _AVAILABILITY_RECEIPT_SCHEMA_VERSION,
        "status": "passed",
        "trajectory_turn": False,
        "trajectory_pass": False,
        "fresh_throwaway_thread": True,
        "answer_exact": "OK",
        "model": run_record["model"],
        "model_provider": run_record["model_provider"],
        "model_provider_base_url": run_record["model_provider_base_url"],
        "request_max_retries": run_record["request_max_retries"],
        "stream_max_retries": run_record["stream_max_retries"],
        "supports_websockets": run_record["supports_websockets"],
        "reasoning_effort": run_record["reasoning_effort"],
        "service_tier": run_record["service_tier"],
        "service_tier_evidence": run_record["service_tier_evidence"],
        "rollout_service_tier_evidence": run_record["rollout_service_tier_evidence"],
        "cli_version": run_record["cli_version"],
        "dynamic_tool_count": run_record["dynamic_tool_count"],
        "model_visible_tool_count": run_record["model_visible_tool_count"],
        "tool_free": run_record["tool_free"],
        "thread_id": thread_id,
        "response_id": response_id,
        "prompt_sha256": prompt_sha256,
        "answer_sha256": answer_sha256,
        "usage": usage.as_dict(),
        "cost_usd": run_record["cost_usd"],
        "catalog_sha256": run_record["catalog_sha256"],
        "client_output_token_ceiling": run_record["client_output_token_ceiling"],
        "max_output_tokens_wire_value": run_record["max_output_tokens_wire_value"],
        "provider_retry_policy": "custom_official_responses_request_0_stream_0",
        "credential_source": CredentialSource.COURSE.value,
    }


def _trajectory_result_from_completed_request(
    turn_directory: Path,
    *,
    run_root: Path,
    turn: int,
    expected_prompt_sha256: str,
    expected_thread_id: str | None,
    previous_request_input_tokens: int,
    previous_request_output_tokens: int,
    catalog_sha256: str,
) -> CodexTurnResult:
    """Reconstruct a paid turn only from its fully audited durable receipt.

    ``run.json`` is written only after exact usage has been postcharged and all
    CLI/rollout invariants have passed.  Any missing or inconsistent artifact
    therefore remains ambiguous and is rejected instead of replaying a request.
    """

    if type(turn) is not int or turn < 1:
        raise CodexDriverError("completed trajectory turn is invalid")
    if re.fullmatch(r"[0-9a-f]{64}", expected_prompt_sha256) is None:
        raise CodexDriverError("completed trajectory prompt hash is invalid")
    try:
        run_record = json.loads(
            _read_owner_only_text(turn_directory / "run.json", max_bytes=1024 * 1024)
        )
        intent = json.loads(
            _read_owner_only_text(
                turn_directory / "request-intent.json", max_bytes=1024 * 1024
            )
        )
        prompt = _read_owner_only_text(
            turn_directory / "prompt.md", max_bytes=16 * 1024 * 1024
        )
        answer = _read_owner_only_text(
            turn_directory / "answer.md", max_bytes=16 * 1024 * 1024
        )
        raw_events = _read_owner_only_text(
            turn_directory / "events.jsonl", max_bytes=64 * 1024 * 1024
        )
        _read_owner_only_text(turn_directory / "stderr.log", max_bytes=16 * 1024 * 1024)
    except json.JSONDecodeError as exc:
        raise CodexDriverError("completed trajectory receipt is malformed") from exc
    if not isinstance(run_record, Mapping) or not isinstance(intent, Mapping):
        raise CodexDriverError("completed trajectory receipt is malformed")
    prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    answer_sha256 = hashlib.sha256(answer.encode("utf-8")).hexdigest()
    if prompt_sha256 != expected_prompt_sha256:
        raise CodexDriverError("completed trajectory prompt differs from journaled intent")
    required_run = {
        "schema_version": _COMPLETED_RUN_SCHEMA_VERSION,
        "request_kind": "trajectory_turn",
        "turn": turn,
        "model": EDITOR_MODEL,
        "model_provider": EDITOR_PROVIDER,
        "model_provider_base_url": EDITOR_PROVIDER_BASE_URL,
        "request_max_retries": 0,
        "stream_max_retries": 0,
        "supports_websockets": False,
        "reasoning_effort": EDITOR_REASONING_EFFORT,
        "service_tier": EDITOR_SERVICE_TIER,
        "cli_version": PINNED_CODEX_CLI_VERSION,
        "dynamic_tool_count": 0,
        "model_visible_tool_count": 0,
        "tool_free": True,
        "sandbox": "read-only",
        "client_output_token_ceiling": RESPONSE_OUTPUT_RESERVATION,
        "catalog_sha256": catalog_sha256,
        "return_code": 0,
        "prompt_sha256": prompt_sha256,
        "answer_sha256": answer_sha256,
        "previous_request_input_tokens": previous_request_input_tokens,
        "previous_request_output_tokens": previous_request_output_tokens,
        "credential_source": CredentialSource.COURSE.value,
    }
    if any(run_record.get(key) != value for key, value in required_run.items()):
        raise CodexDriverError("completed trajectory run receipt is inconsistent")
    required_intent = {
        "schema_version": _REQUEST_INTENT_SCHEMA_VERSION,
        "request_kind": "trajectory_turn",
        "turn": turn,
        "model": EDITOR_MODEL,
        "model_provider": EDITOR_PROVIDER,
        "reasoning_effort": EDITOR_REASONING_EFFORT,
        "service_tier": EDITOR_SERVICE_TIER,
        "thread_id_requested": expected_thread_id,
        "prompt_sha256": prompt_sha256,
        "prompt_relative_path": "prompt.md",
        "previous_request_input_tokens": previous_request_input_tokens,
        "previous_request_output_tokens": previous_request_output_tokens,
        "output_token_ceiling": RESPONSE_OUTPUT_RESERVATION,
        "catalog_sha256": catalog_sha256,
        "credential_source": CredentialSource.COURSE.value,
    }
    if any(intent.get(key) != value for key, value in required_intent.items()):
        raise CodexDriverError("completed trajectory request intent is inconsistent")
    if intent.get("command_sha256") != run_record.get("command_sha256"):
        raise CodexDriverError("completed trajectory command binding changed")
    if run_record.get("service_tier_evidence") not in {
        "wire_default",
        "strict_config_default_omitted_on_wire",
    } or run_record.get("rollout_service_tier_evidence") not in {
        "rollout_session_configured",
        "strict_cli_config_not_persisted_by_cli_0.153.4",
    }:
        raise CodexDriverError("completed trajectory tier evidence is invalid")

    thread_id = run_record.get("thread_id")
    response_id = run_record.get("response_id")
    turn_id = run_record.get("turn_id")
    if not isinstance(thread_id, str) or _SAFE_THREAD_ID.fullmatch(thread_id) is None:
        raise CodexDriverError("completed trajectory thread id is invalid")
    if expected_thread_id is not None and thread_id != expected_thread_id:
        raise CodexDriverError("completed trajectory resumed a different thread")
    if not isinstance(response_id, str) or _SAFE_RESPONSE_ID.fullmatch(response_id) is None:
        raise CodexDriverError("completed trajectory response id is invalid")
    if not isinstance(turn_id, str) or _SAFE_TURN_ID.fullmatch(turn_id) is None:
        raise CodexDriverError("completed trajectory turn id is invalid")
    raw_usage = run_record.get("usage")
    if not isinstance(raw_usage, Mapping):
        raise CodexDriverError("completed trajectory usage is malformed")
    try:
        usage = TokenUsage(
            input_tokens=raw_usage.get("input_tokens"),
            cached_input_tokens=raw_usage.get("cached_input_tokens"),
            cache_write_tokens=raw_usage.get("cache_write_tokens"),
            output_tokens=raw_usage.get("output_tokens"),
        )
    except (TypeError, ValueError, UsageError) as exc:
        raise CodexDriverError("completed trajectory usage is malformed") from exc
    if usage.input_tokens >= REQUEST_INPUT_GUARD or usage.output_tokens > RESPONSE_OUTPUT_RESERVATION:
        raise CodexDriverError("completed trajectory usage exceeds its pinned guards")
    cost = str(calculate_cost(usage, model=GPT6_ASTRA_MODEL))
    if run_record.get("cost_usd") != cost:
        raise CodexDriverError("completed trajectory cost does not match exact usage")
    events = _json_events(raw_events)
    audited = _audit_cli_events(events)
    if audited.thread_id != thread_id or audited.answer != answer:
        raise CodexDriverError("completed trajectory CLI receipt differs from answer")
    wall = run_record.get("wall_seconds")
    if not isinstance(wall, (int, float)) or isinstance(wall, bool) or wall < 0:
        raise CodexDriverError("completed trajectory wall time is invalid")
    rollout_relative = run_record.get("rollout_relative_path")
    if not isinstance(rollout_relative, str):
        raise CodexDriverError("completed trajectory rollout path is invalid")
    expected_rollout = (run_root / rollout_relative).resolve(strict=True)
    try:
        expected_rollout.relative_to(run_root.resolve(strict=True))
    except ValueError as exc:
        raise CodexDriverError("completed trajectory rollout escaped the run root") from exc
    _read_owner_only_text(expected_rollout, max_bytes=64 * 1024 * 1024)
    return CodexTurnResult(
        turn=turn,
        thread_id=thread_id,
        answer=answer,
        events=events,
        usage=usage,
        cost_usd=cost,
        wall_seconds=float(wall),
        turn_directory=turn_directory,
        response_id=response_id,
        rollout_path=expected_rollout,
    )


class BudgetedCodexCLI:
    """Execute one paid, tool-free Codex turn and account for exact API usage."""

    def __init__(
        self,
        *,
        run_root: Path,
        credentials: OpenAICredentials,
        budget: BudgetManager,
        instructions: str,
        timeout_seconds: int = CLI_TIMEOUT_SECONDS,
    ) -> None:
        credential_source = _required_editor_credential_source()
        if not credentials.has_course:
            raise CodexDriverError("preregistered course credential is not configured")
        self.run_root = run_root.resolve()
        self.credentials = credentials
        self.credential_source = credential_source
        self.budget = budget
        self.instructions = instructions
        self.timeout_seconds = timeout_seconds
        self.codex_home = self.run_root / "private" / "codex-home"
        self.editor_cwd = self.run_root / "private" / "editor-empty-cwd"
        self.editor_home = self.run_root / "private" / "editor-empty-home"
        self.instructions_path = self.run_root / "private" / "editor-instructions.md"
        for path in (
            self.codex_home,
            self.editor_cwd,
            self.editor_home,
            self.instructions_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.instructions_path.exists():
            _write_owner_only(self.instructions_path, instructions.rstrip() + "\n")
        elif (
            _read_owner_only_text(self.instructions_path, max_bytes=16 * 1024 * 1024)
            != instructions.rstrip() + "\n"
        ):
            raise CodexDriverError("editor instructions changed after initialization")
        # This is deterministic and unpaid. It intentionally precedes every
        # future ledger reservation.
        self.catalog_evidence = inspect_local_codex_catalog(cwd=self.editor_cwd)
        self.request_shape_evidence = inspect_local_codex_request_shape(
            private_root=self.instructions_path.parent,
            catalog_sha256=self.catalog_evidence.catalog_sha256,
        )

    def _run_request(
        self,
        *,
        turn: int,
        prompt: str,
        thread_id: str | None,
        previous_request_input_tokens: int,
        previous_request_output_tokens: int,
        turn_directory: Path,
        output_token_ceiling: int,
        request_kind: str,
    ) -> CodexTurnResult:
        assert_editor_input_is_leakage_free(prompt)
        if turn < 0:
            raise CodexDriverError("turn cannot be negative")
        # Snapshot and validate the narrow host-proxy allowlist before creating
        # durable request artifacts or reserving budget. No raw value is ever
        # written to a receipt. Local catalog and loopback audits deliberately
        # continue to use the proxy-free default environment.
        proxy_environment = _validated_proxy_environment(os.environ)

        # Finish all fallible local setup before reserving budget. The intent is
        # durable before the paid subprocess can start.
        turn_directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        answer_path = turn_directory / "answer.md"
        command = build_codex_command(
            instructions_path=self.instructions_path,
            answer_path=answer_path,
            thread_id=thread_id,
            output_token_ceiling=output_token_ceiling,
        )
        command_sha256 = hashlib.sha256(
            json.dumps(command, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        marker = capture_usage_marker(self.codex_home)
        _write_owner_only(turn_directory / "prompt.md", prompt)
        _write_owner_only(
            turn_directory / "request-intent.json",
            json.dumps(
                {
                    "schema_version": _REQUEST_INTENT_SCHEMA_VERSION,
                    "request_kind": request_kind,
                    "turn": turn,
                    "model": EDITOR_MODEL,
                    "model_provider": EDITOR_PROVIDER,
                    "reasoning_effort": EDITOR_REASONING_EFFORT,
                    "service_tier": EDITOR_SERVICE_TIER,
                    "thread_id_requested": thread_id,
                    "prompt_sha256": prompt_sha256,
                    "prompt_relative_path": "prompt.md",
                    "previous_request_input_tokens": previous_request_input_tokens,
                    "previous_request_output_tokens": previous_request_output_tokens,
                    "command_sha256": command_sha256,
                    "output_token_ceiling": output_token_ceiling,
                    "catalog_sha256": self.catalog_evidence.catalog_sha256,
                    "credential_source": self.credential_source.value,
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
        )
        estimate = estimate_next_usage(
            prompt=prompt,
            instructions=self.instructions,
            previous_request_input_tokens=previous_request_input_tokens,
            previous_request_output_tokens=previous_request_output_tokens,
            output_token_ceiling=output_token_ceiling,
        )
        reservation = self.budget.preflight(BudgetPhase.SCREEN, estimate, model=GPT6_ASTRA_MODEL)
        _write_owner_only(
            turn_directory / "reservation.json",
            json.dumps(
                {
                    "schema_version": _RESERVATION_RECEIPT_SCHEMA_VERSION,
                    "reservation_id": reservation.reservation_id,
                    "reserved_usd": str(reservation.reserved_usd),
                    "estimated_usage": reservation.estimated_usage.as_dict(),
                    "model": reservation.model,
                    "credential_source": self.credential_source.value,
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
        )
        started = time.monotonic()

        def invoke(raw_key: str) -> subprocess.CompletedProcess[str]:
            completed = _run_process_group(
                command,
                prompt=prompt,
                cwd=self.editor_cwd,
                environment=_minimal_environment(
                    raw_key=raw_key,
                    codex_home=self.codex_home,
                    home=self.editor_home,
                    proxy_environment=proxy_environment,
                ),
                timeout_seconds=self.timeout_seconds,
            )
            _assert_sensitive_values_absent(
                raw_key,
                proxy_environment,
                completed.stdout,
                completed.stderr,
            )
            if _new_rollout_contains_sensitive_value(
                self.codex_home,
                marker,
                raw_key,
                proxy_environment,
            ):
                raise CodexCredentialExposure(
                    "Codex rollout contained a sensitive environment value; "
                    "no driver copy was persisted"
                )
            return completed

        try:
            completed = self.credentials.make_client(invoke, self.credential_source)
        except subprocess.TimeoutExpired as exc:
            # A timed-out request can be billable. The process group has been
            # reaped, but the reservation remains active for a billing audit.
            raise CodexDriverError(
                "Codex editor request timed out; billing audit required"
            ) from exc
        wall = time.monotonic() - started

        # stdout/stderr were buffered and scanned while the raw key was still
        # available. They are safe to persist only after that check.
        _write_owner_only(turn_directory / "events.jsonl", completed.stdout)
        _write_owner_only(turn_directory / "stderr.log", completed.stderr)
        if completed.returncode != 0:
            raise CodexDriverError("Codex editor request failed; billing audit required")

        events = _json_events(completed.stdout)
        metered = read_exact_new_response(self.codex_home, marker)
        # Account first. Any later protocol/config failure still incurred this
        # exact provider response and must not leave a fictitious reservation.
        charge = self.budget.postcharge(
            reservation,
            metered.usage,
            response_id=metered.response_id,
        )
        rollout = audit_new_rollout(
            self.codex_home,
            marker,
            metered=metered,
            expected_thread_id=thread_id,
        )
        cli = _audit_cli_events(events)
        if cli.thread_id != metered.thread_id:
            raise CodexDriverError("CLI and rollout thread ids differ")
        if metered.usage.input_tokens >= REQUEST_INPUT_GUARD:
            raise CodexUsageError("actual editor request reached the 250k input guard")
        if metered.usage.output_tokens > output_token_ceiling:
            raise CodexUsageError("actual editor response exceeded its output ceiling")

        answer = cli.answer
        _write_owner_only(answer_path, answer)
        run_record = {
            "schema_version": _COMPLETED_RUN_SCHEMA_VERSION,
            "request_kind": request_kind,
            "turn": turn,
            "thread_id": metered.thread_id,
            "turn_id": metered.turn_id,
            "response_id": metered.response_id,
            "model": rollout.model,
            "model_provider": rollout.model_provider,
            "model_provider_base_url": EDITOR_PROVIDER_BASE_URL,
            "request_max_retries": self.request_shape_evidence.request_max_retries,
            "stream_max_retries": self.request_shape_evidence.stream_max_retries,
            "supports_websockets": self.request_shape_evidence.supports_websockets,
            "reasoning_effort": rollout.reasoning_effort,
            "service_tier": rollout.service_tier,
            "service_tier_evidence": self.request_shape_evidence.service_tier_evidence,
            "rollout_service_tier_evidence": rollout.service_tier_evidence,
            "cli_version": rollout.cli_version,
            "dynamic_tool_count": rollout.dynamic_tool_count,
            "model_visible_tool_count": (self.request_shape_evidence.model_visible_tool_count),
            "tool_free": True,
            "sandbox": "read-only",
            "client_output_token_ceiling": output_token_ceiling,
            "output_reservation_basis": "gpt_6_astra_128k_server_max_within_ordinary_272k_context",
            "max_output_tokens_wire_value": (
                self.request_shape_evidence.max_output_tokens_wire_value
            ),
            "unpaid_shape_audit_websocket_attempt_count": (
                self.request_shape_evidence.websocket_attempt_count
            ),
            "fail_closed_diagnostic_count": cli.fail_closed_diagnostic_count,
            "command_sha256": command_sha256,
            "prompt_sha256": prompt_sha256,
            "prompt_relative_path": "prompt.md",
            "previous_request_input_tokens": previous_request_input_tokens,
            "previous_request_output_tokens": previous_request_output_tokens,
            "answer_sha256": hashlib.sha256(answer.encode("utf-8")).hexdigest(),
            "rollout_relative_path": str(metered.rollout_path.relative_to(self.run_root)),
            "usage": metered.usage.as_dict(),
            "cost_usd": str(charge.actual_usd),
            "wall_seconds": wall,
            "return_code": completed.returncode,
            "catalog_sha256": self.catalog_evidence.catalog_sha256,
            "credential_source": self.credential_source.value,
        }
        _write_owner_only(
            turn_directory / "run.json",
            json.dumps(run_record, sort_keys=True, indent=2) + "\n",
        )
        return CodexTurnResult(
            turn=turn,
            thread_id=metered.thread_id,
            answer=answer,
            events=events,
            usage=metered.usage,
            cost_usd=str(charge.actual_usd),
            wall_seconds=wall,
            turn_directory=turn_directory,
            response_id=metered.response_id,
            rollout_path=metered.rollout_path,
        )

    def availability_smoke(self) -> Mapping[str, Any]:
        """Run one tiny paid availability/configuration probe on a fresh thread.

        The prompt contains no experiment content, the thread is never resumed,
        and the receipt stores only hashes, observed configuration, usage, and
        cost. It is outside the trajectory turn/pass counters.
        """

        smoke_directory = self.run_root / "private" / "editor-availability-smoke"
        receipt_path = smoke_directory / "receipt.json"
        if receipt_path.exists():
            expected = _availability_receipt_from_completed_request(
                smoke_directory,
                catalog_sha256=self.catalog_evidence.catalog_sha256,
            )
            try:
                value = json.loads(_read_owner_only_text(receipt_path, max_bytes=1024 * 1024))
            except json.JSONDecodeError as exc:
                raise CodexDriverError("availability smoke receipt is unreadable") from exc
            if value != expected:
                raise CodexDriverError("availability smoke receipt is invalid")
            return expected
        if smoke_directory.exists():
            # A crash may occur after the metered response was charged and its
            # run record was fsynced but before the tiny summary receipt. Rebuild
            # only from a fully audited completion; any earlier partial state is
            # deliberately ambiguous and fails closed without another paid call.
            receipt = _availability_receipt_from_completed_request(
                smoke_directory,
                catalog_sha256=self.catalog_evidence.catalog_sha256,
            )
            _write_owner_only(
                receipt_path,
                json.dumps(receipt, sort_keys=True, indent=2) + "\n",
            )
            return receipt
        result = self._run_request(
            turn=0,
            prompt=_AVAILABILITY_PROMPT,
            thread_id=None,
            previous_request_input_tokens=0,
            previous_request_output_tokens=0,
            turn_directory=smoke_directory,
            output_token_ceiling=SMOKE_OUTPUT_RESERVATION,
            request_kind="availability_smoke",
        )
        if result.answer != "OK":
            raise CodexDriverError("availability smoke did not answer exactly OK")
        receipt = _availability_receipt_from_completed_request(
            smoke_directory,
            catalog_sha256=self.catalog_evidence.catalog_sha256,
        )
        _write_owner_only(
            receipt_path,
            json.dumps(receipt, sort_keys=True, indent=2) + "\n",
        )
        return receipt

    def run_turn(
        self,
        *,
        turn: int,
        prompt: str,
        thread_id: str | None,
        previous_request_input_tokens: int = 0,
        previous_request_output_tokens: int = 0,
    ) -> CodexTurnResult:
        turn_directory = self.run_root / "editor" / "turns" / f"t{turn:03d}"
        return self._run_request(
            turn=turn,
            prompt=prompt,
            thread_id=thread_id,
            previous_request_input_tokens=previous_request_input_tokens,
            previous_request_output_tokens=previous_request_output_tokens,
            turn_directory=turn_directory,
            output_token_ceiling=RESPONSE_OUTPUT_RESERVATION,
            request_kind="trajectory_turn",
        )

    def recover_completed_turn(
        self,
        *,
        turn: int,
        expected_prompt_sha256: str,
        expected_thread_id: str | None,
        previous_request_input_tokens: int,
        previous_request_output_tokens: int,
    ) -> CodexTurnResult:
        """Recover a fully completed request without issuing network traffic."""

        turn_directory = self.run_root / "editor" / "turns" / f"t{turn:03d}"
        return _trajectory_result_from_completed_request(
            turn_directory,
            run_root=self.run_root,
            turn=turn,
            expected_prompt_sha256=expected_prompt_sha256,
            expected_thread_id=expected_thread_id,
            previous_request_input_tokens=previous_request_input_tokens,
            previous_request_output_tokens=previous_request_output_tokens,
            catalog_sha256=self.catalog_evidence.catalog_sha256,
        )


__all__ = [
    "CLI_CONTEXT_WINDOW",
    "HANDOFF_AFTER_TURNS",
    "MAX_PYTHON_EXECUTIONS",
    "PINNED_CODEX_CLI_VERSION",
    "REQUIRED_SUCCESSFUL_PASSES",
    "AuditedCliEvents",
    "BudgetedCodexCLI",
    "CatalogEvidence",
    "CodexDriverError",
    "CodexTurnResult",
    "CodexUsageError",
    "EditorAction",
    "EditorProtocolError",
    "MeteredResponse",
    "RequestShapeEvidence",
    "RolloutAudit",
    "UsageMarker",
    "assert_editor_input_is_leakage_free",
    "audit_new_rollout",
    "audit_responses_request_shape",
    "audit_tool_free_events",
    "build_codex_command",
    "build_handoff_prompt",
    "capture_usage_marker",
    "compose_turn_prompt",
    "estimate_next_usage",
    "inspect_local_codex_catalog",
    "inspect_local_codex_request_shape",
    "parse_editor_action",
    "read_exact_new_response",
    "read_exact_new_usage",
    "validate_bundled_catalog",
]
