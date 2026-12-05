"""Crash-safe paid-editor orchestration for the independent math study.

The module is intentionally ignorant of credentials.  An already constructed
``OpenAIEditor`` is injected by the operator, while this layer binds it to one
fresh, run-owned native artifact and records only sanitized reproducibility
evidence.  It never opens the formal-evaluation directory.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Mapping
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .budget import ASTRA_MODEL, MAX_EXPERIMENT_CAP_USD, TokenUsage
from .config import canonical_sha256, file_sha256
from .harness import FINALIZER_TOOL_NAME, EditorToolbox
from .openai_editor import EditorResult, InputEstimateError, OpenAIEditor
from .wsp_math_config import MathStudyConfig
from .wsp_math_prompts import (
    STABLE_INSTRUCTIONS,
    continuation_prompt,
    stable_prompt_sha256,
    trajectory_prompt,
)
from .wsp_math_run import MathRunStage, MathStudyRun


class MathSessionError(RuntimeError):
    """A math trajectory is unsafe, inconsistent, or incomplete."""


_SCHEMA = 1
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SECRET_TEXT = re.compile(r"(?i)(?:sk|sess)-[A-Za-z0-9_-]{10,}")
_SENSITIVE_KEYS = re.compile(r"(?i)(?:api[_-]?key|authorization|password|credential|secret)")
_CHECKPOINT_TOOLS = {
    "probe_visible_math": "probe",
    # Kept during the transition from the v1 toolbox.  Production validation
    # rejects an IFEval-bearing runner; the alias lets focused mocked tests and
    # old harness objects exercise the durability machinery.
    "probe_visible_dev": "probe",
    "commit_native_patch": "commit",
    FINALIZER_TOOL_NAME: "finalize",
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise MathSessionError(f"non-JSON session evidence type: {type(value).__name__}")


def _sanitize(value: Any, *, key: str | None = None) -> Any:
    """Detach JSON evidence and redact credential-shaped content fail-closed."""

    if key is not None and _SENSITIVE_KEYS.search(key):
        return "[REDACTED]"
    if isinstance(value, Mapping):
        return {str(name): _sanitize(item, key=str(name)) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _SECRET_TEXT.sub("[REDACTED]", value)
    return _json_safe(value)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(_sanitize(value), handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


@dataclasses.dataclass(frozen=True, slots=True)
class MathSessionFactoryResult:
    """Run-owned native toolbox and editor-visible, train-only metadata."""

    toolbox: EditorToolbox
    quantization: Mapping[str, Any]
    visible_manifest: Mapping[str, Any]
    cleanup: Callable[[], None] | None = dataclasses.field(
        default=None, repr=False, compare=False
    )


@dataclasses.dataclass(frozen=True, slots=True)
class MathSessionResult:
    condition: str
    run_id: str
    freeze_record: Mapping[str, Any]
    freeze_path: Path
    editor_result: EditorResult | None


class MathSessionJournal:
    """Owner-only, hash-chained trajectory and API-usage journal."""

    def __init__(
        self,
        directory: str | Path,
        *,
        study_id: str,
        condition: str,
        run_id: str,
        source_sha256: str,
        create: bool,
    ) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.header_path = self.directory / "session.json"
        self.events_path = self.directory / "events.jsonl"
        self.checkpoint_directory = self.directory / "checkpoints"
        self.current_checkpoint_path = self.directory / "current-checkpoint.json"
        self.freeze_path = self.directory / "freeze.json"
        expected = {
            "schema_version": _SCHEMA,
            "study_id": study_id,
            "condition": condition,
            "run_id": run_id,
            "source_sha256": source_sha256,
            "stable_prompt_sha256": stable_prompt_sha256(),
        }
        if create:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self.header_path.exists() or self.events_path.exists():
                raise MathSessionError("fresh trajectory already has a session journal")
            _atomic_json(self.header_path, {**expected, "created_at": _utc_now()})
            self.checkpoint_directory.mkdir(mode=0o700)
            self.append("session_created", expected)
        else:
            try:
                header = json.loads(self.header_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise MathSessionError("resume session header is missing or invalid") from exc
            for name, value in expected.items():
                if header.get(name) != value:
                    raise MathSessionError(f"resume session identity mismatch: {name}")
            self.verify()

    def _events(self) -> list[Mapping[str, Any]]:
        if not self.events_path.exists():
            return []
        values: list[Mapping[str, Any]] = []
        try:
            lines = self.events_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise MathSessionError("session journal cannot be read") from exc
        previous = "0" * 64
        for expected_index, line in enumerate(lines, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise MathSessionError("session journal contains invalid JSON") from exc
            if not isinstance(value, Mapping):
                raise MathSessionError("session journal record is not an object")
            body = dict(value)
            digest = body.pop("sha256", None)
            if (
                body.get("schema_version") != _SCHEMA
                or body.get("index") != expected_index
                or body.get("previous_sha256") != previous
                or digest != canonical_sha256(body)
            ):
                raise MathSessionError("session journal hash chain is invalid")
            previous = str(digest)
            values.append(value)
        return values

    def verify(self) -> int:
        return len(self._events())

    def append(self, event_type: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if not isinstance(event_type, str) or not event_type:
            raise MathSessionError("session event type is invalid")
        prior = self._events()
        previous = str(prior[-1]["sha256"]) if prior else "0" * 64
        body = {
            "schema_version": _SCHEMA,
            "index": len(prior) + 1,
            "time_utc": _utc_now(),
            "type": event_type,
            "previous_sha256": previous,
            "payload": _sanitize(payload),
        }
        event = {**body, "sha256": canonical_sha256(body)}
        descriptor = os.open(
            self.events_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        try:
            with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            # fdopen owns the descriptor.
            pass
        return event

    def completed_tool_result(self, call_id: str) -> Any | None:
        for event in reversed(self._events()):
            if event.get("type") != "tool_execution_completed":
                continue
            payload = event.get("payload")
            if isinstance(payload, Mapping) and payload.get("call_id") == call_id:
                return payload.get("result")
        return None

    def completed_tool_count(self) -> int:
        return sum(event.get("type") == "tool_execution_completed" for event in self._events())

    def api_usage(self) -> tuple[TokenUsage, Decimal, int]:
        usage = TokenUsage(0, 0, 0, 0)
        cost = Decimal(0)
        requests = 0
        for event in self._events():
            if event.get("type") != "api_response_usage":
                continue
            payload = event.get("payload")
            if not isinstance(payload, Mapping):
                raise MathSessionError("API usage event is invalid")
            raw = payload.get("usage")
            if not isinstance(raw, Mapping):
                raise MathSessionError("API token usage is absent")
            try:
                usage += TokenUsage(
                    input_tokens=raw.get("input_tokens"),
                    cached_input_tokens=raw.get("cached_input_tokens", 0),
                    cache_write_tokens=raw.get("cache_write_tokens", 0),
                    output_tokens=raw.get("output_tokens", 0),
                )
                cost += Decimal(str(payload.get("cost_usd")))
            except (InvalidOperation, TypeError, ValueError) as exc:
                raise MathSessionError("API usage event cannot be aggregated") from exc
            requests += 1
        return usage, cost, requests

    def persist_checkpoint(self, toolbox: EditorToolbox, *, kind: str) -> Path:
        state = _json_safe(toolbox.checkpoint_state())
        counters = state.get("quota_counters") if isinstance(state, Mapping) else None
        if not isinstance(counters, Mapping):
            raise MathSessionError("toolbox checkpoint lacks quota counters")
        rounds = int(counters.get("probe_rounds", -1))
        commits = int(counters.get("commits", -1))
        if kind == "probe":
            name = f"probe-{rounds:04d}"
        elif kind == "commit":
            name = f"commit-{commits:04d}"
        elif kind == "finalize":
            name = f"finalized-{rounds:04d}"
            saver = getattr(toolbox.store, "save_named_checkpoint", None)
            if not callable(saver):
                raise MathSessionError("native store cannot save the finalized state")
            saver(name, metadata={"kind": "frozen_candidate", "probe_round": rounds})
        else:
            raise MathSessionError("unknown durable checkpoint kind")
        record = {
            "schema_version": _SCHEMA,
            "kind": kind,
            "named_checkpoint": name,
            "probe_rounds": rounds,
            "commits": commits,
            "store_token": state.get("store_token"),
            "toolbox_state": state,
            "created_at": _utc_now(),
        }
        record["record_sha256"] = canonical_sha256(record)
        path = self.checkpoint_directory / f"{name}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != _sanitize(record):
                raise MathSessionError("durable checkpoint name collided with different state")
        else:
            _atomic_json(path, record)
        pointer = {
            "schema_version": _SCHEMA,
            "record": path.relative_to(self.directory).as_posix(),
            "record_sha256": file_sha256(path),
        }
        _atomic_json(self.current_checkpoint_path, pointer)
        self.append(
            "durable_checkpoint_saved",
            {
                "kind": kind,
                "named_checkpoint": name,
                "probe_rounds": rounds,
                "commits": commits,
                "store_token": state.get("store_token"),
                "record_sha256": pointer["record_sha256"],
            },
        )
        return path

    def restore_latest(self, toolbox: EditorToolbox) -> Mapping[str, Any] | None:
        if not self.current_checkpoint_path.exists():
            return None
        try:
            pointer = json.loads(self.current_checkpoint_path.read_text(encoding="utf-8"))
            path = (self.directory / str(pointer["record"])).resolve(strict=True)
            path.relative_to(self.checkpoint_directory.resolve())
            if file_sha256(path) != pointer.get("record_sha256"):
                raise MathSessionError("current checkpoint record changed")
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            raise MathSessionError("current checkpoint pointer is invalid") from exc
        body = dict(record)
        digest = body.pop("record_sha256", None)
        if digest != canonical_sha256(body):
            raise MathSessionError("current checkpoint record digest is invalid")
        restorer = getattr(toolbox.store, "restore_named_checkpoint", None)
        if not callable(restorer):
            raise MathSessionError("native store cannot restore a named checkpoint")
        restorer(str(record["named_checkpoint"]))
        toolbox.restore_checkpoint_state(record["toolbox_state"])
        if toolbox.checkpoint_state().get("store_token") != record.get("store_token"):
            raise MathSessionError("restored toolbox token differs from durable checkpoint")
        self.append(
            "durable_checkpoint_restored",
            {
                "named_checkpoint": record["named_checkpoint"],
                "probe_rounds": record["probe_rounds"],
                "commits": record["commits"],
                "store_token": record["store_token"],
            },
        )
        return record


class _DurableToolRouter:
    def __init__(self, toolbox: EditorToolbox, journal: MathSessionJournal) -> None:
        self.toolbox = toolbox
        self.journal = journal
        self._pending: Mapping[str, Any] | None = None

    def event_sink(self, event: Mapping[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "tool_call":
            self._pending = dict(event)
            self.journal.append("api_tool_call", event)
        elif event_type == "response_usage":
            self.journal.append("api_response_usage", event)
        elif event_type == "tool_result":
            rendered = str(event.get("result", ""))
            self.journal.append(
                "api_tool_result_ack",
                {
                    "response_id": event.get("response_id"),
                    "call_id": event.get("call_id"),
                    "name": event.get("name"),
                    "result_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                },
            )
            self._pending = None
        else:
            self.journal.append("api_editor_event", event)

    def handler(self, name: str) -> Callable[[Mapping[str, Any]], Any]:
        def execute(arguments: Mapping[str, Any]) -> Any:
            pending = self._pending
            if (
                not isinstance(pending, Mapping)
                or pending.get("name") != name
                or pending.get("arguments") != dict(arguments)
                or not isinstance(pending.get("call_id"), str)
            ):
                raise MathSessionError("tool execution is not bound to the journaled API call")
            call_id = str(pending["call_id"])
            completed = self.journal.completed_tool_result(call_id)
            if completed is not None:
                self.journal.append(
                    "tool_execution_replayed",
                    {"call_id": call_id, "name": name},
                )
                return completed
            self.journal.append(
                "tool_execution_started",
                {
                    "response_id": pending.get("response_id"),
                    "call_id": call_id,
                    "name": name,
                    "arguments_sha256": canonical_sha256(dict(arguments)),
                },
            )
            result = self.toolbox.dispatch(name, arguments)
            checkpoint_kind = _CHECKPOINT_TOOLS.get(name)
            checkpoint_path = None
            if checkpoint_kind is not None:
                checkpoint_path = self.journal.persist_checkpoint(
                    self.toolbox, kind=checkpoint_kind
                )
            detached = _sanitize(result)
            self.journal.append(
                "tool_execution_completed",
                {
                    "response_id": pending.get("response_id"),
                    "call_id": call_id,
                    "name": name,
                    "result": detached,
                    "checkpoint": (
                        None
                        if checkpoint_path is None
                        else checkpoint_path.relative_to(self.journal.directory).as_posix()
                    ),
                },
            )
            return detached

        return execute


def _validate_editor(editor: OpenAIEditor, config: MathStudyConfig) -> None:
    if getattr(editor, "model", None) != ASTRA_MODEL:
        raise MathSessionError("math trajectory requires exactly gpt-6.2-astra")
    if getattr(editor, "reasoning_effort", None) != "max":
        raise MathSessionError("math trajectory requires Astra max reasoning")
    if getattr(editor, "max_request_input_tokens", None) != config.editor.max_request_input_tokens:
        raise MathSessionError("editor request guard differs from the 250k preregistration")
    if getattr(editor, "stable_prompt_prefix", None) != STABLE_INSTRUCTIONS:
        raise MathSessionError("editor does not use the exact stable prompt prefix")
    if getattr(editor, "prompt_cache_retention", None) != config.editor.prompt_cache_retention:
        raise MathSessionError("editor prompt-cache retention differs from preregistration")
    budget = getattr(editor, "budget", None)
    if getattr(budget, "experiment_id", None) != config.study_id:
        raise MathSessionError("Astra editor budget is not scoped to this experiment")
    if Decimal(str(getattr(budget, "experiment_cap_usd", -1))) != Decimal(
        str(config.budget.subexperiment_cap_usd)
    ):
        raise MathSessionError("Astra editor does not enforce the USD 30 experiment cap")
    if Decimal(str(config.budget.subexperiment_cap_usd)) > MAX_EXPERIMENT_CAP_USD:
        raise MathSessionError("configured experiment cap exceeds the application maximum")


def _validate_factory(run: MathStudyRun, condition: str, result: MathSessionFactoryResult) -> None:
    artifact = run.config.artifact(condition)
    store = result.toolbox.store
    source = getattr(store, "_initial", None)
    source_sha = getattr(store, "source_sha256", None)
    expected_path = run.artifact_path(condition).resolve()
    if source is None or Path(source).resolve() != expected_path:
        raise MathSessionError("native store was not constructed from this run's immutable source")
    if source_sha != artifact.source_sha256:
        raise MathSessionError("native store source digest differs from preregistration")
    serialized = json.dumps(
        {"quantization": result.quantization, "visible_manifest": result.visible_manifest},
        sort_keys=True,
    ).lower()
    if "ifeval" in serialized or "aime" in serialized or "heldout" in serialized:
        raise MathSessionError("editor-visible factory metadata contains forbidden data")
    required_manifest = {
        "gsm8k_train_count",
        "math_train_count",
        "gsm8k_train_sha256",
        "math_train_sha256",
        "practice_prompt_protocol_sha256",
    }
    if set(result.visible_manifest) != required_manifest:
        raise MathSessionError("visible practice manifest schema is invalid")


def _fresh_context_prompt(*, successful_rounds: int, active_checkpoint: str) -> str:
    """Describe only journaled state when an exact Responses continuation is gone."""

    if 0 <= successful_rounds < 10:
        return continuation_prompt(
            successful_rounds=successful_rounds,
            active_checkpoint=active_checkpoint,
        )
    if successful_rounds == 10:
        return (
            "Continue the same preregistered trajectory after a context rollover. "
            "The crash-safe journal verifies all 10/10 successful probes and active "
            f"named checkpoint {active_checkpoint!r}. Do not probe or edit again. "
            "Reinspect the journaled audit state using non-mutating tools if needed, then "
            "immediately finalize one already-probed state."
        )
    raise MathSessionError("fresh-context handoff has an invalid successful-probe count")


def _freeze(
    run: MathStudyRun,
    condition: str,
    run_id: str,
    toolbox: EditorToolbox,
    journal: MathSessionJournal,
) -> tuple[Mapping[str, Any], Path]:
    state = toolbox.checkpoint_state()
    counters = state.get("quota_counters")
    if (
        not isinstance(counters, Mapping)
        or counters.get("probe_rounds") != run.config.rounds
        or not toolbox.finalized
    ):
        raise MathSessionError("trajectory cannot freeze before ten probes and finalization")
    if run.stage is not MathRunStage.VALIDATED or run.state.get("heldout_opened") is not False:
        raise MathSessionError("formal data opened before trajectory freeze")
    token = state.get("store_token")
    if not isinstance(token, str) or _SHA256.fullmatch(token) is None:
        raise MathSessionError("frozen native state lacks a content digest")
    saver = getattr(toolbox.store, "save_named_checkpoint", None)
    if not callable(saver):
        raise MathSessionError("native store cannot retain the frozen state")
    named = "frozen-round-0010"
    saver(
        named,
        metadata={
            "kind": "formal_evaluation_boundary",
            "condition": condition,
            "run_id": run_id,
            "probe_round": run.config.rounds,
        },
    )
    usage, cost, requests = journal.api_usage()
    body = {
        "schema_version": _SCHEMA,
        "study_id": run.config.study_id,
        "condition": condition,
        "run_id": run_id,
        "successful_probe_rounds": run.config.rounds,
        "named_checkpoint": named,
        "artifact_sha256": token,
        "source_sha256": run.config.artifact(condition).source_sha256,
        "heldout_opened": False,
        "stable_prompt_sha256": stable_prompt_sha256(),
        "toolbox_state": _sanitize(state),
        "api_usage": usage.as_dict(),
        "api_requests": requests,
        "api_cost_usd": str(cost),
        "journal_sha256": file_sha256(journal.events_path),
        "frozen_at": _utc_now(),
    }
    record = {**body, "record_sha256": canonical_sha256(body)}
    if journal.freeze_path.exists():
        existing = json.loads(journal.freeze_path.read_text(encoding="utf-8"))
        # Timestamps make a second publication observably different, so accept
        # only the already-published record with the same scientific boundary.
        if any(existing.get(key) != record.get(key) for key in body if key != "frozen_at"):
            raise MathSessionError("a different freeze record already exists")
        record = existing
    else:
        _atomic_json(journal.freeze_path, record)
        journal.append(
            "trajectory_frozen",
            {
                "condition": condition,
                "run_id": run_id,
                "successful_probe_rounds": run.config.rounds,
                "artifact_sha256": token,
                "record_sha256": record["record_sha256"],
            },
        )
    return record, journal.freeze_path


def run_math_editor_session(
    run: MathStudyRun,
    factory_result: MathSessionFactoryResult,
    editor: OpenAIEditor,
    *,
    condition: str,
    resume: bool = False,
    max_context_rollovers: int = 8,
) -> MathSessionResult:
    """Run or crash-resume one and only one ten-probe Astra trajectory."""

    config = run.config
    if condition not in {item.name for item in config.artifacts}:
        raise MathSessionError("condition is not the preregistered GGUF Q8_0 trajectory")
    if run.stage is not MathRunStage.VALIDATED or run.state.get("heldout_opened") is not False:
        raise MathSessionError("editor trajectories require validated, still-sealed formal data")
    _validate_editor(editor, config)
    _validate_factory(run, condition, factory_result)
    # This local import avoids a module cycle: production owns the paid access
    # gate, while this module owns the subsequent trajectory.
    from .wsp_math_production import require_astra_access_smoke

    require_astra_access_smoke(run)
    run_id = f"{config.study_id}:{condition}:r1"
    session_directory = run.root / "trajectories" / f"{condition}-r1"
    journal = MathSessionJournal(
        session_directory,
        study_id=config.study_id,
        condition=condition,
        run_id=run_id,
        source_sha256=config.artifact(condition).source_sha256,
        create=not resume,
    )
    toolbox = factory_result.toolbox
    try:
        restored: Mapping[str, Any] | None = None
        if resume:
            restored = journal.restore_latest(toolbox)
        if toolbox.finalized:
            freeze, path = _freeze(run, condition, run_id, toolbox, journal)
            return MathSessionResult(condition, run_id, freeze, path, None)

        router = _DurableToolRouter(toolbox, journal)
        definitions = tuple(toolbox.tool_definitions)
        names = [str(value.get("name")) for value in definitions]
        if len(names) != len(set(names)) or FINALIZER_TOOL_NAME in names:
            raise MathSessionError("toolbox tool schema is inconsistent")
        handlers = {name: router.handler(name) for name in names}
        if resume:
            rounds = toolbox.quota.probe_rounds
            active = (
                str(restored["named_checkpoint"])
                if isinstance(restored, Mapping)
                else "immutable-round-zero"
            )
            initial_input = _fresh_context_prompt(
                successful_rounds=rounds,
                active_checkpoint=active,
            )
            journal.append(
                "fresh_context_handoff",
                {
                    "reason": "process_resume",
                    "successful_probe_rounds": rounds,
                    "active_checkpoint": active,
                    "exact_api_continuation_available": False,
                },
            )
        else:
            initial_input = trajectory_prompt(
                config,
                condition=condition,
                run_id=run_id,
                quantization=factory_result.quantization,
                visible_manifest=factory_result.visible_manifest,
            )
        rollovers = 0
        editor_result: EditorResult | None = None

        def incomplete() -> str | None:
            rounds = toolbox.quota.probe_rounds
            if rounds < config.rounds:
                return (
                    f"The durable meter records {rounds}/10 successful probes. Continue the "
                    "same trajectory and complete exactly the remaining visible-practice probes."
                )
            return None

        while editor_result is None:
            remaining_interactions = config.editor.max_tool_interactions - journal.completed_tool_count()
            if remaining_interactions < 1:
                raise MathSessionError("trajectory exhausted the preregistered tool-interaction cap")
            try:
                editor_result = editor.run(
                    initial_input,
                    tools=definitions,
                    tool_handlers=handlers,
                    max_output_tokens=config.editor.max_output_tokens,
                    max_tool_rounds=remaining_interactions,
                    event_sink=router.event_sink,
                    completion_guard=incomplete,
                    max_incomplete_terminals=3,
                    finalizer_tool=toolbox.finalizer_tool_definition,
                    finalizer_handler=router.handler(FINALIZER_TOOL_NAME),
                )
            except InputEstimateError:
                rollovers += 1
                if rollovers > max_context_rollovers:
                    raise MathSessionError("Astra context rollovers exceeded the safety cap") from None
                rounds = toolbox.quota.probe_rounds
                checkpoints = getattr(toolbox.store, "list_named_checkpoints", lambda: ())()
                active = f"probe-{rounds:04d}" if rounds else "immutable-round-zero"
                initial_input = _fresh_context_prompt(
                    successful_rounds=rounds,
                    active_checkpoint=active,
                )
                journal.append(
                    "fresh_context_handoff",
                    {
                        "reason": "request_input_guard",
                        "successful_probe_rounds": rounds,
                        "active_checkpoint": active,
                        "available_named_checkpoint_count": len(checkpoints),
                    },
                )
                continue

        if toolbox.quota.probe_rounds != config.rounds or not toolbox.finalized:
            raise MathSessionError("editor returned without the exact finalized ten-probe state")
        journal.append(
            "editor_terminal",
            {
                "response_id": editor_result.response_id,
                "output_text": editor_result.output_text,
                "segment_usage": editor_result.usage.as_dict(),
                "segment_cost_usd": str(editor_result.cost_usd),
                "credential_source": editor_result.credential_source.value,
                "segment_requests": editor_result.requests,
                "segment_tool_rounds": editor_result.tool_rounds,
                "continuation": editor_result.continuation.as_dict(),
            },
        )
        freeze, path = _freeze(run, condition, run_id, toolbox, journal)
        run.append_event(
            "trajectory_frozen",
            {
                "condition": condition,
                "run_id": run_id,
                "freeze_record": path.relative_to(run.root).as_posix(),
                "artifact_sha256": freeze["artifact_sha256"],
                "api_cost_usd": freeze["api_cost_usd"],
            },
        )
        return MathSessionResult(condition, run_id, freeze, path, editor_result)
    finally:
        probes = getattr(toolbox, "probes", None)
        close = getattr(probes, "close", None)
        try:
            if callable(close):
                close()
        finally:
            if factory_result.cleanup is not None:
                factory_result.cleanup()


__all__ = [
    "MathSessionError",
    "MathSessionFactoryResult",
    "MathSessionJournal",
    "MathSessionResult",
    "run_math_editor_session",
]
