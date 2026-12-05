"""Native production factory for the independent Qwen2.5 GGUF Q8 trajectory.

Importing this module performs no model load, generation, credential access, or
network request.  The public factory copies no historical editor state: every
store is rooted directly in :class:`MathStudyRun`'s immutable artifact copy.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from .budget import ABSOLUTE_STOP_USD, ASTRA_MODEL, BudgetManager
from .config import canonical_sha256, file_sha256
from .harness import EditorToolbox, ToolQuota, primary_tensor_eligible
from .openai_editor import OpenAIEditor
from .wsp_math_config import CONDITIONS, MathStudyConfig
from .wsp_math_prompts import STABLE_INSTRUCTIONS
from .wsp_math_run import MathRunStage, MathStudyRun
from .wsp_math_session import MathSessionFactoryResult


class MathProductionError(RuntimeError):
    """A native store, probe runner, or editor binding is unsafe."""


ASTRA_SMOKE_PREFIX = (
    "Authorized API access and serial function-tool transport smoke. "
    "Use only the declared protocol_smoke tool; do not discuss any model, dataset, "
    "checkpoint, experiment result, or credential."
)


@dataclasses.dataclass(frozen=True, slots=True)
class MathPracticeProbeBundle:
    """Train-only practice runner returned by a local backend builder."""

    runner: Any
    visible_manifest: Mapping[str, Any]
    settings: Mapping[str, Any]


ProbeBuilder = Callable[
    [MathStudyRun, str, Any, Path, str],
    MathPracticeProbeBundle,
]


def _native_work_directory(run: MathStudyRun, condition: str, *, resume: bool) -> Path:
    trajectory = run.root / "trajectories" / f"{condition}-r1"
    work = trajectory / "native"
    if not resume and trajectory.exists():
        raise MathProductionError(f"fresh trajectory directory already exists: {condition}")
    trajectory.mkdir(parents=True, exist_ok=True, mode=0o700)
    work.mkdir(parents=True, exist_ok=resume, mode=0o700)
    return work


def build_native_math_store(
    run: MathStudyRun,
    *,
    condition: str,
    resume: bool = False,
    ggml_bridge_path: str | Path | None = None,
) -> Any:
    """Construct one codec-verified store from the v2 run's immutable source."""

    if condition not in CONDITIONS:
        raise MathProductionError("condition is not a preregistered WSP trajectory")
    if run.stage is not MathRunStage.VALIDATED or run.state.get("heldout_opened") is not False:
        raise MathProductionError("native editor stores require validated, sealed run state")
    source = run.artifact_path(condition).resolve(strict=True)
    artifact = run.config.artifact(condition)
    expected_parent = run.root / "artifacts" / "original" / artifact.artifact_id
    try:
        source.relative_to(expected_parent.resolve(strict=True))
    except ValueError as exc:
        raise MathProductionError("native source escaped the run-owned immutable artifact") from exc
    if source.stat().st_size != artifact.source_size or file_sha256(source) != artifact.source_sha256:
        raise MathProductionError("native source differs from the preregistered immutable bytes")
    work = _native_work_directory(run, condition, resume=resume)

    from .formats.ggml_native import GGMLBridge, GGUFNativeTensorStore

    if ggml_bridge_path is None:
        # Reuse the already-pinned local bridge resolver; this does not load a
        # model or touch historical editor state.
        from .production import _default_ggml_bridge_path

        ggml_bridge_path = _default_ggml_bridge_path()
    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(ggml_bridge_path),
        work,
        artifact_id=artifact.artifact_id,
    )
    if getattr(store, "source_sha256", None) != artifact.source_sha256:
        raise MathProductionError("native no-op verification returned a different source digest")
    if getattr(store, "official_source_verified", None) is not True:
        raise MathProductionError("native store did not verify the official pinned layout")
    return store


def _expected_practice_settings(config: MathStudyConfig) -> Mapping[str, Any]:
    raw = config.raw.get("practice_probe")
    if not isinstance(raw, Mapping):
        raise MathProductionError("practice-probe preregistration is absent")
    return dict(raw)


def _validate_probe_bundle(
    config: MathStudyConfig,
    store: Any,
    bundle: MathPracticeProbeBundle,
) -> None:
    required_manifest = {
        "gsm8k_train_count",
        "math_train_count",
        "gsm8k_train_sha256",
        "math_train_sha256",
        "practice_prompt_protocol_sha256",
    }
    if set(bundle.visible_manifest) != required_manifest:
        raise MathProductionError("practice runner manifest is incomplete")
    serialized = json.dumps(
        {"manifest": bundle.visible_manifest, "settings": bundle.settings}, sort_keys=True
    ).lower()
    if "ifeval" in serialized or "aime" in serialized or "heldout" in serialized:
        raise MathProductionError("practice runner exposes forbidden non-training data")
    if dict(bundle.settings) != _expected_practice_settings(config):
        raise MathProductionError("practice runner decoding/seed settings differ from preregistration")
    runner = bundle.runner
    if not callable(getattr(runner, "run_selected", None)):
        raise MathProductionError("practice runner lacks adaptive train-ID selection")
    # VersionAwareLocalBackend is mandatory for packed stores, and the harness
    # independently checks both its protocol marker and object identity.
    backend = getattr(runner, "backend", None)
    if backend is None:
        raise MathProductionError("practice runner lacks its version-aware edited backend")
    if getattr(backend, "artifact_store", None) is not store:
        raise MathProductionError("practice runner is not bound to the native editing store")


def build_math_production_factory(
    run: MathStudyRun,
    *,
    condition: str,
    probe_builder: ProbeBuilder,
    resume: bool = False,
    ggml_bridge_path: str | Path | None = None,
) -> MathSessionFactoryResult:
    """Build a ten-round math-only toolbox without running a probe or API call."""

    if not callable(probe_builder):
        raise MathProductionError("a local train-only practice probe builder is required")
    store = build_native_math_store(
        run,
        condition=condition,
        resume=resume,
        ggml_bridge_path=ggml_bridge_path,
    )
    run_id = f"{run.config.study_id}:{condition}:r1"
    try:
        bundle = probe_builder(run, condition, store, run.artifact_path(condition).parent, run_id)
        if not isinstance(bundle, MathPracticeProbeBundle):
            raise MathProductionError("practice probe builder returned an invalid bundle")
        _validate_probe_bundle(run.config, store, bundle)
        descriptors = tuple(store.descriptors())
        eligible = sum(
            item.size
            for item in descriptors
            if item.editable and primary_tensor_eligible(item.name)
        )
        if eligible <= 0:
            raise MathProductionError("native store exposes no editable projection weights")
        editing = run.config.raw.get("editing")
        if not isinstance(editing, Mapping):
            raise MathProductionError("editing preregistration is absent")
        logical_fraction = float(editing.get("logical_edit_fraction_cap", -1))
        structured_cap = int(editing.get("max_structured_entries_per_proposal", -1))
        if logical_fraction != 0.25 or structured_cap != 5_000_000:
            raise MathProductionError("dense structured-edit allowance differs from preregistration")
        quota = ToolQuota(
            max_probe_rounds=run.config.rounds,
            max_sequences_per_round=run.config.probe_max_answered_problems,
            total_sequence_multiplier=run.config.probe_max_answered_problems,
            max_analysis_calls=int(editing["max_analysis_calls"]),
            max_commits=int(editing["max_commits"]),
            max_logical_edit_fraction=logical_fraction,
            strict_analysis_fraction=logical_fraction,
            max_sparse_entries_per_call=structured_cap,
            require_balanced_probe_pairs=False,
        )
        toolbox = EditorToolbox(
            store,
            bundle.runner,
            quota,
            total_non_embedding_weights=eligible,
        )
        artifact = run.config.artifact(condition)
        quantization: dict[str, Any] = {
            "condition": condition,
            "native_format": artifact.format,
            "artifact_id": artifact.artifact_id,
            "source_revision": artifact.source_revision,
            "source_sha256": artifact.source_sha256,
            "codec_id": getattr(store, "codec_id", None),
            "logical_edit_fraction_cap": logical_fraction,
            "max_structured_entries_per_proposal": structured_cap,
        }
        return MathSessionFactoryResult(
            toolbox=toolbox,
            quantization=quantization,
            visible_manifest=dict(bundle.visible_manifest),
        )
    except Exception:
        close = getattr(locals().get("bundle", None), "runner", None)
        close = getattr(close, "close", None)
        if callable(close):
            close()
        raise


def build_math_budget_manager(config: MathStudyConfig) -> BudgetManager:
    """Return the ledger-backed USD 30 experiment scope; make no reservation."""

    return BudgetManager(
        config.budget.ledger,
        experiment_id=config.study_id,
        experiment_cap_usd=Decimal(str(config.budget.subexperiment_cap_usd)),
    )


def build_astra_editor(
    config: MathStudyConfig,
    *,
    credentials: Any,
    budget: BudgetManager,
    client_factory: Callable[[str], Any] | None = None,
) -> OpenAIEditor:
    """Construct the exact editor from injected credentials without reading them."""

    if budget.experiment_id != config.study_id or budget.experiment_cap_usd != Decimal("30"):
        raise MathProductionError("budget manager is not the preregistered USD 30 scope")
    return OpenAIEditor(
        credentials,
        budget,
        phase="screen",
        model=config.editor.model,
        reasoning_effort=config.editor.reasoning_effort,
        max_request_input_tokens=config.editor.max_request_input_tokens,
        prompt_cache_key="wsp-math-q8-astra-20261129-v1",
        prompt_cache_retention=config.editor.prompt_cache_retention,
        stable_prompt_prefix=STABLE_INSTRUCTIONS,
        client_factory=client_factory,
    )


def build_astra_smoke_editor(
    config: MathStudyConfig,
    *,
    credentials: Any,
    budget: BudgetManager,
    client_factory: Callable[[str], Any] | None = None,
    sleep_function: Callable[[float], None] | None = None,
) -> OpenAIEditor:
    """Construct the minimal-cost Astra transport smoke editor."""

    if budget.experiment_id != config.study_id or budget.experiment_cap_usd != Decimal("30"):
        raise MathProductionError("smoke budget is not the preregistered USD 30 scope")
    return OpenAIEditor(
        credentials,
        budget,
        phase="screen",
        model=ASTRA_MODEL,
        reasoning_effort="max",
        max_request_input_tokens=config.editor.max_request_input_tokens,
        prompt_cache_key="wsp-math-q8-astra-access-smoke-v1",
        prompt_cache_retention="24h",
        stable_prompt_prefix=ASTRA_SMOKE_PREFIX,
        client_factory=client_factory,
        sleep_function=sleep_function,
    )


def _write_once_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    encoded = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if path.exists():
        if path.read_bytes() != encoded:
            raise MathProductionError(f"refusing to overwrite immutable evidence: {path.name}")
        return
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != encoded:
                raise MathProductionError(
                    f"immutable evidence was concurrently changed: {path.name}"
                ) from None
    finally:
        temporary.unlink(missing_ok=True)


def write_budget_preflight_evidence(
    run: MathStudyRun,
    budget: BudgetManager,
) -> Path:
    """Seal a live, chain-validated ledger snapshot before the first paid call."""

    config = run.config
    if run.stage is not MathRunStage.VALIDATED or run.state.get("heldout_opened") is not False:
        raise MathProductionError("budget preflight requires validated, sealed run state")
    if budget.experiment_id != config.study_id or budget.experiment_cap_usd != Decimal("30"):
        raise MathProductionError("budget manager is not scoped to this math experiment")
    snapshot = budget.snapshot()  # Parses/verifies the chain and adjacent anchor.
    if snapshot.active_reservations != 0 or snapshot.reserved_usd != 0:
        raise MathProductionError("an active or ambiguous ledger reservation blocks paid execution")
    if snapshot.experiment_reserved_usd != 0:
        raise MathProductionError("the math experiment already has an active reservation")
    cumulative_limit = Decimal(str(config.budget.cumulative_limit_usd))
    project_remaining = cumulative_limit - snapshot.committed_usd
    experiment_remaining = Decimal("30") - snapshot.experiment_committed_usd
    hard_cap = min(Decimal("30"), project_remaining)
    conservative = Decimal(str(config.budget.conservative_usd))
    if min(hard_cap, experiment_remaining) < conservative:
        raise MathProductionError("remaining budget cannot accommodate the conservative estimate")
    ledger_path = budget.ledger_path.resolve(strict=True)
    anchor_path = budget.anchor_path.resolve(strict=True)
    record = {
        "schema_version": 1,
        "study_id": config.study_id,
        "captured_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "chain_valid": True,
        "ledger_path": str(ledger_path),
        "ledger_sha256": file_sha256(ledger_path),
        "anchor_path": str(anchor_path),
        "anchor_sha256": file_sha256(anchor_path),
        "global_spent_usd": str(snapshot.spent_usd),
        "global_reserved_usd": str(snapshot.reserved_usd),
        "global_active_reservations": snapshot.active_reservations,
        "global_remaining_to_150_usd": str(project_remaining),
        "application_stop_usd": str(budget.app_stop_usd),
        "application_stop_remaining_usd": str(budget.app_stop_usd - snapshot.committed_usd),
        "absolute_stop_usd": str(ABSOLUTE_STOP_USD),
        "experiment_spent_usd": str(snapshot.experiment_spent_usd),
        "experiment_reserved_usd": str(snapshot.experiment_reserved_usd),
        "experiment_remaining_usd": str(experiment_remaining),
        "expected_cost_usd": [
            str(config.budget.expected_usd_low),
            str(config.budget.expected_usd_high),
        ],
        "conservative_cost_usd": str(config.budget.conservative_usd),
        "subexperiment_hard_cap_usd": str(hard_cap),
        "effective_remaining_cap_usd": str(min(hard_cap, experiment_remaining)),
        "no_active_ambiguous_reservations": True,
    }
    record["record_sha256"] = canonical_sha256(record)
    preflight_directory = run.root / "preflight"
    base = preflight_directory / "budget-before-first-paid-request.json"
    path = base
    if base.exists():
        try:
            existing = json.loads(base.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MathProductionError("existing budget preflight evidence is invalid") from exc
        if not isinstance(existing, Mapping):
            raise MathProductionError("existing budget preflight evidence is invalid")
        existing_body = dict(existing)
        existing_digest = existing_body.pop("record_sha256", None)
        if existing_digest != canonical_sha256(existing_body):
            raise MathProductionError("existing budget preflight evidence digest is invalid")
        live_binding = (
            existing.get("study_id") == config.study_id
            and existing.get("ledger_path") == str(ledger_path)
            and existing.get("ledger_sha256") == record["ledger_sha256"]
            and existing.get("anchor_path") == str(anchor_path)
            and existing.get("anchor_sha256") == record["anchor_sha256"]
            and existing.get("global_spent_usd") == record["global_spent_usd"]
            and existing.get("global_reserved_usd") == "0"
            and existing.get("experiment_spent_usd") == record["experiment_spent_usd"]
            and existing.get("experiment_reserved_usd") == "0"
            and existing.get("no_active_ambiguous_reservations") is True
        )
        if live_binding:
            # A crash after sealing but before the first request can safely reuse
            # this exact snapshot; no timestamp-dependent rewrite is attempted.
            return base
        # Preserve stale valid evidence and publish a new immutable snapshot.
        # This can occur if unrelated project spend lands between a crashed
        # preflight and its first request.
        for index in range(2, 1_000):
            candidate = preflight_directory / (
                f"budget-before-first-paid-request-{index:04d}.json"
            )
            if not candidate.exists():
                path = candidate
                break
        else:
            raise MathProductionError("budget preflight retry namespace is exhausted")
    _write_once_json(path, record)
    return path


def run_astra_access_smoke(
    run: MathStudyRun,
    editor: OpenAIEditor,
) -> Path:
    """Make one tiny paid Astra access/tool smoke, but no target-model probe."""

    path = run.root / "preflight" / "astra-access-smoke.json"
    if path.exists():
        return path
    if (
        editor.model != ASTRA_MODEL
        or editor.reasoning_effort != "max"
        or editor.stable_prompt_prefix != ASTRA_SMOKE_PREFIX
        or editor.max_request_input_tokens != run.config.editor.max_request_input_tokens
        or editor.budget.experiment_id != run.config.study_id
        or editor.budget.experiment_cap_usd != Decimal("30")
    ):
        raise MathProductionError("Astra smoke editor differs from the sealed protocol")
    budget_record = write_budget_preflight_evidence(run, editor.budget)
    nonce = canonical_sha256(
        {"study_id": run.config.study_id, "purpose": "astra-access-smoke-v1"}
    )[:24]
    called: list[str] = []

    def handler(arguments: Mapping[str, Any]) -> Mapping[str, Any]:
        if arguments != {"nonce": nonce}:
            raise MathProductionError("Astra smoke returned the wrong nonce")
        called.append(nonce)
        return {"ok": True, "nonce": nonce}

    tools = (
        {
            "type": "function",
            "name": "protocol_smoke",
            "description": "Return the supplied opaque nonce once to verify serial tool transport.",
            "parameters": {
                "type": "object",
                "properties": {"nonce": {"type": "string", "const": nonce}},
                "required": ["nonce"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    )
    events: list[Mapping[str, Any]] = []
    result = editor.run(
        "Call protocol_smoke exactly once with its declared nonce, then reply only OK.",
        tools=tools,
        tool_handlers={"protocol_smoke": handler},
        max_output_tokens=256,
        max_tool_rounds=2,
        event_sink=lambda event: events.append(dict(event)),
    )
    if called != [nonce]:
        raise MathProductionError("Astra access smoke did not complete the serial tool call")
    # The smoke transcript contains only the opaque nonce and token accounting.
    body = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "status": "pass",
        "editor_model": editor.model,
        "reasoning_effort": editor.reasoning_effort,
        "max_output_tokens": 256,
        "target_model_forward_passes": 0,
        "wsp_conditions_consumed": 0,
        "tool_called": True,
        "nonce_sha256": hashlib.sha256(nonce.encode()).hexdigest(),
        "response_id_sha256": hashlib.sha256(result.response_id.encode()).hexdigest(),
        "usage": result.usage.as_dict(),
        "cost_usd": str(result.cost_usd),
        "requests": result.requests,
        "tool_rounds": result.tool_rounds,
        "budget_preflight_sha256": file_sha256(budget_record),
        "budget_preflight_record": budget_record.relative_to(run.root).as_posix(),
        "event_types": [str(event.get("type")) for event in events],
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    record = {**body, "record_sha256": canonical_sha256(body)}
    _write_once_json(path, record)
    run.append_event(
        "astra_access_smoke_passed",
        {
            "record": path.relative_to(run.root).as_posix(),
            "record_sha256": file_sha256(path),
            "cost_usd": str(result.cost_usd),
            "target_model_forward_passes": 0,
        },
    )
    return path


def require_astra_access_smoke(run: MathStudyRun) -> Mapping[str, Any]:
    path = run.root / "preflight" / "astra-access-smoke.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MathProductionError("paid Astra access smoke has not passed") from exc
    body = dict(record)
    digest = body.pop("record_sha256", None)
    if (
        digest != canonical_sha256(body)
        or record.get("study_id") != run.config.study_id
        or record.get("status") != "pass"
        or record.get("editor_model") != ASTRA_MODEL
        or record.get("reasoning_effort") != "max"
        or record.get("target_model_forward_passes") != 0
        or record.get("wsp_conditions_consumed") != 0
        or record.get("tool_called") is not True
        or not isinstance(record.get("usage"), Mapping)
        or not isinstance(record.get("requests"), int)
        or record.get("requests", 0) < 2
    ):
        raise MathProductionError("Astra access smoke evidence is invalid")
    relative_budget_path = record.get(
        "budget_preflight_record", "preflight/budget-before-first-paid-request.json"
    )
    if not isinstance(relative_budget_path, str):
        raise MathProductionError("Astra smoke budget binding path is invalid")
    budget_path = (run.root / relative_budget_path).resolve()
    try:
        budget_path.relative_to((run.root / "preflight").resolve())
    except ValueError as exc:
        raise MathProductionError("Astra smoke budget binding escaped preflight") from exc
    if (
        not budget_path.is_file()
        or record.get("budget_preflight_sha256") != file_sha256(budget_path)
    ):
        raise MathProductionError("Astra smoke is not bound to sealed budget preflight evidence")
    return record


__all__ = [
    "MathPracticeProbeBundle",
    "MathProductionError",
    "ASTRA_SMOKE_PREFIX",
    "build_astra_editor",
    "build_astra_smoke_editor",
    "build_math_budget_manager",
    "build_math_production_factory",
    "build_native_math_store",
    "require_astra_access_smoke",
    "run_astra_access_smoke",
    "write_budget_preflight_evidence",
]
