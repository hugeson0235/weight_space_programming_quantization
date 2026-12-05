"""Command-line entry point for the staged WSP quantization study."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import importlib.util
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .artifacts import ARTIFACT_MANIFESTS, build_download_plan
from .budget import BudgetManager, BudgetPhase
from .checkpoint_evidence import (
    checkpoint_measurement_completeness,
    checkpoint_report_markdown,
    checkpoint_report_rows,
    checkpoint_uncertainty_rows,
    native_editability_gate_rows,
    runtime_manifest_rows,
    visible_baseline_completeness,
    visible_baseline_progress_rows,
    visible_baseline_report_rows,
)
from .config import file_sha256, load_model_config, load_study_config
from .data_prep import prepare_pinned_data
from .datasets import generate_synthetic_ifeval, write_jsonl_atomic
from .downloads import download_pinned_artifacts, required_bytes, verify_materialized_artifacts
from .evaluation import FinalEvaluator
from .experiment import RunStage, StudyRun
from .final_generation import load_final_predictions, run_final_predictions
from .openai_editor import OpenAIEditor
from .reporting import build_report, report_to_json, report_to_markdown
from .secrets import load_openai_credentials
from .session import EditorFactoryResult, evaluate_published_checkpoint, run_editor_session
from .stats import PairedItemResult

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENT_CONFIG = PACKAGE_ROOT / "configs" / "experiment.yaml"
DEFAULT_MODEL_CONFIG = PACKAGE_ROOT / "configs" / "models.yaml"


def _json_default(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "value"):
        return value.value
    return str(value)


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=_json_default))


def _study_config(args: argparse.Namespace):
    return load_study_config(args.config)


def command_doctor(args: argparse.Namespace) -> int:
    study = _study_config(args)
    models = load_model_config(args.models)
    optional = {
        name: importlib.util.find_spec(name) is not None
        for name in (
            "openai",
            "torch",
            "transformers",
            "datasets",
            "huggingface_hub",
            "safetensors",
            "gguf",
            "lm_eval",
            "llama_cpp",
        )
    }
    secret_status: Mapping[str, Any]
    try:
        credentials = load_openai_credentials(study.editor.secret_file)
        secret_status = {
            "valid_owner_only_file": True,
            "primary_configured": True,
            "course_fallback_configured": credentials.has_course,
        }
    except Exception as exc:
        secret_status = {
            "valid_owner_only_file": False,
            "error": str(exc),
        }
    gpu: Mapping[str, Any] = {"available": False}
    if optional["torch"]:
        import torch

        if torch.cuda.is_available():
            gpu = {
                "available": True,
                "count": torch.cuda.device_count(),
                "name": torch.cuda.get_device_name(0),
                "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            }
    disk = shutil.disk_usage(Path.cwd())
    result = {
        "study_id": study.study_id,
        "config_fingerprint": study.fingerprint,
        "models": len(models),
        "budget": {
            "planned_usd": study.budget.planned_total_usd,
            "application_stop_usd": study.budget.application_stop_usd,
            "absolute_limit_usd": study.budget.absolute_limit_usd,
        },
        "secret": secret_status,
        "optional_dependencies": optional,
        "gpu": gpu,
        "disk": {"free_bytes": disk.free, "artifact_payload_bytes": required_bytes()},
    }
    _print_json(result)
    return 0 if secret_status.get("valid_owner_only_file") else 2


def command_plan(args: argparse.Namespace) -> int:
    study = _study_config(args)
    temporary_root = Path(args.run) if args.run else None
    rows = []
    checkpoint_counts = {horizon: 0 for horizon in study.checkpoint_measurements.horizons}
    for phase in study.phases:
        condition_count = study.phase_condition_count(phase.name)
        paths_at_target = condition_count * phase.replicates
        predecessor = None if phase.continues_from is None else study.phase(phase.continues_from)
        continued_replicates = (
            0 if predecessor is None else min(phase.replicates, predecessor.replicates)
        )
        continued_paths = condition_count * continued_replicates
        fresh_paths = paths_at_target - continued_paths
        start_round = 0 if predecessor is None else predecessor.rounds
        continued_measurements = (
            []
            if predecessor is None
            else [
                horizon
                for horizon in study.checkpoint_measurements.horizons
                if start_round < horizon <= phase.rounds
            ]
        )
        fresh_measurements = (
            []
            if fresh_paths == 0
            else [
                horizon
                for horizon in study.checkpoint_measurements.horizons
                if horizon <= phase.rounds
            ]
        )
        for horizon in continued_measurements:
            checkpoint_counts[horizon] += continued_paths
        for horizon in fresh_measurements:
            checkpoint_counts[horizon] += fresh_paths
        rows.append(
            {
                "phase": phase.name,
                "conditions": condition_count,
                "replicates": phase.replicates,
                "cumulative_target_round": phase.rounds,
                "continues_from": phase.continues_from,
                "paths_at_target": paths_at_target,
                "continued_paths": continued_paths,
                "fresh_independent_starts": fresh_paths,
                "extension_rounds_per_continued_path": (
                    None if predecessor is None else phase.rounds - start_round
                ),
                "checkpoint_cost_per_path_usd": study.budget.checkpoint_cost(phase.rounds),
                "new_measurements_for_continued_paths": continued_measurements,
                "new_measurements_for_fresh_paths": fresh_measurements,
                "planned_incremental_usd": study.phase_planned_cost_usd(phase.name),
                "hard_cap_usd": study.budget.phase_cap(phase.name),
            }
        )
    _print_json(
        {
            "study_id": study.study_id,
            "run": str(temporary_root) if temporary_root else None,
            "round_semantics": (
                "one round is one successful target-model probe pass; "
                "checkpoints are cumulative"
            ),
            "tool_interaction_call_cap": study.editor.tool_interaction_call_cap,
            "max_sequences_per_probe_pass": study.editor.max_sequences_per_round,
            "phases": rows,
            "planned_checkpoint_records": {
                str(horizon): checkpoint_counts[horizon]
                for horizon in study.checkpoint_measurements.horizons
            },
            "planned_total_usd": sum(item["planned_incremental_usd"] for item in rows),
            "combined_phase_caps_usd": sum(
                study.budget.phase_cap(phase.name) for phase in study.phases
            ),
            "application_stop_usd": study.budget.application_stop_usd,
            "absolute_limit_usd": study.budget.absolute_limit_usd,
        }
    )
    return 0


def command_init(args: argparse.Namespace) -> int:
    run = StudyRun.create(
        args.run,
        experiment_config=args.config,
        model_config=args.models,
    )
    _print_json({"run": str(run.root), "stage": run.stage.value, "study_id": run.config.study_id})
    return 0


def command_status(args: argparse.Namespace) -> int:
    run = StudyRun(args.run)
    run.assert_preregistration_integrity()
    run.verify_event_chain()
    _print_json(run.state)
    return 0


def command_advance(args: argparse.Namespace) -> int:
    run = StudyRun(args.run)
    target = RunStage(args.stage)
    if args.evidence:
        evidence_path = Path(args.evidence)
        with evidence_path.open("r", encoding="utf-8") as handle:
            evidence = json.load(handle)
        if not isinstance(evidence, Mapping):
            raise ValueError("Evidence JSON must be an object")
        sealed = StudyRun.seal_evidence(evidence)
    else:
        sealed = run.derive_transition_evidence(target)
    run.advance(target, sealed)
    _print_json({"stage": run.stage.value})
    return 0


def command_artifacts_plan(args: argparse.Namespace) -> int:
    plan = build_download_plan(
        Path(args.destination).expanduser().resolve(),
        args.artifact or None,
        include_optional=args.include_optional,
    )
    _print_json(
        {
            "total_bytes": sum(item.expected_size for item in plan),
            "files": [
                {
                    "artifact": item.artifact_id,
                    "repo": item.repo_id,
                    "revision": item.revision,
                    "filename": item.filename,
                    "destination": str(item.destination),
                    "expected_size": item.expected_size,
                    "expected_sha256": item.expected_sha256,
                }
                for item in plan
            ],
        }
    )
    return 0


def command_artifacts_download(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("Refusing network/download writes without --execute")
    records = download_pinned_artifacts(
        args.destination,
        args.artifact or None,
        include_optional=args.include_optional,
    )
    _print_json({"verified": len(records), "records": records})
    return 0


def command_artifacts_verify(args: argparse.Namespace) -> int:
    records = verify_materialized_artifacts(
        args.destination,
        args.artifact or None,
        include_optional=args.include_optional,
    )
    _print_json({"verified": len(records), "records": records})
    return 0


def command_auxiliary_manifest(args: argparse.Namespace) -> int:
    """Seal already materialized local tokenizer/config files for one artifact."""

    if not args.execute:
        raise RuntimeError("Refusing run-evidence writes without --execute")
    from .production import write_auxiliary_manifest

    run = StudyRun(args.run)
    path = write_auxiliary_manifest(run, args.artifact)
    _print_json({"artifact": args.artifact, "manifest": str(path)})
    return 0


def command_visible_baselines(args: argparse.Namespace) -> int:
    """Run local visible-development baselines without opening final data."""

    if not args.execute:
        raise RuntimeError("Refusing model execution/run-evidence writes without --execute")
    run = StudyRun(args.run)
    if args.continue_matrix:
        from .baseline_orchestration import continue_visible_baseline_matrix

        def emit(event: Mapping[str, Any]) -> None:
            print(
                "[visible-baseline-orchestrator] "
                + json.dumps(event, sort_keys=True, default=_json_default),
                file=sys.stderr,
                flush=True,
            )

        status = continue_visible_baseline_matrix(run, event_sink=emit)
        _print_json(
            {
                "run": str(run.root),
                "matrix": status,
                "final_data_opened": False,
                "editor_api_calls": 0,
            }
        )
        return 0

    from .production import run_visible_baselines

    results = run_visible_baselines(run, conditions=args.condition or None)
    _print_json(
        {
            "run": str(run.root),
            "completed": [
                {
                    "condition": item["condition"],
                    "metrics": item["metrics"],
                    "macro_accuracy": item["macro_accuracy"],
                    "runtime_id": item["runtime_id"],
                }
                for item in results
            ],
            "final_data_opened": False,
        }
    )
    return 0


def command_visible_baseline_status(args: argparse.Namespace) -> int:
    """Validate and report the local visible-baseline matrix without model loading."""

    from .baseline_orchestration import visible_baseline_matrix_status

    run = StudyRun(args.run)
    _print_json(visible_baseline_matrix_status(run))
    return 0


def command_import_visible_baselines(args: argparse.Namespace) -> int:
    """Validate and optionally publish an explicit baseline rebind."""

    from .baseline_import import import_visible_baselines

    result = import_visible_baselines(
        StudyRun(args.source),
        StudyRun(args.destination),
        execute=args.execute,
    )
    _print_json(result)
    return 0


def command_archive_incomplete_editor_attempt(args: argparse.Namespace) -> int:
    """Validate and optionally archive one preterminal editor attempt."""

    from .editor_attempt_archive import archive_incomplete_editor_attempt

    result = archive_incomplete_editor_attempt(
        StudyRun(args.run),
        args.session,
        reason=args.reason,
        execute=args.execute,
    )
    _print_json(result)
    return 0


def command_native_gates(args: argparse.Namespace) -> int:
    """Run exact local packed-format admission gates without model inference."""

    if not args.execute:
        raise RuntimeError("Refusing native-gate execution/run-evidence writes without --execute")
    from .production import run_native_editability_gates

    run = StudyRun(args.run)
    records = run_native_editability_gates(run, conditions=args.condition or None)
    _print_json(
        {
            "run": str(run.root),
            "records": [
                {
                    "condition": record["condition"],
                    "status": record["gate"]["status"],
                    "record_id": record["record_id"],
                    "path": str(
                        run.root / "native_editability_gates" / f"{record['condition']}.json"
                    ),
                }
                for record in records
            ],
        }
    )
    return 0


def command_budget(args: argparse.Namespace) -> int:
    snapshot = BudgetManager(args.ledger).snapshot() if args.ledger else BudgetManager().snapshot()
    _print_json(snapshot)
    return 0


def command_generate_ifeval(args: argparse.Namespace) -> int:
    output = Path(args.output).expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {output}; pass --overwrite")
    examples = generate_synthetic_ifeval(args.count, seed=args.seed)
    write_jsonl_atomic(output, examples)
    _print_json({"path": str(output), "count": len(examples), "seed": args.seed})
    return 0


def command_prepare_data(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("Refusing benchmark downloads/final-data writes without --execute")
    manifest = prepare_pinned_data(args.output, seed=args.seed)
    if args.run:
        run = StudyRun(args.run)
        fingerprints = run.record_dataset_manifest(
            Path(args.output).expanduser().resolve() / "dataset-manifest.json"
        )
        manifest = {**dict(manifest), "registered_fingerprints": dict(fingerprints)}
    _print_json(manifest)
    return 0


def command_api_smoke(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("Refusing a paid API call without --execute")
    study = _study_config(args)
    credentials = load_openai_credentials(study.editor.secret_file)
    budget = BudgetManager(
        phase_caps={item.name: item.cap_usd for item in study.budget.phases},
        app_stop_usd=study.budget.application_stop_usd,
        absolute_stop_usd=study.budget.absolute_limit_usd,
    )
    editor = OpenAIEditor(
        credentials,
        budget,
        phase=BudgetPhase.PILOT,
        model=study.editor.model,
        reasoning_effort=study.editor.reasoning_effort,
        max_request_input_tokens=study.editor.max_request_input_tokens,
    )
    tools = [
        {
            "type": "function",
            "name": "harness_ping",
            "description": "Return a fixed local harness health response.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            "strict": True,
        }
    ]
    result = editor.run(
        "Call harness_ping exactly once, then state that the harness is ready.",
        tools=tools,
        tool_handlers={"harness_ping": lambda _: {"status": "ready"}},
        instructions="This is a minimal tool-protocol smoke test. Do not do any other work.",
        max_output_tokens=512,
        max_tool_rounds=2,
    )
    _print_json(
        {
            "model": study.editor.model,
            "response_id": result.response_id,
            "credential_source": result.credential_source.value,
            "requests": result.requests,
            "tool_rounds": result.tool_rounds,
            "usage": result.usage.as_dict(),
            "cost_usd": str(result.cost_usd),
            "output": result.output_text,
        }
    )
    return 0


def _load_factory(specification: str):
    if ":" not in specification:
        raise ValueError("Factory must use module:function syntax")
    module_name, function_name = specification.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name, None)
    if not callable(factory):
        raise ValueError(f"Factory is not callable: {specification}")
    return factory


def command_run_editor(args: argparse.Namespace) -> int:
    if not args.execute:
        raise RuntimeError("Refusing a paid editor session without --execute")
    run = StudyRun(args.run)
    factory = _load_factory(args.toolbox_factory)
    produced = factory(
        run=run,
        phase=args.phase,
        condition=args.condition,
        replicate=args.replicate,
    )
    if not isinstance(produced, EditorFactoryResult):
        raise TypeError("Toolbox factory must return EditorFactoryResult")
    result, path = run_editor_session(
        run,
        produced,
        phase=args.phase,
        condition=args.condition,
        replicate=args.replicate,
        resume_checkpoint=args.resume_checkpoint,
        target_rounds=args.target_rounds,
        probe_sequence_cap=args.probe_sequence_cap,
    )
    with path.open("r", encoding="utf-8") as handle:
        session_evidence = json.load(handle)
    _print_json(
        {
            "evidence": str(path),
            "checkpoint": session_evidence.get("checkpoint"),
            "checkpoints": session_evidence.get("checkpoints", []),
            "response_id": result.response_id,
            "usage": result.usage.as_dict(),
            "cost_usd": str(result.cost_usd),
        }
    )
    return 0


def command_evaluate_checkpoint(args: argparse.Namespace) -> int:
    """Recover and locally evaluate a published checkpoint; never call OpenAI."""

    run = StudyRun(args.run)
    factory = _load_factory(args.toolbox_factory)
    produced = factory(
        run=run,
        phase=args.phase,
        condition=args.condition,
        replicate=args.replicate,
    )
    if not isinstance(produced, EditorFactoryResult):
        raise TypeError("Toolbox factory must return EditorFactoryResult")
    path = evaluate_published_checkpoint(
        run,
        produced,
        phase=args.phase,
        condition=args.condition,
        replicate=args.replicate,
        checkpoint_record=args.checkpoint,
        restore=True,
    )
    _print_json(
        {
            "evidence": str(path),
            "sha256": file_sha256(path),
            "paid_api_calls": 0,
        }
    )
    return 0


def command_select(args: argparse.Namespace) -> int:
    run = StudyRun(args.run)
    selected = run.select_and_record_candidates(count=args.count)
    _print_json({"selected": selected})
    return 0


def command_freeze(args: argparse.Namespace) -> int:
    run = StudyRun(args.run)
    with Path(args.patches).open("r", encoding="utf-8") as handle:
        patches = json.load(handle)
    if not isinstance(patches, list) or not all(isinstance(item, Mapping) for item in patches):
        raise ValueError("Patch input must be a JSON array of objects")
    run.record_frozen_patches(patches)
    _print_json({"recorded": len(patches), "stage": run.stage.value})
    return 0


def command_final_generate(args: argparse.Namespace) -> int:
    """Generate/resume one artifact-bound final prediction journal."""

    if not args.execute:
        raise RuntimeError("Refusing to open final data or run inference without --execute")
    run = StudyRun(args.run)
    path = run_final_predictions(
        run,
        format_id=args.format_id,
        arm=args.arm,
        task=args.task,
    )
    sealed = load_final_predictions(
        run,
        format_id=args.format_id,
        arm=args.arm,
        task=args.task,
    )
    _print_json(
        {
            "manifest": str(path),
            "manifest_sha256": sealed.manifest_sha256,
            "format_id": sealed.format_id,
            "arm": sealed.arm,
            "task": sealed.task,
            "predictions": len(sealed.predictions),
            "measurement_scope": sealed.provenance.measurement_scope,
            "paid_api_calls": 0,
        }
    )
    return 0


def command_final_score(args: argparse.Namespace) -> int:
    """Consume one sealed final prediction journal through the official scorer."""

    if not args.execute:
        raise RuntimeError("Refusing to open final data or consume a final score without --execute")
    run = StudyRun(args.run)
    evaluator = FinalEvaluator(run)
    lock = evaluator.lock_registered_dataset(args.task)
    if args.task == "gsm8k":
        result = evaluator.score_gsm8k_artifact(
            lock.name,
            format_id=args.format_id,
            arm=args.arm,
        )
    else:
        result = evaluator.score_ifeval_artifact(
            lock.name,
            format_id=args.format_id,
            arm=args.arm,
        )
    _print_json(
        {
            "format_id": result.format_id,
            "arm": result.arm,
            "task": result.task,
            "metrics": result.metrics,
            "measurement_scope": result.measurement_scope,
            "generation_telemetry": result.generation_telemetry,
            "provenance_fingerprint": result.provenance_fingerprint,
            "paid_api_calls": 0,
        }
    )
    return 0


def command_report(args: argparse.Namespace) -> int:
    rows: list[PairedItemResult] = []
    final_generation_measurements: Mapping[str, object] | None = None
    planned_formats = None
    family_size = None
    confirmatory = False
    dataset_fingerprints = None
    if args.run:
        if args.input is not None:
            raise ValueError(
                "Confirmatory reports derive rows from the run; do not supply input JSONL"
            )
        run = StudyRun(args.run)
        if run.stage is not RunStage.FINAL_COMPLETE:
            raise ValueError("Confirmatory reporting requires a final_complete study run")
        model_ids = set(load_model_config(run.root / "preregistration" / "models.yaml"))
        quantization_ids = model_ids - {"bf16", "gguf_fp16"}
        family_size = len(quantization_ids)
        confirmatory = True
        dataset_fingerprints = run.final_dataset_fingerprints()
        evaluator = FinalEvaluator(run)
        rows.extend(evaluator.paired_results())
        final_generation_measurements = evaluator.final_generation_measurements()
        planned_formats = sorted({row.format_id for row in rows})
        if len(quantization_ids) != 9 or not set(planned_formats).issubset(quantization_ids):
            raise ValueError("Run does not contain the locked nine-quantization family")
    else:
        if args.input is None:
            raise ValueError("Exploratory reporting requires an input JSONL file")
        with Path(args.input).open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(PairedItemResult.from_mapping(json.loads(line)))
                except Exception as exc:
                    raise ValueError(f"Invalid record at line {line_number}") from exc
    report = build_report(
        rows,
        n_resamples=args.bootstrap_samples,
        seed=args.seed,
        planned_formats=planned_formats,
        holm_family_size=family_size,
        confirmatory=confirmatory,
        expected_dataset_fingerprints=dataset_fingerprints,
    )
    if final_generation_measurements is not None:
        report["final_generation_measurements"] = final_generation_measurements
    rendered = (
        report_to_markdown(report, title=args.title)
        if args.format == "markdown"
        else report_to_json(report)
    )
    if args.output:
        output = Path(args.output).expanduser().resolve()
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output}; pass --overwrite")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        _print_json({"output": str(output), "groups": len(report["groups"])})
    else:
        print(rendered, end="")
    return 0


def command_checkpoint_report(args: argparse.Namespace) -> int:
    """Render validated aggregate learning curves without hidden item rows."""

    run = StudyRun(args.run)
    if args.format == "json":
        rendered = (
            json.dumps(
                {
                    "visible_baseline_completeness": visible_baseline_completeness(run),
                    "visible_baseline_progress_rows": visible_baseline_progress_rows(run),
                    "visible_baseline_rows": visible_baseline_report_rows(run),
                    "completeness": checkpoint_measurement_completeness(run),
                    "native_editability_gates": native_editability_gate_rows(run),
                    "runtime_manifests": runtime_manifest_rows(run),
                    "checkpoint_rows": checkpoint_report_rows(run),
                    "checkpoint_uncertainty_rows": checkpoint_uncertainty_rows(run),
                },
                indent=2,
                sort_keys=True,
                default=_json_default,
            )
            + "\n"
        )
    else:
        rendered = checkpoint_report_markdown(run)
    if args.output:
        output = Path(args.output).expanduser().resolve()
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output}; pass --overwrite")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        _print_json({"output": str(output)})
    else:
        print(rendered, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wspq", description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_EXPERIMENT_CONFIG))
    parser.add_argument("--models", default=str(DEFAULT_MODEL_CONFIG))
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "doctor", help="Validate config, secrets, hardware, and dependencies"
    ).set_defaults(func=command_doctor)
    plan = subparsers.add_parser("plan", help="Show the locked phase/session budget")
    plan.add_argument("--run")
    plan.set_defaults(func=command_plan)

    initialize = subparsers.add_parser("init", help="Create an immutable study run")
    initialize.add_argument("run")
    initialize.set_defaults(func=command_init)
    status = subparsers.add_parser("status", help="Verify and show run state")
    status.add_argument("run")
    status.set_defaults(func=command_status)
    advance = subparsers.add_parser("advance", help="Advance one staged gate with JSON evidence")
    advance.add_argument("run")
    advance.add_argument(
        "stage", choices=[item.value for item in RunStage if item is not RunStage.PREREGISTERED]
    )
    advance.add_argument(
        "evidence",
        nargs="?",
        help="External evidence JSON; omit for run-derived editor/patch gates",
    )
    advance.set_defaults(func=command_advance)

    artifacts = subparsers.add_parser(
        "artifacts", help="Plan, download, or verify pinned artifacts"
    )
    artifact_sub = artifacts.add_subparsers(dest="artifact_command", required=True)
    for name, function in (
        ("plan", command_artifacts_plan),
        ("download", command_artifacts_download),
        ("verify", command_artifacts_verify),
    ):
        item = artifact_sub.add_parser(name)
        item.add_argument("destination")
        item.add_argument("--artifact", action="append", choices=sorted(ARTIFACT_MANIFESTS))
        item.add_argument("--include-optional", action="store_true")
        if name == "download":
            item.add_argument("--execute", action="store_true")
        item.set_defaults(func=function)

    auxiliary = subparsers.add_parser(
        "auxiliary-manifest",
        help="Seal run-owned safetensors tokenizer/config auxiliaries",
    )
    auxiliary.add_argument("run")
    auxiliary.add_argument(
        "artifact",
        choices=["bf16", "awq", "gptq_int4", "gptq_int8"],
    )
    auxiliary.add_argument("--execute", action="store_true")
    auxiliary.set_defaults(func=command_auxiliary_manifest)

    baseline_status = subparsers.add_parser(
        "visible-baseline-status",
        help="Validate and report visible-baseline results and resumable journals",
    )
    baseline_status.add_argument("run")
    baseline_status.set_defaults(func=command_visible_baseline_status)

    baseline_import = subparsers.add_parser(
        "import-visible-baselines",
        help="Validate or execute a write-once deterministic baseline rebind",
    )
    baseline_import.add_argument("source")
    baseline_import.add_argument("destination")
    baseline_import.add_argument("--execute", action="store_true")
    baseline_import.set_defaults(func=command_import_visible_baselines)

    attempt_archive = subparsers.add_parser(
        "archive-incomplete-editor-attempt",
        help="Archive a validated preterminal attempt before a fresh planned retry",
    )
    attempt_archive.add_argument("run")
    attempt_archive.add_argument("session")
    attempt_archive.add_argument(
        "--reason",
        required=True,
        help="Short non-secret operator explanation recorded in the manifest/event",
    )
    attempt_archive.add_argument("--execute", action="store_true")
    attempt_archive.set_defaults(func=command_archive_incomplete_editor_attempt)

    baselines = subparsers.add_parser(
        "visible-baselines",
        help="Generate write-once visible local baselines, one resident model at a time",
    )
    baselines.add_argument("run")
    baseline_selection = baselines.add_mutually_exclusive_group()
    baseline_selection.add_argument(
        "--condition",
        action="append",
        choices=[
            "bf16",
            "gguf_q2_k",
            "gguf_q3_k_m",
            "gguf_q4_k_m",
            "gguf_q5_k_m",
            "gguf_q6_k",
            "gguf_q8_0",
            "gguf_fp16",
            "awq_int4",
            "gptq_int4",
            "gptq_int8",
        ],
        help="Limit the run; BF16 must already exist before a condition-only run",
    )
    baseline_selection.add_argument(
        "--continue",
        dest="continue_matrix",
        action="store_true",
        help="Fail-fast, then resume every missing condition in registered order",
    )
    baselines.add_argument("--execute", action="store_true")
    baselines.set_defaults(func=command_visible_baselines, continue_matrix=False)

    native_gates = subparsers.add_parser(
        "native-gates",
        help="Run and seal exact source-specific packed-editability gates",
    )
    native_gates.add_argument("run")
    native_gates.add_argument(
        "--condition",
        action="append",
        choices=[
            "bf16",
            "gguf_q2_k",
            "gguf_q3_k_m",
            "gguf_q4_k_m",
            "gguf_q5_k_m",
            "gguf_q6_k",
            "gguf_q8_0",
            "gguf_fp16",
            "awq_int4",
            "gptq_int4",
            "gptq_int8",
        ],
    )
    native_gates.add_argument("--execute", action="store_true")
    native_gates.set_defaults(func=command_native_gates)

    budget = subparsers.add_parser("budget", help="Show the append-only API spend ledger")
    budget.add_argument("--ledger")
    budget.set_defaults(func=command_budget)
    synthetic = subparsers.add_parser("generate-ifeval", help="Create synthetic instruction probes")
    synthetic.add_argument("output")
    synthetic.add_argument("--count", type=int, default=1536)
    synthetic.add_argument("--seed", type=int, default=20261126)
    synthetic.add_argument("--overwrite", action="store_true")
    synthetic.set_defaults(func=command_generate_ifeval)
    prepare_data = subparsers.add_parser(
        "prepare-data", help="Download pinned benchmarks and create locked splits"
    )
    prepare_data.add_argument("output")
    prepare_data.add_argument("--seed", type=int, default=20261126)
    prepare_data.add_argument("--execute", action="store_true")
    prepare_data.add_argument("--run", help="Register final split locks in this study run")
    prepare_data.set_defaults(func=command_prepare_data)

    smoke = subparsers.add_parser("api-smoke", help="Make one minimal paid Sol tool-call test")
    smoke.add_argument("--execute", action="store_true")
    smoke.set_defaults(func=command_api_smoke)
    editor = subparsers.add_parser("run-editor", help="Run one paid preregistered editor session")
    editor.add_argument("run")
    editor.add_argument("phase", choices=["pilot", "screen", "confirm"])
    editor.add_argument("condition")
    editor.add_argument("replicate", type=int)
    editor.add_argument(
        "--toolbox-factory",
        default="wsp_quant.production:production_toolbox_factory",
        help="module:function returning EditorFactoryResult",
    )
    editor.add_argument(
        "--resume-checkpoint",
        help="Explicit parent checkpoint record (normally derived from preregistration)",
    )
    editor.add_argument(
        "--target-rounds",
        type=int,
        help="Assert the preregistered cumulative successful-probe target",
    )
    editor.add_argument(
        "--probe-sequence-cap",
        type=int,
        help=(
            "Opt-in per-call sequence ceiling no greater than the preregistered cap; "
            "the effective value is bound into checkpoint and session evidence"
        ),
    )
    editor.add_argument("--execute", action="store_true")
    editor.set_defaults(func=command_run_editor)
    checkpoint_eval = subparsers.add_parser(
        "evaluate-checkpoint",
        help="Restore and locally evaluate one published checkpoint (no paid API call)",
    )
    checkpoint_eval.add_argument("run")
    checkpoint_eval.add_argument("phase", choices=["pilot", "screen", "confirm"])
    checkpoint_eval.add_argument("condition")
    checkpoint_eval.add_argument("replicate", type=int)
    checkpoint_eval.add_argument("checkpoint")
    checkpoint_eval.add_argument(
        "--toolbox-factory",
        default="wsp_quant.production:production_checkpoint_evaluation_toolbox_factory",
        help="module:function returning EditorFactoryResult",
    )
    checkpoint_eval.set_defaults(func=command_evaluate_checkpoint)

    select = subparsers.add_parser("select", help="Apply the locked screen selection rule")
    select.add_argument("run")
    select.add_argument("--count", type=int, default=2)
    select.set_defaults(func=command_select)
    freeze = subparsers.add_parser(
        "freeze", help="Record confirmed patch hashes before final tests"
    )
    freeze.add_argument("run")
    freeze.add_argument("patches")
    freeze.set_defaults(func=command_freeze)
    final_generate = subparsers.add_parser(
        "final-generate",
        help="Generate/resume one sealed, artifact-bound final prediction journal",
    )
    final_generate.add_argument("run")
    final_generate.add_argument("format_id")
    final_generate.add_argument("arm")
    final_generate.add_argument("task", choices=["gsm8k", "ifeval"])
    final_generate.add_argument("--execute", action="store_true")
    final_generate.set_defaults(func=command_final_generate)
    final_score = subparsers.add_parser(
        "final-score",
        help="Consume one sealed final prediction journal with the official scorer",
    )
    final_score.add_argument("run")
    final_score.add_argument("format_id")
    final_score.add_argument("arm")
    final_score.add_argument("task", choices=["gsm8k", "ifeval"])
    final_score.add_argument("--execute", action="store_true")
    final_score.set_defaults(func=command_final_score)
    report = subparsers.add_parser(
        "report", help="Build exploratory JSONL or run-derived confirmatory reports"
    )
    report.add_argument(
        "input",
        nargs="?",
        help="Paired JSONL for exploratory analysis; omit with --run",
    )
    report.add_argument(
        "--run",
        help="Locked final_complete run whose durable scores are the report input",
    )
    report.add_argument("--output")
    report.add_argument("--format", choices=["json", "markdown"], default="markdown")
    report.add_argument("--bootstrap-samples", type=int, default=10000)
    report.add_argument("--seed", type=int, default=20261126)
    report.add_argument("--title", default="WSP Quantization Evaluation")
    report.add_argument("--overwrite", action="store_true")
    report.set_defaults(func=command_report)
    checkpoint_report = subparsers.add_parser(
        "checkpoint-report",
        help="Validate and render aggregate hidden-development learning curves",
    )
    checkpoint_report.add_argument("run")
    checkpoint_report.add_argument("--output")
    checkpoint_report.add_argument("--format", choices=["json", "markdown"], default="markdown")
    checkpoint_report.add_argument("--overwrite", action="store_true")
    checkpoint_report.set_defaults(func=command_checkpoint_report)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
