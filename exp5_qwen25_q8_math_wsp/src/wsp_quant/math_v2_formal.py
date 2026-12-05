"""Production orchestration for the sealed round-0/round-10 math evaluation.

Importing this module does not open data or load a model.  The public executor
first validates the sole GGUF Q8_0 trajectory freeze record, then advances the
durable run boundary, and only then obtains formal-data capabilities.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import canonical_sha256, file_sha256
from .math_v2_data import PREREGISTERED_SAMPLING, load_manifest
from .math_v2_evaluation import (
    EXPECTED_WSP_CONDITIONS,
    FormalEvaluationGate,
    FormalPredictionJournal,
    assert_evaluator_versions,
    paired_formal_statistics,
    summarize_formal_journal,
)
from .math_v2_generation import (
    LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS,
    VersionAwareMathGenerator,
    _load_auxiliary_file_hashes,
    _PinnedArtifactStore,
    _resolve_math_data_root,
    run_formal_generation,
)
from .math_v2_stats import PairedMathSample, summarize_paired_math
from .production import _llama_cpp_runtime_provenance, _preflight_runtime
from .wsp_math_run import MathRunStage, MathStudyRun


class MathFormalExecutionError(RuntimeError):
    """A frozen artifact, formal gate, or journal violated the protocol."""


def _read_json_mapping(path: Path, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MathFormalExecutionError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, Mapping):
        raise MathFormalExecutionError(f"{label} is not a JSON object")
    return value


def _freeze_record(run: MathStudyRun, condition: str) -> Mapping[str, Any]:
    path = run.root / "trajectories" / f"{condition}-r1" / "freeze.json"
    value = _read_json_mapping(path, f"{condition} freeze record")
    body = dict(value)
    claimed = body.pop("record_sha256", None)
    if (
        claimed != canonical_sha256(body)
        or value.get("condition") != condition
        or value.get("successful_probe_rounds") != 10
        or value.get("named_checkpoint") != "frozen-round-0010"
        or value.get("heldout_opened") is not False
    ):
        raise MathFormalExecutionError(f"{condition} freeze record is invalid")
    digest = value.get("artifact_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise MathFormalExecutionError(f"{condition} freeze artifact hash is invalid")
    return value


def _bf16_binding(run: MathStudyRun) -> tuple[Path, str]:
    raw = run.config.raw.get("reference")
    value = raw.get("bf16") if isinstance(raw, Mapping) else None
    if not isinstance(value, Mapping):
        raise MathFormalExecutionError("BF16 reference preregistration is absent")
    artifact_id = str(value["artifact_id"])
    primary_file = str(value["primary_file"])
    digest = str(value["source_sha256"])
    path = run.root / "artifacts" / "original" / artifact_id / primary_file
    if path.is_symlink() or not path.is_file() or file_sha256(path) != digest:
        raise MathFormalExecutionError("BF16 reference artifact binding changed")
    return path.resolve(), digest


def prepare_formal_evaluation_gate(run: MathStudyRun) -> FormalEvaluationGate:
    """Create/reopen the durable gate and register the exact GGUF Q8_0 freeze."""

    if run.stage not in {
        MathRunStage.TRAJECTORIES_FROZEN,
        MathRunStage.FORMAL_OPEN,
        MathRunStage.EVALUATED,
    }:
        raise MathFormalExecutionError("formal gate requires the frozen GGUF Q8_0 trajectory")
    data_root = _resolve_math_data_root(run.root)
    freeze_records = {
        condition: _freeze_record(run, condition) for condition in EXPECTED_WSP_CONDITIONS
    }
    _, bf16_digest = _bf16_binding(run)
    baselines = {
        condition: run.config.artifact(condition).source_sha256
        for condition in EXPECTED_WSP_CONDITIONS
    }
    baselines["bf16"] = bf16_digest
    state_path = run.root / "formal_evaluation" / "gate.json"
    gate = FormalEvaluationGate(
        state_path,
        data_root=data_root,
        run_identity=run.config.study_id,
        baseline_artifacts=baselines,
        create=not state_path.exists(),
    )
    for condition in EXPECTED_WSP_CONDITIONS:
        record = freeze_records[condition]
        gate.freeze_trajectory(
            condition=condition,
            artifact_sha256=str(record["artifact_sha256"]),
            checkpoint_name=str(record["named_checkpoint"]),
            successful_probe_rounds=int(record["successful_probe_rounds"]),
        )
    if not gate.all_trajectories_frozen:
        raise MathFormalExecutionError("formal gate did not retain the GGUF Q8_0 freeze")
    return gate


def _transition_to_formal_open(
    run: MathStudyRun,
    gate: FormalEvaluationGate,
    preopen_validation: Mapping[str, Any],
) -> None:
    if preopen_validation.get("record_sha256") != canonical_sha256(
        {key: value for key, value in preopen_validation.items() if key != "record_sha256"}
    ):
        raise MathFormalExecutionError("formal pre-open validation binding is invalid")
    frozen_bindings = {
        condition: str(_freeze_record(run, condition)["artifact_sha256"])
        for condition in EXPECTED_WSP_CONDITIONS
    }
    settings_sha256 = canonical_sha256(
        {
            "data_manifest_sha256": file_sha256(
                _resolve_math_data_root(run.root) / "manifest.json"
            ),
            "sampling": PREREGISTERED_SAMPLING.to_dict(),
            "prompt_protocol": "original_wsp_experiment8_single_newline_v1",
            "run_identity": run.config.study_id,
            "frozen_artifacts": frozen_bindings,
            "formal_rounds": [0, 10],
            "llama_cpp_neutral_sampler_controls": dict(LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS),
            "preopen_validation_sha256": preopen_validation["record_sha256"],
        }
    )
    if run.stage is MathRunStage.TRAJECTORIES_FROZEN:
        if gate.heldout_opened or run.state.get("heldout_opened") is not False:
            raise MathFormalExecutionError("held-out state opened before formal transition")
        run.transition(
            MathRunStage.FORMAL_OPEN,
            {
                "formal_settings_sha256": settings_sha256,
                "preopen_validation": "formal_evaluation/preopen-validation.json",
                "preopen_validation_sha256": preopen_validation["record_sha256"],
            },
        )
    elif run.stage is MathRunStage.FORMAL_OPEN:
        if run.state.get("formal_settings_sha256") != settings_sha256:
            raise MathFormalExecutionError("formal-open settings binding changed")
    else:
        raise MathFormalExecutionError("formal executor cannot start from this run stage")


def _make_loader(run: MathStudyRun, condition: str, artifact_directory: Path) -> Any:
    from .versioned_probes import CanonicalGGUFBackendLoader, CanonicalSafetensorsBackendLoader

    if condition == "gguf_q8_0":
        return CanonicalGGUFBackendLoader(
            n_ctx=8192,
            n_gpu_layers=-1,
            n_threads=16,
            n_threads_batch=16,
        )
    if condition != "bf16":
        raise MathFormalExecutionError(f"unexpected formal condition {condition!r}")
    view_parent = run.root / "runtime_math_views" / "formal-bf16"
    view_parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return CanonicalSafetensorsBackendLoader(
        artifact_directory,
        _load_auxiliary_file_hashes(artifact_directory),
        view_parent=view_parent,
        dtype="bfloat16",
        device_map="auto",
    )


def _restore_frozen_store(run: MathStudyRun, condition: str) -> Any:
    if condition != "gguf_q8_0":
        raise MathFormalExecutionError(f"unexpected WSP condition {condition!r}")
    source = run.artifact_path(condition).resolve(strict=True)
    work = run.root / "trajectories" / f"{condition}-r1" / "native"
    from .formats.ggml_native import GGMLBridge, GGUFNativeTensorStore
    from .production import _default_ggml_bridge_path

    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(_default_ggml_bridge_path()),
        work,
        artifact_id=run.config.artifact(condition).artifact_id,
    )
    store.restore_named_checkpoint("frozen-round-0010")
    expected = str(_freeze_record(run, condition)["artifact_sha256"])
    if store.current_version_token != expected or file_sha256(store.current_path) != expected:
        raise MathFormalExecutionError(f"{condition} frozen checkpoint restoration changed bytes")
    return store


def _generator_from_store(
    run: MathStudyRun,
    condition: str,
    store: Any,
    artifact_directory: Path,
) -> VersionAwareMathGenerator:
    from .versioned_probes import VersionAwareLocalBackend

    backend = VersionAwareLocalBackend(
        store,
        _make_loader(run, condition, artifact_directory),
    )
    return VersionAwareMathGenerator(backend, default_batch_size=8, owns_backend=True)


def _generator_for_state(
    run: MathStudyRun,
    condition: str,
    round_number: int,
) -> VersionAwareMathGenerator:
    if condition == "bf16":
        if round_number != 0:
            raise MathFormalExecutionError("BF16 is a round-0 reference only")
        path, digest = _bf16_binding(run)
        store: Any = _PinnedArtifactStore(path, digest)
        artifact_directory = path.parent
    elif round_number == 0:
        path = run.artifact_path(condition).resolve(strict=True)
        store = _PinnedArtifactStore(path, run.config.artifact(condition).source_sha256)
        artifact_directory = path.parent
    elif round_number == 10:
        store = _restore_frozen_store(run, condition)
        artifact_directory = run.artifact_path(condition).resolve(strict=True).parent
    else:
        raise MathFormalExecutionError("formal generators exist only at rounds 0 and 10")
    return _generator_from_store(run, condition, store, artifact_directory)


def _paired_rows(
    before: FormalPredictionJournal,
    after: FormalPredictionJournal,
) -> list[PairedMathSample]:
    left = {(str(row["item_id"]), int(row["sample_index"])): row for row in before.rows()}
    right = {(str(row["item_id"]), int(row["sample_index"])): row for row in after.rows()}
    if set(left) != set(right):
        raise MathFormalExecutionError("paired formal journals have different coverage")
    values: list[PairedMathSample] = []
    for key in sorted(left):
        if left[key]["seed"] != right[key]["seed"]:
            raise MathFormalExecutionError("paired formal journals have different seeds")
        values.append(
            PairedMathSample(
                item_id=key[0],
                task=before.permit.task,
                sample_index=key[1],
                round0=int(bool(left[key]["score"]["correct"])),  # type: ignore[index]
                round10=int(bool(right[key]["score"]["correct"])),  # type: ignore[index]
            )
        )
    return values


def _atomic_report(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    encoded = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != encoded:
            raise MathFormalExecutionError("formal summary changed on resume")
        return
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _formal_state_bindings(run: MathStudyRun) -> tuple[tuple[str, int, str], ...]:
    states: list[tuple[str, int, str]] = [("bf16", 0, _bf16_binding(run)[1])]
    for condition in EXPECTED_WSP_CONDITIONS:
        states.append((condition, 0, run.config.artifact(condition).source_sha256))
        states.append((condition, 10, str(_freeze_record(run, condition)["artifact_sha256"])))
    return tuple(states)


def _preopen_validation_path(run: MathStudyRun) -> Path:
    return run.root / "formal_evaluation" / "preopen-validation.json"


def _read_preopen_validation(run: MathStudyRun) -> Mapping[str, Any]:
    value = _read_json_mapping(
        _preopen_validation_path(run),
        "formal pre-open validation",
    )
    body = dict(value)
    claimed = body.pop("record_sha256", None)
    expected_bindings = [
        {
            "condition": condition,
            "round": round_number,
            "artifact_sha256": artifact_sha256,
        }
        for condition, round_number, artifact_sha256 in _formal_state_bindings(run)
    ]
    state_records = value.get("states")
    observed_bindings = []
    if isinstance(state_records, list):
        observed_bindings = [
            {
                "condition": record.get("condition"),
                "round": record.get("round"),
                "artifact_sha256": record.get("artifact_sha256"),
            }
            for record in state_records
            if isinstance(record, Mapping)
        ]
    if (
        claimed != canonical_sha256(body)
        or value.get("schema_version") != 1
        or value.get("study_id") != run.config.study_id
        or value.get("heldout_content_accessed") is not False
        or value.get("model_forward_passes") != 0
        or value.get("sampling") != PREREGISTERED_SAMPLING.to_dict()
        or value.get("llama_cpp_neutral_sampler_controls")
        != dict(LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS)
        or observed_bindings != expected_bindings
    ):
        raise MathFormalExecutionError("formal pre-open validation record is invalid")
    return value


def _prompt_sentinel_from_execution(
    execution: Mapping[str, Any],
    *,
    condition: str,
) -> Mapping[str, Any]:
    if execution.get("loaded_snapshot_sha256") is None:
        raise MathFormalExecutionError(
            f"{condition} pre-open backend omitted its loaded artifact binding"
        )
    sampled = execution.get("sampled_math_backend")
    if not isinstance(sampled, Mapping):
        raise MathFormalExecutionError(
            f"{condition} pre-open backend omitted sampled-generation metadata"
        )
    if sampled.get("sampling") != PREREGISTERED_SAMPLING.to_dict():
        raise MathFormalExecutionError(
            f"{condition} pre-open backend changed the preregistered sampler"
        )
    if condition == "gguf_q8_0" and sampled.get("llama_cpp_neutral_sampler_controls") != dict(
        LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS
    ):
        raise MathFormalExecutionError(
            "GGUF pre-open backend changed neutral llama.cpp sampler controls"
        )
    prompt = sampled.get("prompt_tokenizer_provenance")
    if not isinstance(prompt, Mapping):
        raise MathFormalExecutionError(
            f"{condition} pre-open backend omitted synthetic prompt provenance"
        )
    required_hashes = (
        "sentinel_problem_sha256",
        "sentinel_user_prompt_sha256",
        "rendered_sentinel_prompt_sha256",
        "rendered_sentinel_token_ids_sha256",
    )
    if any(
        not isinstance(prompt.get(field), str) or len(str(prompt[field])) != 64
        for field in required_hashes
    ) or not isinstance(prompt.get("rendered_sentinel_token_count"), int):
        raise MathFormalExecutionError(f"{condition} synthetic prompt provenance is incomplete")
    return prompt


def _validate_formal_preopen(
    run: MathStudyRun,
    gate: FormalEvaluationGate,
) -> Mapping[str, Any]:
    """Attest every formal backend without opening data or running inference."""

    if run.stage is not MathRunStage.TRAJECTORIES_FROZEN:
        raise MathFormalExecutionError("pre-open validation requires a frozen run")
    if run.state.get("heldout_opened") is not False or gate.heldout_opened:
        raise MathFormalExecutionError("held-out state opened before pre-open validation")

    data_root = _resolve_math_data_root(run.root)
    manifest = load_manifest(data_root)
    evaluator_versions = dict(assert_evaluator_versions())

    # These checks fingerprint the actual native build and reject a CPU-only
    # llama.cpp wheel before any heavyweight backend construction.
    _preflight_runtime("bf16")
    _preflight_runtime("gguf_q8_0")
    llama_cpp_runtime = dict(_llama_cpp_runtime_provenance())

    # Replay and byte-check the named checkpoint before loading any formal
    # backend.  This is deliberately before the irreversible FORMAL_OPEN edge.
    restored_stores = {
        condition: _restore_frozen_store(run, condition) for condition in EXPECTED_WSP_CONDITIONS
    }

    state_records: list[Mapping[str, Any]] = []
    parity: Mapping[str, Any] | None = None
    parity_fields = (
        "sentinel_problem_sha256",
        "sentinel_user_prompt_sha256",
        "rendered_sentinel_prompt_sha256",
        "rendered_sentinel_token_ids_sha256",
        "rendered_sentinel_token_count",
    )
    for condition, round_number, artifact_sha256 in _formal_state_bindings(run):
        if condition == "gguf_q8_0" and round_number == 10:
            generator = _generator_from_store(
                run,
                condition,
                restored_stores[condition],
                run.artifact_path(condition).resolve(strict=True).parent,
            )
        else:
            generator = _generator_for_state(run, condition, round_number)
        try:
            execution = dict(generator.runtime_execution_metadata())
        finally:
            generator.close()
        if execution.get("loaded_snapshot_sha256") != artifact_sha256:
            raise MathFormalExecutionError(
                f"{condition} round {round_number} backend loaded the wrong artifact"
            )
        prompt = _prompt_sentinel_from_execution(execution, condition=condition)
        current_parity = {field: prompt[field] for field in parity_fields}
        if parity is None:
            parity = current_parity
        elif current_parity != parity:
            raise MathFormalExecutionError(
                "BF16/GGUF formal backends tokenize the synthetic prompt differently"
            )
        # Round-trip through JSON here so the durable record can never contain
        # backend-specific objects that serialize differently on resume.
        normalized_execution = json.loads(json.dumps(execution, sort_keys=True, allow_nan=False))
        state_records.append(
            {
                "condition": condition,
                "round": round_number,
                "artifact_sha256": artifact_sha256,
                "execution": normalized_execution,
            }
        )
        if run.state.get("heldout_opened") is not False or gate.heldout_opened:
            raise MathFormalExecutionError(
                "held-out state changed during synthetic pre-open validation"
            )

    body: dict[str, Any] = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "scope": "artifact-load-and-synthetic-tokenizer-sentinel-only",
        "heldout_content_accessed": False,
        "model_forward_passes": 0,
        "data_manifest_sha256": file_sha256(data_root / "manifest.json"),
        "data_protocol": manifest.get("protocol"),
        "evaluator_versions": evaluator_versions,
        "runtime_preflight_conditions": ["bf16", "gguf_q8_0"],
        "llama_cpp_runtime": json.loads(
            json.dumps(llama_cpp_runtime, sort_keys=True, allow_nan=False)
        ),
        "sampling": PREREGISTERED_SAMPLING.to_dict(),
        "llama_cpp_neutral_sampler_controls": dict(LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS),
        "synthetic_prompt_parity": dict(parity or {}),
        "states": state_records,
    }
    record = {**body, "record_sha256": canonical_sha256(body)}
    _atomic_report(_preopen_validation_path(run), record)
    return _read_preopen_validation(run)


def run_preregistered_formal_evaluation(
    run: MathStudyRun,
    *,
    transformers_batch_size: int = 8,
) -> Mapping[str, Any]:
    """Crash-resume the three frozen/reference states and write paired results.

    This is the only production entrypoint that opens official GSM8K test or
    MATH-500.  It intentionally has no editor, prompt, or credential argument.
    """

    if isinstance(transformers_batch_size, bool) or transformers_batch_size <= 0:
        raise ValueError("transformers_batch_size must be positive")
    report_path = run.root / "formal_evaluation" / "summary.json"
    if run.stage is MathRunStage.EVALUATED:
        return _read_json_mapping(report_path, "completed formal summary")
    if report_path.exists() and run.stage is MathRunStage.FORMAL_OPEN:
        completed = _read_json_mapping(report_path, "completed formal summary")
        body = dict(completed)
        claimed = body.pop("report_sha256", None)
        if claimed != canonical_sha256(body) or completed.get("study_id") != run.config.study_id:
            raise MathFormalExecutionError("completed formal summary binding is invalid")
        run.transition(
            MathRunStage.EVALUATED,
            {
                "formal_summary": report_path.relative_to(run.root).as_posix(),
                "formal_summary_sha256": file_sha256(report_path),
                "states": completed.get("states"),
            },
        )
        return completed
    gate = prepare_formal_evaluation_gate(run)
    if run.stage is MathRunStage.TRAJECTORIES_FROZEN:
        preopen_validation = _validate_formal_preopen(run, gate)
    elif run.stage is MathRunStage.FORMAL_OPEN:
        preopen_validation = _read_preopen_validation(run)
    else:
        raise MathFormalExecutionError("formal executor cannot start from this run stage")
    _transition_to_formal_open(run, gate, preopen_validation)
    data_root = _resolve_math_data_root(run.root)
    load_manifest(data_root)  # Revalidate the public manifest before opening capabilities.

    states = list(_formal_state_bindings(run))
    journals: dict[tuple[str, int, str], FormalPredictionJournal] = {}
    generation_records: list[Mapping[str, Any]] = []
    for condition, round_number, artifact_sha256 in states:
        generator = _generator_for_state(run, condition, round_number)
        try:
            for task in ("gsm8k", "math500"):
                permit, records = gate.open_records(
                    condition=condition,
                    round=round_number,
                    artifact_sha256=artifact_sha256,
                    task=task,  # type: ignore[arg-type]
                )
                journal = FormalPredictionJournal(
                    run.root
                    / "formal_evaluation"
                    / "raw"
                    / condition
                    / f"round-{round_number:02d}"
                    / f"{task}.jsonl",
                    permit=permit,
                    records=records,
                    run_seed=run.config.seed,
                )
                generation = run_formal_generation(
                    generator,
                    journal,
                    records,
                    batch_size=(1 if condition == "gguf_q8_0" else transformers_batch_size),
                )
                seal = journal.seal()
                generation_records.append(
                    {
                        "condition": condition,
                        "round": round_number,
                        "task": task,
                        "generation": dict(generation),
                        "seal": dict(seal),
                    }
                )
                journals[(condition, round_number, task)] = journal
        finally:
            generator.close()

    summaries = {
        f"{condition}/round-{round_number}/{task}": summarize_formal_journal(journal)
        for (condition, round_number, task), journal in sorted(journals.items())
    }
    bf16_scores = {
        task: float(summaries[f"bf16/round-0/{task}"]["sample_accuracy"])
        for task in ("gsm8k", "math500")
    }
    paired: dict[str, Any] = {}
    for condition in EXPECTED_WSP_CONDITIONS:
        combined: list[PairedMathSample] = []
        task_tests: dict[str, Any] = {}
        for task in ("gsm8k", "math500"):
            before = journals[(condition, 0, task)]
            after = journals[(condition, 10, task)]
            combined.extend(_paired_rows(before, after))
            task_tests[task] = paired_formal_statistics(before, after)
        paired[condition] = {
            "outcomes": summarize_paired_math(combined, bf16_scores=bf16_scores),
            "paired_tests": task_tests,
        }
    report: dict[str, Any] = {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "exploratory_one_replicate": True,
        "states": len(states),
        "formal_tasks": ["gsm8k", "math500"],
        "sampling": PREREGISTERED_SAMPLING.to_dict(),
        "summaries": summaries,
        "paired": paired,
        "generation_records": generation_records,
    }
    report["report_sha256"] = canonical_sha256(report)
    _atomic_report(report_path, report)
    run.transition(
        MathRunStage.EVALUATED,
        {
            "formal_summary": report_path.relative_to(run.root).as_posix(),
            "formal_summary_sha256": file_sha256(report_path),
            "states": len(states),
        },
    )
    return report


__all__ = [
    "MathFormalExecutionError",
    "prepare_formal_evaluation_gate",
    "run_preregistered_formal_evaluation",
]
