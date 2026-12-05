"""End-to-end entry points for the independent Astra GGUF Q8 math study.

The sole target-model trajectory has its own editor context, native store,
replay journal, and checkpoint namespace.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .config import canonical_sha256
from .production import _llama_cpp_runtime_provenance, _preflight_runtime
from .wsp_math_config import CONDITIONS
from .wsp_math_production import (
    ProbeBuilder,
    build_astra_editor,
    build_astra_smoke_editor,
    build_math_budget_manager,
    build_math_production_factory,
    require_astra_access_smoke,
    run_astra_access_smoke,
)
from .wsp_math_run import MathRunStage, MathStudyRun
from .wsp_math_session import MathSessionResult, run_math_editor_session


class MathExecutionError(RuntimeError):
    """The one-condition production sequence cannot safely continue."""


@dataclasses.dataclass(frozen=True, slots=True)
class MathPaidExecution:
    smoke_record: Path
    session: MathSessionResult | None
    freeze_record: Mapping[str, Any]


def _read_canonical_record(path: Path, *, label: str) -> tuple[Mapping[str, Any], str]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MathExecutionError(f"{label} is unreadable") from exc
    if not isinstance(value, Mapping):
        raise MathExecutionError(f"{label} is not an object")
    body = dict(value)
    digest = body.pop("record_sha256", None)
    if digest != canonical_sha256(body):
        raise MathExecutionError(f"{label} canonical digest is invalid")
    return value, hashlib.sha256(raw).hexdigest()


def require_validated_llama_runtime_binding(
    run: MathStudyRun,
    *,
    runtime_probe: Callable[[], Mapping[str, Any]] | None = None,
) -> Mapping[str, Any]:
    """Require the current native build to equal the audited local-smoke build.

    The check is intentionally repeated immediately before any paid Astra
    request.  A CUDA-capable runtime swapped in after validation must not allow
    paid execution merely because it also exports GPU-offload support.
    """

    state = run.state
    validation_relative = state.get("validation_record")
    validation_sha256 = state.get("validation_record_sha256")
    if (
        validation_relative != "preflight/validation.json"
        or not isinstance(validation_sha256, str)
    ):
        raise MathExecutionError("run state lacks the sealed preflight validation binding")
    run_root = run.root.resolve()
    try:
        validation_path = (run.root / validation_relative).resolve(strict=True)
        validation_path.relative_to(run_root)
        smoke_path = (
            run.root / "preflight" / "local-inference-smoke" / "evidence.json"
        ).resolve(strict=True)
        smoke_path.relative_to(run_root)
    except (OSError, ValueError) as exc:
        raise MathExecutionError("preflight validation binding escapes or is missing") from exc

    validation, validation_file_sha256 = _read_canonical_record(
        validation_path,
        label="preflight validation record",
    )
    smoke, smoke_file_sha256 = _read_canonical_record(
        smoke_path,
        label="validated local inference smoke",
    )
    smoke_binding = validation.get("local_inference_smoke")
    if (
        validation_file_sha256 != validation_sha256
        or not isinstance(smoke_binding, Mapping)
        or smoke_binding.get("path") != "preflight/local-inference-smoke/evidence.json"
        or smoke_binding.get("sha256") != smoke_file_sha256
    ):
        raise MathExecutionError(
            "run-state validation does not bind the current local inference smoke"
        )

    expected_runtime = smoke.get("native_gpu_runtime")
    expected_runtime_sha256 = smoke.get("native_gpu_runtime_sha256")
    if (
        smoke.get("schema_version") != 2
        or smoke.get("status") != "pass"
        or smoke.get("source_sha256")
        != run.config.artifact(CONDITIONS[0]).source_sha256
        or smoke.get("requested_full_gpu_offload") is not True
        or not isinstance(smoke.get("actual_cuda_offload"), Mapping)
        or not isinstance(expected_runtime, Mapping)
        or expected_runtime.get("gpu_offload_supported") is not True
        or expected_runtime_sha256 != canonical_sha256(expected_runtime)
    ):
        raise MathExecutionError("validated local inference smoke binding is invalid")

    probe = runtime_probe or _llama_cpp_runtime_provenance
    try:
        current_runtime = dict(probe())
    except Exception as exc:
        raise MathExecutionError("current llama.cpp runtime fingerprint failed") from exc
    current_runtime_sha256 = canonical_sha256(current_runtime)
    if (
        current_runtime.get("gpu_offload_supported") is not True
        or current_runtime_sha256 != expected_runtime_sha256
        or current_runtime != dict(expected_runtime)
    ):
        raise MathExecutionError(
            "current llama.cpp native build differs from the validated CUDA smoke"
        )

    native_build = current_runtime.get("native_build")
    loaded_library = current_runtime.get("loaded_library")
    if not isinstance(native_build, Mapping) or not isinstance(loaded_library, Mapping):
        raise MathExecutionError("current llama.cpp runtime omitted its native fingerprints")
    return {
        "native_gpu_runtime_sha256": current_runtime_sha256,
        "native_build_sha256": native_build.get("sha256"),
        "loaded_library_sha256": loaded_library.get("sha256"),
    }


def _read_freeze(run: MathStudyRun, condition: str) -> Mapping[str, Any] | None:
    path = run.root / "trajectories" / f"{condition}-r1" / "freeze.json"
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MathExecutionError(f"freeze record is invalid: {condition}") from exc
    body = dict(record)
    digest = body.pop("record_sha256", None)
    expected_run_id = f"{run.config.study_id}:{condition}:r1"
    if (
        digest != canonical_sha256(body)
        or record.get("condition") != condition
        or record.get("run_id") != expected_run_id
        or record.get("successful_probe_rounds") != 10
        or record.get("heldout_opened") is not False
        or record.get("source_sha256") != run.config.artifact(condition).source_sha256
    ):
        raise MathExecutionError(f"freeze record identity is invalid: {condition}")
    return record


def _default_probe_builder() -> ProbeBuilder:
    try:
        from .math_v2_generation import build_native_math_practice_probe
    except ImportError as exc:
        raise MathExecutionError("native train-only practice probe builder is unavailable") from exc
    return build_native_math_practice_probe


def _default_formal_runner(
    run: MathStudyRun,
    freeze_record: Mapping[str, Any],
) -> Any:
    """Bind the formal executor to the exact GGUF Q8 record just frozen here."""

    on_disk = _read_freeze(run, CONDITIONS[0])
    if on_disk is None or dict(freeze_record) != on_disk:
        raise MathExecutionError("formal evaluation freeze bindings changed before opening data")
    try:
        from .math_v2_formal import run_preregistered_formal_evaluation
    except ImportError as exc:
        raise MathExecutionError("formal evaluation orchestrator is unavailable") from exc
    return run_preregistered_formal_evaluation(run)


def execute_paid_trajectory(
    run: MathStudyRun,
    *,
    credentials: Any,
    probe_builder: ProbeBuilder | None = None,
    client_factory: Callable[[str], Any] | None = None,
    ggml_bridge_path: str | Path | None = None,
) -> MathPaidExecution:
    """Run the access smoke and exactly one ten-probe GGUF Q8 trajectory."""

    if run.stage not in {MathRunStage.VALIDATED, MathRunStage.TRAJECTORIES_FROZEN}:
        raise MathExecutionError(
            "paid trajectory execution requires validated or already-frozen run state"
        )
    if run.state.get("heldout_opened") is not False:
        raise MathExecutionError("cannot execute or resume editors after formal data opens")
    # Fail before even the minimal paid Astra transport smoke if the native
    # llama.cpp runtime cannot honor the preregistered full-GPU-offload request.
    _preflight_runtime(CONDITIONS[0])
    require_validated_llama_runtime_binding(run)
    builder = probe_builder or _default_probe_builder()
    budget = build_math_budget_manager(run.config)
    smoke_path = run.root / "preflight" / "astra-access-smoke.json"
    if not smoke_path.exists():
        smoke_editor = build_astra_smoke_editor(
            run.config,
            credentials=credentials,
            budget=budget,
            client_factory=client_factory,
        )
        smoke_path = run_astra_access_smoke(run, smoke_editor)
    require_astra_access_smoke(run)

    condition = CONDITIONS[0]
    session: MathSessionResult | None = None
    frozen = _read_freeze(run, condition)
    if frozen is None:
        trajectory_directory = run.root / "trajectories" / f"{condition}-r1"
        resume = (trajectory_directory / "session.json").exists()
        factory = build_math_production_factory(
            run,
            condition=condition,
            probe_builder=builder,
            resume=resume,
            ggml_bridge_path=ggml_bridge_path,
        )
        editor = build_astra_editor(
            run.config,
            credentials=credentials,
            budget=budget,
            client_factory=client_factory,
        )
        session = run_math_editor_session(
            run,
            factory,
            editor,
            condition=condition,
            resume=resume,
        )
        frozen = session.freeze_record

    if frozen.get("condition") != condition:
        raise MathExecutionError("the GGUF Q8 freeze record is missing or invalid")
    if run.stage is MathRunStage.VALIDATED:
        run.transition(
            MathRunStage.TRAJECTORIES_FROZEN,
            {
                "freeze_records": [
                    {
                        "condition": frozen["condition"],
                        "run_id": frozen["run_id"],
                        "successful_probe_rounds": frozen["successful_probe_rounds"],
                        "artifact_sha256": frozen["artifact_sha256"],
                        "heldout_opened": frozen["heldout_opened"],
                    }
                ]
            },
        )
    return MathPaidExecution(
        smoke_record=smoke_path,
        session=session,
        freeze_record=frozen,
    )


def execute_full_math_study(
    run: MathStudyRun,
    *,
    credentials: Any,
    formal_runner: Callable[[MathStudyRun, Mapping[str, Any]], Any] | None = None,
    probe_builder: ProbeBuilder | None = None,
    client_factory: Callable[[str], Any] | None = None,
    ggml_bridge_path: str | Path | None = None,
) -> tuple[MathPaidExecution, Any]:
    """Run/finalize editors, then and only then invoke the formal evaluator."""

    paid = execute_paid_trajectory(
        run,
        credentials=credentials,
        probe_builder=probe_builder,
        client_factory=client_factory,
        ggml_bridge_path=ggml_bridge_path,
    )
    if formal_runner is None:
        formal_runner = _default_formal_runner
    if run.stage is not MathRunStage.TRAJECTORIES_FROZEN:
        raise MathExecutionError("formal evaluator cannot run before the GGUF Q8 freeze")
    formal_result = formal_runner(run, paid.freeze_record)
    return paid, formal_result


__all__ = [
    "MathExecutionError",
    "MathPaidExecution",
    "require_validated_llama_runtime_binding",
    "execute_paid_trajectory",
    "execute_full_math_study",
]
