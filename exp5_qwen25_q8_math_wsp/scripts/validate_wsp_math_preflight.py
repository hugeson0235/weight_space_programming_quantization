#!/usr/bin/env python3
"""Bind preflight evidence and advance the sealed math run to VALIDATED."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, Mapping

from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.quality_gates import verify_quality_gate_evidence
from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_run import MathRunStage, MathStudyRun


def _verified_record(path: Path) -> Mapping[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise RuntimeError(f"evidence is not an object: {path}")
    body = dict(value)
    digest = body.pop("record_sha256", None)
    if digest != canonical_sha256(body):
        raise RuntimeError(f"evidence digest is invalid: {path}")
    return value


def _write_once(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        if path.read_bytes() != encoded:
            raise RuntimeError("validation evidence already exists with different bytes")
        return
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o400)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _positive_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and float(value) > 0
    )


def main() -> int:
    config = load_math_study_config("configs/wsp_math_astra.yaml")
    run = MathStudyRun.open(config)
    validation_path = run.root / "preflight" / "validation.json"
    if run.stage is MathRunStage.VALIDATED:
        record = _verified_record(validation_path)
        print(json.dumps({"status": "already_validated", "record_sha256": record["record_sha256"]}))
        return 0
    if run.stage is not MathRunStage.DATA_READY or run.state.get("heldout_opened") is not False:
        raise RuntimeError("preflight validation requires sealed data_ready state")
    if (run.root / "trajectories").exists() or (run.root / "formal_evaluation").exists():
        raise RuntimeError("trajectory or formal namespace exists before validation")

    native_path = run.root / "preflight" / "actual-native-q8-gate-v2" / "evidence.json"
    smoke_path = run.root / "preflight" / "local-inference-smoke" / "evidence.json"
    tests_path = run.root / "preflight" / "test-gates" / "evidence.json"
    native = _verified_record(native_path)
    smoke = _verified_record(smoke_path)
    tests = _verified_record(tests_path)
    cuda_offload = smoke.get("actual_cuda_offload")
    source_sha256 = config.artifact("gguf_q8_0").source_sha256
    if (
        native.get("status") != "pass"
        or native.get("source_sha256") != source_sha256
        or native.get("final_active_sha256") != source_sha256
        or native.get("named_root_restore_pass") is not True
        or native.get("named_edited_restore_pass") is not True
        or native.get("target_model_forward_passes") != 0
        or native.get("trajectory_probe_rounds_consumed") != 0
        or int(native.get("exact_edited_delta_audit", {}).get("exact_net_retained_logical_weights", 0))
        <= 0
    ):
        raise RuntimeError("native Q8 preflight did not pass all gates")
    if (
        smoke.get("schema_version") != 2
        or not isinstance(cuda_offload, Mapping)
        or smoke.get("status") != "pass"
        or smoke.get("source_sha256") != source_sha256
        or smoke.get("dataset_source") != "synthetic_only"
        or smoke.get("trajectory_probe_rounds_consumed") != 0
        or smoke.get("wsp_conditions_consumed") != 0
        or smoke.get("editor_visible") is not False
        or smoke.get("heldout_opened") is not False
        or smoke.get("bf16_weights_loaded_for_smoke") is not False
        or not isinstance(smoke.get("bf16_q8_synthetic_prompt_parity"), Mapping)
        or smoke.get("requested_full_gpu_offload") is not True
        or smoke.get("audited_backend_reload_count") != 1
        or not isinstance(smoke.get("native_gpu_runtime"), Mapping)
        or smoke["native_gpu_runtime"].get("gpu_offload_supported") is not True
        or smoke.get("native_gpu_runtime_sha256")
        != canonical_sha256(smoke["native_gpu_runtime"])
        or cuda_offload.get("schema_version") != 1
        or cuda_offload.get("expected_device") != "CUDA0"
        or cuda_offload.get("expected_model_layers") != 24
        or cuda_offload.get("reported_model_layers") != 24
        or cuda_offload.get("expected_offloadable_layers") != 25
        or cuda_offload.get("reported_offloaded_layers") != 25
        or cuda_offload.get("reported_offloadable_layers") != 25
        or cuda_offload.get("assigned_layer_count") != 25
        or cuda_offload.get("assigned_layer_ids") != list(range(25))
        or cuda_offload.get("assigned_devices") != ["CUDA0"]
        or cuda_offload.get("preferred_cuda_buffer_fallbacks") != 0
        or cuda_offload.get("non_device_buffer_fallback_count") != 1
        or cuda_offload.get("non_device_buffer_fallbacks")
        != [
            {
                "representative_tensor": "token_embd.weight",
                "tensor_type": "q8_0",
                "additional_tensors": 0,
                "preferred_buffer": "CUDA_Host",
                "used_buffer": "CPU",
            }
        ]
        or cuda_offload.get("raw_native_log_retained") is not False
        or not _positive_finite_number(cuda_offload.get("cuda_model_buffer_count"))
        or not _positive_finite_number(cuda_offload.get("cuda_model_buffer_mib"))
        or not _positive_finite_number(cuda_offload.get("cuda_compute_buffer_count"))
        or not _positive_finite_number(cuda_offload.get("cuda_compute_buffer_mib"))
    ):
        raise RuntimeError("local synthetic inference smoke did not pass all gates")
    pytest_summary = tests.get("pytest")
    project_root = Path(__file__).resolve().parents[1]
    if not isinstance(pytest_summary, Mapping):
        raise RuntimeError("durable quality gates are incomplete")
    verify_quality_gate_evidence(run, tests, project_root=project_root, minimum_tests=493)

    data_root = run.root / "data" / "math_v2"
    data_manifest = data_root / "manifest.json"
    practice_manifest = data_root / "practice" / "manifest.json"
    formal_root = data_root / "formal_locked"
    formal_mode = stat.S_IMODE(formal_root.stat().st_mode)
    if formal_mode != 0:
        raise RuntimeError("formal data tree is not sealed mode 000")
    run.verify_original_artifacts()
    if file_sha256(run.artifact_path("gguf_q8_0")) != source_sha256:
        raise RuntimeError("immutable Q8 source changed during preflight")

    body = {
        "schema_version": 1,
        "study_id": config.study_id,
        "validated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "config_fingerprint": config.fingerprint,
        "config_sha256": file_sha256(config.source),
        "data_manifest_sha256": file_sha256(data_manifest),
        "practice_manifest_sha256": file_sha256(practice_manifest),
        "formal_tree_mode": "000",
        "heldout_opened": False,
        "trajectory_namespace_absent": True,
        "formal_evaluation_namespace_absent": True,
        "trajectory_probe_rounds_consumed": 0,
        "paid_api_requests": 0,
        "native_gate": {
            "path": native_path.relative_to(run.root).as_posix(),
            "sha256": file_sha256(native_path),
        },
        "local_inference_smoke": {
            "path": smoke_path.relative_to(run.root).as_posix(),
            "sha256": file_sha256(smoke_path),
            "out_of_trajectory_forward_passes": 1,
        },
        "quality_gates": {
            "path": tests_path.relative_to(run.root).as_posix(),
            "sha256": file_sha256(tests_path),
            "pytest": dict(pytest_summary),
            "ruff": "pass",
            "compile": "pass",
        },
        "immutable_q8_sha256": source_sha256,
        "operator_scripts_sha256": {
            name: file_sha256(project_root / "scripts" / name)
            for name in (
                "run_wsp_math_native_gate.py",
                "run_wsp_math_local_smoke.py",
                "run_wsp_math_astra_v1.py",
                "capture_wsp_math_quality_gates.py",
                "validate_wsp_math_preflight.py",
            )
        },
    }
    record = {**body, "record_sha256": canonical_sha256(body)}
    _write_once(validation_path, record)
    run.transition(
        MathRunStage.VALIDATED,
        {
            "validation_record": validation_path.relative_to(run.root).as_posix(),
            "validation_record_sha256": file_sha256(validation_path),
            "native_q8_gate": "pass",
            "local_inference_smoke": "pass",
            "trajectory_probe_rounds_consumed": 0,
            "heldout_opened": False,
        },
    )
    MathStudyRun.open(config).verify_integrity()
    print(
        json.dumps(
            {
                "status": "validated",
                "validation_sha256": file_sha256(validation_path),
                "stage": MathStudyRun.open(config).stage.value,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
