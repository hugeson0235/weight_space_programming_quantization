#!/usr/bin/env python3
"""Run one synthetic, out-of-trajectory GGUF inference preflight."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tempfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from wsp_quant.config import canonical_json, canonical_sha256, file_sha256
from wsp_quant.inference import ChatMessage, LlamaCppBackend
from wsp_quant.llama_offload_audit import audit_llama_cpp_cuda_initialization
from wsp_quant.math_v2_data import MathSamplingConfig, render_original_math_prompt
from wsp_quant.math_v2_generation import (
    VersionAwareMathGenerator,
    _PinnedArtifactStore,
)
from wsp_quant.production import _llama_cpp_runtime_provenance, _preflight_runtime
from wsp_quant.versioned_probes import (
    CanonicalGGUFBackendLoader,
    VersionAwareLocalBackend,
)
from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_run import MathRunStage, MathStudyRun

_EXPECTED_QWEN_MODEL_LAYERS = 24
_EXPECTED_LLAMA_CPP_DEVICE = "CUDA0"


def _write_once(path: Path, value: object) -> None:
    encoded = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        if path.read_bytes() != encoded:
            raise RuntimeError("local smoke evidence already exists with different bytes")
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


def _initialize_q8_backend_and_read_layer_count(
    backend: VersionAwareLocalBackend,
) -> int:
    """Construct the exact bound backend and query its native layer count."""

    with backend._lock:
        effective, snapshot = backend._ensure_loaded()
        try:
            if not isinstance(effective, LlamaCppBackend):
                raise RuntimeError("Q8 smoke did not construct the canonical llama.cpp backend")
            llama = getattr(effective, "llama", None)
            native_model = getattr(getattr(llama, "_model", None), "model", None)
            if native_model is None:
                raise RuntimeError("loaded llama.cpp backend did not expose its native model")
            from llama_cpp import llama_cpp as native

            layer_count = int(native.llama_model_n_layer(native_model))
        finally:
            backend._post_call_gate(snapshot)
    return layer_count


def main() -> int:
    config = load_math_study_config("configs/wsp_math_astra.yaml")
    run = MathStudyRun.open(config)
    if run.stage is not MathRunStage.DATA_READY or run.state.get("heldout_opened") is not False:
        raise RuntimeError("local smoke requires sealed data_ready state")
    if (run.root / "trajectories").exists():
        raise RuntimeError("local smoke refuses to create or reuse a trajectory namespace")
    native_gate = (
        run.root / "preflight" / "actual-native-q8-gate-v2" / "evidence.json"
    )
    if not native_gate.is_file():
        raise RuntimeError("the full native Q8 gate must pass before local inference smoke")
    native_record = json.loads(native_gate.read_text(encoding="utf-8"))
    native_body = dict(native_record)
    native_digest = native_body.pop("record_sha256", None)
    if (
        native_digest != canonical_sha256(native_body)
        or native_record.get("status") != "pass"
        or native_record.get("source_sha256")
        != config.artifact("gguf_q8_0").source_sha256
        or native_record.get("final_active_sha256")
        != config.artifact("gguf_q8_0").source_sha256
        or native_record.get("named_root_restore_pass") is not True
        or native_record.get("named_edited_restore_pass") is not True
    ):
        raise RuntimeError("the full native Q8 gate evidence is invalid")

    evidence_path = run.root / "preflight" / "local-inference-smoke" / "evidence.json"
    if evidence_path.exists():
        print(json.dumps({"status": "already_complete", "sha256": file_sha256(evidence_path)}))
        return 0

    source = run.artifact_path("gguf_q8_0").resolve(strict=True)
    source_sha256 = config.artifact("gguf_q8_0").source_sha256
    # This capability check is deliberately before model construction.  The
    # subsequent successful completion proves the same process can load and
    # execute the requested full-offload backend.
    _preflight_runtime("gguf_q8_0")
    gpu_runtime = dict(_llama_cpp_runtime_provenance())
    if gpu_runtime.get("gpu_offload_supported") is not True:
        raise RuntimeError("local smoke requires a CUDA-capable llama.cpp build")
    store = _PinnedArtifactStore(source, source_sha256)
    loader = CanonicalGGUFBackendLoader(
        n_ctx=8192,
        n_gpu_layers=-1,
        n_threads=16,
        n_threads_batch=16,
    )
    backend = VersionAwareLocalBackend(store, loader)
    generator = VersionAwareMathGenerator(backend, owns_backend=True)
    problem = "Compute 1 + 1."
    prompt = render_original_math_prompt(problem)
    settings = MathSamplingConfig(max_new_tokens=32)
    try:
        # Capture native diagnostics only while the exact Q8 model and context
        # are constructed.  The helper returns structured placement evidence
        # and discards all raw native log lines before returning.
        actual_model_layers, cuda_offload = audit_llama_cpp_cuda_initialization(
            lambda: _initialize_q8_backend_and_read_layer_count(backend),
            expected_model_layers=_EXPECTED_QWEN_MODEL_LAYERS,
            expected_device=_EXPECTED_LLAMA_CPP_DEVICE,
        )
        if actual_model_layers != _EXPECTED_QWEN_MODEL_LAYERS:
            raise RuntimeError(
                "loaded Q8 model layer count differs from the pinned GGUF metadata"
            )
        cuda_offload = {
            **dict(cuda_offload),
            "reported_model_layers": actual_model_layers,
            "model_layer_count_source": "llama_model_n_layer",
        }
        runtime = dict(generator.runtime_execution_metadata())
        if backend.reload_count != 1:
            raise RuntimeError("Q8 backend reloaded after the audited model construction")
        result = generator.generate_sampled(
            [(ChatMessage(role="user", content=prompt),)],
            [config.seed],
            settings=settings,
            batch_size=1,
        )[0]
        if backend.reload_count != 1:
            raise RuntimeError("Q8 backend reloaded during the synthetic completion")
    finally:
        generator.close()
    if result.generated_tokens <= 0 or file_sha256(source) != source_sha256:
        raise RuntimeError("synthetic local inference smoke failed")

    # Prove before paid execution that the untouched BF16 tokenizer and GGUF
    # tokenizer feed identical token IDs for the exact synthetic math protocol.
    # Only tokenizer/config files are opened here; BF16 weights are not loaded.
    from transformers import AutoTokenizer

    reference = config.raw.get("reference", {}).get("bf16", {})
    bf16_path = (
        run.root
        / "artifacts"
        / "original"
        / str(reference.get("artifact_id"))
        / str(reference.get("primary_file"))
    )
    bf16_path = bf16_path.resolve(strict=True)
    if file_sha256(bf16_path) != reference.get("source_sha256"):
        raise RuntimeError("BF16 tokenizer reference artifact binding changed")
    bf16_directory = bf16_path.parent
    bf16_tokenizer = AutoTokenizer.from_pretrained(
        bf16_directory,
        trust_remote_code=False,
        local_files_only=True,
    )
    messages = [{"role": "user", "content": prompt}]
    bf16_rendered = bf16_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    bf16_ids = tuple(
        int(value)
        for value in bf16_tokenizer(
            bf16_rendered,
            add_special_tokens=False,
        )["input_ids"]
    )
    bf16_parity = {
        "sentinel_problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
        "sentinel_user_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "rendered_sentinel_prompt_sha256": hashlib.sha256(
            bf16_rendered.encode()
        ).hexdigest(),
        "rendered_sentinel_token_ids_sha256": hashlib.sha256(
            canonical_json(bf16_ids).encode()
        ).hexdigest(),
        "rendered_sentinel_token_count": len(bf16_ids),
    }
    try:
        q8_prompt = runtime["sampled_math_backend"]["prompt_tokenizer_provenance"]  # type: ignore[index]
        q8_parity = dict(q8_prompt)  # type: ignore[arg-type]
    except (KeyError, TypeError) as exc:
        raise RuntimeError("Q8 runtime omitted synthetic prompt provenance") from exc
    parity_fields = tuple(bf16_parity)
    if {field: q8_parity.get(field) for field in parity_fields} != bf16_parity:
        raise RuntimeError("BF16 and GGUF tokenize the synthetic math prompt differently")

    body = {
        "schema_version": 2,
        "study_id": config.study_id,
        "condition": "gguf_q8_0",
        "status": "pass",
        "completed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_sha256": source_sha256,
        "native_gate_sha256": file_sha256(native_gate),
        "dataset_source": "synthetic_only",
        "synthetic_problem_sha256": hashlib.sha256(problem.encode()).hexdigest(),
        "rendered_user_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "output_sha256": hashlib.sha256(result.text.encode()).hexdigest(),
        "output_characters": len(result.text),
        "prompt_tokens": result.prompt_tokens,
        "generated_tokens": result.generated_tokens,
        "finish_reason": result.finish_reason,
        "latency_seconds": result.latency_seconds,
        "smoke_sampling": settings.to_dict(),
        "preregistered_sampling_deviation": "max_new_tokens reduced from 2048 to 32 for smoke only",
        "runtime": runtime,
        "bf16_q8_synthetic_prompt_parity": bf16_parity,
        "bf16_weights_loaded_for_smoke": False,
        "native_gpu_runtime": gpu_runtime,
        "native_gpu_runtime_sha256": canonical_sha256(gpu_runtime),
        "requested_full_gpu_offload": True,
        "actual_cuda_offload": cuda_offload,
        "audited_backend_reload_count": 1,
        "target_model_forward_passes": 1,
        "trajectory_probe_rounds_consumed": 0,
        "wsp_conditions_consumed": 0,
        "editor_visible": False,
        "heldout_opened": False,
    }
    record = {**body, "record_sha256": canonical_sha256(body)}
    _write_once(evidence_path, record)
    print(
        json.dumps(
            {
                "status": "pass",
                "generated_tokens": result.generated_tokens,
                "finish_reason": result.finish_reason,
                "latency_seconds": result.latency_seconds,
                "evidence_sha256": file_sha256(evidence_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
