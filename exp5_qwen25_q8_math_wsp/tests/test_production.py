from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import wsp_quant.checkpoint_evidence as checkpoint_evidence
import wsp_quant.experiment as experiment
import wsp_quant.production as production
from wsp_quant.artifacts import ARTIFACT_MANIFESTS, ArtifactFile, ArtifactManifest
from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.datasets import Example, fingerprint_examples, write_jsonl_atomic
from wsp_quant.experiment import RunStage, StudyRun
from wsp_quant.inference import ChatMessage, GenerationResult
from wsp_quant.probes import ProbeCase
from wsp_quant.production import (
    ProductionSetupError,
    VerifiedArtifact,
    VisibleProbeData,
    gsm8k_lm_eval_messages,
    load_auxiliary_spec,
    load_gsm8k_prompt_protocol,
    load_native_gate_record,
    load_visible_probe_data,
    write_auxiliary_manifest,
)

ROOT = Path(__file__).resolve().parents[1]


def _gguf_native_runtime_fixture(
    *, gpu_offload_supported: bool = False, marker: str = "a"
) -> dict[str, object]:
    library = {
        "names": ["libllama.so", "libllama.so.1"],
        "size": 7,
        "sha256": marker * 64,
    }
    build_body = {"schema_version": 1, "libraries": [library]}
    return {
        "schema_version": 1,
        "gpu_offload_supported": gpu_offload_supported,
        "loaded_library": library,
        "native_build": {**build_body, "sha256": canonical_sha256(build_body)},
    }


@pytest.fixture(autouse=True)
def _pin_fixture_gguf_native_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        production,
        "_llama_cpp_runtime_provenance",
        lambda: _gguf_native_runtime_fixture(),
    )


def _run(tmp_path: Path) -> StudyRun:
    return StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )


def _relocated_artifact_records(
    clone_root: Path,
    original_root: Path,
    artifact_ids: tuple[str, ...],
) -> tuple[dict[str, ArtifactManifest], list[dict[str, object]], dict[str, Path]]:
    manifests: dict[str, ArtifactManifest] = {}
    records: list[dict[str, object]] = []
    candidates: dict[str, Path] = {}
    for index, artifact_id in enumerate(artifact_ids):
        original = ARTIFACT_MANIFESTS[artifact_id]
        filename = original.files[0].filename
        payload = f"relocated-{artifact_id}-{index}".encode()
        candidate = clone_root / "artifacts" / artifact_id / filename
        candidate.parent.mkdir(parents=True, exist_ok=True)
        candidate.write_bytes(payload)
        digest = file_sha256(candidate)
        manifest = ArtifactManifest(
            artifact_id=artifact_id,
            repo_id=original.repo_id,
            revision=original.revision,
            storage_format=original.storage_format,
            quantization=original.quantization,
            files=(ArtifactFile(filename, len(payload), digest),),
        )
        manifests[artifact_id] = manifest
        candidates[artifact_id] = candidate
        records.append(
            {
                "artifact_id": artifact_id,
                "repo_id": manifest.repo_id,
                "revision": manifest.revision,
                "filename": filename,
                "local_path": str(original_root / "artifacts" / artifact_id / filename),
                "size": len(payload),
                "sha256": digest,
                "expected_size": len(payload),
                "expected_sha256": digest,
                "recorded_at": "2026-11-28T00:00:00+00:00",
            }
        )
    checksum_path = clone_root / "artifacts" / "checksums.json"
    checksum_path.parent.mkdir(parents=True, exist_ok=True)
    checksum_path.write_text(
        json.dumps({"schema_version": 1, "records": records}),
        encoding="utf-8",
    )
    return manifests, records, candidates


def test_exact_lm_eval_gsm8k_prompt_protocol() -> None:
    demonstrations, protocol_sha = load_gsm8k_prompt_protocol()
    messages = gsm8k_lm_eval_messages("What is 20 plus 22?", demonstrations)

    assert len(demonstrations) == 8
    assert len(protocol_sha) == 64
    assert messages == (ChatMessage("user", messages[0].content),)
    assert messages[0].content.count("Q: ") == 9
    assert messages[0].content.startswith(
        "Q: There are 15 trees in the grove. Grove workers will plant trees"
    )
    assert messages[0].content.endswith("Q: What is 20 plus 22?\nA:")


def test_verified_artifact_relocates_all_five_screen_conditions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clone_root = tmp_path / "clone"
    original_root = tmp_path / "sealed-original"
    artifact_ids = ("bf16", "gguf_q8_0", "awq", "gptq_int4", "gptq_int8")
    manifests, _, candidates = _relocated_artifact_records(
        clone_root,
        original_root,
        artifact_ids,
    )
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)
    run = SimpleNamespace(root=clone_root.resolve())

    conditions = ("bf16", "gguf_q8_0", "awq_int4", "gptq_int4", "gptq_int8")
    resolved = {condition: production.verified_artifact(run, condition) for condition in conditions}

    for condition in conditions:
        artifact_id = production.CONDITION_TO_ARTIFACT[condition]
        assert resolved[condition].path == candidates[artifact_id].resolve()
        assert resolved[condition].sha256 == file_sha256(candidates[artifact_id])


def test_relocated_run_preserves_sealed_artifact_evidence_without_rewriting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _run(tmp_path / "source")
    manifests, _, _ = _relocated_artifact_records(
        source.root,
        source.root,
        ("bf16", "gptq_int8"),
    )
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)
    monkeypatch.setattr(experiment, "ARTIFACT_MANIFESTS", manifests)
    evidence = source.derive_transition_evidence(RunStage.ARTIFACTS_VERIFIED)
    source.advance(RunStage.ARTIFACTS_VERIFIED, evidence)
    source_checksums = source.root / "artifacts" / "checksums.json"
    source_bytes = source_checksums.read_bytes()

    clone_path = tmp_path / "clone"
    shutil.copytree(source.root, clone_path)
    clone = StudyRun(clone_path)

    assert (clone.root / "artifacts" / "checksums.json").read_bytes() == source_bytes
    assert file_sha256(clone.root / "artifacts" / "checksums.json") == file_sha256(source_checksums)
    clone.verify_event_chain()
    assert clone.derive_transition_evidence(RunStage.ARTIFACTS_VERIFIED) == evidence
    assert production.verified_artifact(clone, "bf16").path == (
        clone.root / "artifacts" / "bf16" / "model.safetensors"
    )

    clone_artifact = clone.root / "artifacts" / "bf16" / "model.safetensors"
    clone_artifact.write_bytes(b"relocated-bf1x-0")
    with pytest.raises(ProductionSetupError, match="identity mismatch"):
        production.verified_artifact(clone, "bf16")
    with pytest.raises(experiment.ExperimentError, match="Pinned artifact verification mismatch"):
        clone.derive_transition_evidence(RunStage.ARTIFACTS_VERIFIED)


def test_verified_artifact_preserves_canonical_root_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "run"
    manifests, records, candidates = _relocated_artifact_records(
        run_root,
        tmp_path / "unused-original",
        ("bf16",),
    )
    records[0]["local_path"] = str(candidates["bf16"].resolve())
    (run_root / "artifacts" / "checksums.json").write_text(
        json.dumps({"schema_version": 1, "records": records}),
        encoding="utf-8",
    )
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)

    artifact = production.verified_artifact(SimpleNamespace(root=run_root.resolve()), "bf16")

    assert artifact.path == candidates["bf16"].resolve()


def test_verified_artifact_rejects_noncanonical_in_run_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root = tmp_path / "run"
    manifests, records, candidates = _relocated_artifact_records(
        run_root,
        run_root,
        ("bf16",),
    )
    shadow = run_root / "shadow" / "artifacts" / "bf16" / candidates["bf16"].name
    shadow.parent.mkdir(parents=True)
    shadow.write_bytes(candidates["bf16"].read_bytes())
    records[0]["local_path"] = str(shadow)
    (run_root / "artifacts" / "checksums.json").write_text(
        json.dumps({"schema_version": 1, "records": records}),
        encoding="utf-8",
    )
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)

    with pytest.raises(ProductionSetupError, match="not the canonical artifact target"):
        production.verified_artifact(SimpleNamespace(root=run_root.resolve()), "bf16")


def test_relocated_artifact_flows_through_native_gate_and_checkpoint_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    manifests, _, candidates = _relocated_artifact_records(
        run.root,
        tmp_path / "sealed-original",
        ("bf16",),
    )
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)
    artifact = production.verified_artifact(run, "bf16")
    record = production._evaluate_native_gate(
        run,
        "bf16",
        artifact,
        {"repo_id": manifests["bf16"].repo_id},
    )
    destination = run.root / "native_editability_gates" / "bf16.json"
    production._write_owner_only_json_once(destination, record)

    loaded = load_native_gate_record(run, "bf16")
    binding = checkpoint_evidence._native_gate_binding(
        run,
        {
            "condition": "bf16",
            "artifact": {"source_sha256": file_sha256(candidates["bf16"])},
        },
    )

    assert loaded["artifact"]["path"] == "artifacts/bf16/model.safetensors"
    assert binding["record_path"] == "native_editability_gates/bf16.json"
    assert binding["record"] == loaded


@pytest.mark.parametrize(
    "unsafe_path",
    (
        "/sealed/original/run/../run/artifacts/bf16/model.safetensors",
        "/sealed/original/run/not-artifacts/bf16/model.safetensors",
        "../../sealed-original/artifacts/bf16/model.safetensors",
        "/sealed//original/run/artifacts/bf16/model.safetensors",
    ),
)
def test_relocated_artifact_rejects_unsafe_provenance_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unsafe_path: str,
) -> None:
    clone_root = tmp_path / "clone"
    manifests, records, _ = _relocated_artifact_records(
        clone_root,
        tmp_path / "sealed-original",
        ("bf16",),
    )
    records[0]["local_path"] = unsafe_path
    (clone_root / "artifacts" / "checksums.json").write_text(
        json.dumps({"schema_version": 1, "records": records}),
        encoding="utf-8",
    )
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)

    with pytest.raises(ProductionSetupError, match="canonical relocation binding"):
        production.verified_artifact(SimpleNamespace(root=clone_root.resolve()), "bf16")


@pytest.mark.parametrize("symlink_kind", ("leaf", "parent"))
def test_relocated_artifact_rejects_symlinked_in_run_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    symlink_kind: str,
) -> None:
    clone_root = tmp_path / "clone"
    manifests, _, candidates = _relocated_artifact_records(
        clone_root,
        tmp_path / "sealed-original",
        ("bf16",),
    )
    candidate = candidates["bf16"]
    payload = candidate.read_bytes()
    candidate.unlink()
    outside = tmp_path / "outside" / candidate.name
    outside.parent.mkdir()
    outside.write_bytes(payload)
    if symlink_kind == "leaf":
        candidate.symlink_to(outside)
    else:
        candidate.parent.rmdir()
        candidate.parent.symlink_to(outside.parent, target_is_directory=True)
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)

    with pytest.raises(
        ProductionSetupError,
        match="relocated artifact target is unavailable or unsafe",
    ):
        production.verified_artifact(SimpleNamespace(root=clone_root.resolve()), "bf16")


def test_verified_artifact_requires_checksum_schema_v1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clone_root = tmp_path / "clone"
    manifests, records, _ = _relocated_artifact_records(
        clone_root,
        tmp_path / "sealed-original",
        ("bf16",),
    )
    (clone_root / "artifacts" / "checksums.json").write_text(
        json.dumps({"schema_version": 2, "records": records}),
        encoding="utf-8",
    )
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)

    with pytest.raises(ProductionSetupError, match="schema is invalid"):
        production.verified_artifact(SimpleNamespace(root=clone_root.resolve()), "bf16")


@pytest.mark.parametrize("tampered", (b"x", b"relocated-bf1x-0"))
def test_relocated_artifact_rejects_size_or_hash_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tampered: bytes,
) -> None:
    clone_root = tmp_path / "clone"
    manifests, _, candidates = _relocated_artifact_records(
        clone_root,
        tmp_path / "sealed-original",
        ("bf16",),
    )
    candidates["bf16"].write_bytes(tampered)
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)

    with pytest.raises(ProductionSetupError, match="identity mismatch"):
        production.verified_artifact(SimpleNamespace(root=clone_root.resolve()), "bf16")


@pytest.mark.parametrize(
    ("field", "invalid"),
    (
        ("repo_id", "attacker/model"),
        ("revision", "0" * 40),
        ("expected_size", 1),
        ("expected_sha256", "0" * 64),
    ),
)
def test_relocated_artifact_rejects_mismatched_checksum_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    invalid: object,
) -> None:
    clone_root = tmp_path / "clone"
    manifests, records, _ = _relocated_artifact_records(
        clone_root,
        tmp_path / "sealed-original",
        ("bf16",),
    )
    records[0][field] = invalid
    (clone_root / "artifacts" / "checksums.json").write_text(
        json.dumps({"schema_version": 1, "records": records}),
        encoding="utf-8",
    )
    monkeypatch.setattr(production, "ARTIFACT_MANIFESTS", manifests)

    with pytest.raises(ProductionSetupError, match="identity mismatch"):
        production.verified_artifact(SimpleNamespace(root=clone_root.resolve()), "bf16")


def test_auxiliary_manifest_hashes_only_safe_downloaded_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    directory = run.root / "artifacts" / "bf16"
    directory.mkdir(parents=True)
    contents = {
        "config.json": '{"model_type":"qwen2"}',
        "tokenizer_config.json": '{"chat_template":"fixture"}',
        "tokenizer.json": '{"version":"1.0"}',
        "generation_config.json": '{"do_sample":false}',
    }
    for name, content in contents.items():
        (directory / name).write_text(content, encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"not-used-by-this-test")
    (directory / "README.md").write_text("ignored", encoding="utf-8")
    monkeypatch.setattr(production, "verified_artifact", lambda _run, _condition: object())

    path = write_auxiliary_manifest(run, "bf16")
    spec = load_auxiliary_spec(run, "bf16")

    assert path == directory / "auxiliary-manifest.json"
    assert set(spec.files) == set(contents)
    assert spec.directory == directory
    assert all(spec.files[name] == file_sha256(directory / name) for name in contents)
    with pytest.raises(ProductionSetupError, match="overwrite"):
        write_auxiliary_manifest(run, "bf16")

    (directory / "config.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ProductionSetupError, match="hash mismatch"):
        load_auxiliary_spec(run, "bf16")


def test_visible_probe_loader_never_opens_hidden_or_final_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    data = run.root / "data"
    development = data / "development"
    gsm = [Example(f"gsm-{index}", f"problem {index}", "#### 1") for index in range(1024)]
    ifeval = [
        Example(
            f"ifeval-{index}",
            f"instruction {index}",
            metadata={"constraints": []},
        )
        for index in range(1024)
    ]
    gsm_path = development / "gsm8k-visible.jsonl"
    ifeval_path = development / "ifeval-visible.jsonl"
    write_jsonl_atomic(gsm_path, gsm)
    write_jsonl_atomic(ifeval_path, ifeval)
    gsm_fingerprint = fingerprint_examples("gsm8k_visible", "visible", gsm)
    ifeval_fingerprint = fingerprint_examples("ifeval_synthetic_visible", "visible", ifeval)
    manifest = {
        "schema_version": 1,
        "sources": {
            "gsm8k": {
                "repo_id": run.config.raw["data"]["gsm8k"]["repo_id"],
                "revision": run.config.raw["data"]["gsm8k"]["revision"],
            },
            "ifeval": {
                "repo_id": run.config.raw["data"]["ifeval_final"]["repo_id"],
                "revision": run.config.raw["data"]["ifeval_final"]["revision"],
            },
        },
        "files": {
            "gsm8k_visible": {
                "path": "development/gsm8k-visible.jsonl",
                **dataclasses.asdict(gsm_fingerprint),
            },
            "ifeval_synthetic_visible": {
                "path": "development/ifeval-visible.jsonl",
                **dataclasses.asdict(ifeval_fingerprint),
            },
            "gsm8k_hidden": {"path": "development/do-not-open-hidden.jsonl"},
            "gsm8k_final": {"path": "final_locked/do-not-open-final.jsonl"},
            "ifeval_final": {"path": "final_locked/do-not-open-ifeval.jsonl"},
        },
    }
    manifest_path = data / "dataset-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    state = dict(run.state)
    state["dataset_manifest"] = {
        "path": "data/dataset-manifest.json",
        "sha256": file_sha256(manifest_path),
        "fingerprints": {"gsm8k": "a" * 64, "ifeval": "b" * 64},
    }
    (run.root / StudyRun.STATE_FILE).write_text(json.dumps(state), encoding="utf-8")
    opened: list[Path] = []
    original = production.read_jsonl

    def recording_reader(path: str | Path):
        opened.append(Path(path))
        return original(path)

    monkeypatch.setattr(production, "read_jsonl", recording_reader)
    visible = load_visible_probe_data(run)

    assert len(visible.gsm8k) == len(visible.ifeval) == 1024
    assert opened == [gsm_path, ifeval_path]


class _BaselineBackend:
    name = "fixture-baseline"

    def __init__(self) -> None:
        self.limits: list[int] = []
        self.artifact_loader = type(
            "FixtureGGUFLoader",
            (),
            {
                "n_ctx": 8192,
                "n_gpu_layers": -1,
                "n_threads": 16,
                "n_threads_batch": 16,
            },
        )()

    def generate(self, conversations, settings):
        self.limits.append(settings.max_new_tokens)
        prompt = conversations[0][0].content
        text = "The answer is 42" if "math" in prompt else "OK"
        return [GenerationResult(text, 10, 4, 0.25, "stop", 123)]

    def tokenize_chat(self, conversation):
        return [len(message.content) for message in conversation]


class _InterruptingBaselineBackend(_BaselineBackend):
    def __init__(self, *, fail_after: int | None = None) -> None:
        super().__init__()
        self.fail_after = fail_after
        self.completed = 0

    def generate(self, conversations, settings):
        if self.fail_after is not None and self.completed >= self.fail_after:
            raise RuntimeError("simulated local inference interruption")
        self.completed += 1
        return super().generate(conversations, settings)


def _visible_fixture() -> VisibleProbeData:
    messages_math = (ChatMessage("user", "math"),)
    messages_instruction = (ChatMessage("user", "instruction"),)
    return VisibleProbeData(
        (ProbeCase("g", "gsm8k", messages_math, lambda output: "42" in output),),
        (ProbeCase("i", "ifeval", messages_instruction, lambda output: output == "OK"),),
        {"gsm8k": "a" * 64, "ifeval": "b" * 64},
        "c" * 64,
    )


def _gguf_fixture_artifact(tmp_path: Path) -> VerifiedArtifact:
    manifest_file = ARTIFACT_MANIFESTS["gguf_q2_k"].files[0]
    return VerifiedArtifact(
        "gguf_q2_k",
        "gguf_q2_k",
        tmp_path / manifest_file.filename,
        manifest_file.expected_sha256 or "",
        manifest_file.expected_size,
    )


def test_llama_cpp_native_build_fingerprint_is_path_independent_and_content_bound(
    tmp_path: Path,
) -> None:
    outputs = []
    for directory_name in ("first", "second"):
        library_directory = tmp_path / directory_name / "lib"
        library_directory.mkdir(parents=True)
        llama_versioned = library_directory / "libllama.so.1.0.0"
        llama_versioned.write_bytes(b"llama-build")
        (library_directory / "libllama.so.1").symlink_to(llama_versioned.name)
        (library_directory / "libllama.so").symlink_to("libllama.so.1")
        ggml_versioned = library_directory / "libggml-cpu.so.1.0.0"
        ggml_versioned.write_bytes(b"cpu-build")
        (library_directory / "libggml-cpu.so").symlink_to(ggml_versioned.name)
        outputs.append(
            production._fingerprint_llama_cpp_native_build(library_directory / "libllama.so")
        )

    assert outputs[0] == outputs[1]
    loaded, build = outputs[0]
    assert loaded["names"] == ["libllama.so", "libllama.so.1", "libllama.so.1.0.0"]
    assert build["sha256"] == canonical_sha256(
        {"schema_version": 1, "libraries": build["libraries"]}
    )
    assert str(tmp_path) not in json.dumps(outputs[0], sort_keys=True)

    (tmp_path / "second" / "lib" / "libggml-cpu.so.1.0.0").write_bytes(b"different-build")
    changed = production._fingerprint_llama_cpp_native_build(
        tmp_path / "second" / "lib" / "libllama.so"
    )
    assert changed[1]["sha256"] != build["sha256"]


def test_optional_llama_cpp_build_manifest_is_owner_only_and_path_independent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WSP_LLAMA_CPP_BUILD_MANIFEST", raising=False)
    assert production._llama_cpp_build_manifest_provenance() is None

    manifest = tmp_path / "build-manifest.json"
    manifest.write_text('{"cuda":"12.8","architecture":"sm120"}\n', encoding="utf-8")
    manifest.chmod(0o600)
    monkeypatch.setenv("WSP_LLAMA_CPP_BUILD_MANIFEST", str(manifest))
    provenance = production._llama_cpp_build_manifest_provenance()
    assert provenance == {
        "size": manifest.stat().st_size,
        "sha256": file_sha256(manifest),
    }
    assert str(tmp_path) not in json.dumps(provenance)

    manifest.chmod(0o644)
    with pytest.raises(ProductionSetupError, match="owner-only"):
        production._llama_cpp_build_manifest_provenance()


def test_gguf_runtime_metadata_records_native_build_and_gpu_capability() -> None:
    runtime = production._runtime_metadata(_BaselineBackend(), "gguf_q2_k")

    native = runtime["llama_cpp"]["native_runtime"]
    assert native["gpu_offload_supported"] is False
    assert native["loaded_library"]["sha256"] == "a" * 64
    assert native["native_build"]["sha256"] == canonical_sha256(
        {
            "schema_version": 1,
            "libraries": native["native_build"]["libraries"],
        }
    )


def test_production_gguf_preflight_requires_gpu_capable_native_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(production, "_require_package", lambda _package: None)
    monkeypatch.setattr(
        production,
        "_llama_cpp_runtime_provenance",
        lambda: _gguf_native_runtime_fixture(gpu_offload_supported=False),
    )
    with pytest.raises(ProductionSetupError, match="CPU-only"):
        production._preflight_runtime("gguf_q2_k")

    monkeypatch.setattr(
        production,
        "_llama_cpp_runtime_provenance",
        lambda: _gguf_native_runtime_fixture(gpu_offload_supported=True, marker="a"),
    )
    production._preflight_runtime("gguf_q2_k")


def test_checkpoint_evaluation_factory_isolates_and_cleans_packed_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    paid_work = run.root / "editor_work" / "pilot-gguf_q8_0-r1-31415"
    paid_work.mkdir(parents=True)
    paid_sentinel = paid_work / "paid-session-version.gguf"
    paid_sentinel.write_bytes(b"paid-session")
    evidence = run.root / "checkpoint_evaluations" / "evidence.json"
    evidence.parent.mkdir()
    evidence.write_text('{"write_once":true}\n', encoding="utf-8")
    captured: dict[str, Path] = {}

    def fake_builder(**kwargs):
        workspace = kwargs["packed_work_directory"]
        assert isinstance(workspace, Path)
        assert workspace != paid_work
        assert list(workspace.iterdir()) == []
        captured["workspace"] = workspace
        (workspace / "restored-checkpoint.gguf").write_bytes(b"restored")
        return production.EditorFactoryResult(
            toolbox=SimpleNamespace(),
            quantization={},
            baseline_metrics={},
        )

    monkeypatch.setattr(production, "_production_toolbox_factory", fake_builder)
    produced = production.production_checkpoint_evaluation_toolbox_factory(
        run=run,
        phase="pilot",
        condition="gguf_q8_0",
        replicate=1,
    )

    workspace = captured["workspace"]
    assert workspace.is_dir()
    assert produced.cleanup is not None
    produced.cleanup()
    assert not workspace.exists()
    assert paid_sentinel.read_bytes() == b"paid-session"
    assert evidence.read_text(encoding="utf-8") == '{"write_once":true}\n'


def test_baseline_payload_has_replayable_items_and_telemetry(tmp_path: Path) -> None:
    run = _run(tmp_path)
    visible = _visible_fixture()
    artifact = _gguf_fixture_artifact(tmp_path)
    backend = _BaselineBackend()
    payload = production._evaluate_visible_baseline(
        run,
        "gguf_q2_k",
        artifact,
        backend,
        visible,
        tokenizer_sha256="d" * 64,
        auxiliary_manifest_sha256=None,
    )
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = production._load_existing_baseline(
        path,
        "gguf_q2_k",
        artifact.sha256,
        run=run,
        visible=visible,
    )
    assert backend.limits == [768, 1280]
    assert loaded["metrics"] == {"gsm8k": 1.0, "ifeval": 1.0}
    assert loaded["macro_accuracy"] == 1.0
    assert loaded["telemetry"]["gsm8k"]["n_outputs"] == 1
    assert loaded["final_data_opened"] is False

    payload["items"][0]["correct"] = False
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProductionSetupError, match="item score"):
        production._load_existing_baseline(
            path,
            "gguf_q2_k",
            artifact.sha256,
            run=run,
            visible=visible,
        )


def test_baseline_progress_resumes_exact_prefix_and_is_owner_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _run(tmp_path)
    visible = _visible_fixture()
    artifact = _gguf_fixture_artifact(tmp_path)
    progress = tmp_path / "progress"
    monkeypatch.setattr(production, "_BASELINE_PROGRESS_INTERVAL", 1)

    interrupted = _InterruptingBaselineBackend(fail_after=1)
    with pytest.raises(RuntimeError, match="interruption"):
        production._evaluate_visible_baseline(
            run,
            "gguf_q2_k",
            artifact,
            interrupted,
            visible,
            tokenizer_sha256="d" * 64,
            auxiliary_manifest_sha256=None,
            progress_directory=progress,
        )

    assert interrupted.limits == [768]
    assert (progress / "header.json").stat().st_mode & 0o777 == 0o600
    assert (progress / "items" / "000000.json").stat().st_mode & 0o777 == 0o600
    assert progress.stat().st_mode & 0o777 == 0o700
    assert [path.name for path in (progress / "items").iterdir()] == ["000000.json"]

    resumed = _InterruptingBaselineBackend()
    payload = production._evaluate_visible_baseline(
        run,
        "gguf_q2_k",
        artifact,
        resumed,
        visible,
        tokenizer_sha256="d" * 64,
        auxiliary_manifest_sha256=None,
        progress_directory=progress,
    )

    assert resumed.limits == [1280]
    assert [row["item_id"] for row in payload["items"]] == ["g", "i"]
    assert sorted(path.name for path in (progress / "items").iterdir()) == [
        "000000.json",
        "000001.json",
    ]
    stderr = capsys.readouterr().err
    assert "gguf_q2_k: 1/2" in stderr
    assert "gguf_q2_k: resumed 1/2" in stderr
    assert "gguf_q2_k: 2/2" in stderr

    already_complete = _InterruptingBaselineBackend(fail_after=0)
    replayed = production._evaluate_visible_baseline(
        run,
        "gguf_q2_k",
        artifact,
        already_complete,
        visible,
        tokenizer_sha256="d" * 64,
        auxiliary_manifest_sha256=None,
        progress_directory=progress,
    )
    assert already_complete.limits == []
    assert replayed == payload


def test_baseline_progress_rejects_binding_change_before_generation(tmp_path: Path) -> None:
    run = _run(tmp_path)
    visible = _visible_fixture()
    artifact = _gguf_fixture_artifact(tmp_path)
    progress = tmp_path / "progress"
    interrupted = _InterruptingBaselineBackend(fail_after=1)
    with pytest.raises(RuntimeError, match="interruption"):
        production._evaluate_visible_baseline(
            run,
            "gguf_q2_k",
            artifact,
            interrupted,
            visible,
            tokenizer_sha256="d" * 64,
            auxiliary_manifest_sha256=None,
            progress_directory=progress,
        )

    backend = _InterruptingBaselineBackend()
    with pytest.raises(ProductionSetupError, match="binding"):
        production._evaluate_visible_baseline(
            run,
            "gguf_q2_k",
            artifact,
            backend,
            visible,
            tokenizer_sha256="e" * 64,
            auxiliary_manifest_sha256=None,
            progress_directory=progress,
        )
    assert backend.limits == []


def test_baseline_progress_rejects_cpu_to_cuda_runtime_change_before_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    visible = _visible_fixture()
    artifact = _gguf_fixture_artifact(tmp_path)
    progress = tmp_path / "progress"
    monkeypatch.setattr(
        production,
        "_llama_cpp_runtime_provenance",
        lambda: _gguf_native_runtime_fixture(gpu_offload_supported=False, marker="a"),
    )
    with pytest.raises(RuntimeError, match="interruption"):
        production._evaluate_visible_baseline(
            run,
            "gguf_q2_k",
            artifact,
            _InterruptingBaselineBackend(fail_after=1),
            visible,
            tokenizer_sha256="d" * 64,
            auxiliary_manifest_sha256=None,
            progress_directory=progress,
        )

    monkeypatch.setattr(
        production,
        "_llama_cpp_runtime_provenance",
        lambda: _gguf_native_runtime_fixture(gpu_offload_supported=True, marker="a"),
    )
    cuda_backend = _InterruptingBaselineBackend()
    with pytest.raises(ProductionSetupError, match="binding"):
        production._evaluate_visible_baseline(
            run,
            "gguf_q2_k",
            artifact,
            cuda_backend,
            visible,
            tokenizer_sha256="d" * 64,
            auxiliary_manifest_sha256=None,
            progress_directory=progress,
        )
    assert cuda_backend.limits == []


def test_baseline_progress_rejects_tampered_hash_chain_and_order(tmp_path: Path) -> None:
    run = _run(tmp_path)
    visible = _visible_fixture()
    artifact = _gguf_fixture_artifact(tmp_path)
    progress = tmp_path / "progress"
    payload = production._evaluate_visible_baseline(
        run,
        "gguf_q2_k",
        artifact,
        _BaselineBackend(),
        visible,
        tokenizer_sha256="d" * 64,
        auxiliary_manifest_sha256=None,
        progress_directory=progress,
    )
    first_path = progress / "items" / "000000.json"
    first = json.loads(first_path.read_text(encoding="utf-8"))
    first["record_sha256"] = "0" * 64
    first_path.write_text(json.dumps(first), encoding="utf-8")
    first_path.chmod(0o600)

    backend = _InterruptingBaselineBackend()
    with pytest.raises(ProductionSetupError, match="hash chain"):
        production._evaluate_visible_baseline(
            run,
            "gguf_q2_k",
            artifact,
            backend,
            visible,
            tokenizer_sha256="d" * 64,
            auxiliary_manifest_sha256=None,
            progress_directory=progress,
        )
    assert backend.limits == []

    final_path = tmp_path / "baseline.json"
    payload["items"] = list(reversed(payload["items"]))
    final_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ProductionSetupError, match="generation row"):
        production._load_existing_baseline(
            final_path,
            "gguf_q2_k",
            artifact.sha256,
            run=run,
            visible=visible,
        )


def test_native_gate_record_is_canonical_and_owner_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _run(tmp_path)
    source = run.root / "artifacts" / "bf16" / "model.safetensors"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"fixture")
    artifact = VerifiedArtifact(
        "bf16",
        "bf16",
        source,
        file_sha256(source),
        source.stat().st_size,
    )
    model = {"repo_id": "Qwen/Qwen2.5-0.5B-Instruct"}
    record = production._evaluate_native_gate(run, "bf16", artifact, model)
    destination = run.root / "native_editability_gates" / "bf16.json"
    production._write_owner_only_json_once(destination, record)
    monkeypatch.setattr(production, "verified_artifact", lambda _run, _condition: artifact)

    loaded = load_native_gate_record(run, "bf16")
    assert loaded["gate"]["status"] == "not_applicable"
    assert loaded["record_id"] == canonical_sha256(
        {key: value for key, value in loaded.items() if key != "record_id"}
    )
    assert destination.stat().st_mode & 0o077 == 0
