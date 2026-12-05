from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

import wsp_quant.baseline_import as baseline_import
from wsp_quant.cli import build_parser
from wsp_quant.config import canonical_sha256
from wsp_quant.experiment import StudyRun

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path: Path, name: str, study_id: str) -> StudyRun:
    source = (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    lines = source.splitlines()
    lines[1] = f"study_id: {study_id}"
    config = tmp_path / f"{name}.yaml"
    config.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config.chmod(0o600)
    return StudyRun.create(
        tmp_path / name,
        experiment_config=config,
        model_config=ROOT / "configs" / "models.yaml",
    )


def _binding(raw: bytes = b'{"runtime":"cuda"}\n') -> baseline_import._RuntimeBinding:
    digest = hashlib.sha256(raw).hexdigest()
    native = {
        "schema_version": 1,
        "gpu_offload_supported": True,
        "build_manifest": {"size": len(raw), "sha256": digest},
    }
    return baseline_import._RuntimeBinding(
        active_manifest_bytes=raw,
        active_manifest_sha256=digest,
        active_manifest_size=len(raw),
        source_manifest_sha256=digest,
        live_llama_cpp_native_runtime=native,
    )


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_execute_is_write_once_archives_exact_sources_and_records_zero_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _run(tmp_path, "source", "source-study")
    destination = _run(tmp_path, "destination", "destination-study")
    source_record = source.root / "fixture-source.json"
    source_bytes = b'{"immutable":"source-record"}\n'
    source_record.write_bytes(source_bytes)
    source_record.chmod(0o600)
    destination_record = destination.root / "baselines" / "bf16.json"
    payload = {
        "study_id": destination.config.study_id,
        "config_fingerprint": destination.config.fingerprint,
        "import_provenance": {
            "source_record_sha256": hashlib.sha256(source_bytes).hexdigest()
        },
    }
    prepared = baseline_import._PreparedRecord(
        condition="bf16",
        source_path=source_record,
        source_bytes=source_bytes,
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        destination_path=destination_record,
        payload=payload,
        artifact_sha256="1" * 64,
        runtime_id="2" * 64,
        source_auxiliary_manifest_sha256="3" * 64,
        destination_auxiliary_manifest_sha256="4" * 64,
    )
    binding = _binding()
    equivalence = {
        "schema_version": 1,
        "equivalence_sha256": "5" * 64,
    }
    monkeypatch.setattr(baseline_import, "_preflight_runs", lambda *unused: None)
    monkeypatch.setattr(
        baseline_import,
        "_runtime_binding",
        lambda *unused: binding,
    )
    monkeypatch.setattr(
        baseline_import,
        "_execution_equivalence",
        lambda *unused: equivalence,
    )
    monkeypatch.setattr(
        baseline_import,
        "_prepare_records",
        lambda *unused: (prepared,),
    )
    monkeypatch.setattr(
        baseline_import,
        "_validate_destination_records",
        lambda *unused: None,
    )
    monkeypatch.setattr(
        baseline_import,
        "_run_identity",
        lambda run: {
            "study_id": run.config.study_id,
            "config_fingerprint": run.config.fingerprint,
        },
    )

    before = sorted(path.relative_to(destination.root) for path in destination.root.rglob("*"))
    preview = baseline_import.import_visible_baselines(source, destination)
    after = sorted(path.relative_to(destination.root) for path in destination.root.rglob("*"))
    assert before == after
    assert preview["executed"] is False
    assert preview["inference_requests"] == 0
    assert preview["editor_api_calls"] == 0

    result = baseline_import.import_visible_baselines(source, destination, execute=True)

    runtime_manifest = destination.root / "runtime_manifests" / "llama_cpp_cuda.json"
    archived = destination.root / "baseline_imports" / "source_records" / "bf16.json"
    manifest = destination.root / "baseline_imports" / "visible-baselines-v1.json"
    assert runtime_manifest.read_bytes() == binding.active_manifest_bytes
    assert archived.read_bytes() == source_bytes
    assert source_record.read_bytes() == source_bytes
    assert _mode(runtime_manifest) == 0o600
    assert _mode(archived) == 0o600
    assert _mode(destination_record) == 0o600
    assert _mode(manifest) == 0o600
    assert result["executed"] is True
    assert result["runtime_manifest_sha256"] == binding.active_manifest_sha256
    assert not any((destination.root / name).exists() for name in baseline_import._FORBIDDEN_IMPORT_CATEGORIES)

    events = [
        json.loads(line)
        for line in (destination.root / StudyRun.EVENT_FILE).read_text(encoding="utf-8").splitlines()
    ]
    event = events[-1]
    assert event["event_type"] == "visible_baselines_imported"
    assert event["payload"]["inference_requests"] == 0
    assert event["payload"]["editor_api_calls"] == 0
    assert event["payload"]["final_data_opened"] is False
    assert event["payload"]["runtime_manifest_sha256"] == binding.active_manifest_sha256
    assert event["payload"]["source_records_archive_sha256"] == canonical_sha256(
        [{"condition": "bf16", "sha256": prepared.source_sha256}]
    )

    with pytest.raises(baseline_import.BaselineImportError, match="reuse import directory"):
        baseline_import.import_visible_baselines(source, destination, execute=True)


def test_failed_publish_rolls_back_all_import_files_and_does_not_append_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _run(tmp_path, "source", "source-study")
    destination = _run(tmp_path, "destination", "destination-study")
    source_record = source.root / "fixture-source.json"
    source_bytes = b'{"immutable":true}\n'
    source_record.write_bytes(source_bytes)
    source_record.chmod(0o600)
    prepared = baseline_import._PreparedRecord(
        condition="bf16",
        source_path=source_record,
        source_bytes=source_bytes,
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        destination_path=destination.root / "baselines" / "bf16.json",
        payload={"fixture": True},
        artifact_sha256="1" * 64,
        runtime_id="2" * 64,
        source_auxiliary_manifest_sha256=None,
        destination_auxiliary_manifest_sha256=None,
    )
    monkeypatch.setattr(baseline_import, "_preflight_runs", lambda *unused: None)
    monkeypatch.setattr(baseline_import, "_runtime_binding", lambda *unused: _binding())
    monkeypatch.setattr(
        baseline_import,
        "_execution_equivalence",
        lambda *unused: {"equivalence_sha256": "5" * 64},
    )
    monkeypatch.setattr(baseline_import, "_prepare_records", lambda *unused: (prepared,))
    monkeypatch.setattr(
        baseline_import,
        "_validate_destination_records",
        lambda *unused: (_ for _ in ()).throw(RuntimeError("validation failure")),
    )
    monkeypatch.setattr(
        baseline_import,
        "_run_identity",
        lambda run: {"study_id": run.config.study_id},
    )
    event_bytes = (destination.root / StudyRun.EVENT_FILE).read_bytes()

    with pytest.raises(RuntimeError, match="validation failure"):
        baseline_import.import_visible_baselines(source, destination, execute=True)

    assert (destination.root / StudyRun.EVENT_FILE).read_bytes() == event_bytes
    for name in ("runtime_manifests", "baseline_imports", "baselines"):
        assert not (destination.root / name).exists()


def test_runtime_binding_rejects_manifest_inside_either_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _run(tmp_path, "source", "source-study")
    destination = _run(tmp_path, "destination", "destination-study")
    unsafe = source.root / "old-runtime-manifest.json"
    unsafe.write_text("{}\n", encoding="utf-8")
    unsafe.chmod(0o600)
    monkeypatch.setenv("WSP_LLAMA_CPP_BUILD_MANIFEST", str(unsafe))

    with pytest.raises(baseline_import.BaselineImportError, match="independent"):
        baseline_import._runtime_binding(source, destination)


def test_runtime_binding_requires_exact_external_active_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _run(tmp_path, "source", "source-study")
    destination = _run(tmp_path, "destination", "destination-study")
    raw = b'{"cuda":"12.8","wheel":"llama-cpp-python"}\n'
    active = tmp_path / "active-build-manifest.json"
    active.write_bytes(raw)
    active.chmod(0o600)
    source_runtime = source.root / "runtime_manifests"
    source_runtime.mkdir(mode=0o700)
    source_manifest = source_runtime / "llama_cpp_cuda.json"
    source_manifest.write_bytes(raw)
    source_manifest.chmod(0o600)
    digest = hashlib.sha256(raw).hexdigest()
    native = {
        "schema_version": 1,
        "gpu_offload_supported": True,
        "build_manifest": {"size": len(raw), "sha256": digest},
    }
    monkeypatch.setenv("WSP_LLAMA_CPP_BUILD_MANIFEST", str(active))
    monkeypatch.setattr(
        baseline_import.production_module,
        "_preflight_runtime",
        lambda unused: None,
    )
    monkeypatch.setattr(
        baseline_import.production_module,
        "_llama_cpp_runtime_provenance",
        lambda: native,
    )

    binding = baseline_import._runtime_binding(source, destination)
    assert binding.active_manifest_bytes == raw
    assert binding.live_llama_cpp_native_runtime == native

    source_manifest.write_text('{"different":true}\n', encoding="utf-8")
    with pytest.raises(baseline_import.BaselineImportError, match="differs"):
        baseline_import._runtime_binding(source, destination)


def test_prepare_rejects_source_runtime_that_differs_from_live_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _run(tmp_path, "source", "source-study")
    destination = _run(tmp_path, "destination", "destination-study")
    baseline_root = source.root / "baselines"
    baseline_root.mkdir(mode=0o700)
    source_path = baseline_root / "bf16.json"
    source_path.write_text("{}\n", encoding="utf-8")
    source_path.chmod(0o600)
    source_runtime = {
        "backend": "version-aware:canonical-safetensors",
        "condition": "bf16",
        "packages": {"torch": "old"},
    }
    source_payload = {key: None for key in baseline_import._BASELINE_KEYS}
    source_payload.update(
        {
            "tokenizer": {"sha256": "6" * 64},
            "runtime": source_runtime,
            "runtime_id": canonical_sha256(source_runtime),
            "auxiliary_manifest_sha256": "7" * 64,
        }
    )
    artifact = SimpleNamespace(
        artifact_id="bf16",
        sha256="1" * 64,
        size=123,
        path=tmp_path / "artifact.safetensors",
    )
    visible = SimpleNamespace(cases=(), dataset_fingerprints={}, prompt_protocol_sha256="8" * 64)
    monkeypatch.setattr(baseline_import, "BASELINE_CONDITIONS", ("bf16",))
    monkeypatch.setattr(baseline_import, "verified_artifact", lambda *unused: artifact)
    monkeypatch.setattr(baseline_import, "load_visible_probe_data", lambda *unused: visible)
    monkeypatch.setattr(
        baseline_import,
        "_auxiliary_equivalence",
        lambda *unused: (
            {"manifest_sha256": "7" * 64},
            {"manifest_sha256": "9" * 64},
        ),
    )
    monkeypatch.setattr(
        baseline_import,
        "_load_existing_baseline",
        lambda *unused, **unused_keywords: source_payload,
    )
    monkeypatch.setattr(
        baseline_import,
        "_live_runtime_metadata",
        lambda *unused: {
            "backend": "version-aware:canonical-safetensors",
            "condition": "bf16",
            "packages": {"torch": "current"},
        },
    )

    with pytest.raises(baseline_import.BaselineImportError, match="Live canonical runtime"):
        baseline_import._prepare_records(
            source,
            destination,
            {"equivalence_sha256": "5" * 64},
            _binding(),
        )


def test_only_study_id_and_editor_are_removed_from_config_equivalence() -> None:
    first = {"study_id": "old", "seed": 7, "editor": {"rounds": 10}, "budget": 150}
    allowed = {"study_id": "new", "seed": 7, "editor": {"rounds": 25}, "budget": 150}
    changed_seed = {**allowed, "seed": 8}
    assert baseline_import._baseline_config_projection(first) == baseline_import._baseline_config_projection(allowed)
    assert baseline_import._baseline_config_projection(first) != baseline_import._baseline_config_projection(changed_seed)


def test_import_cli_is_dry_run_by_default() -> None:
    parsed = build_parser().parse_args(["import-visible-baselines", "source", "destination"])
    assert parsed.execute is False
    assert parsed.func.__name__ == "command_import_visible_baselines"
