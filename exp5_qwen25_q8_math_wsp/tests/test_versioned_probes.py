from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from wsp_quant.harness import EditorToolbox, EffectiveEdit, TensorDescriptor, ToolQuota
from wsp_quant.inference import ChatMessage, GenerationResult, GenerationSettings
from wsp_quant.probes import BalancedProbeRunner, ProbeCase
from wsp_quant.versioned_probes import (
    TRUSTED_ARTIFACT_LOADER_PROTOCOL,
    ArtifactBinding,
    CanonicalArtifactBackendLoader,
    CanonicalGGUFBackendLoader,
    CanonicalSafetensorsBackendLoader,
    LoadedArtifactBackend,
    PathBoundBackendLoader,
    VersionAwareLocalBackend,
    VersionedProbeError,
    build_version_aware_probe_runner,
    is_trusted_canonical_loader,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _Store:
    def __init__(self, path: Path) -> None:
        self.publish(path)

    def publish(self, path: Path, *, token: str | None = None) -> None:
        self.current_path = path.resolve()
        self.current_version_token = token or _sha256(path)


class _Backend:
    name = "fixture-backend"

    def __init__(self, path: Path, events: list[tuple[str, str]]) -> None:
        self.bound_path = path.resolve()
        self.text = path.read_text(encoding="utf-8")
        self.events = events
        self.closed = False
        events.append(("load", self.bound_path.name))

    def generate(self, conversations, settings):
        assert not self.closed
        return [GenerationResult(self.text, 3, 5, 0.1, "stop") for _ in conversations]

    def tokenize_chat(self, conversation):
        assert not self.closed
        return [len(message.content) for message in conversation]

    def close(self) -> None:
        assert not self.closed
        self.closed = True
        self.events.append(("close", self.bound_path.name))


def _loader(events: list[tuple[str, str]]) -> PathBoundBackendLoader:
    return PathBoundBackendLoader(
        lambda snapshot: _Backend(snapshot.path, events),
        bound_path=lambda backend: backend.bound_path,
        unload=lambda backend: backend.close(),
        name="fixture",
    )


def _settings() -> GenerationSettings:
    return GenerationSettings(max_new_tokens=8)


def _conversation():
    return [(ChatMessage("user", "question"),)]


@pytest.mark.parametrize("suffix", [".gguf", ".safetensors"])
def test_backend_reloads_only_when_store_path_or_version_changes(
    tmp_path: Path, suffix: str
) -> None:
    first = tmp_path / f"first{suffix}"
    second = tmp_path / f"second{suffix}"
    identical_copy = tmp_path / f"identical{suffix}"
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")
    identical_copy.write_text("second", encoding="utf-8")
    store = _Store(first)
    events: list[tuple[str, str]] = []
    backend = VersionAwareLocalBackend(store, _loader(events))

    assert backend.generate(_conversation(), _settings())[0].text == "first"
    assert backend.generate(_conversation(), _settings())[0].text == "first"
    assert events == [("load", first.name)]

    store.publish(second)
    assert backend.generate(_conversation(), _settings())[0].text == "second"
    assert events[-2:] == [("close", first.name), ("load", second.name)]

    # A path transition reloads even when its content token is unchanged.
    store.publish(identical_copy)
    assert backend.generate(_conversation(), _settings())[0].text == "second"
    assert events[-2:] == [("close", second.name), ("load", identical_copy.name)]

    # Restoring an earlier copy-on-write artifact reloads that exact version.
    store.publish(first)
    assert backend.generate(_conversation(), _settings())[0].text == "first"
    assert events[-2:] == [("close", identical_copy.name), ("load", first.name)]
    assert backend.reload_count == 4


def test_same_path_new_version_token_forces_reload(tmp_path: Path) -> None:
    artifact = tmp_path / "model.safetensors"
    artifact.write_text("before", encoding="utf-8")
    store = _Store(artifact)
    events: list[tuple[str, str]] = []
    backend = VersionAwareLocalBackend(store, _loader(events))
    assert backend.generate(_conversation(), _settings())[0].text == "before"

    artifact.write_text("after", encoding="utf-8")
    store.publish(artifact)
    assert backend.generate(_conversation(), _settings())[0].text == "after"
    assert events == [
        ("load", artifact.name),
        ("close", artifact.name),
        ("load", artifact.name),
    ]


def test_versioned_backend_exposes_exact_loaded_model_for_bf16(tmp_path: Path) -> None:
    artifact = tmp_path / "model.safetensors"
    artifact.write_text("weights", encoding="utf-8")
    model = object()
    events: list[tuple[str, str]] = []

    def factory(snapshot):
        loaded = _Backend(snapshot.path, events)
        loaded.model = model
        return loaded

    loader = PathBoundBackendLoader(
        factory,
        bound_path=lambda backend: backend.bound_path,
        unload=lambda backend: backend.close(),
        name="bf16-fixture",
    )
    backend = VersionAwareLocalBackend(_Store(artifact), loader)

    assert backend.model is model
    assert backend.model is model
    assert backend.reload_count == 1
    backend.close()
    assert events == [("load", artifact.name), ("close", artifact.name)]


def test_balanced_probe_behavior_is_unchanged(tmp_path: Path) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_text("The answer is 42", encoding="utf-8")
    store = _Store(artifact)
    messages = (ChatMessage("user", "x"),)
    gsm = [ProbeCase("g", "gsm8k", messages, lambda text: "42" in text, "42")]
    ifeval = [ProbeCase("i", "ifeval", messages, lambda text: text.startswith("The"))]

    events: list[tuple[str, str]] = []
    versioned = build_version_aware_probe_runner(store, _loader(events), gsm, ifeval)
    direct_backend = _Backend(artifact, [])
    direct = BalancedProbeRunner(direct_backend, gsm, ifeval)

    assert versioned.visible_count == direct.visible_count == 2
    assert versioned.run_visible(0, 2) == direct.run_visible(0, 2)
    assert events == [("load", artifact.name)]


class _EditorStore(_Store):
    def descriptors(self):
        return [
            TensorDescriptor(
                name="model.layers.0.self_attn.q_proj.weight",
                shape=(1,),
                storage_dtype="fixture",
                logical_dtype="float32",
                quantization={"kind": "fixture"},
                editable=True,
            )
        ]


class _CommitStore(_EditorStore):
    def __init__(self, initial: Path, edited: Path) -> None:
        super().__init__(initial)
        self.initial = initial
        self.edited = edited

    def stage_sparse_delta(self, name, indices, deltas):
        return {"effective_if_committed": len(indices), "native_repack": True}

    def commit(self):
        self.publish(self.edited)
        return EffectiveEdit(
            tensor="model.layers.0.self_attn.q_proj.weight",
            requested_count=1,
            effective_count=1,
            changed_codes=1,
            changed_scales=0,
            max_abs_requested_delta=1.0,
            max_abs_effective_delta=1.0,
            touched_blocks=(0,),
            audit_sha256="0" * 64,
        )

    def restore_last_commit(self):
        self.publish(self.initial)


def test_editor_toolbox_rejects_a_stale_backend_for_versioned_store(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_text("The answer is 42", encoding="utf-8")
    store = _EditorStore(artifact)
    messages = (ChatMessage("user", "x"),)
    gsm = [ProbeCase("g", "gsm8k", messages, lambda text: "42" in text)]
    ifeval = [ProbeCase("i", "ifeval", messages, lambda text: text.startswith("The"))]
    direct = BalancedProbeRunner(_Backend(artifact, []), gsm, ifeval)

    with pytest.raises(ValueError, match="VersionAwareLocalBackend"):
        EditorToolbox(
            store,
            direct,
            ToolQuota(max_probe_rounds=1),
            total_non_embedding_weights=1,
        )

    versioned = build_version_aware_probe_runner(store, _loader([]), gsm, ifeval)
    toolbox = EditorToolbox(
        store,
        versioned,
        ToolQuota(max_probe_rounds=1),
        total_non_embedding_weights=1,
    )
    assert toolbox.probes is versioned


def test_toolbox_probes_follow_commit_and_restore_artifacts(tmp_path: Path) -> None:
    initial = tmp_path / "initial.gguf"
    edited = tmp_path / "edited.gguf"
    initial.write_text("The answer is 42", encoding="utf-8")
    edited.write_text("wrong", encoding="utf-8")
    store = _CommitStore(initial, edited)
    messages = (ChatMessage("user", "x"),)
    gsm = [ProbeCase("g", "gsm8k", messages, lambda text: "42" in text)]
    ifeval = [ProbeCase("i", "ifeval", messages, lambda text: text.startswith("The"))]
    events: list[tuple[str, str]] = []
    probes = build_version_aware_probe_runner(store, _loader(events), gsm, ifeval)
    toolbox = EditorToolbox(
        store,
        probes,
        ToolQuota(max_probe_rounds=3, max_logical_edit_fraction=1.0),
        total_non_embedding_weights=1,
    )

    assert toolbox.dispatch("probe_visible_dev", {"offset": 0, "count": 2})["macro_accuracy"] == 1.0
    toolbox.dispatch(
        "stage_sparse_delta",
        {
            "name": "model.layers.0.self_attn.q_proj.weight",
            "indices": [0],
            "deltas": [1.0],
        },
    )
    toolbox.dispatch("commit_native_patch", {})
    assert toolbox.dispatch("probe_visible_dev", {"offset": 0, "count": 2})["macro_accuracy"] == 0.0
    toolbox.dispatch("restore_last_commit", {})
    assert toolbox.dispatch("probe_visible_dev", {"offset": 0, "count": 2})["macro_accuracy"] == 1.0
    assert events == [
        ("load", initial.name),
        ("close", initial.name),
        ("load", edited.name),
        ("close", edited.name),
        ("load", initial.name),
    ]


class _DeclaredBindingLoader:
    name = "declared"

    def __init__(
        self,
        backend_path: Path,
        binding: ArtifactBinding,
        events: list[tuple[str, str]],
    ) -> None:
        self.backend_path = backend_path
        self.binding = binding
        self.events = events

    def load(self, snapshot):
        backend = _Backend(self.backend_path, self.events)
        return LoadedArtifactBackend(backend, self.binding, backend.close)


@pytest.mark.parametrize("mismatch", ["path", "hash"])
def test_reload_fails_closed_on_backend_binding_mismatch(tmp_path: Path, mismatch: str) -> None:
    expected = tmp_path / "expected.gguf"
    other = tmp_path / "other.gguf"
    expected.write_text("expected", encoding="utf-8")
    other.write_text("other", encoding="utf-8")
    binding = (
        ArtifactBinding(other, _sha256(other))
        if mismatch == "path"
        else ArtifactBinding(expected, "0" * 64)
    )
    events: list[tuple[str, str]] = []
    backend = VersionAwareLocalBackend(
        _Store(expected), _DeclaredBindingLoader(expected, binding, events)
    )

    with pytest.raises(VersionedProbeError, match="different artifact path|wrong SHA-256"):
        backend.generate(_conversation(), _settings())
    assert events == [("load", expected.name), ("close", expected.name)]
    assert backend.loaded_snapshot is None


def test_store_token_must_match_current_file_before_load(tmp_path: Path) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_text("content", encoding="utf-8")
    store = _Store(artifact)
    store.current_version_token = "0" * 64
    events: list[tuple[str, str]] = []
    backend = VersionAwareLocalBackend(store, _loader(events))

    with pytest.raises(VersionedProbeError, match="does not match"):
        backend.generate(_conversation(), _settings())
    assert events == []


def test_unpublished_byte_mutation_closes_stale_backend(tmp_path: Path) -> None:
    artifact = tmp_path / "model.safetensors"
    artifact.write_text("old", encoding="utf-8")
    store = _Store(artifact)
    events: list[tuple[str, str]] = []
    backend = VersionAwareLocalBackend(store, _loader(events))
    assert backend.generate(_conversation(), _settings())[0].text == "old"

    artifact.write_text("new-version", encoding="utf-8")
    with pytest.raises(VersionedProbeError, match="version token"):
        backend.generate(_conversation(), _settings())
    assert events == [("load", artifact.name), ("close", artifact.name)]
    assert backend.loaded_snapshot is None


def test_result_is_discarded_when_store_changes_during_generation(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.gguf"
    second = tmp_path / "second.gguf"
    first.write_text("first", encoding="utf-8")
    second.write_text("second", encoding="utf-8")
    store = _Store(first)
    events: list[tuple[str, str]] = []

    class SwitchingBackend(_Backend):
        def generate(self, conversations, settings):
            results = super().generate(conversations, settings)
            store.publish(second)
            return results

    loader = PathBoundBackendLoader(
        lambda snapshot: SwitchingBackend(snapshot.path, events),
        bound_path=lambda backend: backend.bound_path,
        unload=lambda backend: backend.close(),
        name="switching",
    )
    backend = VersionAwareLocalBackend(store, loader)

    with pytest.raises(VersionedProbeError, match="changed during backend use"):
        backend.generate(_conversation(), _settings())
    assert events == [("load", first.name), ("close", first.name)]


def test_canonical_gguf_loader_binds_snapshot_without_backend_path_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "model.gguf"
    unrelated = tmp_path / "unrelated.gguf"
    artifact.write_text("canonical", encoding="utf-8")
    unrelated.write_text("unrelated", encoding="utf-8")
    events: list[tuple[str, str]] = []
    calls: list[tuple[Path, dict[str, object]]] = []

    def fake_llama(path, **options):
        calls.append((Path(path), options))
        loaded = _Backend(Path(path), events)
        # A backend-reported path is deliberately false.  The canonical
        # loader must never consult it for binding evidence.
        loaded.bound_path = unrelated
        return loaded

    monkeypatch.setattr("wsp_quant.versioned_probes.LlamaCppBackend", fake_llama)
    loader = CanonicalGGUFBackendLoader(
        n_ctx=2048,
        n_gpu_layers=7,
        n_threads=6,
        n_threads_batch=8,
        chat_format="chatml",
    )
    assert isinstance(loader, CanonicalArtifactBackendLoader)
    assert loader.trusted_loader_protocol == TRUSTED_ARTIFACT_LOADER_PROTOCOL
    assert is_trusted_canonical_loader(loader)

    backend = VersionAwareLocalBackend(_Store(artifact), loader)
    assert backend.artifact_loader is loader
    assert backend.generate(_conversation(), _settings())[0].text == "canonical"
    assert calls == [
        (
            artifact.resolve(),
            {
                "n_ctx": 2048,
                "n_gpu_layers": 7,
                "n_threads": 6,
                "n_threads_batch": 8,
                "chat_format": "chatml",
            },
        )
    ]
    assert backend.loaded_snapshot is not None
    assert backend.loaded_snapshot.binding == ArtifactBinding(artifact, _sha256(artifact))
    backend.close()
    assert events == [("load", artifact.name), ("close", unrelated.name)]


def _make_auxiliary_manifest(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    auxiliary = tmp_path / "auxiliary"
    auxiliary.mkdir()
    contents = {
        "config.json": '{"model_type":"qwen2","quantization_config":{"bits":4}}',
        "tokenizer_config.json": '{"chat_template":"fixture"}',
        "tokenizer.json": '{"version":"1.0"}',
        "quantize_config.json": '{"bits":4,"group_size":128}',
    }
    for name, content in contents.items():
        (auxiliary / name).write_text(content, encoding="utf-8")
    return auxiliary, {name: _sha256(auxiliary / name) for name in contents}


def test_canonical_safetensors_loader_builds_exact_private_model_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "edited.wsp-v0001.safetensors"
    artifact.write_bytes(b"exact-awq-or-gptq-snapshot")
    auxiliary, manifest = _make_auxiliary_manifest(tmp_path)
    events: list[tuple[str, str]] = []
    calls: list[tuple[Path, dict[str, object]]] = []
    views: list[Path] = []

    def fake_transformers(path, **options):
        view = Path(path).resolve()
        views.append(view)
        calls.append((view, options))
        model_link = view / "model.safetensors"
        assert model_link.read_bytes() == artifact.read_bytes()
        assert os.stat(model_link).st_dev == os.stat(artifact).st_dev
        assert os.stat(model_link).st_ino == os.stat(artifact).st_ino
        files = {
            candidate.relative_to(view).as_posix()
            for candidate in view.rglob("*")
            if candidate.is_file()
        }
        assert files == {*manifest, "model.safetensors"}
        for relative_name in manifest:
            assert _sha256(view / relative_name) == manifest[relative_name]
        loaded = _Backend(model_link, events)
        loaded.bound_path = tmp_path / "backend-claimed-other-file.safetensors"
        return loaded

    monkeypatch.setattr("wsp_quant.versioned_probes.TransformersBackend", fake_transformers)
    loader = CanonicalSafetensorsBackendLoader(
        auxiliary,
        manifest,
        view_parent=tmp_path,
        dtype="float16",
        device_map="cpu",
    )
    assert loader.trusted_loader_protocol == TRUSTED_ARTIFACT_LOADER_PROTOCOL
    assert is_trusted_canonical_loader(loader)
    assert len(loader.auxiliary_manifest_sha256) == 64

    backend = VersionAwareLocalBackend(_Store(artifact), loader)
    assert backend.generate(_conversation(), _settings())[0].text == artifact.read_text()
    assert len(calls) == 1
    assert calls[0][1] == {
        "dtype": "float16",
        "device_map": "cpu",
        "trust_remote_code": False,
        "local_files_only": True,
        "use_safetensors": True,
    }
    assert views[0].exists()
    assert backend.loaded_snapshot is not None
    assert backend.loaded_snapshot.binding == ArtifactBinding(artifact, _sha256(artifact))

    backend.close()
    assert not views[0].exists()
    assert events == [
        ("load", "model.safetensors"),
        ("close", "backend-claimed-other-file.safetensors"),
    ]


def test_canonical_safetensors_loader_rejects_tampered_auxiliary_file(
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "model.safetensors"
    artifact.write_bytes(b"weights")
    auxiliary, manifest = _make_auxiliary_manifest(tmp_path)
    constructor_calls = 0

    def fake_transformers(path, **options):
        nonlocal constructor_calls
        constructor_calls += 1
        return _Backend(Path(path) / "model.safetensors", [])

    loader = CanonicalSafetensorsBackendLoader(
        auxiliary,
        manifest,
        view_parent=tmp_path,
        backend_constructor=fake_transformers,
    )
    (auxiliary / "config.json").write_text("tampered", encoding="utf-8")
    backend = VersionAwareLocalBackend(_Store(artifact), loader)
    with pytest.raises(VersionedProbeError, match="auxiliary file SHA-256 mismatch"):
        backend.generate(_conversation(), _settings())
    assert constructor_calls == 0
    assert list(tmp_path.glob(".wsp-model-view-*")) == []


def test_injected_canonical_constructors_are_not_paid_session_trusted(
    tmp_path: Path,
) -> None:
    auxiliary, manifest = _make_auxiliary_manifest(tmp_path)

    def injected(*args, **kwargs):
        raise AssertionError("not called")

    gguf = CanonicalGGUFBackendLoader(backend_constructor=injected)
    safetensors = CanonicalSafetensorsBackendLoader(
        auxiliary, manifest, backend_constructor=injected
    )
    for loader in (gguf, safetensors):
        assert isinstance(loader, CanonicalArtifactBackendLoader)
        assert loader.trusted_loader_protocol is None
        assert loader.trusted_for_paid_sessions is False
        assert not is_trusted_canonical_loader(loader)


def test_safetensors_auxiliary_manifest_rejects_other_weights_and_indexes(
    tmp_path: Path,
) -> None:
    auxiliary, manifest = _make_auxiliary_manifest(tmp_path)
    for forbidden in ("other.safetensors", "model.safetensors.index.json", "modeling.py"):
        with pytest.raises(ValueError, match="weights, indexes, or code"):
            CanonicalSafetensorsBackendLoader(
                auxiliary,
                {**manifest, forbidden: "0" * 64},
                backend_constructor=lambda *args, **kwargs: None,
            )
