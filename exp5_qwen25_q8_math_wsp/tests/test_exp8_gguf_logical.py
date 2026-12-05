from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wsp_quant.exp8_repro.gguf_logical import (
    FROZEN_LOGICAL_TENSORS,
    QWEN25_TENSOR_COUNT,
    FrozenTensorError,
    GGUFLogicalError,
    Qwen25GGUFLogicalMapping,
    Qwen25GGUFLogicalStore,
    ScalarRescaleRejected,
    expected_qwen25_tensor_manifest,
    gguf_to_qwen25_logical_name,
    qwen25_logical_to_gguf_name,
)
from wsp_quant.formats.base import SafetyGateError
from wsp_quant.formats.ggml_native import GGMLTypeInfo


class _MetadataBridge:
    def type_info(self, name: str) -> GGMLTypeInfo:
        assert name == "Q8_0"
        return GGMLTypeInfo(type_id=1, name=name, block_size=32, type_size=34)


class _MiniBridge:
    """Four-byte test codec: byte zero is a scale role, the rest are codes."""

    def type_info(self, name: str) -> GGMLTypeInfo:
        assert name == "Q8_0"
        return GGMLTypeInfo(type_id=1, name=name, block_size=4, type_size=4)

    def dequantize_blocks(self, type_info: GGMLTypeInfo, packed: bytes) -> np.ndarray:
        assert len(packed) % type_info.type_size == 0
        return np.frombuffer(packed, dtype=np.uint8).astype(np.float32)

    def quantize_block_ref(
        self,
        type_info: GGMLTypeInfo,
        values: np.ndarray,
    ) -> bytes:
        assert values.size == type_info.block_size
        return np.rint(values).clip(0, 254).astype(np.uint8).tobytes()

    def byte_roles(self, type_info: GGMLTypeInfo) -> tuple[int, ...]:
        assert type_info.type_size == 4
        return (2, 1, 1, 1)

    def validate_mmap_region(
        self,
        mapping: object,
        offset: int,
        n_bytes: int,
        type_info: GGMLTypeInfo,
        block_count: int,
    ) -> None:
        assert n_bytes == block_count * type_info.type_size
        raw = bytes(mapping[offset : offset + n_bytes])  # type: ignore[index]
        decoded = self.dequantize_blocks(type_info, raw)
        encoded = b"".join(
            self.quantize_block_ref(type_info, decoded[start : start + 4])
            for start in range(0, decoded.size, 4)
        )
        assert encoded == raw


class _Reader:
    def __init__(self, path: str, mode: str, tensors: list[SimpleNamespace]) -> None:
        assert mode == "r"
        assert Path(path).is_file()
        self.byte_order = "I"
        self.data_offset = 16
        self.tensors = tensors

    def close(self) -> None:
        return None


def _tensor(
    name: str,
    storage_type: str,
    shape: tuple[int, ...],
    n_bytes: int,
    offset: int,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        tensor_type=SimpleNamespace(name=storage_type),
        shape=np.asarray(shape, dtype=np.uint64),
        n_elements=int(np.prod(shape)),
        n_bytes=n_bytes,
        data_offset=offset,
    )


def test_canonical_manifest_maps_all_291_tensors_and_freezes_exactly_three() -> None:
    manifest = expected_qwen25_tensor_manifest()
    assert len(manifest) == QWEN25_TENSOR_COUNT == 291
    assert len({item.gguf_name for item in manifest}) == 291
    assert len({item.logical_name for item in manifest}) == 291
    assert sum(item.storage_type == "Q8_0" for item in manifest) == 170
    assert sum(item.storage_type == "F32" for item in manifest) == 121
    assert {item.logical_name for item in manifest if item.frozen} == FROZEN_LOGICAL_TENSORS

    examples = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output.weight": "lm_head.weight",
        "output_norm.weight": "model.norm.weight",
        "blk.7.attn_norm.weight": "model.layers.7.input_layernorm.weight",
        "blk.7.ffn_norm.weight": "model.layers.7.post_attention_layernorm.weight",
        "blk.7.attn_k.bias": "model.layers.7.self_attn.k_proj.bias",
        "blk.23.ffn_down.weight": "model.layers.23.mlp.down_proj.weight",
    }
    for gguf_name, logical_name in examples.items():
        assert gguf_to_qwen25_logical_name(gguf_name) == logical_name
        assert qwen25_logical_to_gguf_name(logical_name) == gguf_name


def test_strict_mapping_validates_all_shapes_types_and_names(tmp_path: Path) -> None:
    tensors: list[SimpleNamespace] = []
    offset = 16
    for item in expected_qwen25_tensor_manifest():
        n_elements = math_prod(item.gguf_shape)
        n_bytes = n_elements * 4 if item.storage_type == "F32" else n_elements // 32 * 34
        tensors.append(_tensor(item.gguf_name, item.storage_type, item.gguf_shape, n_bytes, offset))
        offset += n_bytes
    source = tmp_path / "metadata-only.gguf"
    with source.open("wb") as handle:
        handle.write(b"GGUF" + (3).to_bytes(4, "little") + b"header00")
        handle.truncate(offset)
    mapping = Qwen25GGUFLogicalMapping.from_source(
        source,
        _MetadataBridge(),  # type: ignore[arg-type]
        reader_factory=lambda path, mode: _Reader(path, mode, tensors),
    )
    assert len(mapping.NAMES) == 291
    assert mapping.by_logical("model.layers.0.self_attn.k_proj.weight").logical_shape == (
        128,
        896,
    )
    assert mapping.by_logical("model.layers.0.mlp.down_proj.weight").logical_shape == (
        896,
        4864,
    )
    assert sum(item.editable for item in mapping.layouts()) == 288


def math_prod(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _open_mini_store(
    source: Path,
    work_directory: Path,
    *,
    resume_existing: bool = False,
) -> Qwen25GGUFLogicalStore:
    tensors = [
        _tensor("blk.0.attn_q.weight", "Q8_0", (4, 2), 8, 16),
        _tensor("blk.0.attn_norm.weight", "F32", (4,), 16, 24),
        _tensor("output_norm.weight", "F32", (4,), 16, 40),
    ]
    return Qwen25GGUFLogicalStore(
        source,
        _MiniBridge(),  # type: ignore[arg-type]
        work_directory,
        expected_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        reader_factory=lambda path, mode: _Reader(path, mode, tensors),
        allow_test_layouts=True,
        resume_existing=resume_existing,
    )


@pytest.fixture
def mini_store(tmp_path: Path) -> tuple[Qwen25GGUFLogicalStore, Path]:
    q8 = bytes((10, 20, 30, 40, 50, 60, 70, 80))
    norm = np.asarray((1.0, 2.0, 3.0, 4.0), dtype="<f4").tobytes()
    frozen = np.asarray((5.0, 6.0, 7.0, 8.0), dtype="<f4").tobytes()
    source = tmp_path / "source.gguf"
    source.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + b"header00" + q8 + norm + frozen)
    store = _open_mini_store(source, tmp_path / "native")
    return store, source


def test_store_has_bit_identical_noop_and_refuses_frozen_and_scalar_edits(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, source = mini_store
    assert store.noop_evidence["bit_identical"] is True
    assert store.current_path.read_bytes() == source.read_bytes()
    assert store.commit_pending() == hashlib.sha256(source.read_bytes()).hexdigest()

    q_name = "model.layers.0.self_attn.q_proj.weight"
    original = store.load_original(q_name)
    assert original.shape == (2, 4)
    store.save_edit(q_name, original)
    assert store.edited() == []
    assert store.current_path.read_bytes() == source.read_bytes()

    with pytest.raises(ScalarRescaleRejected, match="whole-tensor scalar rescale"):
        store.save_edit(q_name, original * np.float32(2.0))
    with pytest.raises(FrozenTensorError, match="frozen tensor"):
        store.save_edit("model.norm.weight", store.load_original("model.norm.weight") + 1)


def test_q8_and_f32_full_tensor_save_drop_audit_and_named_restore(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, source = mini_store
    q_name = "model.layers.0.self_attn.q_proj.weight"
    norm_name = "model.layers.0.input_layernorm.weight"

    q_target = store.load(q_name)
    q_target[0, 1] += np.float32(2.0)
    assert store.save_edit(q_name, q_target) is None
    assert store.edited() == [q_name]
    np.testing.assert_array_equal(store.load(q_name), q_target)
    assert store.current_path.read_bytes()[:17] == source.read_bytes()[:17]
    assert store.current_path.read_bytes()[18:] == source.read_bytes()[18:]
    assert store.current_path.read_bytes()[17] == source.read_bytes()[17] + 2
    first_token = store.state_token
    assert first_token == hashlib.sha256(store.current_path.read_bytes()).hexdigest()
    first_audit = store.private_audits()[-1]
    assert first_audit["requested_changed_values"] == 1
    assert first_audit["effective_changed_values"] == 1
    assert first_audit["rounding_noop_values"] == 0
    assert first_audit["changed_native_code_bytes"] == 1
    assert first_audit["changed_native_scale_bytes"] == 0

    checkpoint = store.save_named_checkpoint("after-q8")
    assert checkpoint["artifact_sha256"] == first_token
    checkpoint_root = store.work_directory / "private_checkpoints"
    assert not (checkpoint_root / "after-q8" / "artifact.gguf").exists()
    objects = list((checkpoint_root / "objects").iterdir())
    assert {path.suffix for path in objects} == {".npy", ".bin"}
    # The checkpoint stores only the edited tensor region and logical overlay,
    # not another whole model artifact.
    assert sum(path.stat().st_size for path in objects if path.suffix == ".bin") < source.stat().st_size

    norm_target = store.load(norm_name)
    norm_target[2] += np.float32(0.25)
    store.save_edit(norm_name, norm_target)
    assert store.edited() == [norm_name, q_name]
    np.testing.assert_array_equal(store.load(norm_name), norm_target)
    f32_audit = store.private_audits()[-1]
    assert f32_audit["storage_type"] == "F32"
    assert f32_audit["effective_changed_values"] == 1
    assert f32_audit["changed_native_value_bytes"] > 0
    assert f32_audit["changed_native_code_bytes"] == 0

    restored = store.restore_named_checkpoint("after-q8")
    assert restored["artifact_sha256"] == first_token
    assert store.state_token == first_token
    assert store.edited() == [q_name]
    np.testing.assert_array_equal(store.load(norm_name), store.load_original(norm_name))

    store.drop_edit(q_name)
    assert store.edited() == []
    assert store.current_path.read_bytes() == source.read_bytes()
    assert store.private_audits()[-1]["event"] == "drop_edit"


def test_quantization_rounding_noop_is_private_and_native_bytes_do_not_change(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, _ = mini_store
    name = "model.layers.0.self_attn.q_proj.weight"
    target = store.load(name)
    target[1, 3] += np.float32(0.1)
    token = store.state_token
    store.save_edit(name, target)
    assert store.state_token == token
    assert store.edited() == [name]
    np.testing.assert_array_equal(store.load(name), target)
    audit = store.private_audits()[-1]
    assert audit["native_noop"] is True
    assert audit["rounding_noop_values"] == 1
    assert audit["effective_changed_values"] == 0
    # The reference-style editor functions return no audit/quantization feedback.
    assert store.save_edit(name, target) is None


def test_store_resumes_cleanly_without_replaying_an_edit(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, source = mini_store
    name = "model.layers.0.self_attn.q_proj.weight"
    target = store.load(name)
    target[0, 2] += np.float32(3.0)
    store.save_edit(name, target)
    token = store.state_token
    audit_count = len(store.private_audits())

    resumed = _open_mini_store(source, store.work_directory, resume_existing=True)

    assert resumed.state_token == token
    assert resumed.edited() == [name]
    np.testing.assert_array_equal(resumed.load(name), target)
    assert len(resumed.private_audits()) == audit_count


def test_store_audits_recovery_when_state_receipt_lags_native_transaction(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, source = mini_store
    name = "model.layers.0.self_attn.q_proj.weight"
    stale_receipt = (store.work_directory / "private_state.json").read_bytes()
    target = store.load(name)
    target[1, 1] += np.float32(4.0)
    store.save_edit(name, target)
    (store.work_directory / "private_state.json").write_bytes(stale_receipt)

    resumed = _open_mini_store(source, store.work_directory, resume_existing=True)

    assert resumed.edited() == [name]
    np.testing.assert_array_equal(resumed.load(name), target)
    assert resumed.private_audits()[-1]["event"] == "crash_resume_recovery"
    assert resumed.private_audits()[-1]["artifact_sha256"] == resumed.state_token


def test_store_rejects_orphan_native_change_without_a_logical_overlay(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, source = mini_store
    with store.current_path.open("r+b") as handle:
        handle.seek(17)
        handle.write(bytes((source.read_bytes()[17] + 1,)))

    with pytest.raises(SafetyGateError, match="orphan modification"):
        _open_mini_store(source, store.work_directory, resume_existing=True)


def test_store_rejects_orphan_native_change_outside_discovered_edit_regions(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, source = mini_store
    name = "model.layers.0.self_attn.q_proj.weight"
    target = store.load(name)
    target[0, 0] += np.float32(2.0)
    store.save_edit(name, target)
    with store.current_path.open("r+b") as handle:
        handle.seek(28)
        original = source.read_bytes()[28]
        handle.write(bytes((original ^ 1,)))

    with pytest.raises(SafetyGateError, match="orphan modification"):
        _open_mini_store(source, store.work_directory, resume_existing=True)


def test_named_checkpoint_is_idempotent_and_ignores_unpublished_staging(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, _ = mini_store
    name = "model.layers.0.self_attn.q_proj.weight"
    target = store.load(name)
    target[0, 1] += np.float32(2.0)
    store.save_edit(name, target)

    checkpoint_root = store.work_directory / "private_checkpoints"
    stale_staging = checkpoint_root / ".checkpoint-after-edit-crashed"
    stale_staging.mkdir()
    (stale_staging / "manifest.json").write_text("partial", encoding="utf-8")

    first = store.save_named_checkpoint("after-edit")
    second = store.save_named_checkpoint("after-edit")
    assert first == second
    assert (checkpoint_root / "after-edit" / "manifest.json").is_file()
    assert stale_staging.is_dir()


def test_named_checkpoint_rejects_a_partial_published_destination(
    mini_store: tuple[Qwen25GGUFLogicalStore, Path],
) -> None:
    store, _ = mini_store
    partial = store.work_directory / "private_checkpoints" / "partial"
    partial.mkdir()

    with pytest.raises(GGUFLogicalError, match="incomplete"):
        store.save_named_checkpoint("partial")
