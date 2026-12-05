from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from wsp_quant.formats import (
    EXPECTED_LLAMA_CPP_COMMIT,
    SUPPORTED_GGML_TYPES,
    GGMLBridge,
    GGMLBridgeError,
    GGUFNativeCodec,
    GGUFNativeTensorStore,
    SparseGGUFEdit,
    UnsupportedEditError,
    gguf_name_to_editor_name,
)
from wsp_quant.harness import compact_index_ranges

_FAKE_COMMIT = EXPECTED_LLAMA_CPP_COMMIT
_FAKE_BRIDGE_SOURCE = rf"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char * last_error = "";
static const char * names[] = {{"", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}};

uint32_t ggml_wsp_bridge_abi_version(void) {{ return 1; }}
const char * ggml_wsp_llama_commit(void) {{ return "{_FAKE_COMMIT}"; }}
const char * ggml_wsp_last_error(void) {{ return last_error; }}

int ggml_wsp_type_from_name(const char * name, int32_t * out) {{
    if (name == NULL || out == NULL) {{ last_error = "missing type"; return -1; }}
    for (int32_t i = 1; i <= 6; ++i) {{
        if (strcmp(name, names[i]) == 0) {{ *out = i; return 0; }}
    }}
    last_error = "unsupported type";
    return -2;
}}

const char * ggml_wsp_type_name(int32_t type) {{
    if (type < 1 || type > 6) {{ last_error = "bad type"; return NULL; }}
    return names[type];
}}

int64_t ggml_wsp_block_size(int32_t type) {{ return type >= 1 && type <= 6 ? 4 : -1; }}
size_t ggml_wsp_type_size(int32_t type) {{ return type >= 1 && type <= 6 ? 4 : 0; }}

int ggml_wsp_block_byte_role(int32_t type, size_t index) {{
    if (type < 1 || type > 6 || index >= 4) {{ last_error = "bad role"; return 0; }}
    return index == 0 ? 2 : 1;
}}

int ggml_wsp_dequantize_blocks(
    int32_t type, const void * source, size_t source_size, size_t block_count,
    float * destination, size_t destination_count
) {{
    if (type < 1 || type > 6 || source == NULL || destination == NULL ||
        source_size != block_count * 4 || destination_count != block_count * 4) {{
        last_error = "bad decode";
        return -1;
    }}
    const uint8_t * bytes = (const uint8_t *) source;
    for (size_t i = 0; i < destination_count; ++i) {{
        destination[i] = bytes[i] == 255 ? 254.0f : (float) bytes[i];
    }}
    return 0;
}}

int ggml_wsp_dequantize_block(
    int32_t type, const void * source, size_t source_size,
    float * destination, size_t destination_count
) {{
    return ggml_wsp_dequantize_blocks(
        type, source, source_size, 1, destination, destination_count
    );
}}

int ggml_wsp_quantize_block_ref(
    int32_t type, const float * source, size_t source_count,
    void * destination, size_t destination_size
) {{
    if (type < 1 || type > 6 || source == NULL || destination == NULL ||
        source_count != 4 || destination_size != 4) {{
        last_error = "bad encode";
        return -1;
    }}
    uint8_t * bytes = (uint8_t *) destination;
    for (size_t i = 0; i < 4; ++i) {{
        long value = lrintf(source[i]);
        if (value < 0) value = 0;
        if (value > 255) value = 255;
        bytes[i] = (uint8_t) value;
    }}
    return 0;
}}

int ggml_wsp_validate_blocks(
    int32_t type, const void * source, size_t source_size, size_t block_count,
    size_t * first_bad_block
) {{
    if (type < 1 || type > 6 || source == NULL || first_bad_block == NULL ||
        source_size != block_count * 4) {{
        last_error = "bad validation";
        return -1;
    }}
    const uint8_t * bytes = (const uint8_t *) source;
    for (size_t block = 0; block < block_count; ++block) {{
        for (size_t i = 0; i < 4; ++i) {{
            if (bytes[block * 4 + i] == 255) {{
                *first_bad_block = block;
                last_error = "decode/reference-reencode block identity mismatch";
                return 1;
            }}
        }}
    }}
    *first_bad_block = (size_t) -1;
    return 0;
}}
"""


@pytest.fixture(scope="session")
def fake_bridge_library() -> Path:
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("a C compiler is required for the native ABI test")
    # The system pytest temp mount is noexec in the course environment, so
    # build the disposable test library under the executable workspace mount.
    with tempfile.TemporaryDirectory(prefix=".pytest-ggml-", dir=Path.cwd()) as raw:
        directory = Path(raw)
        source = directory / "fake_bridge.c"
        library = directory / "libfake_ggml_wsp.so"
        source.write_text(_FAKE_BRIDGE_SOURCE, encoding="utf-8")
        subprocess.run(
            [
                compiler,
                "-shared",
                "-fPIC",
                "-O2",
                str(source),
                "-lm",
                "-o",
                str(library),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        yield library


class _FakeReader:
    def __init__(
        self,
        path: str,
        mode: str,
        *,
        tensor_name: str,
        shape: tuple[int, ...] = (8,),
        quant_type: str = "Q4_K",
    ) -> None:
        assert mode == "r"
        assert Path(path).is_file()
        self.byte_order = "I"
        self.data_offset = 16
        self.tensors = [
            SimpleNamespace(
                name=tensor_name,
                tensor_type=SimpleNamespace(name=quant_type),
                shape=np.asarray(shape, dtype=np.uint64),
                n_elements=8,
                n_bytes=8,
                data_offset=16,
            )
        ]

    def close(self) -> None:
        return None


def _reader_factory(
    tensor_name: str = "blk.0.attn_q.weight",
    shape: tuple[int, ...] = (8,),
    quant_type: str = "Q4_K",
):
    return lambda path, mode: _FakeReader(
        path,
        mode,
        tensor_name=tensor_name,
        shape=shape,
        quant_type=quant_type,
    )


def _write_fake_gguf(path: Path, packed: bytes = bytes(range(1, 9))) -> Path:
    assert len(packed) == 8
    path.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + b"header00" + packed)
    assert path.stat().st_size == 24
    return path


def _legacy_fixture_tensor_summary(store: GGUFNativeTensorStore) -> dict[str, object]:
    """Reproduce the former full-matrix audit for fixture equivalence checks."""

    descriptor = store.descriptors()[0]
    actual_name = str(descriptor.quantization["gguf_tensor_name"])
    root_path = store.versions[0]
    layout = next(
        item for item in store.codec.tensor_layouts(root_path) if item.name == actual_name
    )
    matrix_shape = descriptor.shape if len(descriptor.shape) == 2 else (1, descriptor.size)
    before = store.codec.dequantize_tensor(root_path, actual_name).reshape(matrix_shape)
    after = store.codec.dequantize_tensor(store.current_path, actual_name).reshape(matrix_shape)
    changed = before != after
    changed_count = int(np.count_nonzero(changed))
    row_indices = np.flatnonzero(changed.any(axis=1))
    column_indices = np.flatnonzero(changed.any(axis=0))
    delta = after - before
    delta64 = delta.astype(np.float64, copy=False)

    with root_path.open("rb") as root_handle, store.current_path.open("rb") as active_handle:
        root_handle.seek(layout.data_offset)
        active_handle.seek(layout.data_offset)
        root_bytes = root_handle.read(layout.n_bytes)
        active_bytes = active_handle.read(layout.n_bytes)
    unequal = (
        np.frombuffer(root_bytes, dtype=np.uint8)
        != np.frombuffer(active_bytes, dtype=np.uint8)
    ).reshape(layout.block_count, layout.quant_type.type_size)
    roles = np.asarray(store.codec.bridge.byte_roles(layout.quant_type), dtype=np.uint8)
    code_mask = roles == 1
    scale_mask = roles == 2
    native_block_indices = np.flatnonzero(unequal.any(axis=1))
    return {
        "tensor": descriptor.name,
        "gguf_tensor_name": actual_name,
        "shape": list(descriptor.shape),
        "quantization_type": layout.quant_type.name,
        "net_changed_logical_weights": changed_count,
        "affected_rows": int(row_indices.size),
        "affected_row_ranges": [list(item) for item in compact_index_ranges(row_indices)],
        "affected_columns": int(column_indices.size),
        "affected_column_ranges": [
            list(item) for item in compact_index_ranges(column_indices)
        ],
        "affected_native_blocks": int(native_block_indices.size),
        "affected_native_block_ranges": [
            list(item) for item in compact_index_ranges(native_block_indices)
        ],
        "net_delta_l2": float(np.sqrt(np.dot(delta64.ravel(), delta64.ravel()))),
        "max_abs_net_delta": float(np.max(np.abs(delta)) if changed_count else 0.0),
        "changed_native_code_bytes": int(np.count_nonzero(unequal[:, code_mask])),
        "changed_native_scale_bytes": int(np.count_nonzero(unequal[:, scale_mask])),
    }


def test_bridge_validates_abi_commit_and_all_supported_types(
    fake_bridge_library: Path,
) -> None:
    bridge = GGMLBridge(fake_bridge_library)
    assert bridge.llama_cpp_commit == _FAKE_COMMIT
    assert bridge.library_sha256 == hashlib.sha256(fake_bridge_library.read_bytes()).hexdigest()
    for name in sorted(SUPPORTED_GGML_TYPES):
        info = bridge.type_info(name)
        assert info.name == name
        assert (info.block_size, info.type_size) == (4, 4)
        assert bridge.byte_roles(info) == (2, 1, 1, 1)
    with pytest.raises(GGMLBridgeError, match="unsupported GGML tensor type"):
        bridge.type_info("F16")


def test_bridge_fails_closed_without_a_library(tmp_path: Path) -> None:
    with pytest.raises(GGMLBridgeError, match="does not exist"):
        GGMLBridge(tmp_path / "missing.so")


def test_codec_validates_every_block_and_plans_only_touched_native_blocks(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "model.gguf")
    destination = tmp_path / "roundtrip.gguf"
    bridge = GGMLBridge(fake_bridge_library)
    codec = GGUFNativeCodec(bridge, reader_factory=_reader_factory())

    codec.noop_roundtrip(source, destination)
    assert destination.read_bytes() == source.read_bytes()
    assert codec.audit_metadata()["last_noop"]["validated_block_count"] == 2

    plan = codec.plan_patches(
        source,
        [SparseGGUFEdit("blk.0.attn_q.weight", 6, 10.0)],
    )
    assert len(plan.patches) == 1
    assert plan.patches[0].offset == 20
    assert plan.patches[0].before == bytes([5, 6, 7, 8])
    assert plan.patches[0].after == bytes([5, 6, 17, 8])
    assert plan.metadata["touched_blocks"] == {"blk.0.attn_q.weight": [1]}
    assert plan.metadata["effective_edit_count"] == 1
    assert plan.metadata["blocks"][0]["codes_before_hex"] == "060708"
    assert plan.metadata["blocks"][0]["scales_before_hex"] == "05"


def test_source_roundtrip_rejects_noncanonical_valid_length_blocks(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "noncanonical.gguf", bytes([1, 2, 255, 4, 5, 6, 7, 8]))
    codec = GGUFNativeCodec(GGMLBridge(fake_bridge_library), reader_factory=_reader_factory())
    with pytest.raises(GGMLBridgeError, match="identity validation failed at block 0"):
        codec.noop_roundtrip(source, tmp_path / "must-not-exist.gguf")
    assert not (tmp_path / "must-not-exist.gguf").exists()


def test_codec_rejects_protected_or_nonprojection_tensor_edits(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "model.gguf")
    codec = GGUFNativeCodec(
        GGMLBridge(fake_bridge_library),
        reader_factory=_reader_factory("token_embd.weight"),
    )
    with pytest.raises(UnsupportedEditError, match="restricted"):
        codec.plan_patches(
            source,
            [SparseGGUFEdit("token_embd.weight", 0, 1.0)],
        )


def test_projection_aliases_include_attention_output() -> None:
    assert (
        gguf_name_to_editor_name("blk.7.attn_output.weight")
        == "model.layers.7.self_attn.o_proj.weight"
    )
    with pytest.raises(UnsupportedEditError):
        gguf_name_to_editor_name("output.weight")


def test_tensor_store_exposes_pytorch_shape_without_changing_flat_order(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "rectangular.gguf")
    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        tmp_path / "rectangular-versions",
        allow_test_fixtures=True,
        reader_factory=_reader_factory(shape=(4, 2)),
    )
    assert store.descriptors()[0].shape == (2, 4)
    np.testing.assert_array_equal(
        store.read_flat("model.layers.0.self_attn.q_proj.weight", [0, 4, 7]),
        [1, 5, 8],
    )


def test_tensor_store_is_copy_on_write_and_implements_editor_protocol(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "model.gguf")
    original = source.read_bytes()
    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        tmp_path / "versions",
        allow_test_fixtures=True,
        reader_factory=_reader_factory(),
    )
    editor_name = "model.layers.0.self_attn.q_proj.weight"
    initial_token = hashlib.sha256(source.read_bytes()).hexdigest()
    assert store.current_version_token == initial_token

    descriptor = store.descriptors()[0]
    assert descriptor.name == editor_name
    assert descriptor.editable
    np.testing.assert_array_equal(store.read_flat(editor_name, [0, 2, 7]), [1, 3, 8])
    assert store.aggregate(editor_name)["count"] == 8

    preview = store.stage_sparse_delta(editor_name, [2], [10.0])
    assert preview["native_repack"] is True
    assert preview["touched_blocks"] == [0]
    effective = store.commit()
    assert effective.tensor == editor_name
    assert effective.requested_count == effective.effective_count == 1
    assert effective.touched_blocks == (0,)
    assert source.read_bytes() == original
    assert store.current_path != source
    assert store.current_path.read_bytes()[18] == 13
    assert (
        store.current_version_token == hashlib.sha256(store.current_path.read_bytes()).hexdigest()
    )
    assert store.current_version_token != initial_token
    assert len(store.versions) == 2

    committed_path = store.current_path
    store.restore_last_commit()
    assert store.current_path == source
    assert store.current_version_token == initial_token
    assert not committed_path.exists()
    assert list((tmp_path / "versions").glob("*.audit.json"))


def test_tensor_store_accepts_numpy_indices_emitted_by_editor_toolbox(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "numpy-indices.gguf")
    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        tmp_path / "numpy-indices-versions",
        allow_test_fixtures=True,
        reader_factory=_reader_factory(),
    )
    editor_name = "model.layers.0.self_attn.q_proj.weight"

    preview = store.stage_sparse_delta(
        editor_name,
        np.asarray([2, 6], dtype=np.int64),
        np.asarray([10.0, 10.0], dtype=np.float64),
    )

    assert preview["effective_if_committed"] == 2
    assert preview["touched_blocks"] == [0, 1]
    effective = store.commit()
    assert effective.requested_count == effective.effective_count == 2
    np.testing.assert_array_equal(store.read_flat(editor_name, [2, 6]), [13.0, 17.0])


def test_exact_retained_delta_audit_counts_net_logical_and_native_changes(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "retained.gguf")
    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        tmp_path / "retained-versions",
        allow_test_fixtures=True,
        reader_factory=_reader_factory(quant_type="Q8_0"),
    )
    editor_name = "model.layers.0.self_attn.q_proj.weight"

    root = store.exact_retained_delta_audit()
    assert root["exact_net_retained_logical_weights"] == 0
    assert root["affected_tensor_count"] == 0
    assert root["changed_native_code_bytes"] == 0
    assert root["changed_native_scale_bytes"] == 0

    store.stage_sparse_delta(editor_name, [2], [10.0])
    store.commit()
    retained = store.exact_retained_delta_audit()
    assert retained["method"] == "exact-immutable-root-vs-active-logical-and-native"
    assert retained["exact_net_retained_logical_weights"] == 1
    assert retained["eligible_projection_logical_parameter_denominator"] == 8
    assert retained["all_stored_logical_model_parameter_denominator"] == 8
    assert retained["changed_native_code_bytes"] == 1
    assert retained["changed_native_scale_bytes"] == 0
    assert retained["affected_native_blocks"] == 1
    assert retained["affected_tensors"] == [editor_name]
    tensor = retained["tensor_summaries"][0]
    assert tensor["net_changed_logical_weights"] == 1
    assert tensor["affected_rows"] == 1
    assert tensor["affected_columns"] == 1
    assert tensor["affected_native_block_ranges"] == [[0, 1]]

    store.restore_last_commit()
    restored = store.exact_retained_delta_audit()
    assert restored["exact_net_retained_logical_weights"] == 0
    assert restored["tensor_summaries"] == []


def test_exact_retained_delta_audit_matches_legacy_evidence_with_one_layout_parse(
    tmp_path: Path,
    fake_bridge_library: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_fake_gguf(tmp_path / "streamed-retained.gguf")
    reader_calls: list[tuple[str, str]] = []

    def counting_reader_factory(path: str, mode: str) -> _FakeReader:
        reader_calls.append((path, mode))
        return _FakeReader(
            path,
            mode,
            tensor_name="blk.0.attn_q.weight",
            shape=(4, 2),
            quant_type="Q8_0",
        )

    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        tmp_path / "streamed-retained-versions",
        allow_test_fixtures=True,
        reader_factory=counting_reader_factory,
    )
    editor_name = "model.layers.0.self_attn.q_proj.weight"
    store.stage_sparse_delta(editor_name, [0, 2, 4, 7], [10.0, 10.0, 10.0, 10.0])
    store.commit()
    expected_tensor = _legacy_fixture_tensor_summary(store)

    reader_calls.clear()

    def reject_full_tensor_dequantization(*args: object, **kwargs: object) -> np.ndarray:
        raise AssertionError("streamed audit must not call dequantize_tensor")

    monkeypatch.setattr(store.codec, "dequantize_tensor", reject_full_tensor_dequantization)
    observed = store.exact_retained_delta_audit()

    assert reader_calls == [(str(source.resolve()), "r")]
    assert observed["tensor_summaries"] == [expected_tensor]
    assert observed["exact_net_retained_logical_weights"] == 4
    assert observed["changed_native_code_bytes"] == 2
    assert observed["changed_native_scale_bytes"] == 2
    assert observed["affected_native_blocks"] == 2
    assert expected_tensor["affected_row_ranges"] == [[0, 2]]
    assert expected_tensor["affected_column_ranges"] == [[0, 1], [2, 4]]
    assert expected_tensor["affected_native_block_ranges"] == [[0, 2]]


def test_gguf_named_checkpoint_restores_by_replay_from_immutable_root(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "named.gguf")
    original = source.read_bytes()
    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        tmp_path / "named-versions",
        allow_test_fixtures=True,
        reader_factory=_reader_factory(),
    )
    editor_name = "model.layers.0.self_attn.q_proj.weight"

    store.stage_sparse_delta(editor_name, [2], [10.0])
    store.commit()
    first_token = store.current_version_token
    first_bytes = store.current_path.read_bytes()
    store.save_named_checkpoint("best", metadata={"probe_round": 1})

    store.stage_sparse_delta(editor_name, [6], [10.0])
    store.commit()
    assert store.current_version_token != first_token
    restored = store.restore_named_checkpoint("best")

    assert restored["store_token"] == first_token
    assert store.current_version_token == first_token
    assert store.current_path.read_bytes() == first_bytes
    assert source.read_bytes() == original
    np.testing.assert_array_equal(store.read_flat(editor_name, [2, 6]), [13.0, 7.0])


def test_fresh_gguf_store_restores_named_checkpoint_without_version_collision(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "fresh-named.gguf")
    work_directory = tmp_path / "fresh-named-versions"
    editor_name = "model.layers.0.self_attn.q_proj.weight"
    original = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        work_directory,
        allow_test_fixtures=True,
        reader_factory=_reader_factory(),
    )
    original.stage_sparse_delta(editor_name, [2], [10.0])
    original.commit()
    frozen_path = original.current_path
    frozen_bytes = frozen_path.read_bytes()
    frozen_token = original.current_version_token
    original.save_named_checkpoint("round-10-frozen", metadata={"probe_round": 10})
    assert frozen_path.name == "fresh-named.wsp-v0001.gguf"

    # Formal evaluation constructs a fresh store against the immutable root but
    # intentionally reuses the trajectory's replay/native work directory.
    formal_store = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        work_directory,
        allow_test_fixtures=True,
        reader_factory=_reader_factory(),
    )
    restored = formal_store.restore_named_checkpoint("round-10-frozen")

    assert restored["store_token"] == frozen_token
    assert restored["metadata"] == {"probe_round": 10}
    assert formal_store.current_path.name == "fresh-named.wsp-v0002.gguf"
    assert formal_store.current_path.read_bytes() == frozen_bytes
    assert formal_store.current_version_token == frozen_token
    assert frozen_path.is_file()
    assert frozen_path.read_bytes() == frozen_bytes
    np.testing.assert_array_equal(formal_store.read_flat(editor_name, [2]), [13.0])


def test_tensor_store_checkpoint_resume_preserves_artifact_and_undo(
    tmp_path: Path, fake_bridge_library: Path
) -> None:
    source = _write_fake_gguf(tmp_path / "resume.gguf")
    editor_name = "model.layers.0.self_attn.q_proj.weight"
    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        tmp_path / "resume-versions-a",
        allow_test_fixtures=True,
        reader_factory=_reader_factory(),
    )
    store.stage_sparse_delta(editor_name, [2], [10.0])
    store.commit()
    expected_token = store.current_version_token
    expected_values = store.read_flat(editor_name, [0, 2, 7]).copy()
    checkpoint = store.checkpoint_resume_state()

    resumed = GGUFNativeTensorStore(
        source,
        GGMLBridge(fake_bridge_library),
        tmp_path / "resume-versions-b",
        allow_test_fixtures=True,
        reader_factory=_reader_factory(),
    )
    resumed.restore_checkpoint_resume_state(checkpoint)
    assert resumed.current_version_token == expected_token
    np.testing.assert_array_equal(resumed.read_flat(editor_name, [0, 2, 7]), expected_values)

    resumed.restore_last_commit()
    assert resumed.current_path == source
    np.testing.assert_array_equal(resumed.read_flat(editor_name, [0, 2, 7]), [1, 3, 8])
