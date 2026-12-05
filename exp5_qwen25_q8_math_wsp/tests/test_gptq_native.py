from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_quant.formats.gptq_native import (  # noqa: E402, I001
    GPTQNativeCodec,
    GPTQNativeError,
    GPTQSparseEdit,
    pack_gptq_codes,
    unpack_gptq_words,
)


BASE = "model.layers.0.self_attn.q_proj"


def _i32_bytes(words: np.ndarray) -> bytes:
    return np.asarray(words, dtype="<u4").tobytes()


def _write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for name, dtype, shape, encoded in tensors:
        start = len(payload)
        payload.extend(encoded)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    encoded_header = json.dumps(header, separators=(",", ":")).encode()
    encoded_header += b" " * (-len(encoded_header) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded_header)) + encoded_header + payload)


def _fixture(
    path: Path,
    *,
    bits: int = 4,
    base: str = BASE,
    desc_act: bool = False,
    bad_g_idx: bool = False,
) -> dict[str, object]:
    pack = 32 // bits
    out_features = pack
    in_features = 128
    if bits == 4:
        word = 0x76543210
        zero_word = 0x77777777
    else:
        word = 0xFF7F0100
        zero_word = 0x7F7F7F7F
    qweight = np.full((in_features // pack, out_features), word, dtype=np.uint32)
    qzeros = np.full((1, out_features // pack), zero_word, dtype=np.uint32)
    scales = np.full((1, out_features), 0.5, dtype="<f2")
    g_idx = np.zeros(in_features, dtype="<i4")
    if bad_g_idx:
        g_idx[-1] = 1
    _write_safetensors(
        path,
        [
            (base + ".qweight", "I32", list(qweight.shape), _i32_bytes(qweight)),
            (base + ".qzeros", "I32", list(qzeros.shape), _i32_bytes(qzeros)),
            (base + ".scales", "F16", list(scales.shape), scales.tobytes()),
            (base + ".g_idx", "I32", list(g_idx.shape), g_idx.tobytes()),
        ],
    )
    return {
        "quantization_config": {
            "quant_method": "gptq",
            "bits": bits,
            "group_size": 128,
            "sym": True,
            "desc_act": desc_act,
        }
    }


def test_gptq_golden_pack_order_int4_and_int8() -> None:
    int4 = np.arange(8, dtype=np.uint8)
    assert int(pack_gptq_codes(int4, 4)) == 0x76543210
    assert np.array_equal(unpack_gptq_words(np.uint32(0x76543210), 4), int4)

    int8 = np.array([0, 1, 127, 255], dtype=np.uint16)
    assert int(pack_gptq_codes(int8, 8)) == 0xFF7F0100
    assert np.array_equal(unpack_gptq_words(np.uint32(0xFF7F0100), 8), int8)


def test_gptq_group_local_edit_emits_direct_guarded_word_patch(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    config = _fixture(source)
    codec = GPTQNativeCodec(config, bits=4, allow_test_fixtures=True)
    # qweight code for input 9 is slot 1 => 1.  Symmetric z=8 and s=.5,
    # so delta +1.0 maps it to code 3.
    edit = GPTQSparseEdit(BASE + ".weight", 3 * 128 + 9, 1.0, block_index=3)

    plan = codec.plan_patches(source, [edit])

    assert len(plan.patches) == 1
    assert plan.patches[0].before == struct.pack("<I", 0x76543210)
    assert plan.patches[0].after == struct.pack("<I", 0x76543230)
    assert plan.metadata["effective_count"] == 1
    assert plan.metadata["changed_scales"] == 0


def test_gptq_noop_is_bit_identical_after_full_layout_validation(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    destination = tmp_path / "noop.safetensors"
    config = _fixture(source, bits=8)
    codec = GPTQNativeCodec(config, bits=8, allow_test_fixtures=True)

    codec.noop_roundtrip(source, destination)

    assert destination.read_bytes() == source.read_bytes()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"desc_act": True}, "desc_act=false"),
        ({"sym": False}, "sym=true"),
        ({"group_size": 64}, "group_size"),
    ],
)
def test_gptq_rejects_unsupported_quantization_metadata(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    source = tmp_path / "model.safetensors"
    config = _fixture(source)
    config["quantization_config"].update(change)  # type: ignore[union-attr]
    codec = GPTQNativeCodec(config, allow_test_fixtures=True)

    with pytest.raises(GPTQNativeError, match=message):
        codec.noop_roundtrip(source, tmp_path / "out.safetensors")


def test_gptq_rejects_noncanonical_g_idx_and_nonprojection_family(tmp_path: Path) -> None:
    bad_index = tmp_path / "bad-index.safetensors"
    config = _fixture(bad_index, bad_g_idx=True)
    with pytest.raises(GPTQNativeError, match="g_idx"):
        GPTQNativeCodec(config, allow_test_fixtures=True).plan_patches(
            bad_index, [GPTQSparseEdit(BASE, 0, 1.0)]
        )

    bad_family = tmp_path / "bad-family.safetensors"
    config = _fixture(bad_family, base="model.embed_tokens")
    with pytest.raises(GPTQNativeError, match="projection allowlist"):
        GPTQNativeCodec(config, allow_test_fixtures=True).plan_patches(
            bad_family, [GPTQSparseEdit("model.embed_tokens", 0, 1.0)]
        )


def test_gptq_default_mode_rejects_unpinned_synthetic_artifact(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    config = _fixture(source)
    with pytest.raises(GPTQNativeError, match="pinned official artifact size"):
        GPTQNativeCodec(config).noop_roundtrip(source, tmp_path / "out.safetensors")
