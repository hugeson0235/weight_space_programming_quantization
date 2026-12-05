from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_quant.formats.awq_native import (  # noqa: E402, I001
    AWQNativeCodec,
    AWQNativeError,
    AWQSparseEdit,
    pack_awq_codes,
    unpack_awq_words,
)


BASE = "model.layers.0.mlp.down_proj"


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
    base: str = BASE,
    version: str = "gemm",
    zero_point: bool = True,
) -> dict[str, object]:
    qweight = np.full((128, 1), 0x75316420, dtype=np.uint32)
    # Logical zeros [8,7,6,5,4,3,2,1], packed with AWQ's order map.
    qzeros = np.full((1, 1), 0x13572468, dtype=np.uint32)
    scales = np.full((1, 8), 0.5, dtype="<f2")
    _write_safetensors(
        path,
        [
            (base + ".qweight", "I32", list(qweight.shape), qweight.astype("<u4").tobytes()),
            (base + ".qzeros", "I32", list(qzeros.shape), qzeros.astype("<u4").tobytes()),
            (base + ".scales", "F16", list(scales.shape), scales.tobytes()),
        ],
    )
    return {
        "quantization_config": {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
            "zero_point": zero_point,
            "version": version,
        }
    }


def test_awq_golden_gemm_pack_order() -> None:
    logical = np.arange(8, dtype=np.uint8)
    assert int(pack_awq_codes(logical)) == 0x75316420
    assert np.array_equal(unpack_awq_words(np.uint32(0x75316420)), logical)
    zeros = np.array([8, 7, 6, 5, 4, 3, 2, 1], dtype=np.uint8)
    assert int(pack_awq_codes(zeros)) == 0x13572468


def test_awq_merges_two_output_edits_in_one_native_word(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    config = _fixture(source)
    codec = AWQNativeCodec(config, allow_test_fixtures=True)
    edits = [
        # out 0: q=0,z=8,s=.5; +.5 -> q=1 (low nibble).
        AWQSparseEdit(BASE + ".weight", 9, 0.5, block_index=0),
        # out 1: q=1,z=7,s=.5; +1 -> q=3 (AWQ storage nibble 4).
        AWQSparseEdit(BASE + ".weight", 128 + 9, 1.0, block_index=1),
    ]

    plan = codec.plan_patches(source, edits)

    assert len(plan.patches) == 1
    assert plan.patches[0].before == struct.pack("<I", 0x75316420)
    assert plan.patches[0].after == struct.pack("<I", 0x75336421)
    assert plan.metadata["effective_count"] == 2
    assert plan.metadata["changed_scales"] == 0


def test_awq_noop_is_bit_identical_after_full_layout_validation(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    destination = tmp_path / "noop.safetensors"
    config = _fixture(source)
    codec = AWQNativeCodec(config, allow_test_fixtures=True)

    codec.noop_roundtrip(source, destination)

    assert destination.read_bytes() == source.read_bytes()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"version": "gemv"}, "GEMM"),
        ({"zero_point": False}, "zero_point=true"),
    ],
)
def test_awq_rejects_unsupported_metadata(
    tmp_path: Path, kwargs: dict[str, object], message: str
) -> None:
    source = tmp_path / "model.safetensors"
    config = _fixture(source, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(AWQNativeError, match=message):
        AWQNativeCodec(config, allow_test_fixtures=True).noop_roundtrip(
            source, tmp_path / "out.safetensors"
        )


def test_awq_rejects_nonprojection_qweight_family(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    config = _fixture(source, base="model.lm_head")
    with pytest.raises(AWQNativeError, match="projection allowlist"):
        AWQNativeCodec(config, allow_test_fixtures=True).plan_patches(
            source, [AWQSparseEdit("model.lm_head", 0, 1.0)]
        )


def test_awq_default_mode_rejects_unpinned_synthetic_artifact(tmp_path: Path) -> None:
    source = tmp_path / "model.safetensors"
    config = _fixture(source)
    with pytest.raises(AWQNativeError, match="pinned official artifact size"):
        AWQNativeCodec(config).noop_roundtrip(source, tmp_path / "out.safetensors")
