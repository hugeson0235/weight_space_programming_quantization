from __future__ import annotations

import json
import shutil
import struct
import sys
from enum import Enum
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_quant.formats import (  # noqa: E402
    AWQAdapter,
    BytePatch,
    BytePatchTransaction,
    ByteRange,
    GGUFAdapter,
    GPTQAdapter,
    NativePackedCodec,
    PackedFormatAdapter,
    PatchPlan,
    PatchValidationError,
    SafetensorsInspectionError,
    SafetyGateError,
    UnsupportedEditError,
    assert_unchanged_outside_ranges,
)


class PassthroughCodec(NativePackedCodec):
    def __init__(self, format_id: str = "fixture") -> None:
        self._format_id = format_id

    @property
    def format_id(self) -> str:
        return self._format_id

    @property
    def codec_id(self) -> str:
        return "test-codec/1"

    def noop_roundtrip(self, source: Path, destination: Path) -> None:
        shutil.copyfile(source, destination)

    def plan_patches(self, source: Path, edits) -> PatchPlan:
        return PatchPlan(tuple(edits), {"source_size": source.stat().st_size})

    def audit_metadata(self):
        return {"fixture": True}


class CorruptNoopCodec(PassthroughCodec):
    def noop_roundtrip(self, source: Path, destination: Path) -> None:
        data = bytearray(source.read_bytes())
        data[-1] ^= 1
        destination.write_bytes(data)


def test_byte_patch_transaction_changes_only_declared_ranges(tmp_path) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "edited.bin"
    original = bytes(range(64))
    source.write_bytes(original)
    patches = (
        BytePatch(4, original[4:8], b"ABCD", "first"),
        BytePatch(40, original[40:43], b"xyz", "second"),
    )

    audit = BytePatchTransaction(
        source, destination, patches, metadata={"experiment": "test"}
    ).commit()

    edited = destination.read_bytes()
    assert source.read_bytes() == original
    assert edited[:4] == original[:4]
    assert edited[4:8] == b"ABCD"
    assert edited[8:40] == original[8:40]
    assert edited[40:43] == b"xyz"
    assert edited[43:] == original[43:]
    assert audit.same_size and audit.unchanged_outside_ranges
    assert audit.changed_bytes > 0
    assert audit.metadata["experiment"] == "test"
    assert_unchanged_outside_ranges(
        source,
        destination,
        (ByteRange(4, 8), ByteRange(40, 43)),
    )


def test_patch_validation_rejects_size_change_overlap_and_bounds(tmp_path) -> None:
    with pytest.raises(PatchValidationError, match="preserve length"):
        BytePatch(0, b"a", b"longer")

    source = tmp_path / "source.bin"
    source.write_bytes(b"0123456789")
    overlap_destination = tmp_path / "overlap.bin"
    with pytest.raises(PatchValidationError, match="overlapping"):
        BytePatchTransaction(
            source,
            overlap_destination,
            (
                BytePatch(2, b"234", b"abc"),
                BytePatch(4, b"45", b"de"),
            ),
        ).commit()
    assert not overlap_destination.exists()

    with pytest.raises(PatchValidationError, match="exceeds"):
        BytePatchTransaction(
            source,
            tmp_path / "bounds.bin",
            (BytePatch(9, b"xx", b"yy"),),
        ).commit()


def test_unchanged_assertion_detects_an_undeclared_mutation(tmp_path) -> None:
    source = tmp_path / "source.bin"
    target = tmp_path / "target.bin"
    source.write_bytes(b"abcdefghij")
    target.write_bytes(b"ZbcXXXghij")
    with pytest.raises(SafetyGateError, match="outside declared"):
        assert_unchanged_outside_ranges(source, target, (ByteRange(3, 6),))


def test_adapter_fails_closed_without_codec_or_noop_gate(tmp_path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"abcdefgh")
    patch = BytePatch(2, b"cd", b"XY")

    without_codec = PackedFormatAdapter("fixture")
    with pytest.raises(UnsupportedEditError, match="native codec"):
        without_codec.apply_edits(source, tmp_path / "one.bin", [patch])

    adapter = PackedFormatAdapter("fixture", PassthroughCodec())
    with pytest.raises(SafetyGateError, match="no-op"):
        adapter.apply_edits(source, tmp_path / "two.bin", [patch])


def test_verified_codec_can_commit_and_records_gate_evidence(tmp_path) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "edited.bin"
    source.write_bytes(b"abcdefgh")
    adapter = PackedFormatAdapter("fixture", PassthroughCodec())

    verification = adapter.verify_noop_roundtrip(source)
    assert verification.bit_identical
    audit = adapter.apply_edits(
        source,
        destination,
        [BytePatch(2, b"cd", b"XY", "block-0")],
    )

    assert destination.read_bytes() == b"abXYefgh"
    assert audit.metadata["codec_id"] == "test-codec/1"
    assert audit.metadata["noop_verification"]["bit_identical"] is True
    assert audit.metadata["codec_plan"]["source_size"] == 8


def test_failed_or_stale_noop_verification_blocks_edits(tmp_path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"abcdefgh")
    corrupt = PackedFormatAdapter("fixture", CorruptNoopCodec())
    with pytest.raises(SafetyGateError, match="bit-identical"):
        corrupt.verify_noop_roundtrip(source)

    adapter = PackedFormatAdapter("fixture", PassthroughCodec())
    adapter.verify_noop_roundtrip(source)
    source.write_bytes(b"abcdEfgh")
    with pytest.raises(SafetyGateError, match="changed"):
        adapter.apply_edits(
            source,
            tmp_path / "edited.bin",
            [BytePatch(2, b"cd", b"XY")],
        )


def _write_safetensors(path: Path) -> None:
    header = {
        "__metadata__": {"format": "pt"},
        "layer.qweight": {
            "dtype": "I32",
            "shape": [1],
            "data_offsets": [0, 4],
        },
        "layer.scales": {
            "dtype": "F16",
            "shape": [2],
            "data_offsets": [4, 8],
        },
    }
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"12345678")


def test_awq_safetensors_inspection_reads_tensor_and_group_metadata(tmp_path) -> None:
    model = tmp_path / "model.safetensors"
    _write_safetensors(model)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "awq",
                    "bits": 4,
                    "group_size": 128,
                    "zero_point": True,
                    "version": "gemm",
                }
            }
        ),
        encoding="utf-8",
    )

    adapter = AWQAdapter()
    inspection = adapter.inspect(model)
    assert inspection.tensor_count == 2
    assert inspection.quantization.method == "awq"
    assert inspection.quantization.bits == 4
    assert inspection.quantization.group_size == 128
    assert inspection.quantization.zero_point is True
    assert inspection.quantization.version == "gemm"
    assert not adapter.native_codec_available
    with pytest.raises(UnsupportedEditError):
        adapter.apply_edits(model, tmp_path / "edited.safetensors", [])


def test_safetensors_adapter_rejects_wrong_quantization_method(tmp_path) -> None:
    model = tmp_path / "model.safetensors"
    _write_safetensors(model)
    config = {"quantization_config": {"quant_method": "awq", "bits": 4}}
    with pytest.raises(SafetensorsInspectionError, match="expected 'gptq'"):
        GPTQAdapter().inspect(model, config)


class FieldType(Enum):
    UINT32 = 1


class FakeField:
    types = (FieldType.UINT32,)
    parts = ([3],)
    data = (0,)


class FakeTensor:
    name = "blk.0.attn_q.weight"
    shape = (16, 32)
    tensor_type = "Q4_K"
    data_offset = 64
    n_bytes = 128
    n_elements = 512


class FakeGGUFReader:
    def __init__(self, path: str, mode: str) -> None:
        assert mode == "r"
        self.path = path
        self.fields = {"general.version": FakeField()}
        self.tensors = (FakeTensor(),)
        self.byte_order = "little"
        self.alignment = 32
        self.data_offset = 64
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_gguf_inspection_uses_optional_parser_but_does_not_enable_edits(
    tmp_path, monkeypatch
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF" + struct.pack("<I", 3) + b"\x00" * 248)
    monkeypatch.setattr(GGUFAdapter, "_load_reader_class", staticmethod(lambda: FakeGGUFReader))

    adapter = GGUFAdapter()
    inspection = adapter.inspect(model)
    assert inspection.version == 3
    assert inspection.metadata_count == 1
    assert inspection.tensor_count == 1
    assert inspection.tensors[0].tensor_type == "Q4_K"
    assert inspection.tensors[0].shape == (16, 32)
    with pytest.raises(UnsupportedEditError, match="native codec"):
        adapter.apply_edits(model, tmp_path / "edited.gguf", [])
