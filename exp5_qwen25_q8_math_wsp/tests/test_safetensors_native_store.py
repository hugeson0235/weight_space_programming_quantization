from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

import wsp_quant.formats.awq_native as awq_module
import wsp_quant.formats.gptq_native as gptq_module
import wsp_quant.formats.safetensors_native_store as store_module
from wsp_quant.formats.awq_native import (
    AWQNativeCodec,
    AWQNativeError,
    AWQSparseEdit,
)
from wsp_quant.formats.base import (
    BytePatch,
    BytePatchTransaction,
    SafetyGateError,
    sha256_file,
)
from wsp_quant.formats.gptq_native import GPTQNativeCodec
from wsp_quant.formats.safetensors_native_store import (
    AWQNativeTensorStore,
    GPTQNativeTensorStore,
    SafetensorsNativeTensorStore,
)
from wsp_quant.formats.safetensors_quant import AWQAdapter
from wsp_quant.harness import HarnessError

AWQ_BASE = "model.layers.0.mlp.down_proj"
GPTQ_BASE = "model.layers.0.self_attn.q_proj"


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


def _awq_fixture(path: Path) -> dict[str, object]:
    qweight = np.full((128, 1), 0x75316420, dtype="<u4")
    qzeros = np.full((1, 1), 0x13572468, dtype="<u4")
    scales = np.full((1, 8), 0.5, dtype="<f2")
    _write_safetensors(
        path,
        [
            (
                AWQ_BASE + ".qweight",
                "I32",
                list(qweight.shape),
                qweight.tobytes(),
            ),
            (
                AWQ_BASE + ".qzeros",
                "I32",
                list(qzeros.shape),
                qzeros.tobytes(),
            ),
            (
                AWQ_BASE + ".scales",
                "F16",
                list(scales.shape),
                scales.tobytes(),
            ),
        ],
    )
    return {
        "quantization_config": {
            "quant_method": "awq",
            "bits": 4,
            "group_size": 128,
            "zero_point": True,
            "version": "gemm",
        }
    }


def _gptq_fixture(path: Path, *, bits: int = 4) -> dict[str, object]:
    pack = 32 // bits
    out_features = pack
    if bits == 4:
        word = 0x76543210
        zero_word = 0x77777777
    else:
        word = 0xFF7F0100
        zero_word = 0x7F7F7F7F
    qweight = np.full((128 // pack, out_features), word, dtype="<u4")
    qzeros = np.full((1, out_features // pack), zero_word, dtype="<u4")
    scales = np.full((1, out_features), 0.5, dtype="<f2")
    g_idx = np.zeros(128, dtype="<i4")
    _write_safetensors(
        path,
        [
            (
                GPTQ_BASE + ".qweight",
                "I32",
                list(qweight.shape),
                qweight.tobytes(),
            ),
            (
                GPTQ_BASE + ".qzeros",
                "I32",
                list(qzeros.shape),
                qzeros.tobytes(),
            ),
            (
                GPTQ_BASE + ".scales",
                "F16",
                list(scales.shape),
                scales.tobytes(),
            ),
            (
                GPTQ_BASE + ".g_idx",
                "I32",
                list(g_idx.shape),
                g_idx.tobytes(),
            ),
        ],
    )
    return {
        "quantization_config": {
            "quant_method": "gptq",
            "bits": bits,
            "group_size": 128,
            "sym": True,
            "desc_act": False,
        }
    }


def _pin_awq(monkeypatch: pytest.MonkeyPatch, source: Path) -> None:
    metadata = dict(awq_module.OFFICIAL_AWQ_ARTIFACT)
    metadata.update(size=source.stat().st_size, sha256=sha256_file(source))
    monkeypatch.setattr(awq_module, "OFFICIAL_AWQ_ARTIFACT", MappingProxyType(metadata))


def _pin_gptq(monkeypatch: pytest.MonkeyPatch, source: Path, *, bits: int) -> None:
    artifacts = dict(gptq_module.OFFICIAL_GPTQ_ARTIFACTS)
    metadata = dict(artifacts[bits])
    metadata.update(size=source.stat().st_size, sha256=sha256_file(source))
    artifacts[bits] = MappingProxyType(metadata)
    monkeypatch.setattr(gptq_module, "OFFICIAL_GPTQ_ARTIFACTS", MappingProxyType(artifacts))


def test_awq_store_iterative_commits_are_copy_on_write_and_hash_lineaged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    original = source.read_bytes()
    _pin_awq(monkeypatch, source)
    store = AWQNativeTensorStore(source, tmp_path / "versions", quant_config=config)
    name = AWQ_BASE + ".weight"

    descriptor = store.descriptors()[0]
    assert descriptor.name == name
    assert descriptor.shape == (8, 128)
    assert descriptor.editable
    assert store.current_version_token == sha256_file(source)
    np.testing.assert_array_equal(store.read_flat(name, [9, 128 + 9]), [-4.0, -3.0])
    stats = store.aggregate(name)
    assert stats["count"] == 1024
    assert stats["mean"] == -0.5
    assert stats["zero_fraction"] == 0.125

    preview = store.stage_sparse_delta(name, [9], [0.5])
    assert preview["touched_blocks"] == [0]
    assert preview["collateral_if_committed"] == 0
    first = store.commit()
    first_path = store.current_path
    first_token = store.current_version_token
    assert first_token == sha256_file(first_path)
    assert first.effective_count == 1
    assert first.effective_l2 == 0.5
    assert first.collateral_count == 0
    assert source.read_bytes() == original
    assert first_path != source
    np.testing.assert_array_equal(store.read_flat(name, [9, 128 + 9]), [-3.5, -3.0])

    store.stage_sparse_delta(name, [9], [0.5])
    second = store.commit()
    second_path = store.current_path
    assert store.current_version_token == sha256_file(second_path)
    assert second.effective_l2 == 0.5
    assert store.current_version_token not in {sha256_file(source), first_token}
    np.testing.assert_array_equal(store.read_flat(name, [9]), [-3.0])
    assert len(store.versions) == 3

    # Lineage is instance-local.  A fresh strict codec does not accept a
    # derived artifact merely because its size/layout look official.
    with pytest.raises(AWQNativeError, match="audited descendant"):
        AWQNativeCodec(config).noop_roundtrip(
            second_path, tmp_path / "unauthorized-noop.safetensors"
        )

    # Even this store's codec accepts only the exact admitted child digest.
    tampered = tmp_path / "tampered.safetensors"
    tampered.write_bytes(second_path.read_bytes())
    encoded = bytearray(tampered.read_bytes())
    encoded[-1] ^= 1
    tampered.write_bytes(encoded)
    with pytest.raises(AWQNativeError, match="audited descendant"):
        store.codec.noop_roundtrip(tampered, tmp_path / "tampered-noop.safetensors")

    store.restore_last_commit()
    assert store.current_path == first_path
    assert store.current_version_token == first_token
    assert not second_path.exists()
    with pytest.raises(HarnessError, match="No commit to restore"):
        store.restore_last_commit()
    assert len(list((tmp_path / "versions").glob("*.audit.json"))) == 2


def test_gptq_store_supports_iterative_native_commits_and_restore_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _gptq_fixture(source)
    _pin_gptq(monkeypatch, source, bits=4)
    store = GPTQNativeTensorStore(source, tmp_path / "versions", quant_config=config, bits=4)
    name = GPTQ_BASE + ".weight"
    index = 3 * 128 + 9

    descriptor = store.descriptors()[0]
    assert descriptor.shape == (8, 128)
    assert descriptor.storage_dtype == "GPTQ/I4"
    np.testing.assert_array_equal(store.read_flat(name, [index]), [-3.5])

    store.stage_sparse_delta(name, [index], [1.0])
    with pytest.raises(HarnessError, match="Revert the staged"):
        store.restore_last_commit()
    effective = store.commit()
    assert effective.effective_l2 == 1.0
    assert effective.collateral_count == 0
    np.testing.assert_array_equal(store.read_flat(name, [index]), [-2.5])

    store.stage_sparse_delta(name, [index + 1], [0.5])
    store.revert_staged()
    with pytest.raises(HarnessError, match="No staged"):
        store.commit()

    store.stage_sparse_delta(name, [index], [0.5])
    store.commit()
    second_token = store.current_version_token
    assert second_token != sha256_file(source)
    store.restore_last_commit()
    assert store.current_version_token != second_token
    np.testing.assert_array_equal(store.read_flat(name, [index]), [-2.5])


def test_gptq_restore_revokes_lineage_and_allows_identical_recommit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _gptq_fixture(source)
    _pin_gptq(monkeypatch, source, bits=4)
    store = GPTQNativeTensorStore(source, tmp_path / "versions", quant_config=config, bits=4)
    name = GPTQ_BASE + ".weight"
    index = 3 * 128 + 9

    store.stage_sparse_delta(name, [index], [1.0])
    store.commit()
    first_token = store.current_version_token
    store.restore_last_commit()
    assert store.checkpoint_resume_state()["codec_lineage"] == []

    store.stage_sparse_delta(name, [index], [1.0])
    recommitted = store.commit()

    assert recommitted.effective_count == 1
    assert store.current_version_token == first_token
    np.testing.assert_array_equal(store.read_flat(name, [index]), [-2.5])


def test_gptq_int8_store_dequantizes_and_commits_native_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _gptq_fixture(source, bits=8)
    _pin_gptq(monkeypatch, source, bits=8)
    store = GPTQNativeTensorStore(source, tmp_path / "versions", quant_config=config, bits=8)
    name = GPTQ_BASE + ".weight"
    index = 2 * 128 + 3

    np.testing.assert_array_equal(store.read_flat(name, [index]), [63.5])
    store.stage_sparse_delta(name, [index], [-0.5])
    effective = store.commit()

    assert effective.effective_l2 == 0.5
    assert effective.collateral_count == 0
    np.testing.assert_array_equal(store.read_flat(name, [index]), [63.0])


def test_gptq_int8_reversible_cycle_reuses_an_identical_content_edge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _gptq_fixture(source, bits=8)
    _pin_gptq(monkeypatch, source, bits=8)
    store = GPTQNativeTensorStore(source, tmp_path / "versions", quant_config=config, bits=8)
    name = GPTQ_BASE + ".weight"
    first_index = 2 * 128 + 3
    second_index = first_index - 1
    root_token = store.current_version_token

    store.stage_sparse_delta(name, [first_index], [-0.5])
    store.commit()
    first_token = store.current_version_token

    store.stage_sparse_delta(name, [second_index], [-0.5])
    store.commit()
    store.restore_last_commit()
    assert store.current_version_token == first_token

    store.stage_sparse_delta(name, [first_index], [0.5])
    store.commit()
    assert store.current_version_token == root_token
    lineage = store.checkpoint_resume_state()["codec_lineage"]
    assert all(record["destination_sha256"] != root_token for record in lineage)

    # This repeats the fully audited root -> first-token content edge through
    # different copy-on-write paths. Path-bound audit hashes must not make the
    # already trusted content edge conflict with itself.
    store.stage_sparse_delta(name, [first_index], [-0.5])
    recommitted = store.commit()

    assert recommitted.effective_count == 1
    assert store.current_version_token == first_token
    np.testing.assert_array_equal(store.read_flat(name, [first_index]), [63.0])


def test_gptq_root_return_checkpoint_preserves_owned_undo_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _gptq_fixture(source, bits=8)
    _pin_gptq(monkeypatch, source, bits=8)
    name = GPTQ_BASE + ".weight"
    index = 2 * 128 + 3
    store = GPTQNativeTensorStore(source, tmp_path / "versions-a", quant_config=config, bits=8)
    root_token = store.current_version_token

    store.stage_sparse_delta(name, [index], [-0.5])
    store.commit()
    edited_token = store.current_version_token
    store.stage_sparse_delta(name, [index], [0.5])
    store.commit()
    checkpoint = store.checkpoint_resume_state()

    assert checkpoint["current_token"] == root_token
    assert all(record["destination_sha256"] != root_token for record in checkpoint["codec_lineage"])

    resumed = GPTQNativeTensorStore(
        source,
        tmp_path / "versions-b",
        quant_config=config,
        bits=8,
    )
    resumed.restore_checkpoint_resume_state(checkpoint)
    assert resumed.current_version_token == root_token
    assert resumed.current_path != source

    resumed.restore_last_commit()
    assert resumed.current_version_token == edited_token
    np.testing.assert_array_equal(resumed.read_flat(name, [index]), [63.0])


def test_gptq_replayed_edge_checkpoint_preserves_nonrevocable_lineage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _gptq_fixture(source, bits=8)
    _pin_gptq(monkeypatch, source, bits=8)
    name = GPTQ_BASE + ".weight"
    first_index = 2 * 128 + 3
    second_index = first_index - 1
    store = GPTQNativeTensorStore(source, tmp_path / "versions-a", quant_config=config, bits=8)

    # Retain a descendant certificate while returning to the root and replaying
    # the first edge. The replay admission is valid but was not newly inserted.
    store.stage_sparse_delta(name, [first_index], [-0.5])
    store.commit()
    store.stage_sparse_delta(name, [second_index], [-0.5])
    store.commit()
    store.stage_sparse_delta(name, [first_index, second_index], [0.5, 0.5])
    store.commit()
    store.stage_sparse_delta(name, [first_index], [-0.5])
    store.commit()
    checkpoint = store.checkpoint_resume_state()

    assert checkpoint["undo"]["revoke_lineage_on_undo"] is False
    assert len(checkpoint["codec_lineage"]) == 2

    resumed = GPTQNativeTensorStore(
        source,
        tmp_path / "versions-b",
        quant_config=config,
        bits=8,
    )
    resumed.restore_checkpoint_resume_state(checkpoint)
    resumed.restore_last_commit()
    post_undo = resumed.checkpoint_resume_state()

    # Undoing a replay must retain the first-discovery certificate. Otherwise
    # its descendant becomes orphaned and a subsequent resume fails closed.
    assert len(post_undo["codec_lineage"]) == 2
    second_resume = GPTQNativeTensorStore(
        source,
        tmp_path / "versions-c",
        quant_config=config,
        bits=8,
    )
    second_resume.restore_checkpoint_resume_state(post_undo)
    assert second_resume.current_version_token == sha256_file(source)


def test_awq_checkpoint_resume_restores_lineage_artifact_and_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "resume.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    name = AWQ_BASE + ".weight"
    index = 2 * 128 + 3
    store = AWQNativeTensorStore(source, tmp_path / "resume-a", quant_config=config)
    initial = store.read_flat(name, [index]).copy()
    store.stage_sparse_delta(name, [index], [0.5])
    store.commit()
    expected_token = store.current_version_token
    expected = store.read_flat(name, [index]).copy()
    checkpoint = store.checkpoint_resume_state()
    assert checkpoint["codec_lineage"]

    resumed = AWQNativeTensorStore(source, tmp_path / "resume-b", quant_config=config)
    resumed.restore_checkpoint_resume_state(checkpoint)
    assert resumed.current_version_token == expected_token
    np.testing.assert_array_equal(resumed.read_flat(name, [index]), expected)

    resumed.restore_last_commit()
    assert resumed.current_path == source
    np.testing.assert_array_equal(resumed.read_flat(name, [index]), initial)
    assert resumed.checkpoint_resume_state()["codec_lineage"] == []

    resumed.stage_sparse_delta(name, [index], [0.5])
    resumed.commit()
    assert resumed.current_version_token == expected_token
    np.testing.assert_array_equal(resumed.read_flat(name, [index]), expected)


def test_editor_store_forbids_fixture_bypass_even_when_codec_requests_it(
    tmp_path: Path,
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    codec = AWQNativeCodec(config, allow_test_fixtures=True)
    with pytest.raises(SafetyGateError, match="test-fixture pin bypass"):
        SafetensorsNativeTensorStore(source, codec, tmp_path / "versions")


def test_lineage_rejects_change_not_emitted_by_recomputed_codec_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    codec = AWQNativeCodec(config)
    adapter = AWQAdapter(codec)
    verification = adapter.verify_noop_roundtrip(source)
    edit = AWQSparseEdit(AWQ_BASE + ".weight", 0, 0.5, block_index=0)
    expected_plan = codec.plan_patches(source, [edit])
    destination = tmp_path / "malicious.safetensors"
    with source.open("rb") as handle:
        handle.seek(8)
        before = handle.read(4)
    after = bytes([before[0] ^ 1, *before[1:]])
    audit = BytePatchTransaction(
        source,
        destination,
        [BytePatch(8, before, after, AWQ_BASE + ".qweight")],
        metadata={
            "format_id": codec.format_id,
            "codec_id": codec.codec_id,
            "noop_verification": verification.to_dict(),
            "codec_plan": dict(expected_plan.metadata),
        },
    ).commit()

    with pytest.raises(SafetyGateError, match="recomputed codec patch"):
        codec.authorize_derived_artifact(source, destination, audit, [edit])


def test_failed_logical_effect_gate_revokes_provisional_child_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    store = AWQNativeTensorStore(source, tmp_path / "versions", quant_config=config)
    name = AWQ_BASE + ".weight"
    native_dequantize = store.codec.dequantize_tensor
    captured = tmp_path / "captured-provisional.safetensors"

    def inject_collateral(artifact: str | Path, tensor_name: str) -> np.ndarray:
        values = native_dequantize(artifact, tensor_name)
        if Path(artifact).resolve() != source.resolve():
            captured.write_bytes(Path(artifact).read_bytes())
            values[1, 0] += np.float32(0.5)
        return values

    monkeypatch.setattr(store.codec, "dequantize_tensor", inject_collateral)
    store.stage_sparse_delta(name, [0], [0.5])
    with pytest.raises(SafetyGateError, match="unrequested logical values"):
        store.commit()

    provisional = tmp_path / "versions" / "model.wsp-v0001.safetensors"
    assert not provisional.exists()
    assert captured.is_file()
    assert store.current_path == source
    with pytest.raises(AWQNativeError, match="audited descendant"):
        store.codec.noop_roundtrip(captured, tmp_path / "revoked-noop.safetensors")


@pytest.mark.parametrize("format_name", ["awq", "gptq"])
def test_noop_gate_reads_and_roundtrips_every_qweight_word(
    tmp_path: Path, format_name: str
) -> None:
    source = tmp_path / f"{format_name}.safetensors"
    destination = tmp_path / f"{format_name}-noop.safetensors"
    if format_name == "awq":
        config = _awq_fixture(source)
        codec: AWQNativeCodec | GPTQNativeCodec = AWQNativeCodec(config, allow_test_fixtures=True)
    else:
        config = _gptq_fixture(source)
        codec = GPTQNativeCodec(config, bits=4, allow_test_fixtures=True)

    codec.noop_roundtrip(source, destination)

    evidence = codec.audit_metadata()["last_noop_qweight_validation"]
    assert evidence["qweight_words"] == 128
    assert evidence["qweight_bytes"] == 512
    assert evidence["source_qweight_sha256"] == evidence["roundtrip_qweight_sha256"]
    assert evidence["bit_identical"] is True
    assert destination.read_bytes() == source.read_bytes()


@pytest.mark.parametrize("format_name", ["awq", "gptq"])
def test_noop_gate_fails_if_native_repacker_is_not_bit_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, format_name: str
) -> None:
    source = tmp_path / f"{format_name}.safetensors"
    if format_name == "awq":
        config = _awq_fixture(source)
        codec: AWQNativeCodec | GPTQNativeCodec = AWQNativeCodec(config, allow_test_fixtures=True)
        original = awq_module.pack_awq_codes

        def broken(values: object) -> np.ndarray:
            packed = np.asarray(original(values)).copy()
            if np.asarray(values).size > 8:
                packed.reshape(-1)[-1] ^= np.uint32(1)
            return packed

        monkeypatch.setattr(awq_module, "pack_awq_codes", broken)
    else:
        config = _gptq_fixture(source)
        codec = GPTQNativeCodec(config, bits=4, allow_test_fixtures=True)
        original_gptq = gptq_module.pack_gptq_codes

        def broken_gptq(values: object, bits: int) -> np.ndarray:
            packed = np.asarray(original_gptq(values, bits)).copy()
            if np.asarray(values).size > 8:
                packed.reshape(-1)[-1] ^= np.uint32(1)
            return packed

        monkeypatch.setattr(gptq_module, "pack_gptq_codes", broken_gptq)

    with pytest.raises(SafetyGateError, match="exhaustive native word roundtrip"):
        codec.noop_roundtrip(source, tmp_path / "must-not-exist.safetensors")
    assert not (tmp_path / "must-not-exist.safetensors").exists()


def test_store_rejects_bad_indices_deltas_and_double_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    store = AWQNativeTensorStore(source, tmp_path / "versions", quant_config=config)
    name = AWQ_BASE + ".weight"

    with pytest.raises(HarnessError, match="outside logical bounds"):
        store.read_flat(name, [1024])
    with pytest.raises(HarnessError, match="finite"):
        store.stage_sparse_delta(name, [0], [math.inf])
    store.stage_sparse_delta(name, [0], [0.5])
    with pytest.raises(HarnessError, match="existing staged"):
        store.stage_sparse_delta(name, [1], [0.5])
    store.revert_staged()


def test_store_retains_only_current_and_immediate_undo_but_all_audits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    versions = tmp_path / "versions"
    store = AWQNativeTensorStore(
        source,
        versions,
        quant_config=config,
        free_space_headroom_bytes=0,
    )
    name = AWQ_BASE + ".weight"
    generated: list[Path] = []

    for commit_number in range(1, 5):
        store.stage_sparse_delta(name, [9], [0.5])
        store.commit()
        generated.append(store.current_path)
        assert len(list(versions.glob("*.safetensors"))) <= 2
        assert len(store.versions) <= 3  # pinned root plus two generated copies
        assert len(list(versions.glob("*.audit.json"))) == commit_number

    assert not generated[0].exists()
    assert not generated[1].exists()
    assert generated[2].is_file()
    assert generated[3].is_file()
    audits = sorted(versions.glob("*.audit.json"))
    assert len(audits) == 4
    for version, audit_path in enumerate(audits, start=1):
        payload = json.loads(audit_path.read_text(encoding="utf-8"))
        assert payload["schema_version"] == 1
        assert payload["state"] == "committed"
        assert payload["version"] == version
        assert payload["patch_audit"]["same_size"] is True
        assert payload["logical_effect"]["collateral_count"] == 0


def test_restore_deletes_current_copy_but_preserves_durable_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    versions = tmp_path / "versions"
    store = AWQNativeTensorStore(
        source,
        versions,
        quant_config=config,
        free_space_headroom_bytes=0,
    )
    name = AWQ_BASE + ".weight"
    store.stage_sparse_delta(name, [9], [0.5])
    store.commit()
    committed = store.current_path
    audit = versions / "commit-v0001.audit.json"

    store.restore_last_commit()

    assert store.current_path == source
    assert store.versions == (source.resolve(),)
    assert not committed.exists()
    assert audit.is_file()
    with pytest.raises(HarnessError, match="No commit to restore"):
        store.restore_last_commit()


def test_capacity_preflight_leaves_staged_edit_and_disk_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    versions = tmp_path / "versions"
    headroom = 4096
    store = AWQNativeTensorStore(
        source,
        versions,
        quant_config=config,
        free_space_headroom_bytes=headroom,
    )
    store.stage_sparse_delta(AWQ_BASE + ".weight", [9], [0.5])
    required = source.stat().st_size + headroom
    monkeypatch.setattr(
        store_module.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=required - 1),
    )

    with pytest.raises(SafetyGateError, match="insufficient space"):
        store.commit()

    assert store.current_path == source
    assert store.versions == (source.resolve(),)
    assert not list(versions.glob("*.safetensors"))
    assert not list(versions.glob("*.audit.json"))
    store.revert_staged()


def test_commit_validation_failure_deletes_child_and_revokes_its_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    versions = tmp_path / "versions"
    store = AWQNativeTensorStore(
        source,
        versions,
        quant_config=config,
        free_space_headroom_bytes=0,
    )
    captured = tmp_path / "captured-failed-child.safetensors"

    def fail_child_verification(artifact: str | Path) -> object:
        captured.write_bytes(Path(artifact).read_bytes())
        raise SafetyGateError("injected child verification failure")

    monkeypatch.setattr(store._adapter, "verify_noop_roundtrip", fail_child_verification)
    store.stage_sparse_delta(AWQ_BASE + ".weight", [9], [0.5])

    with pytest.raises(SafetyGateError, match="injected child"):
        store.commit()

    assert captured.is_file()
    assert store.current_path == source
    assert store.versions == (source.resolve(),)
    assert not list(versions.glob("*.safetensors"))
    assert not list(versions.glob("*.audit.json"))
    with pytest.raises(AWQNativeError, match="audited descendant"):
        store.codec.noop_roundtrip(captured, tmp_path / "revoked-failed-child.safetensors")


def test_audit_publication_failure_cleans_audit_artifact_and_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.safetensors"
    config = _awq_fixture(source)
    _pin_awq(monkeypatch, source)
    versions = tmp_path / "versions"
    store = AWQNativeTensorStore(
        source,
        versions,
        quant_config=config,
        free_space_headroom_bytes=0,
    )
    native_write_audit = store._write_audit_once

    def publish_then_fail(version: int, payload: Mapping[str, object]) -> Path:
        native_write_audit(version, payload)
        raise SafetyGateError("injected audit publication failure")

    monkeypatch.setattr(store, "_write_audit_once", publish_then_fail)
    store.stage_sparse_delta(AWQ_BASE + ".weight", [9], [0.5])

    with pytest.raises(SafetyGateError, match="audit publication"):
        store.commit()

    assert store.current_path == source
    assert store.versions == (source.resolve(),)
    assert not list(versions.glob("*.safetensors"))
    assert not list(versions.glob("*.audit.json"))
