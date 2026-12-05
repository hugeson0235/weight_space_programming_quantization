from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_quant.artifacts import (  # noqa: E402
    ARTIFACT_MANIFESTS,
    ArtifactFile,
    ArtifactManifest,
    ArtifactVerificationError,
    DownloadPlanItem,
    ManifestValidationError,
    build_download_plan,
    get_manifest,
    record_checksum,
    validate_registry,
    write_checksum_records,
)

EXPECTED = {
    "bf16": ("7ae557604adf67be50417f59c2c2f167def9a775", 988_097_824),
    "gguf_q2_k": (
        "9217f5db79a29953eb74d5343926648285ec7e67",
        415_182_688,
    ),
    "gguf_q3_k_m": (
        "9217f5db79a29953eb74d5343926648285ec7e67",
        432_041_824,
    ),
    "gguf_q4_k_m": (
        "9217f5db79a29953eb74d5343926648285ec7e67",
        491_400_032,
    ),
    "gguf_q5_k_m": (
        "9217f5db79a29953eb74d5343926648285ec7e67",
        522_186_592,
    ),
    "gguf_q6_k": (
        "9217f5db79a29953eb74d5343926648285ec7e67",
        650_379_104,
    ),
    "gguf_q8_0": (
        "9217f5db79a29953eb74d5343926648285ec7e67",
        675_710_816,
    ),
    "gguf_fp16": (
        "9217f5db79a29953eb74d5343926648285ec7e67",
        1_266_425_696,
    ),
    "awq": ("db09cd27ead7fee40cdee309693cf83601b9c899", 730_652_248),
    "gptq_int4": (
        "c34a4a91629f09f73a285f32dbd26106b033c654",
        459_383_592,
    ),
    "gptq_int8": (
        "c68601e5424e69cdaa6e073673e3c94db27b4397",
        639_695_016,
    ),
}


def test_required_artifacts_have_exact_revisions_and_sizes() -> None:
    for artifact_id, (revision, size) in EXPECTED.items():
        manifest = get_manifest(artifact_id)
        assert manifest.revision == revision
        assert len(manifest.files) == 1
        assert manifest.files[0].expected_size == size
        assert len(manifest.files[0].expected_sha256 or "") == 64


def test_fp16_engine_control_is_pinned_and_required_by_default(tmp_path) -> None:
    fp16 = ARTIFACT_MANIFESTS["gguf_fp16"]
    assert not fp16.optional
    assert fp16.files[0].expected_size == 1_266_425_696

    default_ids = {item.artifact_id for item in build_download_plan(tmp_path)}
    all_ids = {item.artifact_id for item in build_download_plan(tmp_path, include_optional=True)}
    assert "gguf_fp16" in default_ids
    assert "gguf_fp16" in all_ids
    explicitly_requested = build_download_plan(tmp_path, ["gguf_fp16"])
    assert explicitly_requested[0].artifact_id == "gguf_fp16"


def test_download_plan_is_collision_free_and_has_immutable_urls(tmp_path) -> None:
    plan = build_download_plan(tmp_path, ["bf16", "awq", "gptq_int4"])
    assert len({item.destination for item in plan}) == 3
    assert list(tmp_path.iterdir()) == [], "planning must not write to disk"
    for item in plan:
        assert f"/resolve/{item.revision}/" in item.url
        assert item.destination.parent.name == item.artifact_id


def test_manifest_rejects_floating_revision_and_unsafe_filename() -> None:
    with pytest.raises(ManifestValidationError, match="pinned"):
        ArtifactManifest(
            artifact_id="bad",
            repo_id="Qwen/example",
            revision="main",
            storage_format="safetensors",
            quantization="bf16",
            files=(ArtifactFile("model.safetensors", 1),),
        )
    with pytest.raises(ManifestValidationError, match="relative"):
        ArtifactFile("../model.safetensors", 1)


def test_registry_rejects_duplicate_payload() -> None:
    original = get_manifest("bf16")
    duplicate = ArtifactManifest(
        artifact_id="bf16_duplicate",
        repo_id=original.repo_id,
        revision=original.revision,
        storage_format=original.storage_format,
        quantization=original.quantization,
        files=original.files,
    )
    with pytest.raises(ManifestValidationError, match="duplicate repository payload"):
        validate_registry((original, duplicate))


def _small_plan(tmp_path, *, expected_size: int, expected_sha256: str):
    return DownloadPlanItem(
        artifact_id="fixture",
        repo_id="Qwen/fixture",
        revision="a" * 40,
        filename="weights.bin",
        destination=tmp_path / "weights.bin",
        expected_size=expected_size,
        expected_sha256=expected_sha256,
    )


def test_checksum_record_verifies_and_persists_atomically(tmp_path) -> None:
    payload = b"packed-weights\x00\x01"
    weights = tmp_path / "weights.bin"
    weights.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    item = _small_plan(tmp_path, expected_size=len(payload), expected_sha256=digest)

    record = record_checksum(item)
    assert record.sha256 == digest
    output = write_checksum_records([record], tmp_path / "checksums.json")
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 1
    assert saved["records"][0]["revision"] == "a" * 40
    assert saved["records"][0]["sha256"] == digest
    with pytest.raises(FileExistsError):
        write_checksum_records([record], output)


def test_checksum_record_rejects_size_and_digest_mismatches(tmp_path) -> None:
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"abc")
    wrong_size = _small_plan(
        tmp_path,
        expected_size=4,
        expected_sha256=hashlib.sha256(b"abc").hexdigest(),
    )
    with pytest.raises(ArtifactVerificationError, match="size mismatch"):
        record_checksum(wrong_size)

    wrong_digest = _small_plan(tmp_path, expected_size=3, expected_sha256="0" * 64)
    with pytest.raises(ArtifactVerificationError, match="SHA-256 mismatch"):
        record_checksum(wrong_digest)
