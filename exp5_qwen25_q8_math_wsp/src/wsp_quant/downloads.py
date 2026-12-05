"""Pinned Hugging Face snapshot materialization with manifest verification."""

from __future__ import annotations

import importlib.util
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

from .artifacts import (
    ARTIFACT_MANIFESTS,
    ArtifactVerificationError,
    ChecksumRecord,
    build_download_plan,
    record_checksum,
    write_checksum_records,
)


class DownloadError(RuntimeError):
    """Raised when a pinned model snapshot cannot be materialized safely."""


_AUXILIARY_PATTERNS = (
    "*.json",
    "*.txt",
    "*.model",
    "*.tiktoken",
    "tokenizer.*",
    "vocab.*",
    "merges.*",
    "README.md",
)


def required_bytes(
    artifact_ids: Sequence[str] | None = None, *, include_optional: bool = False
) -> int:
    return sum(
        item.expected_size
        for item in build_download_plan(Path("."), artifact_ids, include_optional=include_optional)
    )


def check_disk_capacity(
    destination: str | os.PathLike[str],
    artifact_ids: Sequence[str] | None = None,
    *,
    include_optional: bool = False,
    working_headroom_bytes: int = 2 * 1024**3,
) -> dict[str, int]:
    root = Path(destination).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    payload = required_bytes(artifact_ids, include_optional=include_optional)
    required = payload + working_headroom_bytes
    if free < required:
        raise DownloadError(
            f"Insufficient disk: need {required} bytes including headroom, have {free}"
        )
    return {"payload_bytes": payload, "headroom_bytes": working_headroom_bytes, "free_bytes": free}


def download_pinned_artifacts(
    destination: str | os.PathLike[str],
    artifact_ids: Sequence[str] | None = None,
    *,
    include_optional: bool = False,
    checksum_record_name: str = "checksums.json",
) -> tuple[ChecksumRecord, ...]:
    """Download exact revisions and verify weight size plus SHA-256.

    The function intentionally has no `force` option. Existing files are reused
    only after verification; mismatches fail rather than being overwritten.
    """

    if importlib.util.find_spec("huggingface_hub") is None:
        raise DownloadError("Install wsp-quant[models] to download pinned artifacts")
    from huggingface_hub import snapshot_download

    root = Path(destination).expanduser().resolve()
    check_disk_capacity(root, artifact_ids, include_optional=include_optional)
    plan = build_download_plan(root, artifact_ids, include_optional=include_optional)
    grouped: dict[str, list] = {}
    for item in plan:
        grouped.setdefault(item.artifact_id, []).append(item)

    records: list[ChecksumRecord] = []
    for artifact_id, items in grouped.items():
        manifest = ARTIFACT_MANIFESTS[artifact_id]
        local_dir = root / artifact_id
        allow_patterns = list(_AUXILIARY_PATTERNS) + [item.filename for item in items]
        try:
            snapshot_download(
                repo_id=manifest.repo_id,
                revision=manifest.revision,
                local_dir=local_dir,
                allow_patterns=allow_patterns,
            )
        except Exception as exc:
            raise DownloadError(f"Pinned download failed for {artifact_id}: {exc}") from exc
        for item in items:
            try:
                records.append(record_checksum(item))
            except ArtifactVerificationError as exc:
                raise DownloadError(str(exc)) from exc

    record_path = root / checksum_record_name
    if record_path.exists():
        raise DownloadError(f"Checksum record already exists: {record_path}")
    write_checksum_records(records, record_path)
    return tuple(records)


def verify_materialized_artifacts(
    destination: str | os.PathLike[str],
    artifact_ids: Sequence[str] | None = None,
    *,
    include_optional: bool = False,
) -> tuple[ChecksumRecord, ...]:
    plan = build_download_plan(
        Path(destination).expanduser().resolve(),
        artifact_ids,
        include_optional=include_optional,
    )
    return tuple(record_checksum(item) for item in plan)
