"""Write-once archival recovery for an incomplete editor attempt.

The recovery never treats partial editor output as a completed session.  It
validates the run-owned round-zero state, proves that no terminal/evaluation
evidence exists, and atomically moves only the session-specific partial trees
under a hash-bound abort archive.  The normal output paths are then absent so
the same preregistered session can start fresh.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import stat
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .budget import BudgetManager
from .config import canonical_sha256, file_sha256
from .experiment import RunStage, StudyRun
from .production import _assert_run_integrity
from .session import _load_checkpoint_record


class EditorAttemptArchiveError(RuntimeError):
    """Raised when a partial editor attempt cannot be archived safely."""


_SCHEMA_VERSION = 2
_METHOD = "incomplete-editor-attempt-archive/v2"
_EVENT_TYPE = "incomplete_editor_attempt_archived"
_ARCHIVE_ROOT = Path("aborted_editor_attempts")
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_.-]+")
_ATTEMPT_RE = re.compile(r"attempt-([1-9][0-9]*)")
_AUDIT_RE = re.compile(r"commit-v([0-9]{4})\.audit\.json")
_VERSION_RE = re.compile(r".+\.wsp-v([0-9]{4})\.(?:gguf|safetensors)")
_SECRET_RE = re.compile(r"(?:\bsk-(?:proj-)?[A-Za-z0-9_-]{8,}|OPENAI_API_KEY)", re.IGNORECASE)
_SOURCE_CATEGORIES = (
    "editor_checkpoints",
    "editor_checkpoint_artifacts",
    "editor_work",
)
_PHASE_STAGE = {
    "pilot": RunStage.BASELINES_COMPLETE,
    "screen": RunStage.PILOT_COMPLETE,
    "confirm": RunStage.SCREEN_COMPLETE,
}


@dataclasses.dataclass(frozen=True, slots=True)
class _FileRecord:
    source_path: str
    archive_path: str
    size: int
    sha256: str
    mode: int


@dataclasses.dataclass(frozen=True, slots=True)
class _PreparedAttempt:
    session_id: str
    phase: str
    condition: str
    replicate: int
    run_id: int
    start_round: int
    target_round: int
    continuation_session_id: str | None
    attempt_number: int
    attempt_relative: Path
    source_directories: tuple[Path, ...]
    present_source_directories: tuple[Path, ...]
    files: tuple[_FileRecord, ...]
    checkpoint_id: str
    checkpoint_sha256: str
    checkpoint_anchor: Mapping[str, Any]
    work_chain: Mapping[str, Any]
    event_head_before: str
    reason: str


@dataclasses.dataclass(frozen=True, slots=True)
class _CommitAudit:
    version: int
    path: Path
    source: Path
    destination: Path
    source_size: int
    destination_size: int
    source_sha256: str
    destination_sha256: str


def archive_incomplete_editor_attempt(
    run: StudyRun,
    session_id: str,
    *,
    reason: str,
    execute: bool = False,
) -> Mapping[str, Any]:
    """Validate and optionally archive one incomplete planned editor attempt.

    The default is a read-only dry-run.  Execution holds the run lock for the
    complete validation, move, manifest publication, and event append.
    """

    if not isinstance(run, StudyRun):
        raise TypeError("editor attempt archival requires a StudyRun")
    if not isinstance(session_id, str) or _SESSION_ID_RE.fullmatch(session_id) is None:
        raise EditorAttemptArchiveError("Session identity is unsafe")
    normalized_reason = _validated_reason(reason)

    with run._locked():
        _assert_no_active_api_reservations()
        prepared = _prepare_attempt(run, session_id, normalized_reason)
        summary = _summary(run, prepared)
        if not execute:
            return summary
        return _execute_archive(run, prepared, summary)


def validate_editor_attempt_archives(run: StudyRun) -> Mapping[str, Any]:
    """Revalidate every completed attempt archive against its chained event."""

    if not isinstance(run, StudyRun):
        raise TypeError("editor attempt archive validation requires a StudyRun")
    root = run.root / _ARCHIVE_ROOT
    if not root.exists() and not root.is_symlink():
        return {"archive_count": 0, "archived_file_count": 0}
    _require_owner_only_directory(root, "aborted editor attempt root")
    events = [event for event in _events(run) if event.get("event_type") == _EVENT_TYPE]
    event_by_manifest: dict[str, Mapping[str, Any]] = {}
    for event in events:
        payload = event.get("payload")
        if not isinstance(payload, Mapping) or not isinstance(payload.get("manifest_path"), str):
            raise EditorAttemptArchiveError("Attempt archive event is invalid")
        manifest_path = str(payload["manifest_path"])
        if manifest_path in event_by_manifest:
            raise EditorAttemptArchiveError("Attempt archive event is duplicated")
        event_by_manifest[manifest_path] = payload

    archive_count = 0
    archived_file_count = 0
    seen_manifests: set[str] = set()
    for session_root in sorted(root.iterdir()):
        if _SESSION_ID_RE.fullmatch(session_root.name) is None:
            raise EditorAttemptArchiveError("Aborted archive has an unsafe session name")
        _require_owner_only_directory(session_root, "aborted session archive")
        for attempt_root in sorted(session_root.iterdir()):
            match = _ATTEMPT_RE.fullmatch(attempt_root.name)
            if match is None:
                raise EditorAttemptArchiveError("Aborted session archive has an unknown entry")
            _require_owner_only_directory(attempt_root, "aborted editor attempt")
            attempt_number = int(match.group(1))
            attempt_relative = _run_relative(run, attempt_root)
            intent_path = attempt_root / "intent.json"
            manifest_path = attempt_root / "manifest.json"
            _require_owner_only_regular_file(intent_path, "archive intent")
            _require_owner_only_regular_file(manifest_path, "archive manifest")
            intent = _load_json_object(intent_path, "archive intent")
            manifest = _load_json_object(manifest_path, "archive manifest")
            _validate_record_id(intent, "intent_id", "archive intent")
            _validate_record_id(manifest, "manifest_id", "archive manifest")
            manifest_relative = _run_relative(run, manifest_path).as_posix()
            event = event_by_manifest.get(manifest_relative)
            if event is None:
                raise EditorAttemptArchiveError(
                    "Attempt archive manifest is not bound to the event chain"
                )
            seen_manifests.add(manifest_relative)
            if (
                manifest.get("record_type") != "editor_attempt_archive_manifest"
                or manifest.get("executed") is not True
                or manifest.get("session_id") != session_root.name
                or manifest.get("attempt_number") != attempt_number
                or manifest.get("archive_root") != attempt_relative.as_posix()
                or manifest.get("intent_path") != _run_relative(run, intent_path).as_posix()
                or manifest.get("intent_sha256") != file_sha256(intent_path)
                or event.get("manifest_sha256") != file_sha256(manifest_path)
                or event.get("session_id") != session_root.name
                or event.get("attempt_number") != attempt_number
                or event.get("intent_sha256") != file_sha256(intent_path)
                or event.get("files_sha256") != manifest.get("files_sha256")
                or event.get("final_data_opened") is not False
            ):
                raise EditorAttemptArchiveError("Attempt archive manifest/event binding is invalid")
            files = manifest.get("files")
            if not isinstance(files, list):
                raise EditorAttemptArchiveError("Attempt archive file inventory is invalid")
            if not files and manifest.get("schema_version") != 2:
                raise EditorAttemptArchiveError("Attempt archive file inventory is invalid")
            if manifest.get("files_sha256") != canonical_sha256(files):
                raise EditorAttemptArchiveError("Attempt archive inventory hash is invalid")
            expected_files = {
                _run_relative(run, intent_path).as_posix(),
                manifest_relative,
            }
            source_records: dict[str, Mapping[str, Any]] = {}
            for raw_record in files:
                if not isinstance(raw_record, Mapping) or set(raw_record) != {
                    "source_path",
                    "archive_path",
                    "size",
                    "sha256",
                    "mode",
                }:
                    raise EditorAttemptArchiveError("Attempt archive file record is invalid")
                source_relative = _validated_source_relative(
                    raw_record["source_path"], session_root.name
                )
                expected_archive = attempt_relative / source_relative
                if raw_record["archive_path"] != expected_archive.as_posix():
                    raise EditorAttemptArchiveError(
                        "Attempt archive did not preserve the source layout"
                    )
                archive_path = _safe_existing_or_future_relative_path(
                    run, raw_record["archive_path"], "archived editor file"
                )
                _require_owner_only_regular_file(archive_path, "archived editor file")
                mode = raw_record["mode"]
                if (
                    not _positive_int(raw_record["size"])
                    or not _sha256(raw_record["sha256"])
                    or not isinstance(mode, int)
                    or isinstance(mode, bool)
                    or mode & 0o077
                    or archive_path.stat().st_size != raw_record["size"]
                    or stat.S_IMODE(archive_path.stat().st_mode) != mode
                    or file_sha256(archive_path) != raw_record["sha256"]
                ):
                    raise EditorAttemptArchiveError("Archived editor file changed")
                source_key = source_relative.as_posix()
                if source_key in source_records:
                    raise EditorAttemptArchiveError(
                        "Attempt archive source inventory is duplicated"
                    )
                source_records[source_key] = raw_record
                expected_files.add(str(raw_record["archive_path"]))
            observed_files = set()
            observed_directories = set()
            for path in attempt_root.rglob("*"):
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode):
                    raise EditorAttemptArchiveError("Attempt archive contains a symlink")
                if stat.S_ISDIR(info.st_mode):
                    _require_owner_only_directory(path, "attempt archive directory")
                    observed_directories.add(_run_relative(run, path).as_posix())
                else:
                    _require_owner_only_regular_file(path, "attempt archive file")
                    observed_files.add(_run_relative(run, path).as_posix())
            if observed_files != expected_files:
                raise EditorAttemptArchiveError("Attempt archive contains unknown files")
            if manifest.get("schema_version") == 2:
                _validate_v2_archive_bindings(
                    run,
                    manifest,
                    event,
                    source_records,
                    observed_directories,
                )
            elif manifest.get("schema_version") != 1:
                raise EditorAttemptArchiveError("Attempt archive schema version is unsupported")
            archive_count += 1
            archived_file_count += len(files)

    if set(event_by_manifest) != seen_manifests:
        raise EditorAttemptArchiveError("Attempt archive event lacks its manifest")
    return {
        "archive_count": archive_count,
        "archived_file_count": archived_file_count,
    }


def _validate_v2_archive_bindings(
    run: StudyRun,
    manifest: Mapping[str, Any],
    event: Mapping[str, Any],
    source_records: Mapping[str, Mapping[str, Any]],
    observed_directories: set[str],
) -> None:
    anchor = manifest.get("checkpoint_anchor")
    work_chain = manifest.get("work_chain")
    if (
        manifest.get("method") != _METHOD
        or event.get("schema_version") != _SCHEMA_VERSION
        or event.get("method") != _METHOD
        or not isinstance(anchor, Mapping)
        or not isinstance(work_chain, Mapping)
        or manifest.get("checkpoint_anchor_sha256") != canonical_sha256(anchor)
        or event.get("checkpoint_anchor_sha256") != manifest.get("checkpoint_anchor_sha256")
        or manifest.get("work_chain_sha256") != canonical_sha256(work_chain)
        or event.get("work_chain_sha256") != manifest.get("work_chain_sha256")
    ):
        raise EditorAttemptArchiveError("Attempt archive v2 binding is invalid")
    _validate_v2_archive_layout(
        manifest,
        event,
        source_records,
        observed_directories,
    )
    if (
        anchor.get("checkpoint_id") != manifest.get("checkpoint_id")
        or anchor.get("record_sha256") != manifest.get("checkpoint_sha256")
        or anchor.get("checkpoint_id") != event.get("checkpoint_id")
        or anchor.get("record_sha256") != event.get("checkpoint_sha256")
        or anchor.get("condition") != manifest.get("condition")
        or anchor.get("replicate") != manifest.get("replicate")
        or anchor.get("run_id") != manifest.get("run_id")
        or anchor.get("round_target") != manifest.get("start_round")
        or event.get("start_round") != manifest.get("start_round")
        or event.get("continuation_session_id") != manifest.get("continuation_session_id")
    ):
        raise EditorAttemptArchiveError("Attempt archive checkpoint binding is invalid")

    artifact = anchor.get("artifact")
    if (
        not isinstance(artifact, Mapping)
        or not _sha256(anchor.get("checkpoint_id"))
        or not _sha256(anchor.get("record_sha256"))
        or not _sha256(artifact.get("current_sha256"))
        or not _positive_int(artifact.get("current_size"))
    ):
        raise EditorAttemptArchiveError("Attempt archive checkpoint anchor is invalid")
    record_path = _safe_existing_or_future_relative_path(
        run, anchor.get("record_path"), "archived checkpoint anchor"
    )
    current_path = _safe_existing_or_future_relative_path(
        run, artifact.get("current_path"), "archived checkpoint artifact anchor"
    )
    role = anchor.get("role")
    if role == "partial_session_root":
        checkpoint_record = source_records.get(str(anchor["record_path"]))
        artifact_record = source_records.get(str(artifact["current_path"]))
        if (
            checkpoint_record is None
            or checkpoint_record.get("sha256") != anchor.get("record_sha256")
            or artifact_record is None
            or artifact_record.get("sha256") != artifact.get("current_sha256")
            or artifact_record.get("size") != artifact.get("current_size")
            or manifest.get("start_round") != 0
            or manifest.get("continuation_session_id") is not None
        ):
            raise EditorAttemptArchiveError("Archived round-zero checkpoint anchor is invalid")
    elif role == "canonical_continuation_parent":
        expected_record = (
            run.root
            / "editor_checkpoints"
            / str(manifest.get("continuation_session_id"))
            / f"round-{int(manifest.get('start_round')):04d}.json"
        )
        if record_path != expected_record or str(anchor["record_path"]) in source_records:
            raise EditorAttemptArchiveError("Continuation parent checkpoint path is invalid")
        _require_owner_only_regular_file(record_path, "continuation parent checkpoint")
        _require_owner_only_regular_file(current_path, "continuation parent artifact")
        if (
            file_sha256(record_path) != anchor.get("record_sha256")
            or file_sha256(current_path) != artifact.get("current_sha256")
            or current_path.stat().st_size != artifact.get("current_size")
        ):
            raise EditorAttemptArchiveError("Continuation parent anchor changed")
        try:
            checkpoint = _load_checkpoint_record(run, record_path)
        except Exception as exc:
            raise EditorAttemptArchiveError(
                "Continuation parent checkpoint no longer validates"
            ) from exc
        current = checkpoint.get("artifact", {}).get("current")
        if (
            checkpoint.get("checkpoint_id") != anchor.get("checkpoint_id")
            or checkpoint.get("session_id") != anchor.get("session_id")
            or checkpoint.get("trajectory_id") != anchor.get("trajectory_id")
            or checkpoint.get("round_target") != anchor.get("round_target")
            or not isinstance(current, Mapping)
            or current.get("path") != artifact.get("current_path")
            or current.get("sha256") != artifact.get("current_sha256")
            or checkpoint.get("artifact", {}).get("version_number")
            != artifact.get("version_number")
        ):
            raise EditorAttemptArchiveError("Continuation parent checkpoint identity changed")
    else:
        raise EditorAttemptArchiveError("Attempt archive checkpoint role is invalid")

    if (
        work_chain.get("anchor_checkpoint_id") != anchor.get("checkpoint_id")
        or work_chain.get("anchor_checkpoint_sha256") != anchor.get("record_sha256")
        or work_chain.get("anchor_artifact_version") != artifact.get("version_number")
        or work_chain.get("anchor_artifact_sha256") != artifact.get("current_sha256")
        or work_chain.get("anchor_artifact_size") != artifact.get("current_size")
    ):
        raise EditorAttemptArchiveError("Archived partial work anchor is invalid")
    versions = work_chain.get("commit_versions")
    audits = work_chain.get("commit_audits")
    survivors = work_chain.get("surviving_versions")
    anchor_version = artifact.get("version_number")
    if (
        not isinstance(anchor_version, int)
        or isinstance(anchor_version, bool)
        or not isinstance(versions, list)
        or any(not isinstance(item, int) or isinstance(item, bool) for item in versions)
        or versions != (list(range(anchor_version + 1, max(versions) + 1)) if versions else [])
        or not isinstance(audits, list)
        or len(audits) != len(versions)
        or not isinstance(survivors, list)
        or any(item not in versions for item in survivors)
    ):
        raise EditorAttemptArchiveError("Archived partial work sequence is invalid")
    if not source_records and (
        role != "canonical_continuation_parent"
        or not isinstance(manifest.get("start_round"), int)
        or isinstance(manifest.get("start_round"), bool)
        or manifest["start_round"] <= 0
        or versions != []
        or audits != []
        or survivors != []
    ):
        raise EditorAttemptArchiveError(
            "Empty archive inventory is not a pristine continuation attempt"
        )
    audit_by_version: dict[int, Mapping[str, Any]] = {}
    for audit in audits:
        if not isinstance(audit, Mapping) or audit.get("version") not in versions:
            raise EditorAttemptArchiveError("Archived commit audit binding is invalid")
        version = int(audit["version"])
        if version in audit_by_version:
            raise EditorAttemptArchiveError("Archived commit audit is duplicated")
        record = source_records.get(str(audit.get("audit_path")))
        if record is None or record.get("sha256") != audit.get("audit_sha256"):
            raise EditorAttemptArchiveError("Archived commit audit hash is invalid")
        audit_by_version[version] = audit
    if sorted(audit_by_version) != versions:
        raise EditorAttemptArchiveError("Archived commit audit sequence is invalid")
    for version in survivors:
        audit = audit_by_version[version]
        record = source_records.get(str(audit.get("destination_path")))
        if (
            record is None
            or record.get("sha256") != audit.get("destination_sha256")
            or record.get("size") != audit.get("destination_size")
        ):
            raise EditorAttemptArchiveError(
                "Archived surviving derived artifact binding is invalid"
            )


def _validate_v2_archive_layout(
    manifest: Mapping[str, Any],
    event: Mapping[str, Any],
    source_records: Mapping[str, Mapping[str, Any]],
    observed_directories: set[str],
) -> None:
    session_id = manifest.get("session_id")
    archive_root = manifest.get("archive_root")
    if (
        not isinstance(session_id, str)
        or _SESSION_ID_RE.fullmatch(session_id) is None
        or not isinstance(archive_root, str)
    ):
        raise EditorAttemptArchiveError("Attempt archive directory layout is invalid")
    standard_paths = [f"{category}/{session_id}" for category in _SOURCE_CATEGORIES]
    cleared = manifest.get("standard_paths_cleared_on_execute")
    present = manifest.get("source_directories_present")
    absent = manifest.get("source_directories_absent")
    if (
        cleared != standard_paths
        or not isinstance(present, list)
        or not isinstance(absent, list)
        or any(not isinstance(item, str) for item in present + absent)
        or len(set(present)) != len(present)
        or len(set(absent)) != len(absent)
        or present != [item for item in standard_paths if item in set(present)]
        or absent != [item for item in standard_paths if item not in set(present)]
        or event.get("standard_paths_cleared") != cleared
        or event.get("source_directories_present") != present
        or event.get("source_directories_absent") != absent
        or event.get("archived_file_count") != len(source_records)
        or (not source_records and present != [standard_paths[2]])
    ):
        raise EditorAttemptArchiveError("Attempt archive directory binding is invalid")

    expected_directories = _expected_archive_directories(
        Path(archive_root),
        tuple(Path(item) for item in present),
    )
    if observed_directories != expected_directories:
        raise EditorAttemptArchiveError("Attempt archive directory layout changed")


def _prepare_attempt(
    run: StudyRun,
    session_id: str,
    reason: str,
) -> _PreparedAttempt:
    try:
        _assert_run_integrity(run)
    except Exception as exc:
        raise EditorAttemptArchiveError("Run integrity validation failed") from exc
    if run.state.get("final_opened") is not False:
        raise EditorAttemptArchiveError("Final data must remain sealed")

    plan = _planned_session(run, session_id)
    expected_stage = _PHASE_STAGE.get(str(plan.phase))
    if expected_stage is None or run.stage is not expected_stage:
        raise EditorAttemptArchiveError(
            "Run stage is not the fresh-execution stage for this planned session"
        )
    start_round = int(getattr(plan, "start_round", 0))
    target_round = int(plan.rounds)
    continuation_session_id = getattr(plan, "continuation_session_id", None)
    if start_round < 0 or target_round <= start_round:
        raise EditorAttemptArchiveError("Planned session round horizon is invalid")
    if start_round == 0:
        if 0 not in tuple(plan.required_measurement_rounds):
            raise EditorAttemptArchiveError("Planned session lacks a round-zero checkpoint")
        if continuation_session_id is not None:
            raise EditorAttemptArchiveError("Fresh session unexpectedly names a continuation")
    elif (
        not isinstance(continuation_session_id, str)
        or _SESSION_ID_RE.fullmatch(continuation_session_id) is None
    ):
        raise EditorAttemptArchiveError("Continuation session has no safe parent identity")

    attempt_number = _next_attempt_number(run, session_id)
    attempt_relative = _ARCHIVE_ROOT / session_id / f"attempt-{attempt_number}"
    attempt_path = _safe_future_path(run, attempt_relative)
    if attempt_path.exists() or attempt_path.is_symlink():
        raise EditorAttemptArchiveError("Abort archive attempt already exists")

    _assert_terminal_outputs_absent(run, session_id, target_round)

    checkpoint_directory = run.root / "editor_checkpoints" / session_id
    artifact_directory = run.root / "editor_checkpoint_artifacts" / session_id
    work_directory = run.root / "editor_work" / session_id
    source_directories = (
        checkpoint_directory,
        artifact_directory,
        work_directory,
    )
    present_source_directories: list[Path] = []
    if start_round == 0:
        for category, directory in zip(_SOURCE_CATEGORIES, source_directories, strict=True):
            _assert_run_path_confined(run, directory, f"partial {category} directory")
            _require_owner_only_directory(directory, f"partial {category} directory")
            present_source_directories.append(directory)

        checkpoint_path = checkpoint_directory / "round-0000.json"
        _require_exact_flat_files(checkpoint_directory, {checkpoint_path.name})
        try:
            checkpoint = _load_checkpoint_record(run, checkpoint_path)
        except Exception as exc:
            raise EditorAttemptArchiveError("Round-zero checkpoint validation failed") from exc
        _validate_round_zero_checkpoint(checkpoint, plan)

        expected_artifacts = _checkpoint_artifact_paths(
            run,
            artifact_directory,
            checkpoint.get("artifact"),
        )
        _require_exact_flat_files(
            artifact_directory,
            {path.name for path in expected_artifacts},
        )
        binding = checkpoint.get("evaluation_binding")
        assert isinstance(binding, Mapping)
        evaluation_path = _safe_existing_or_future_relative_path(
            run,
            binding.get("record_path"),
            "round-zero checkpoint evaluation",
        )
        if evaluation_path.exists() or evaluation_path.is_symlink():
            raise EditorAttemptArchiveError("Round-zero checkpoint was already evaluated")
        checkpoint_role = "partial_session_root"
    else:
        for category, directory in zip(_SOURCE_CATEGORIES[:2], source_directories[:2], strict=True):
            _assert_run_path_confined(
                run,
                directory,
                f"partial {category} directory",
                allow_missing=True,
            )
            if directory.exists():
                _require_owner_only_directory(directory, f"partial {category} directory")
                _require_exact_flat_files(directory, set())
                present_source_directories.append(directory)
        _assert_run_path_confined(run, work_directory, "partial editor_work directory")
        _require_owner_only_directory(work_directory, "partial editor_work directory")
        present_source_directories.append(work_directory)

        checkpoint_path = (
            run.root
            / "editor_checkpoints"
            / continuation_session_id
            / f"round-{start_round:04d}.json"
        )
        _assert_run_path_confined(run, checkpoint_path, "continuation parent checkpoint")
        try:
            checkpoint = _load_checkpoint_record(run, checkpoint_path)
        except Exception as exc:
            raise EditorAttemptArchiveError(
                "Continuation parent checkpoint validation failed"
            ) from exc
        _validate_continuation_parent(checkpoint, plan)
        checkpoint_role = "canonical_continuation_parent"

    checkpoint_anchor = _checkpoint_anchor(
        run,
        checkpoint_path,
        checkpoint,
        role=checkpoint_role,
    )
    work_chain = _validate_work_directory(
        run,
        work_directory,
        checkpoint_anchor=checkpoint_anchor,
    )
    _assert_no_session_evaluation(run, session_id)

    files = _collect_files(run, present_source_directories, attempt_relative)
    empty_continuation = (
        checkpoint_role == "canonical_continuation_parent"
        and work_chain.get("commit_versions") == []
        and work_chain.get("commit_audits") == []
        and work_chain.get("surviving_versions") == []
        and tuple(present_source_directories) == (work_directory,)
    )
    if not files and not empty_continuation:
        raise EditorAttemptArchiveError("Incomplete attempt contains no partial files")
    return _PreparedAttempt(
        session_id=session_id,
        phase=str(plan.phase),
        condition=str(plan.condition),
        replicate=int(plan.replicate),
        run_id=int(plan.run_id),
        start_round=start_round,
        target_round=target_round,
        continuation_session_id=continuation_session_id,
        attempt_number=attempt_number,
        attempt_relative=attempt_relative,
        source_directories=source_directories,
        present_source_directories=tuple(present_source_directories),
        files=files,
        checkpoint_id=str(checkpoint["checkpoint_id"]),
        checkpoint_sha256=file_sha256(checkpoint_path),
        checkpoint_anchor=checkpoint_anchor,
        work_chain=work_chain,
        event_head_before=_event_head(run),
        reason=reason,
    )


def _planned_session(run: StudyRun, session_id: str) -> Any:
    phase = session_id.split("-", 1)[0]
    if phase not in _PHASE_STAGE:
        raise EditorAttemptArchiveError("Session does not name a supported study phase")
    matches = [plan for plan in run.session_plan(phase) if plan.session_id == session_id]
    if len(matches) != 1:
        raise EditorAttemptArchiveError(
            "Session must identify exactly one preregistered editor plan"
        )
    return matches[0]


def _validate_round_zero_checkpoint(checkpoint: Mapping[str, Any], plan: Any) -> None:
    if (
        checkpoint.get("session_id") != plan.session_id
        or checkpoint.get("phase") != plan.phase
        or checkpoint.get("condition") != plan.condition
        or checkpoint.get("replicate") != plan.replicate
        or checkpoint.get("run_id") != plan.run_id
        or checkpoint.get("round_start") != 0
        or checkpoint.get("round_target") != 0
        or checkpoint.get("incremental_rounds") != 0
        or checkpoint.get("parent") is not None
        or checkpoint.get("response_id") is not None
        or checkpoint.get("resumable_editor") is not False
    ):
        raise EditorAttemptArchiveError(
            "Partial checkpoint is not the untouched root of the planned session"
        )
    api = checkpoint.get("api")
    if not isinstance(api, Mapping) or api.get("continuation") is not None:
        raise EditorAttemptArchiveError("Round-zero API state is invalid")
    cumulative = api.get("cumulative")
    segment = api.get("segment")
    if (
        not isinstance(cumulative, Mapping)
        or not isinstance(segment, Mapping)
        or cumulative.get("requests") != 0
        or cumulative.get("tool_rounds") != 0
        or cumulative.get("cost_usd") != "0"
        or segment.get("requests") != 0
        or segment.get("tool_rounds") != 0
        or segment.get("cost_usd") != "0"
        or segment.get("transcript") != []
    ):
        raise EditorAttemptArchiveError("Round-zero API counters are not empty")
    audit = checkpoint.get("tool_audit")
    if not isinstance(audit, Mapping) or any(
        audit.get(key) != 0
        for key in (
            "analysis_calls",
            "commits",
            "probe_rounds",
            "probe_sequences",
            "unique_logical_weights",
        )
    ):
        raise EditorAttemptArchiveError("Round-zero tool state is not empty")
    artifact = checkpoint.get("artifact")
    if (
        not isinstance(artifact, Mapping)
        or artifact.get("version_number") not in (None, 0)
        or artifact.get("undo") is not None
    ):
        raise EditorAttemptArchiveError("Round-zero artifact state is not pristine")


def _validate_continuation_parent(checkpoint: Mapping[str, Any], plan: Any) -> None:
    continuation_session_id = getattr(plan, "continuation_session_id", None)
    start_round = int(getattr(plan, "start_round", 0))
    trajectory_id = str(
        getattr(
            plan,
            "trajectory_id",
            f"{plan.condition}-r{plan.replicate}-{plan.run_id}",
        )
    )
    parent_phase = (
        continuation_session_id.split("-", 1)[0]
        if isinstance(continuation_session_id, str)
        else None
    )
    if (
        checkpoint.get("session_id") != continuation_session_id
        or checkpoint.get("phase") != parent_phase
        or checkpoint.get("trajectory_id") != trajectory_id
        or checkpoint.get("condition") != plan.condition
        or checkpoint.get("replicate") != plan.replicate
        or checkpoint.get("run_id") != plan.run_id
        or checkpoint.get("round_target") != start_round
        or checkpoint.get("resumable_editor") is not True
        or not isinstance(checkpoint.get("response_id"), str)
        or not checkpoint.get("response_id")
    ):
        raise EditorAttemptArchiveError("Canonical parent does not match the planned continuation")


def _checkpoint_anchor(
    run: StudyRun,
    checkpoint_path: Path,
    checkpoint: Mapping[str, Any],
    *,
    role: str,
) -> Mapping[str, Any]:
    if role not in {"partial_session_root", "canonical_continuation_parent"}:
        raise EditorAttemptArchiveError("Checkpoint anchor role is invalid")
    _require_owner_only_regular_file(checkpoint_path, "checkpoint anchor record")
    checkpoint_id = checkpoint.get("checkpoint_id")
    if not _sha256(checkpoint_id):
        raise EditorAttemptArchiveError("Checkpoint anchor identity is invalid")
    artifact = checkpoint.get("artifact")
    if not isinstance(artifact, Mapping):
        raise EditorAttemptArchiveError("Checkpoint anchor artifact is invalid")
    current = artifact.get("current")
    if not isinstance(current, Mapping):
        raise EditorAttemptArchiveError("Checkpoint anchor current artifact is invalid")
    current_path = _safe_existing_or_future_relative_path(
        run,
        current.get("path"),
        "checkpoint anchor artifact",
    )
    _require_owner_only_regular_file(current_path, "checkpoint anchor artifact")
    current_sha256 = current.get("sha256")
    if not _sha256(current_sha256) or file_sha256(current_path) != current_sha256:
        raise EditorAttemptArchiveError("Checkpoint anchor artifact hash mismatch")
    kind = artifact.get("kind")
    version_number = artifact.get("version_number")
    store_token = artifact.get("store_token")
    source_sha256 = artifact.get("source_sha256")
    if kind == "reloadable_packed":
        if (
            not isinstance(version_number, int)
            or isinstance(version_number, bool)
            or version_number < 0
            or store_token != current_sha256
            or not _sha256(source_sha256)
        ):
            raise EditorAttemptArchiveError("Packed checkpoint anchor is invalid")
    elif kind == "reloadable_bf16":
        if (
            version_number not in (None, 0)
            or not _sha256(store_token)
            or not _sha256(source_sha256)
        ):
            raise EditorAttemptArchiveError("BF16 checkpoint anchor is invalid")
    else:
        raise EditorAttemptArchiveError("Checkpoint anchor artifact kind is invalid")
    return {
        "schema_version": 1,
        "role": role,
        "session_id": checkpoint.get("session_id"),
        "trajectory_id": checkpoint.get("trajectory_id"),
        "phase": checkpoint.get("phase"),
        "condition": checkpoint.get("condition"),
        "replicate": checkpoint.get("replicate"),
        "run_id": checkpoint.get("run_id"),
        "round_target": checkpoint.get("round_target"),
        "record_path": _run_relative(run, checkpoint_path).as_posix(),
        "checkpoint_id": checkpoint_id,
        "record_sha256": file_sha256(checkpoint_path),
        "artifact": {
            "kind": kind,
            "version_number": version_number,
            "store_token": store_token,
            "source_sha256": source_sha256,
            "current_path": _run_relative(run, current_path).as_posix(),
            "current_sha256": current_sha256,
            "current_size": current_path.stat().st_size,
        },
    }


def _checkpoint_artifact_paths(
    run: StudyRun,
    artifact_directory: Path,
    artifact: Any,
) -> tuple[Path, ...]:
    if not isinstance(artifact, Mapping):
        raise EditorAttemptArchiveError("Checkpoint artifact evidence is invalid")
    raw_paths: list[Any] = []
    current = artifact.get("current")
    if not isinstance(current, Mapping):
        raise EditorAttemptArchiveError("Checkpoint current artifact is invalid")
    raw_paths.append(current.get("path"))
    undo = artifact.get("undo")
    if undo is not None:
        if not isinstance(undo, Mapping) or not isinstance(undo.get("previous"), Mapping):
            raise EditorAttemptArchiveError("Checkpoint undo artifact is invalid")
        raw_paths.append(undo["previous"].get("path"))

    paths = []
    for raw in raw_paths:
        path = _safe_existing_or_future_relative_path(run, raw, "checkpoint artifact")
        _require_owner_only_regular_file(path, "checkpoint artifact")
        if path.parent != artifact_directory:
            raise EditorAttemptArchiveError(
                "Checkpoint artifact is outside its session-specific directory"
            )
        paths.append(path)
    if len(paths) != len(set(paths)):
        raise EditorAttemptArchiveError("Checkpoint artifact paths are duplicated")
    return tuple(paths)


def _assert_terminal_outputs_absent(
    run: StudyRun,
    session_id: str,
    target_round: int,
) -> None:
    exact = (
        run.root / "editor_sessions" / f"{session_id}.json",
        run.root / "editor_checkpoints" / session_id / f"round-{target_round:04d}.json",
    )
    for path in exact:
        if path.exists() or path.is_symlink():
            raise EditorAttemptArchiveError(
                "Terminal session or terminal checkpoint already exists"
            )

    artifact_root = run.root / "editor_artifacts"
    if artifact_root.exists() or artifact_root.is_symlink():
        _require_owner_only_directory(artifact_root, "editor artifact directory")
        if any(
            entry.name == session_id or entry.name.startswith(f"{session_id}.")
            for entry in artifact_root.iterdir()
        ):
            raise EditorAttemptArchiveError("Final editor artifact already exists")

    checkpoint_artifact_root = run.root / "editor_checkpoint_artifacts" / session_id
    if checkpoint_artifact_root.exists() and any(
        entry.name.startswith(f"round-{target_round:04d}.")
        for entry in checkpoint_artifact_root.iterdir()
    ):
        raise EditorAttemptArchiveError("Terminal checkpoint artifact already exists")


def _assert_no_session_evaluation(run: StudyRun, session_id: str) -> None:
    for directory_name in ("checkpoint_evaluations", "screen_evaluations"):
        directory = run.root / directory_name
        if not directory.exists() and not directory.is_symlink():
            continue
        _require_owner_only_directory(directory, f"{directory_name} directory")
        for path in directory.rglob("*"):
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise EditorAttemptArchiveError("Evaluation evidence may not contain symlinks")
            if stat.S_ISDIR(info.st_mode):
                _require_owner_only_directory(path, "evaluation evidence directory")
                continue
            _require_owner_only_regular_file(path, "evaluation evidence")
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise EditorAttemptArchiveError("Evaluation evidence is invalid") from exc
            if _contains_string(payload, session_id):
                raise EditorAttemptArchiveError(
                    "Evaluation evidence already exists for the incomplete session"
                )


def _contains_string(value: Any, target: str) -> bool:
    if value == target:
        return True
    if isinstance(value, Mapping):
        return any(_contains_string(item, target) for item in value.values())
    if isinstance(value, list):
        return any(_contains_string(item, target) for item in value)
    return False


def _validate_work_directory(
    run: StudyRun,
    directory: Path,
    *,
    checkpoint_anchor: Mapping[str, Any],
) -> Mapping[str, Any]:
    files = _flat_files(directory)
    anchor_artifact = checkpoint_anchor.get("artifact")
    if not isinstance(anchor_artifact, Mapping):
        raise EditorAttemptArchiveError("Work chain checkpoint anchor is invalid")
    anchor_version = anchor_artifact.get("version_number")
    anchor_sha256 = anchor_artifact.get("current_sha256")
    anchor_size = anchor_artifact.get("current_size")
    if (
        not isinstance(anchor_version, int)
        or isinstance(anchor_version, bool)
        or anchor_version < 0
        or not _sha256(anchor_sha256)
        or not _positive_int(anchor_size)
    ):
        if files:
            raise EditorAttemptArchiveError(
                "Versioned partial work requires a packed checkpoint anchor"
            )
        return {
            "schema_version": 1,
            "anchor_checkpoint_id": checkpoint_anchor.get("checkpoint_id"),
            "anchor_checkpoint_sha256": checkpoint_anchor.get("record_sha256"),
            "anchor_artifact_version": anchor_version,
            "anchor_artifact_sha256": anchor_sha256,
            "anchor_artifact_size": anchor_size,
            "commit_versions": [],
            "commit_audits": [],
            "surviving_versions": [],
        }
    audits: dict[int, Path] = {}
    derived: dict[int, Path] = {}
    for path in files:
        audit_match = _AUDIT_RE.fullmatch(path.name)
        version_match = _VERSION_RE.fullmatch(path.name)
        if audit_match is not None:
            version = int(audit_match.group(1))
            if version < 1 or version in audits:
                raise EditorAttemptArchiveError("Commit audit sequence is invalid")
            audits[version] = path
        elif version_match is not None:
            version = int(version_match.group(1))
            if version < 1 or version in derived:
                raise EditorAttemptArchiveError("Derived model sequence is invalid")
            derived[version] = path
        else:
            raise EditorAttemptArchiveError(
                f"Unexpected file in partial editor work directory: {path.name}"
            )
    if audits and sorted(audits) != list(range(anchor_version + 1, max(audits) + 1)):
        raise EditorAttemptArchiveError("Commit audit sequence contains a gap")
    parsed = {
        version: _validate_commit_audit(run, directory, path, version)
        for version, path in sorted(audits.items())
    }

    for version, path in derived.items():
        audit = parsed.get(version)
        if audit is None or path != audit.destination:
            raise EditorAttemptArchiveError(
                "A surviving derived model artifact is not bound to a commit audit"
            )
        if (
            path.stat().st_size != audit.destination_size
            or file_sha256(path) != audit.destination_sha256
        ):
            raise EditorAttemptArchiveError(
                "A surviving derived model artifact differs from its commit audit"
            )

    for version, audit in parsed.items():
        source_match = _VERSION_RE.fullmatch(audit.source.name)
        if audit.source.parent == directory:
            if source_match is None:
                raise EditorAttemptArchiveError(
                    "Commit audit work source is not a versioned model artifact"
                )
            source_version = int(source_match.group(1))
            source_audit = parsed.get(source_version)
            if (
                source_version >= version
                or source_audit is None
                or audit.source != source_audit.destination
                or audit.source_size != source_audit.destination_size
                or audit.source_sha256 != source_audit.destination_sha256
            ):
                raise EditorAttemptArchiveError(
                    "Commit audit source is not bound to a prior destination"
                )
        elif source_match is not None:
            raise EditorAttemptArchiveError(
                "Commit audit versioned source is outside its session work directory"
            )
        elif audit.source_size != anchor_size or audit.source_sha256 != anchor_sha256:
            raise EditorAttemptArchiveError(
                "Commit audit source is not anchored to the parent artifact"
            )

        _require_owner_only_regular_file(audit.source, "commit audit source artifact")
        if (
            audit.source.stat().st_size != audit.source_size
            or file_sha256(audit.source) != audit.source_sha256
        ):
            raise EditorAttemptArchiveError("Commit audit source artifact changed")

        if audit.destination.exists() or audit.destination.is_symlink():
            survivor = derived.get(version)
            if survivor != audit.destination:
                raise EditorAttemptArchiveError(
                    "Commit audit destination is not an inventoried derived artifact"
                )
            if (
                audit.destination.stat().st_size != audit.destination_size
                or file_sha256(audit.destination) != audit.destination_sha256
            ):
                raise EditorAttemptArchiveError("Commit audit destination artifact changed")

    return {
        "schema_version": 1,
        "anchor_checkpoint_id": checkpoint_anchor.get("checkpoint_id"),
        "anchor_checkpoint_sha256": checkpoint_anchor.get("record_sha256"),
        "anchor_artifact_version": anchor_version,
        "anchor_artifact_sha256": anchor_sha256,
        "anchor_artifact_size": anchor_size,
        "commit_versions": sorted(parsed),
        "commit_audits": [
            {
                "version": version,
                "audit_path": _run_relative(run, audit.path).as_posix(),
                "audit_sha256": file_sha256(audit.path),
                "source_path": _run_relative(run, audit.source).as_posix(),
                "source_size": audit.source_size,
                "source_sha256": audit.source_sha256,
                "destination_path": _run_relative(run, audit.destination).as_posix(),
                "destination_size": audit.destination_size,
                "destination_sha256": audit.destination_sha256,
            }
            for version, audit in sorted(parsed.items())
        ],
        "surviving_versions": sorted(derived),
    }


def _validate_commit_audit(
    run: StudyRun,
    work_directory: Path,
    path: Path,
    version: int,
) -> _CommitAudit:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EditorAttemptArchiveError("Commit audit is invalid JSON") from exc
    if not isinstance(payload, Mapping):
        raise EditorAttemptArchiveError("Commit audit is not an object")
    audit = payload.get("patch_audit") if payload.get("schema_version") == 1 else payload
    if not isinstance(audit, Mapping):
        raise EditorAttemptArchiveError("Commit patch audit is invalid")
    source = _safe_historical_absolute_path(run, audit.get("source_path"), "audit source")
    destination = _safe_historical_absolute_path(
        run, audit.get("destination_path"), "audit destination"
    )
    destination_match = _VERSION_RE.fullmatch(destination.name)
    patches = audit.get("patches")
    if (
        destination.parent != work_directory
        or destination_match is None
        or int(destination_match.group(1)) != version
        or not _sha256(audit.get("source_sha256"))
        or not _sha256(audit.get("destination_sha256"))
        or not _positive_int(audit.get("source_size"))
        or audit.get("destination_size") != audit.get("source_size")
        or audit.get("same_size") is not True
        or audit.get("unchanged_outside_ranges") is not True
        or not isinstance(patches, list)
        or not patches
        or not isinstance(audit.get("metadata"), Mapping)
        or not isinstance(audit.get("committed_at"), str)
        or not audit.get("committed_at")
    ):
        raise EditorAttemptArchiveError("Commit audit binding is invalid")
    changed_total = 0
    previous_end = 0
    for patch in patches:
        if not isinstance(patch, Mapping):
            raise EditorAttemptArchiveError("Commit audit patch is invalid")
        offset = patch.get("offset")
        end = patch.get("end")
        length = patch.get("length")
        changed = patch.get("changed_bytes")
        if (
            not isinstance(offset, int)
            or isinstance(offset, bool)
            or offset < previous_end
            or not _positive_int(length)
            or end != offset + length
            or end > audit["source_size"]
            or not isinstance(changed, int)
            or isinstance(changed, bool)
            or not 0 <= changed <= length
            or not _sha256(patch.get("before_sha256"))
            or not _sha256(patch.get("after_sha256"))
            or not isinstance(patch.get("label"), str)
        ):
            raise EditorAttemptArchiveError("Commit audit patch bounds are invalid")
        changed_total += changed
        previous_end = end
    if audit.get("changed_bytes") != changed_total:
        raise EditorAttemptArchiveError("Commit audit changed-byte count is invalid")
    return _CommitAudit(
        version=version,
        path=path,
        source=source,
        destination=destination,
        source_size=int(audit["source_size"]),
        destination_size=int(audit["destination_size"]),
        source_sha256=str(audit["source_sha256"]),
        destination_sha256=str(audit["destination_sha256"]),
    )


def _collect_files(
    run: StudyRun,
    source_directories: Sequence[Path],
    attempt_relative: Path,
) -> tuple[_FileRecord, ...]:
    records: list[_FileRecord] = []
    seen: set[Path] = set()
    for directory in source_directories:
        for path in sorted(directory.rglob("*")):
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise EditorAttemptArchiveError("Partial editor trees may not contain symlinks")
            if stat.S_ISDIR(info.st_mode):
                _require_owner_only_directory(path, "partial editor subdirectory")
                continue
            _require_owner_only_regular_file(path, "partial editor file")
            relative = _run_relative(run, path)
            if relative in seen:
                raise EditorAttemptArchiveError("Partial editor path is duplicated")
            seen.add(relative)
            raw, info = _read_stable_file(path)
            archive_relative = attempt_relative / relative
            _safe_future_path(run, archive_relative)
            records.append(
                _FileRecord(
                    source_path=relative.as_posix(),
                    archive_path=archive_relative.as_posix(),
                    size=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    mode=stat.S_IMODE(info.st_mode),
                )
            )
    return tuple(sorted(records, key=lambda item: item.source_path))


def _summary(run: StudyRun, prepared: _PreparedAttempt) -> Mapping[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "method": _METHOD,
        "eligible": True,
        "executed": False,
        "study_id": run.config.study_id,
        "config_fingerprint": run.config.fingerprint,
        "session_id": prepared.session_id,
        "phase": prepared.phase,
        "condition": prepared.condition,
        "replicate": prepared.replicate,
        "run_id": prepared.run_id,
        "start_round": prepared.start_round,
        "target_round": prepared.target_round,
        "continuation_session_id": prepared.continuation_session_id,
        "attempt_number": prepared.attempt_number,
        "archive_root": prepared.attempt_relative.as_posix(),
        "reason": prepared.reason,
        "checkpoint_id": prepared.checkpoint_id,
        "checkpoint_sha256": prepared.checkpoint_sha256,
        "checkpoint_anchor": prepared.checkpoint_anchor,
        "checkpoint_anchor_sha256": canonical_sha256(prepared.checkpoint_anchor),
        "work_chain": prepared.work_chain,
        "work_chain_sha256": canonical_sha256(prepared.work_chain),
        "event_head_before": prepared.event_head_before,
        "files": [dataclasses.asdict(item) for item in prepared.files],
        "files_sha256": canonical_sha256([dataclasses.asdict(item) for item in prepared.files]),
        "standard_paths_cleared_on_execute": [
            _run_relative(run, path).as_posix() for path in prepared.source_directories
        ],
        "source_directories_present": [
            _run_relative(run, path).as_posix() for path in prepared.present_source_directories
        ],
        "source_directories_absent": [
            _run_relative(run, path).as_posix()
            for path in prepared.source_directories
            if path not in prepared.present_source_directories
        ],
        "archive_operation_editor_api_calls": 0,
        "archive_operation_inference_requests": 0,
        "final_data_opened": False,
    }


def _execute_archive(
    run: StudyRun,
    prepared: _PreparedAttempt,
    summary: Mapping[str, Any],
) -> Mapping[str, Any]:
    attempt_path = _safe_future_path(run, prepared.attempt_relative)
    created_directories: list[Path] = []
    moved: list[tuple[Path, Path]] = []
    intent_path = attempt_path / "intent.json"
    manifest_path = attempt_path / "manifest.json"
    intent_written = False
    manifest_written = False
    event_appended = False
    event_before = _stable_event_identity(run)
    try:
        _ensure_owner_directory(run.root / _ARCHIVE_ROOT, created_directories)
        _ensure_owner_directory(
            run.root / _ARCHIVE_ROOT / prepared.session_id,
            created_directories,
        )
        _ensure_owner_directory(attempt_path, created_directories)

        intent_body = {
            **summary,
            "record_type": "editor_attempt_archive_intent",
        }
        intent_body["intent_id"] = canonical_sha256(intent_body)
        _write_owner_only_json_once(intent_path, intent_body)
        intent_written = True
        intent_sha256 = file_sha256(intent_path)

        for source in prepared.present_source_directories:
            relative = _run_relative(run, source)
            destination = _safe_future_path(run, prepared.attempt_relative / relative)
            _ensure_owner_directory(destination.parent, created_directories)
            if destination.exists() or destination.is_symlink():
                raise EditorAttemptArchiveError(
                    f"Refusing to overwrite archive destination: {destination}"
                )
            _require_owner_only_directory(source, "partial editor source directory")
            os.rename(source, destination)
            moved.append((source, destination))
            _fsync_directory(source.parent)
            _fsync_directory(destination.parent)

        _validate_published_archive(run, prepared)
        manifest_body = dict(summary)
        manifest_body["executed"] = True
        manifest_body["record_type"] = "editor_attempt_archive_manifest"
        manifest_body["intent_path"] = _run_relative(run, intent_path).as_posix()
        manifest_body["intent_sha256"] = intent_sha256
        manifest_body["manifest_id"] = canonical_sha256(manifest_body)
        _write_owner_only_json_once(manifest_path, manifest_body)
        manifest_written = True
        manifest_sha256 = file_sha256(manifest_path)

        event_payload = {
            "schema_version": _SCHEMA_VERSION,
            "method": _METHOD,
            "study_id": run.config.study_id,
            "config_fingerprint": run.config.fingerprint,
            "session_id": prepared.session_id,
            "phase": prepared.phase,
            "condition": prepared.condition,
            "replicate": prepared.replicate,
            "run_id": prepared.run_id,
            "start_round": prepared.start_round,
            "target_round": prepared.target_round,
            "continuation_session_id": prepared.continuation_session_id,
            "attempt_number": prepared.attempt_number,
            "reason": prepared.reason,
            "checkpoint_id": prepared.checkpoint_id,
            "checkpoint_sha256": prepared.checkpoint_sha256,
            "checkpoint_anchor_sha256": summary["checkpoint_anchor_sha256"],
            "work_chain_sha256": summary["work_chain_sha256"],
            "source_event_head_sha256": prepared.event_head_before,
            "manifest_path": _run_relative(run, manifest_path).as_posix(),
            "manifest_sha256": manifest_sha256,
            "intent_path": _run_relative(run, intent_path).as_posix(),
            "intent_sha256": intent_sha256,
            "files_sha256": summary["files_sha256"],
            "archived_file_count": len(prepared.files),
            "standard_paths_cleared": summary["standard_paths_cleared_on_execute"],
            "source_directories_present": summary["source_directories_present"],
            "source_directories_absent": summary["source_directories_absent"],
            "archive_operation_editor_api_calls": 0,
            "archive_operation_inference_requests": 0,
            "final_data_opened": False,
        }
        try:
            event_sha256 = run._append_event(_EVENT_TYPE, event_payload)
        except Exception:
            event_appended = _stable_event_identity(run) != event_before
            raise
        event_appended = True
        run.verify_event_chain()
        _validate_published_archive(run, prepared)
        validate_editor_attempt_archives(run)
    except Exception:
        if not event_appended:
            _rollback_archive(
                moved,
                manifest_path if manifest_written else None,
                intent_path if intent_written else None,
                created_directories,
            )
        raise

    return {
        **summary,
        "executed": True,
        "manifest_path": _run_relative(run, manifest_path).as_posix(),
        "manifest_sha256": manifest_sha256,
        "intent_path": _run_relative(run, intent_path).as_posix(),
        "intent_sha256": intent_sha256,
        "event_sha256": event_sha256,
    }


def _validate_published_archive(run: StudyRun, prepared: _PreparedAttempt) -> None:
    for source in prepared.source_directories:
        if source.exists() or source.is_symlink():
            raise EditorAttemptArchiveError("Standard editor output path remains after archival")
    expected_paths = {record.archive_path for record in prepared.files}
    observed_paths: set[str] = set()
    observed_directories: set[str] = set()
    attempt_path = _safe_future_path(run, prepared.attempt_relative)
    present_sources = tuple(
        _run_relative(run, path) for path in prepared.present_source_directories
    )
    present_categories = {path.parts[0] for path in present_sources}
    for category in _SOURCE_CATEGORIES:
        category_root = attempt_path / category
        if category not in present_categories:
            if category_root.exists() or category_root.is_symlink():
                raise EditorAttemptArchiveError("Unexpected archive category is present")
            continue
        if not category_root.exists() and not category_root.is_symlink():
            raise EditorAttemptArchiveError("Archive category is missing")
        _require_owner_only_directory(category_root, "archive category")
        observed_directories.add(_run_relative(run, category_root).as_posix())
        for path in category_root.rglob("*"):
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode):
                raise EditorAttemptArchiveError("Published archive contains a symlink")
            if stat.S_ISDIR(info.st_mode):
                _require_owner_only_directory(path, "published archive directory")
                observed_directories.add(_run_relative(run, path).as_posix())
                continue
            _require_owner_only_regular_file(path, "published archive file")
            observed_paths.add(_run_relative(run, path).as_posix())
    if observed_paths != expected_paths:
        raise EditorAttemptArchiveError("Published archive inventory changed")
    if observed_directories != _expected_archive_directories(
        prepared.attempt_relative,
        present_sources,
    ):
        raise EditorAttemptArchiveError("Published archive directory layout changed")
    for record in prepared.files:
        path = _safe_existing_or_future_relative_path(
            run,
            record.archive_path,
            "archived editor file",
        )
        _require_owner_only_regular_file(path, "archived editor file")
        if (
            path.stat().st_size != record.size
            or stat.S_IMODE(path.stat().st_mode) != record.mode
            or file_sha256(path) != record.sha256
        ):
            raise EditorAttemptArchiveError(
                f"Archived editor file changed: {Path(record.source_path).name}"
            )


def _expected_archive_directories(
    archive_root: Path,
    present_sources: Sequence[Path],
) -> set[str]:
    expected: set[str] = set()
    for source in present_sources:
        if (
            source.is_absolute()
            or len(source.parts) != 2
            or source.parts[0] not in _SOURCE_CATEGORIES
            or any(part in {"", ".", ".."} for part in source.parts)
        ):
            raise EditorAttemptArchiveError("Attempt archive source directory is invalid")
        expected.add((archive_root / source.parts[0]).as_posix())
        expected.add((archive_root / source).as_posix())
    return expected


def _rollback_archive(
    moved: Sequence[tuple[Path, Path]],
    manifest_path: Path | None,
    intent_path: Path | None,
    created_directories: Sequence[Path],
) -> None:
    if manifest_path is not None:
        manifest_path.unlink(missing_ok=True)
    if intent_path is not None:
        intent_path.unlink(missing_ok=True)
    for source, destination in reversed(moved):
        if source.exists() or source.is_symlink() or not destination.is_dir():
            raise EditorAttemptArchiveError(
                "Archive rollback could not safely restore partial editor evidence"
            )
        os.rename(destination, source)
        _fsync_directory(source.parent)
        _fsync_directory(destination.parent)
    for directory in reversed(created_directories):
        try:
            directory.rmdir()
        except (FileNotFoundError, OSError):
            pass


def _next_attempt_number(run: StudyRun, session_id: str) -> int:
    root = run.root / _ARCHIVE_ROOT
    if not root.exists() and not root.is_symlink():
        return 1
    _require_owner_only_directory(root, "aborted editor attempt root")
    session_root = root / session_id
    if not session_root.exists() and not session_root.is_symlink():
        return 1
    _require_owner_only_directory(session_root, "aborted session archive")
    numbers = []
    for entry in session_root.iterdir():
        match = _ATTEMPT_RE.fullmatch(entry.name)
        if match is None:
            raise EditorAttemptArchiveError("Aborted session archive has an unknown entry")
        _require_owner_only_directory(entry, "aborted editor attempt")
        manifest = entry / "manifest.json"
        _require_owner_only_regular_file(manifest, "aborted editor attempt manifest")
        payload = _load_json_object(manifest, "aborted editor attempt manifest")
        number = int(match.group(1))
        manifest_id = payload.get("manifest_id")
        body = dict(payload)
        body.pop("manifest_id", None)
        if (
            payload.get("session_id") != session_id
            or payload.get("attempt_number") != number
            or not isinstance(manifest_id, str)
            or manifest_id != canonical_sha256(body)
        ):
            raise EditorAttemptArchiveError("Existing abort manifest is invalid")
        numbers.append(number)
    if sorted(numbers) != list(range(1, len(numbers) + 1)):
        raise EditorAttemptArchiveError("Aborted editor attempt numbering is not contiguous")
    return len(numbers) + 1


def _validate_record_id(
    payload: Mapping[str, Any],
    field: str,
    label: str,
) -> None:
    claimed = payload.get(field)
    body = dict(payload)
    body.pop(field, None)
    if not _sha256(claimed) or claimed != canonical_sha256(body):
        raise EditorAttemptArchiveError(f"{label} identity is invalid")


def _validated_source_relative(raw: Any, session_id: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise EditorAttemptArchiveError("Archived source path is invalid")
    path = Path(raw)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise EditorAttemptArchiveError("Archived source path is unsafe")
    if len(path.parts) < 3 or path.parts[0] not in _SOURCE_CATEGORIES:
        raise EditorAttemptArchiveError("Archived source path is outside editor outputs")
    if path.parts[1] != session_id:
        raise EditorAttemptArchiveError("Archived source path belongs to another session")
    return path


def _validated_reason(value: Any) -> str:
    if not isinstance(value, str) or value != value.strip() or not value:
        raise EditorAttemptArchiveError("Archive reason must be a nonempty trimmed string")
    if len(value) > 500 or not value.isprintable():
        raise EditorAttemptArchiveError("Archive reason must be printable and at most 500 chars")
    if _SECRET_RE.search(value):
        raise EditorAttemptArchiveError("Archive reason appears to contain an API secret")
    return value


def _require_exact_flat_files(directory: Path, expected: set[str]) -> None:
    observed = {path.name for path in _flat_files(directory)}
    if observed != expected:
        raise EditorAttemptArchiveError(
            f"Partial directory contents differ: expected={sorted(expected)}, "
            f"observed={sorted(observed)}"
        )


def _flat_files(directory: Path) -> tuple[Path, ...]:
    files = []
    for path in sorted(directory.iterdir()):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise EditorAttemptArchiveError(
                "Partial session directories may contain only regular files"
            )
        _require_owner_only_regular_file(path, "partial editor file")
        files.append(path)
    return tuple(files)


def _safe_existing_or_future_relative_path(
    run: StudyRun,
    raw: Any,
    label: str,
) -> Path:
    if not isinstance(raw, str) or not raw:
        raise EditorAttemptArchiveError(f"{label} path is invalid")
    relative = Path(raw)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise EditorAttemptArchiveError(f"{label} path is unsafe")
    return _safe_future_path(run, relative)


def _safe_future_path(run: StudyRun, relative: Path) -> Path:
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise EditorAttemptArchiveError("Archive path is unsafe")
    candidate = run.root / relative
    _assert_run_path_confined(
        run,
        candidate,
        "archive path",
        allow_missing=True,
    )
    return candidate


def _safe_historical_absolute_path(run: StudyRun, raw: Any, label: str) -> Path:
    if not isinstance(raw, str) or not raw or not Path(raw).is_absolute():
        raise EditorAttemptArchiveError(f"{label} path is invalid")
    path = Path(raw)
    _assert_run_path_confined(run, path, label, allow_missing=True)
    return path


def _run_relative(run: StudyRun, path: Path) -> Path:
    _assert_run_path_confined(run, path, "run-owned path", allow_missing=True)
    try:
        return path.absolute().relative_to(run.root.resolve(strict=True))
    except ValueError as exc:
        raise EditorAttemptArchiveError("Run-owned path escapes the run root") from exc


def _assert_run_path_confined(
    run: StudyRun,
    path: Path,
    label: str,
    *,
    allow_missing: bool = False,
) -> None:
    """Reject lexical escapes, symlink ancestors, and resolved-path escapes."""

    root = run.root.resolve(strict=True)
    candidate = path.absolute()
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise EditorAttemptArchiveError(f"{label} path escapes the run root") from exc
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise EditorAttemptArchiveError(f"{label} path is unsafe")

    current = root
    missing = False
    for index, part in enumerate(relative.parts):
        current = current / part
        if missing:
            continue
        try:
            info = current.lstat()
        except FileNotFoundError:
            if not allow_missing:
                raise EditorAttemptArchiveError(f"Missing {label}") from None
            missing = True
            continue
        except OSError as exc:
            raise EditorAttemptArchiveError(f"Could not validate {label} path") from exc
        if stat.S_ISLNK(info.st_mode):
            raise EditorAttemptArchiveError(f"{label} path may not contain symlinks")
        if index < len(relative.parts) - 1 and not stat.S_ISDIR(info.st_mode):
            raise EditorAttemptArchiveError(f"{label} path has a non-directory ancestor")

    if not missing:
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError) as exc:
            raise EditorAttemptArchiveError(f"{label} path escapes the run root") from exc
        if resolved != candidate:
            raise EditorAttemptArchiveError(f"{label} path is not canonical")


def _assert_no_active_api_reservations() -> None:
    """Fail closed while any paid API request may still be in flight."""

    try:
        active = BudgetManager().snapshot().active_reservations
    except Exception as exc:
        raise EditorAttemptArchiveError("API budget ledger validation failed") from exc
    if active:
        raise EditorAttemptArchiveError(
            "Cannot archive while the API budget ledger has active reservations"
        )


def _read_stable_file(path: Path) -> tuple[bytes, os.stat_result]:
    _require_owner_only_regular_file(path, "partial editor file")
    before = path.lstat()
    try:
        raw = path.read_bytes()
        after = path.lstat()
    except OSError as exc:
        raise EditorAttemptArchiveError("Could not read partial editor file") from exc
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )
    if identity_before != identity_after:
        raise EditorAttemptArchiveError("Partial editor file changed while it was read")
    return raw, after


def _ensure_owner_directory(path: Path, created: list[Path]) -> None:
    if path.exists() or path.is_symlink():
        _require_owner_only_directory(path, "archive destination directory")
        return
    if not path.parent.is_dir() or path.parent.is_symlink():
        raise EditorAttemptArchiveError("Archive destination parent is unsafe")
    _require_owner_only_directory(path.parent, "archive destination parent")
    path.mkdir(mode=0o700)
    path.chmod(0o700)
    created.append(path)
    _fsync_directory(path.parent)


def _write_owner_only_json_once(path: Path, payload: Mapping[str, Any]) -> None:
    _require_owner_only_directory(path.parent, "archive manifest directory")
    if path.exists() or path.is_symlink():
        raise EditorAttemptArchiveError("Refusing to overwrite archive manifest")
    encoded = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    published = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(0o600)
        os.link(temporary, path)
        published = True
        path.chmod(0o600)
        _fsync_directory(path.parent)
    except FileExistsError as exc:
        raise EditorAttemptArchiveError("Refusing to overwrite archive manifest") from exc
    except Exception:
        if published:
            path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


def _require_owner_only_directory(path: Path, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise EditorAttemptArchiveError(f"Missing {label}") from exc
    if (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise EditorAttemptArchiveError(f"{label} must be an owner-owned, owner-only directory")


def _require_owner_only_regular_file(path: Path, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise EditorAttemptArchiveError(f"Missing {label}") from exc
    if (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise EditorAttemptArchiveError(f"{label} must be an owner-owned, owner-only regular file")


def _event_head(run: StudyRun) -> str:
    rows = _events(run)
    if not rows or not _sha256(rows[-1].get("event_sha256")):
        raise EditorAttemptArchiveError("Run event log has no valid head")
    return str(rows[-1]["event_sha256"])


def _events(run: StudyRun) -> list[Mapping[str, Any]]:
    path = run.root / StudyRun.EVENT_FILE
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EditorAttemptArchiveError("Run event log is unreadable") from exc
    if any(not isinstance(row, Mapping) for row in rows):
        raise EditorAttemptArchiveError("Run event log contains an invalid event")
    return rows


def _stable_event_identity(run: StudyRun) -> tuple[int, str]:
    path = run.root / StudyRun.EVENT_FILE
    return path.stat().st_size, file_sha256(path)


def _load_json_object(path: Path, label: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EditorAttemptArchiveError(f"Invalid {label}") from exc
    if not isinstance(payload, Mapping):
        raise EditorAttemptArchiveError(f"{label} is not an object")
    return payload


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


__all__ = [
    "EditorAttemptArchiveError",
    "archive_incomplete_editor_attempt",
    "validate_editor_attempt_archives",
]
