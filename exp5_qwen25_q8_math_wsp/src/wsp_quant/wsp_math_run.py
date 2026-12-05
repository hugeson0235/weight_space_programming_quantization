"""Crash-safe run envelope for the independent Astra math experiment.

This module owns isolation and stage transitions, not model editing. In particular,
the held-out directory is not materialized or opened until the sole GGUF Q8_0
trajectory freeze record has been validated.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import os
import shutil
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import canonical_sha256, file_sha256
from .wsp_math_config import CONDITIONS, MathStudyConfig


class MathRunError(RuntimeError):
    """The isolated math run is incomplete, inconsistent, or contaminated."""


class MathRunStage(str, Enum):
    PREREGISTERED = "preregistered"
    DATA_READY = "data_ready"
    VALIDATED = "validated"
    TRAJECTORIES_FROZEN = "trajectories_frozen"
    FORMAL_OPEN = "formal_open"
    EVALUATED = "evaluated"
    REPORTED = "reported"


_STAGE_ORDER = tuple(MathRunStage)
_STATE_SCHEMA = 1
_EVENT_SCHEMA = 1


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _atomic_json(path: Path, value: Mapping[str, Any], *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(raw)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()


def _copy_tree_independent(source: Path, destination: Path) -> None:
    """Copy without hard links so chmod/editing cannot alter the historical tree."""

    if destination.exists() or destination.is_symlink():
        raise MathRunError(f"fresh destination already exists: {destination}")
    destination.mkdir(parents=True, mode=0o700)
    for item in sorted(source.iterdir(), key=lambda value: value.name):
        target = destination / item.name
        if item.is_symlink():
            raise MathRunError(f"artifact source may not contain symlinks: {item}")
        if item.is_dir():
            _copy_tree_independent(item, target)
        elif item.is_file():
            # copy2 creates a distinct inode. Copy-on-write support remains an
            # implementation detail of the filesystem and cannot alias writes.
            shutil.copy2(item, target)
        else:
            raise MathRunError(f"unsupported artifact source entry: {item}")


def _make_tree_read_only(root: Path) -> None:
    for path in sorted(root.rglob("*"), reverse=True):
        if path.is_file():
            os.chmod(path, 0o400)
        elif path.is_dir():
            os.chmod(path, 0o500)
    os.chmod(root, 0o500)


def _artifact_manifest(root: Path) -> tuple[dict[str, Any], ...]:
    values: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            stat = path.stat()
            values.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "size": stat.st_size,
                    "sha256": file_sha256(path),
                    "inode": stat.st_ino,
                }
            )
    return tuple(values)


@dataclasses.dataclass(slots=True)
class MathStudyRun:
    root: Path
    config: MathStudyConfig

    @classmethod
    def initialize(
        cls,
        config: MathStudyConfig,
        *,
        historical_artifact_root: str | Path,
        research_record: str | Path,
    ) -> "MathStudyRun":
        root = config.run_root
        if root.exists() or root.is_symlink():
            raise MathRunError(f"fresh experiment root already exists: {root}")
        root.mkdir(parents=True, mode=0o700)
        os.chmod(root, 0o700)
        try:
            prereg = root / "preregistration"
            prereg.mkdir(mode=0o700)
            config_copy = prereg / "wsp_math_astra.yaml"
            research_copy = prereg / "systematic_research.md"
            shutil.copy2(config.source, config_copy)
            shutil.copy2(Path(research_record).expanduser().resolve(), research_copy)
            os.chmod(config_copy, 0o400)
            os.chmod(research_copy, 0o400)

            historical = Path(historical_artifact_root).expanduser().resolve(strict=True)
            original_root = root / "artifacts" / "original"
            original_root.mkdir(parents=True, mode=0o700)
            artifact_specs: list[tuple[str, str, str, int]] = [
                (
                    item.artifact_id,
                    item.primary_file,
                    item.source_sha256,
                    item.source_size,
                )
                for item in config.artifacts
            ]
            reference = config.raw["reference"]["bf16"]
            artifact_specs.append(
                (
                    str(reference["artifact_id"]),
                    str(reference["primary_file"]),
                    str(reference["source_sha256"]),
                    int(reference["source_size"]),
                )
            )
            artifact_records: list[dict[str, Any]] = []
            source_inodes: set[tuple[int, int]] = set()
            for artifact_id, primary_name, expected_sha, expected_size in artifact_specs:
                source_dir = historical / artifact_id
                source_primary = source_dir / primary_name
                if not source_primary.is_file() or source_primary.is_symlink():
                    raise MathRunError(f"missing original artifact: {artifact_id}/{primary_name}")
                source_stat = source_primary.stat()
                if (
                    source_stat.st_size != expected_size
                    or file_sha256(source_primary) != expected_sha
                ):
                    raise MathRunError(f"original artifact hash/size mismatch: {artifact_id}")
                source_inodes.add((source_stat.st_dev, source_stat.st_ino))
                destination = original_root / artifact_id
                _copy_tree_independent(source_dir, destination)
                copied_primary = destination / primary_name
                copied_stat = copied_primary.stat()
                if (copied_stat.st_dev, copied_stat.st_ino) in source_inodes:
                    raise MathRunError(
                        f"artifact was hard-linked instead of independently copied: {artifact_id}"
                    )
                if (
                    copied_stat.st_size != expected_size
                    or file_sha256(copied_primary) != expected_sha
                ):
                    raise MathRunError(f"copied artifact hash/size mismatch: {artifact_id}")
                record = {
                    "artifact_id": artifact_id,
                    "primary_file": primary_name,
                    "primary_sha256": expected_sha,
                    "primary_size": expected_size,
                    "source_path_historical_read_only_reference": str(source_dir),
                    "copied_path": str(destination.relative_to(root)),
                    "files": _artifact_manifest(destination),
                }
                artifact_records.append(record)
                _make_tree_read_only(destination)
            os.chmod(original_root, 0o500)

            manifest = {
                "schema_version": 1,
                "study_id": config.study_id,
                "created_at": _utc_now(),
                "config_sha256": file_sha256(config_copy),
                "config_fingerprint": config.fingerprint,
                "research_sha256": file_sha256(research_copy),
                "fresh_copy_policy": "distinct-inode-independent-copy-read-only",
                "artifacts": artifact_records,
            }
            _atomic_json(prereg / "artifact-manifest.json", manifest, mode=0o400)
            state = {
                "schema_version": _STATE_SCHEMA,
                "study_id": config.study_id,
                "stage": MathRunStage.PREREGISTERED.value,
                "config_fingerprint": config.fingerprint,
                "created_at": _utc_now(),
                "updated_at": _utc_now(),
                "heldout_opened": False,
                "frozen_conditions": [],
                "formal_settings_sha256": None,
                "validation_record": None,
                "validation_record_sha256": None,
            }
            _atomic_json(root / "state.json", state)
            run = cls(root=root, config=config)
            run.append_event(
                "run_initialized",
                {
                    "config_fingerprint": config.fingerprint,
                    "artifact_manifest_sha256": file_sha256(prereg / "artifact-manifest.json"),
                },
            )
            return run
        except Exception:
            # Preserve a failed initialization for audit instead of deleting it.
            # It cannot be resumed because state.json is absent or incomplete.
            raise

    @classmethod
    def open(cls, config: MathStudyConfig) -> "MathStudyRun":
        run = cls(root=config.run_root, config=config)
        run.verify_integrity()
        return run

    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    @property
    def events_path(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def state(self) -> Mapping[str, Any]:
        try:
            with self.state_path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise MathRunError("run state is missing or invalid") from exc
        if not isinstance(value, Mapping) or value.get("schema_version") != _STATE_SCHEMA:
            raise MathRunError("unsupported run-state schema")
        return value

    @property
    def stage(self) -> MathRunStage:
        try:
            return MathRunStage(str(self.state.get("stage")))
        except ValueError as exc:
            raise MathRunError("run state contains an unknown stage") from exc

    def append_event(self, event_type: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if not event_type or not isinstance(payload, Mapping):
            raise MathRunError("event type/payload is invalid")
        previous = "0" * 64
        index = 0
        if self.events_path.exists():
            for index, line in enumerate(
                self.events_path.read_text(encoding="utf-8").splitlines(), 1
            ):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise MathRunError("event chain contains invalid JSON") from exc
                if event.get("index") != index or event.get("previous_sha256") != previous:
                    raise MathRunError("event chain linkage is invalid")
                body = dict(event)
                digest = body.pop("sha256", None)
                calculated = canonical_sha256(body)
                if digest != calculated:
                    raise MathRunError("event chain digest is invalid")
                previous = digest
            index += 1
        else:
            index = 1
        body = {
            "schema_version": _EVENT_SCHEMA,
            "index": index,
            "time_utc": _utc_now(),
            "type": event_type,
            "previous_sha256": previous,
            "payload": json.loads(json.dumps(payload, sort_keys=True, allow_nan=False)),
        }
        event = {**body, "sha256": canonical_sha256(body)}
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        descriptor = os.open(self.events_path, flags, 0o600)
        try:
            with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, sort_keys=True, separators=(",", ":")))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            pass
        return event

    def verify_integrity(self) -> None:
        state = self.state
        if state.get("study_id") != self.config.study_id:
            raise MathRunError("run study identity mismatch")
        if state.get("config_fingerprint") != self.config.fingerprint:
            raise MathRunError("preregistration fingerprint changed")
        copied_config = self.root / "preregistration" / "wsp_math_astra.yaml"
        if not copied_config.is_file():
            raise MathRunError("copied preregistration is absent")
        with copied_config.open("r", encoding="utf-8") as handle:
            if canonical_sha256(yaml_safe_load(handle)) != self.config.fingerprint:
                raise MathRunError("copied preregistration contents changed")
        self.verify_event_chain()
        self.verify_original_artifacts()

    def verify_event_chain(self) -> int:
        if not self.events_path.is_file():
            raise MathRunError("event chain is absent")
        previous = "0" * 64
        count = 0
        with self.events_path.open("r", encoding="utf-8") as handle:
            for count, line in enumerate(handle, 1):
                value = json.loads(line)
                digest = value.pop("sha256", None)
                if (
                    value.get("index") != count
                    or value.get("previous_sha256") != previous
                    or digest != canonical_sha256(value)
                ):
                    raise MathRunError("event chain verification failed")
                previous = digest
        return count

    def verify_original_artifacts(self) -> None:
        reference = self.config.raw["reference"]["bf16"]
        expected = {
            item.artifact_id: (item.primary_file, item.source_size, item.source_sha256)
            for item in self.config.artifacts
        }
        expected[str(reference["artifact_id"])] = (
            str(reference["primary_file"]),
            int(reference["source_size"]),
            str(reference["source_sha256"]),
        )
        for artifact_id, (filename, size, digest) in expected.items():
            path = self.root / "artifacts" / "original" / artifact_id / filename
            if not path.is_file() or path.stat().st_size != size or file_sha256(path) != digest:
                raise MathRunError(f"immutable original artifact changed: {artifact_id}")
            if path.stat().st_mode & 0o222:
                raise MathRunError(f"immutable original artifact is writable: {artifact_id}")

    def artifact_path(self, condition: str) -> Path:
        item = self.config.artifact(condition)
        path = self.root / "artifacts" / "original" / item.artifact_id / item.primary_file
        if file_sha256(path) != item.source_sha256:
            raise MathRunError(f"source artifact changed before trajectory: {condition}")
        return path

    def transition(self, target: MathRunStage, evidence: Mapping[str, Any]) -> None:
        current = self.stage
        if _STAGE_ORDER.index(target) != _STAGE_ORDER.index(current) + 1:
            raise MathRunError(f"invalid stage transition: {current.value} -> {target.value}")
        state = dict(self.state)
        if target is MathRunStage.VALIDATED:
            validation_record = evidence.get("validation_record")
            validation_sha256 = evidence.get("validation_record_sha256")
            if (
                validation_record != "preflight/validation.json"
                or not isinstance(validation_sha256, str)
                or len(validation_sha256) != 64
                or any(character not in "0123456789abcdef" for character in validation_sha256)
            ):
                raise MathRunError(
                    "validated transition requires the sealed preflight validation binding"
                )
            state["validation_record"] = validation_record
            state["validation_record_sha256"] = validation_sha256
        elif target is MathRunStage.TRAJECTORIES_FROZEN:
            self._validate_freeze_records(evidence)
            state["frozen_conditions"] = list(CONDITIONS)
        elif target is MathRunStage.FORMAL_OPEN:
            if tuple(state.get("frozen_conditions", ())) != CONDITIONS:
                raise MathRunError("held-out data cannot open before the GGUF Q8_0 freeze")
            if evidence.get("formal_settings_sha256") is None:
                raise MathRunError("formal settings hash is required before held-out open")
            state["heldout_opened"] = True
            state["formal_settings_sha256"] = evidence["formal_settings_sha256"]
        elif target is MathRunStage.EVALUATED:
            formal_summary = evidence.get("formal_summary")
            formal_summary_sha256 = evidence.get("formal_summary_sha256")
            if (
                formal_summary != "formal_evaluation/summary.json"
                or not isinstance(formal_summary_sha256, str)
                or len(formal_summary_sha256) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in formal_summary_sha256
                )
                or evidence.get("states") != 3
            ):
                raise MathRunError(
                    "evaluated transition requires the sealed formal summary binding"
                )
            summary_path = self.root / formal_summary
            if (
                summary_path.is_symlink()
                or not summary_path.is_file()
                or file_sha256(summary_path) != formal_summary_sha256
            ):
                raise MathRunError("evaluated formal summary binding does not match the file")
            state["formal_summary"] = formal_summary
            state["formal_summary_sha256"] = formal_summary_sha256
        state["stage"] = target.value
        state["updated_at"] = _utc_now()
        _atomic_json(self.state_path, state)
        self.append_event(
            "stage_transition",
            {"from": current.value, "to": target.value, "evidence": evidence},
        )

    def _validate_freeze_records(self, evidence: Mapping[str, Any]) -> None:
        records = evidence.get("freeze_records")
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise MathRunError("freeze records must be an array")
        conditions: list[str] = []
        run_ids: set[str] = set()
        for value in records:
            if not isinstance(value, Mapping):
                raise MathRunError("freeze record must be an object")
            condition = value.get("condition")
            if condition not in CONDITIONS or value.get("successful_probe_rounds") != 10:
                raise MathRunError("freeze record has wrong identity or round count")
            if not isinstance(value.get("artifact_sha256"), str):
                raise MathRunError("freeze record lacks artifact hash")
            if value.get("heldout_opened") is not False:
                raise MathRunError("freeze record indicates held-out contamination")
            run_id = value.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise MathRunError("freeze record lacks stable run identity")
            conditions.append(str(condition))
            run_ids.add(run_id)
        if tuple(conditions) != CONDITIONS or len(run_ids) != 1:
            raise MathRunError("exactly one GGUF Q8_0 trajectory freeze is required")


def yaml_safe_load(handle: Any) -> Mapping[str, Any]:
    # Lazy import keeps the run envelope's import surface small in sandbox tests.
    import yaml

    value = yaml.safe_load(handle)
    if not isinstance(value, Mapping):
        raise MathRunError("copied preregistration is not an object")
    return value


__all__ = ["MathRunError", "MathRunStage", "MathStudyRun"]
