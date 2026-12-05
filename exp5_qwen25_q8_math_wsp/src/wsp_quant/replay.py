"""Compact, content-addressed replay journals for native packed artifacts.

The journal stores only the guarded byte patches already produced by a verified
native codec.  Named checkpoints therefore do not pin another full GGUF or
safetensors inode.  Restoring a name starts from the immutable root, replays the
guarded transitions in order, and verifies the exact expected artifact hash.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import canonical_json
from .formats.base import BytePatch, PatchPlan, SafetyGateError, sha256_file

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


class ReplayError(SafetyGateError):
    """Raised when a replay manifest or named checkpoint fails closed."""


@dataclass(frozen=True, slots=True)
class ReplayCheckpoint:
    name: str
    node_id: str
    store_token: str
    metadata: Mapping[str, Any]


def _atomic_write_once(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (canonical_json(payload) + "\n").encode("utf-8")
    if path.exists():
        try:
            existing = path.read_bytes()
        except OSError as exc:  # pragma: no cover - defensive filesystem failure.
            raise ReplayError("unable to read existing replay record") from exc
        if existing == encoded:
            return
        raise ReplayError(f"refusing to overwrite replay record: {path.name}")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    published = False
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        published = True
    except Exception:
        if published:
            path.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)


class NativeReplayJournal:
    """A small branchable DAG rooted at one immutable packed artifact."""

    schema_version = 1

    def __init__(
        self,
        root_artifact: str | os.PathLike[str],
        directory: str | os.PathLike[str],
        *,
        format_id: str,
        codec_id: str,
    ) -> None:
        self.root_artifact = Path(root_artifact).expanduser().resolve()
        if not self.root_artifact.is_file() or self.root_artifact.is_symlink():
            raise ReplayError("replay root must be an immutable regular file")
        self.root_sha256 = sha256_file(self.root_artifact)
        self.root_size = self.root_artifact.stat().st_size
        self.format_id = str(format_id)
        self.codec_id = str(codec_id)
        if not self.format_id or not self.codec_id:
            raise ReplayError("replay format and codec identities must be nonempty")
        self.directory = Path(directory).expanduser().resolve()
        self.nodes_directory = self.directory / "nodes"
        self.names_directory = self.directory / "names"
        self.nodes_directory.mkdir(parents=True, exist_ok=True)
        self.names_directory.mkdir(parents=True, exist_ok=True)
        root_core = {
            "schema_version": self.schema_version,
            "kind": "native_replay_root",
            "format_id": self.format_id,
            "codec_id": self.codec_id,
            "root_sha256": self.root_sha256,
            "root_size": self.root_size,
        }
        self.root_node_id = hashlib.sha256(canonical_json(root_core).encode()).hexdigest()
        self._head_node_id = self.root_node_id
        self._head_token = self.root_sha256

    @property
    def head_node_id(self) -> str:
        return self._head_node_id

    @property
    def head_token(self) -> str:
        return self._head_token

    def _node_path(self, node_id: str) -> Path:
        if _SHA256_RE.fullmatch(node_id) is None:
            raise ReplayError("invalid replay node id")
        return self.nodes_directory / f"{node_id}.json"

    def _load_node(self, node_id: str) -> Mapping[str, Any]:
        path = self._node_path(node_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReplayError("replay node is missing or invalid") from exc
        if not isinstance(payload, Mapping):
            raise ReplayError("replay node must be an object")
        observed = hashlib.sha256(canonical_json(payload).encode()).hexdigest()
        if observed != node_id:
            raise ReplayError("replay node content hash mismatch")
        expected = {
            "schema_version",
            "kind",
            "format_id",
            "codec_id",
            "root_sha256",
            "root_size",
            "parent_node_id",
            "parent_token",
            "destination_token",
            "patches",
            "metadata",
        }
        if (
            set(payload) != expected
            or payload.get("schema_version") != self.schema_version
            or payload.get("kind") != "native_replay_transition"
            or payload.get("format_id") != self.format_id
            or payload.get("codec_id") != self.codec_id
            or payload.get("root_sha256") != self.root_sha256
            or payload.get("root_size") != self.root_size
        ):
            raise ReplayError("replay node identity mismatch")
        if any(
            not isinstance(payload.get(key), str)
            or _SHA256_RE.fullmatch(str(payload[key])) is None
            for key in ("parent_node_id", "parent_token", "destination_token")
        ):
            raise ReplayError("replay node tokens are invalid")
        patches = payload.get("patches")
        if not isinstance(patches, list) or not patches:
            raise ReplayError("replay transition must contain guarded patches")
        return payload

    @staticmethod
    def _encoded_patch(patch: BytePatch) -> Mapping[str, Any]:
        return {
            "offset": patch.offset,
            "before_hex": patch.before.hex(),
            "after_hex": patch.after.hex(),
            "label": patch.label,
        }

    @staticmethod
    def _decoded_patch(raw: Any) -> BytePatch:
        if not isinstance(raw, Mapping) or set(raw) != {
            "offset",
            "before_hex",
            "after_hex",
            "label",
        }:
            raise ReplayError("replay patch schema is invalid")
        try:
            patch = BytePatch(
                int(raw["offset"]),
                bytes.fromhex(str(raw["before_hex"])),
                bytes.fromhex(str(raw["after_hex"])),
                str(raw["label"]),
            )
        except (TypeError, ValueError) as exc:
            raise ReplayError("replay patch is invalid") from exc
        return patch

    def record_transition(
        self,
        plan: PatchPlan,
        *,
        parent_token: str,
        destination_token: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Write one immutable transition; callers publish it as head after commit."""

        if not isinstance(plan, PatchPlan) or not plan.patches:
            raise ReplayError("a replay transition requires a nonempty PatchPlan")
        if parent_token != self._head_token:
            raise ReplayError("replay parent token does not match the active head")
        if _SHA256_RE.fullmatch(destination_token) is None:
            raise ReplayError("replay destination token is invalid")
        core = {
            "schema_version": self.schema_version,
            "kind": "native_replay_transition",
            "format_id": self.format_id,
            "codec_id": self.codec_id,
            "root_sha256": self.root_sha256,
            "root_size": self.root_size,
            "parent_node_id": self._head_node_id,
            "parent_token": parent_token,
            "destination_token": destination_token,
            "patches": [self._encoded_patch(patch) for patch in plan.patches],
            "metadata": dict(metadata or {}),
        }
        node_id = hashlib.sha256(canonical_json(core).encode()).hexdigest()
        _atomic_write_once(self._node_path(node_id), core)
        return node_id

    def publish_head(self, node_id: str, destination_token: str) -> None:
        node = self._load_node(node_id)
        if (
            node.get("parent_node_id") != self._head_node_id
            or node.get("parent_token") != self._head_token
            or node.get("destination_token") != destination_token
        ):
            raise ReplayError("cannot publish a replay node over a different head")
        self._head_node_id = node_id
        self._head_token = destination_token

    def move_head_to_parent(self) -> None:
        if self._head_node_id == self.root_node_id:
            raise ReplayError("replay root has no parent")
        node = self._load_node(self._head_node_id)
        self._head_node_id = str(node["parent_node_id"])
        self._head_token = str(node["parent_token"])

    def save_named(
        self,
        name: str,
        *,
        store_token: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReplayCheckpoint:
        if not isinstance(name, str) or _NAME_RE.fullmatch(name) is None:
            raise ReplayError("checkpoint name must match [A-Za-z0-9_.-]{1,64}")
        if store_token != self._head_token:
            raise ReplayError("named checkpoint token does not match replay head")
        payload = {
            "schema_version": self.schema_version,
            "kind": "native_named_checkpoint",
            "name": name,
            "format_id": self.format_id,
            "codec_id": self.codec_id,
            "root_sha256": self.root_sha256,
            "root_size": self.root_size,
            "node_id": self._head_node_id,
            "store_token": store_token,
            "metadata": dict(metadata or {}),
        }
        _atomic_write_once(self.names_directory / f"{name}.json", payload)
        return ReplayCheckpoint(name, self._head_node_id, store_token, payload["metadata"])

    def load_named(self, name: str) -> ReplayCheckpoint:
        if not isinstance(name, str) or _NAME_RE.fullmatch(name) is None:
            raise ReplayError("invalid checkpoint name")
        path = self.names_directory / f"{name}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReplayError("named checkpoint is missing or invalid") from exc
        if (
            not isinstance(payload, Mapping)
            or payload.get("schema_version") != self.schema_version
            or payload.get("kind") != "native_named_checkpoint"
            or payload.get("name") != name
            or payload.get("format_id") != self.format_id
            or payload.get("codec_id") != self.codec_id
            or payload.get("root_sha256") != self.root_sha256
            or payload.get("root_size") != self.root_size
            or not isinstance(payload.get("metadata"), Mapping)
        ):
            raise ReplayError("named checkpoint identity mismatch")
        node_id = payload.get("node_id")
        token = payload.get("store_token")
        if (
            not isinstance(node_id, str)
            or _SHA256_RE.fullmatch(node_id) is None
            or not isinstance(token, str)
            or _SHA256_RE.fullmatch(token) is None
        ):
            raise ReplayError("named checkpoint tokens are invalid")
        if node_id == self.root_node_id:
            if token != self.root_sha256:
                raise ReplayError("named root checkpoint token mismatch")
        elif self._load_node(node_id).get("destination_token") != token:
            raise ReplayError("named checkpoint does not match its replay node")
        return ReplayCheckpoint(name, node_id, token, dict(payload["metadata"]))

    def list_named(self) -> tuple[ReplayCheckpoint, ...]:
        checkpoints: list[ReplayCheckpoint] = []
        for path in sorted(self.names_directory.glob("*.json")):
            checkpoints.append(self.load_named(path.stem))
        return tuple(checkpoints)

    def _chain(self, node_id: str) -> tuple[Mapping[str, Any], ...]:
        if node_id == self.root_node_id:
            return ()
        reverse: list[Mapping[str, Any]] = []
        seen: set[str] = set()
        current = node_id
        while current != self.root_node_id:
            if current in seen:
                raise ReplayError("replay graph contains a cycle")
            seen.add(current)
            node = self._load_node(current)
            reverse.append(node)
            current = str(node["parent_node_id"])
        chain = tuple(reversed(reverse))
        expected = self.root_sha256
        for node in chain:
            if node.get("parent_token") != expected:
                raise ReplayError("replay token chain is discontinuous")
            expected = str(node["destination_token"])
        return chain

    def active_chain_metadata(self) -> tuple[Mapping[str, Any], ...]:
        """Return verified compact transition metadata for the active branch."""

        return tuple(dict(node["metadata"]) for node in self._chain(self._head_node_id))

    def materialize_named(self, name: str, destination: str | os.PathLike[str]) -> ReplayCheckpoint:
        checkpoint = self.load_named(name)
        destination_path = Path(destination).expanduser().resolve()
        if destination_path.exists() or destination_path.is_symlink():
            raise ReplayError("refusing to overwrite replay destination")
        if sha256_file(self.root_artifact) != self.root_sha256:
            raise ReplayError("immutable replay root changed")
        chain = self._chain(checkpoint.node_id)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination_path.name}.", dir=destination_path.parent
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        published = False
        try:
            shutil.copyfile(self.root_artifact, temporary)
            with temporary.open("r+b") as handle:
                for node in chain:
                    for raw_patch in node["patches"]:
                        patch = self._decoded_patch(raw_patch)
                        if patch.byte_range.end > self.root_size:
                            raise ReplayError("replay patch lies outside the artifact")
                        handle.seek(patch.offset)
                        if handle.read(len(patch.before)) != patch.before:
                            raise ReplayError("replay patch preimage mismatch")
                        handle.seek(patch.offset)
                        handle.write(patch.after)
                handle.flush()
                os.fsync(handle.fileno())
            if temporary.stat().st_size != self.root_size:
                raise ReplayError("replay changed packed artifact size")
            if sha256_file(temporary) != checkpoint.store_token:
                raise ReplayError("replayed artifact hash differs from named checkpoint")
            os.link(temporary, destination_path)
            published = True
        except Exception:
            if published:
                destination_path.unlink(missing_ok=True)
            raise
        finally:
            temporary.unlink(missing_ok=True)
        return checkpoint

    def adopt_named_head(self, checkpoint: ReplayCheckpoint) -> None:
        loaded = self.load_named(checkpoint.name)
        if loaded != checkpoint:
            raise ReplayError("named checkpoint changed before adoption")
        self._head_node_id = checkpoint.node_id
        self._head_token = checkpoint.store_token
