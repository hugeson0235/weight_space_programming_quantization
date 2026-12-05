"""Live, sparse TensorStore for the unquantized Transformers baseline.

The store deliberately exposes only the preregistered attention/MLP projection
parameters.  Commits mutate the same ``torch.nn.Module`` used for inference, so
the next probe observes the new weights without a reload.  Undo records contain
only the touched values rather than full model copies.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .artifacts import get_manifest
from .formats.base import sha256_file
from .harness import (
    EffectiveEdit,
    HarnessError,
    NoCommitToRestore,
    TensorDescriptor,
    primary_tensor_eligible,
)


class TorchModelTensorStore:
    """Sparse editable view over floating-point parameters of a live model."""

    def __init__(
        self,
        model: Any,
        *,
        eligible: Callable[[str], bool] = primary_tensor_eligible,
        source_artifact_path: str | None = None,
        allow_test_fixtures: bool = False,
    ) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - optional dependency boundary
            raise RuntimeError("TorchModelTensorStore requires PyTorch") from exc

        self._torch = torch
        self._model = model
        self.artifact_id = "bf16"
        self.condition_id = "bf16"
        self.codec_id = "torch-live-float/v1"
        self.official_source_verified = False
        self.source_sha256 = ""
        if allow_test_fixtures:
            if source_artifact_path is not None:
                raise HarnessError("Test fixture stores cannot claim a source artifact")
        else:
            if source_artifact_path is None:
                raise HarnessError("Production float stores require source_artifact_path")
            source = Path(source_artifact_path).expanduser().resolve()
            manifest = get_manifest("bf16")
            expected = manifest.files[0]
            if not source.is_file() or source.stat().st_size != expected.expected_size:
                raise HarnessError("Pinned BF16 source size does not match")
            self.source_sha256 = sha256_file(source)
            if self.source_sha256 != expected.expected_sha256:
                raise HarnessError("Pinned BF16 source SHA-256 does not match")
            self.official_source_verified = True
        self._parameters: dict[str, Any] = {}
        for name, parameter in model.named_parameters():
            if not eligible(name):
                continue
            if parameter.device.type == "meta":
                raise HarnessError(f"Eligible parameter is still on the meta device: {name}")
            if not parameter.is_floating_point():
                raise HarnessError(f"Eligible parameter is not floating point: {name}")
            if not parameter.is_contiguous():
                raise HarnessError(f"Eligible parameter must be contiguous: {name}")
            self._parameters[name] = parameter
        if not self._parameters:
            raise HarnessError("Model exposes no eligible attention/MLP projection parameters")

        self._staged: tuple[str, np.ndarray, np.ndarray] | None = None
        self._history: list[tuple[str, np.ndarray, Any]] = []

    @property
    def model(self) -> Any:
        """The exact live model mutated by commits (never exposed to the editor)."""

        return self._model

    @property
    def has_staged_edit(self) -> bool:
        return self._staged is not None

    def descriptors(self) -> Sequence[TensorDescriptor]:
        return tuple(
            TensorDescriptor(
                name=name,
                shape=tuple(int(size) for size in parameter.shape),
                storage_dtype=str(parameter.dtype).removeprefix("torch."),
                logical_dtype="float32",
                quantization={"kind": "none", "live_model": True},
                editable=True,
            )
            for name, parameter in self._parameters.items()
        )

    def _parameter(self, name: str) -> Any:
        try:
            return self._parameters[name]
        except KeyError as exc:
            raise HarnessError("Tensor is absent or not exposed") from exc

    @staticmethod
    def _validate_indices(size: int, indices: Sequence[int]) -> np.ndarray:
        normalized = np.asarray(indices, dtype=np.int64)
        if normalized.ndim != 1:
            raise HarnessError("Tensor indices must be one-dimensional")
        if len(normalized) != len(set(int(index) for index in normalized)):
            raise HarnessError("Tensor indices must be unique")
        if np.any(normalized < 0) or np.any(normalized >= size):
            raise HarnessError("Tensor index outside logical bounds")
        return normalized

    def read_flat(self, name: str, indices: Sequence[int]) -> np.ndarray:
        parameter = self._parameter(name)
        normalized = self._validate_indices(parameter.numel(), indices)
        torch_indices = self._torch.as_tensor(
            normalized, dtype=self._torch.long, device=parameter.device
        )
        values = parameter.detach().view(-1).index_select(0, torch_indices)
        return values.float().cpu().numpy().copy()

    def aggregate(self, name: str) -> Mapping[str, Any]:
        parameter = self._parameter(name).detach()
        # Float32 reductions give comparable summaries for BF16/FP16 and avoid
        # exporting the tensor to the editor or materializing it on the host.
        value = parameter.float()
        count = int(value.numel())
        nonzero = int(self._torch.count_nonzero(value).item())
        return {
            "count": count,
            "mean": float(value.mean().item()),
            "std": float(value.std(unbiased=False).item()),
            "min": float(value.min().item()),
            "max": float(value.max().item()),
            "l1": float(value.abs().sum().item()),
            "l2": float(self._torch.linalg.vector_norm(value).item()),
            "zero_fraction": float((count - nonzero) / count),
        }

    def current_state_evidence(self) -> Mapping[str, Any]:
        """Hash the exact active sparse logical state without copying the checkpoint.

        The pinned source hash plus every value that still differs from its source
        value uniquely identifies the editor-visible final state.  Restored commits
        are absent from ``_history`` and repeated edits retain the earliest before
        value, so the token depends on state rather than edit history.
        """

        if self._staged is not None:
            raise HarnessError("Cannot attest a float store with an uncommitted edit")
        originals: dict[str, dict[int, float]] = {}
        for name, indices, before in self._history:
            tensor_originals = originals.setdefault(name, {})
            before_values = before.detach().float().cpu().numpy()
            for index, value in zip(indices, before_values, strict=True):
                tensor_originals.setdefault(int(index), float(value))

        digest = hashlib.sha256()
        digest.update(b"torch-sparse-logical-state/v1\0")
        digest.update(bytes.fromhex(self.source_sha256))
        changed = 0
        for name in sorted(originals):
            indices = np.asarray(sorted(originals[name]), dtype="<i8")
            current = np.asarray(self.read_flat(name, indices), dtype="<f4")
            original = np.asarray([originals[name][int(index)] for index in indices], dtype="<f4")
            mask = current.view("<u4") != original.view("<u4")
            if not np.any(mask):
                continue
            name_bytes = name.encode("utf-8")
            changed_indices = indices[mask]
            changed_values = current[mask]
            digest.update(len(name_bytes).to_bytes(4, "little"))
            digest.update(name_bytes)
            digest.update(len(changed_indices).to_bytes(8, "little"))
            digest.update(changed_indices.tobytes())
            digest.update(changed_values.tobytes())
            changed += len(changed_indices)
        return {
            "schema_version": 1,
            "kind": "torch_sparse_logical_state",
            "source_sha256": self.source_sha256,
            "store_token": digest.hexdigest(),
            "changed_logical_values": changed,
        }

    def export_checkpoint(self, destination: str | os.PathLike[str]) -> Mapping[str, Any]:
        """Write a safe NPZ containing exact active values and the undo stack."""

        if self._staged is not None:
            raise HarnessError("Cannot checkpoint a float store with a staged edit")
        path = Path(destination).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"float checkpoint already exists: {path}")

        arrays: dict[str, np.ndarray] = {}
        history_meta: list[Mapping[str, Any]] = []
        all_indices: dict[str, set[int]] = {}
        for position, (name, indices, before) in enumerate(self._history):
            normalized = np.asarray(indices, dtype="<i8")
            before_f32 = np.asarray(before.detach().float().cpu().numpy(), dtype="<f4")
            if before_f32.shape != normalized.shape:
                raise HarnessError("Float checkpoint history is internally inconsistent")
            arrays[f"h{position}_indices"] = normalized
            arrays[f"h{position}_before_bits"] = before_f32.view("<u4")
            history_meta.append({"name": name})
            all_indices.setdefault(name, set()).update(int(index) for index in normalized)

        current_meta: list[Mapping[str, Any]] = []
        for position, name in enumerate(sorted(all_indices)):
            indices = np.asarray(sorted(all_indices[name]), dtype="<i8")
            values = np.asarray(self.read_flat(name, indices), dtype="<f4")
            arrays[f"c{position}_indices"] = indices
            arrays[f"c{position}_value_bits"] = values.view("<u4")
            current_meta.append({"name": name})

        metadata = {
            "schema_version": 1,
            "kind": "torch_sparse_checkpoint",
            "source_sha256": self.source_sha256,
            "history": history_meta,
            "current": current_meta,
        }
        encoded = json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        arrays["metadata"] = np.frombuffer(encoded, dtype=np.uint8)
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        published = False
        try:
            with os.fdopen(descriptor, "wb") as handle:
                np.savez_compressed(handle, **arrays)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary_name, path)
            published = True
        finally:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
            if not published:
                path.unlink(missing_ok=True)

        evidence = self.current_state_evidence()
        return {
            "schema_version": 1,
            "kind": "torch_sparse_checkpoint",
            "path": str(path),
            "sha256": sha256_file(path),
            "store_token": evidence["store_token"],
            "changed_logical_values": evidence["changed_logical_values"],
            "history_depth": len(self._history),
        }

    def restore_checkpoint(
        self,
        source: str | os.PathLike[str],
        *,
        expected_sha256: str,
        expected_store_token: str,
    ) -> None:
        """Restore a checkpoint over a freshly loaded pinned BF16 model."""

        if self._staged is not None or self._history:
            raise HarnessError("Float checkpoint restore requires a fresh store")
        raw_path = Path(source).expanduser()
        if raw_path.is_symlink():
            raise HarnessError("Float checkpoint artifact may not be a symlink")
        path = raw_path.resolve()
        if not path.is_file() or sha256_file(path) != expected_sha256:
            raise HarnessError("Float checkpoint artifact hash mismatch")

        try:
            archive_context = np.load(path, allow_pickle=False)
        except Exception as exc:
            raise HarnessError("Float checkpoint is not a safe NPZ archive") from exc
        if not isinstance(archive_context, np.lib.npyio.NpzFile):
            raise HarnessError("Float checkpoint is not an NPZ archive")
        with archive_context as archive:
            try:
                metadata_array = archive["metadata"]
                if metadata_array.dtype != np.uint8 or metadata_array.ndim != 1:
                    raise HarnessError("Float checkpoint metadata encoding is invalid")
                metadata = json.loads(metadata_array.tobytes().decode("utf-8"))
            except (KeyError, UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
                raise HarnessError("Float checkpoint metadata is invalid") from exc
            if (
                not isinstance(metadata, Mapping)
                or metadata.get("schema_version") != 1
                or metadata.get("kind") != "torch_sparse_checkpoint"
                or metadata.get("source_sha256") != self.source_sha256
                or not isinstance(metadata.get("history"), list)
                or not isinstance(metadata.get("current"), list)
            ):
                raise HarnessError("Float checkpoint metadata does not match this source")

            expected_keys = {"metadata"}
            restored_history: list[tuple[str, np.ndarray, Any]] = []
            originals: dict[str, dict[int, float]] = {}
            for position, entry in enumerate(metadata["history"]):
                if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
                    raise HarnessError("Float checkpoint history entry is invalid")
                name = str(entry["name"])
                parameter = self._parameter(name)
                index_key = f"h{position}_indices"
                before_key = f"h{position}_before_bits"
                expected_keys.update((index_key, before_key))
                indices = np.asarray(archive[index_key])
                before_bits = np.asarray(archive[before_key])
                if (
                    indices.dtype != np.dtype("<i8")
                    or before_bits.dtype != np.dtype("<u4")
                    or indices.ndim != 1
                    or before_bits.shape != indices.shape
                ):
                    raise HarnessError("Float checkpoint history arrays are invalid")
                normalized = self._validate_indices(parameter.numel(), indices)
                before_values = before_bits.view("<f4").copy()
                tensor_originals = originals.setdefault(name, {})
                for index, value in zip(normalized, before_values, strict=True):
                    tensor_originals.setdefault(int(index), float(value))
                restored_history.append((name, normalized.copy(), before_values))

            current_values: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for position, entry in enumerate(metadata["current"]):
                if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
                    raise HarnessError("Float checkpoint current-state entry is invalid")
                name = str(entry["name"])
                if name in current_values:
                    raise HarnessError("Float checkpoint repeats a current-state tensor")
                parameter = self._parameter(name)
                index_key = f"c{position}_indices"
                value_key = f"c{position}_value_bits"
                expected_keys.update((index_key, value_key))
                indices = np.asarray(archive[index_key])
                value_bits = np.asarray(archive[value_key])
                if (
                    indices.dtype != np.dtype("<i8")
                    or value_bits.dtype != np.dtype("<u4")
                    or indices.ndim != 1
                    or value_bits.shape != indices.shape
                ):
                    raise HarnessError("Float checkpoint current-state arrays are invalid")
                normalized = self._validate_indices(parameter.numel(), indices)
                current_values[name] = (normalized.copy(), value_bits.view("<f4").copy())
            if set(archive.files) != expected_keys or set(current_values) != set(originals):
                raise HarnessError("Float checkpoint array manifest is inconsistent")

        # Verify the freshly loaded model at every touched location before applying
        # the checkpoint, then retain exact originals for rollback on any failure.
        rollback: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, tensor_originals in originals.items():
            expected_indices = np.asarray(sorted(tensor_originals), dtype="<i8")
            indices, _values = current_values[name]
            if not np.array_equal(indices, expected_indices):
                raise HarnessError("Float checkpoint current-state indices are inconsistent")
            expected_original = np.asarray(
                [tensor_originals[int(index)] for index in indices], dtype="<f4"
            )
            observed = np.asarray(self.read_flat(name, indices), dtype="<f4")
            if not np.array_equal(observed.view("<u4"), expected_original.view("<u4")):
                raise HarnessError("Fresh BF16 model differs from the checkpoint source state")
            rollback[name] = (indices, observed)

        try:
            for name, (indices, values) in current_values.items():
                parameter = self._parameter(name)
                torch_indices = self._torch.as_tensor(
                    indices, dtype=self._torch.long, device=parameter.device
                )
                torch_values = self._torch.as_tensor(
                    values, dtype=self._torch.float32, device=parameter.device
                ).to(dtype=parameter.dtype)
                with self._torch.no_grad():
                    parameter.view(-1).index_copy_(0, torch_indices, torch_values)
            for name, indices, before_values in restored_history:
                parameter = self._parameter(name)
                before = self._torch.as_tensor(
                    before_values, dtype=self._torch.float32, device=parameter.device
                ).to(dtype=parameter.dtype)
                self._history.append((name, indices, before))
            if self.current_state_evidence()["store_token"] != expected_store_token:
                raise HarnessError("Restored BF16 state token does not match the checkpoint")
        except Exception:
            for name, (indices, values) in rollback.items():
                parameter = self._parameter(name)
                torch_indices = self._torch.as_tensor(
                    indices, dtype=self._torch.long, device=parameter.device
                )
                torch_values = self._torch.as_tensor(
                    values, dtype=self._torch.float32, device=parameter.device
                ).to(dtype=parameter.dtype)
                with self._torch.no_grad():
                    parameter.view(-1).index_copy_(0, torch_indices, torch_values)
            self._history.clear()
            raise

    def stage_sparse_delta(
        self, name: str, indices: Sequence[int], deltas: Sequence[float]
    ) -> Mapping[str, Any]:
        if self._staged is not None:
            raise HarnessError("Commit or revert the existing staged edit first")
        parameter = self._parameter(name)
        normalized = self._validate_indices(parameter.numel(), indices)
        delta_array = np.asarray(deltas, dtype=np.float32)
        if len(normalized) == 0 or delta_array.shape != normalized.shape:
            raise HarnessError("indices and deltas must be nonempty and have equal length")
        if not np.all(np.isfinite(delta_array)):
            raise HarnessError("Sparse edit deltas must be finite")
        self._staged = (name, normalized.copy(), delta_array.copy())
        return {
            "effective_if_committed": len(normalized),
            "native_repack": False,
            "storage_rounding": str(parameter.dtype).removeprefix("torch."),
        }

    def commit(self) -> EffectiveEdit:
        if self._staged is None:
            raise HarnessError("No staged edit to commit")
        name, indices, deltas = self._staged
        parameter = self._parameter(name)
        torch_indices = self._torch.as_tensor(
            indices, dtype=self._torch.long, device=parameter.device
        )
        flat = parameter.view(-1)
        with self._torch.no_grad():
            before = flat.index_select(0, torch_indices).clone()
            requested = self._torch.as_tensor(
                deltas, dtype=self._torch.float32, device=parameter.device
            )
            try:
                updated = before.float() + requested
                flat.index_copy_(0, torch_indices, updated.to(dtype=parameter.dtype))
                after = flat.index_select(0, torch_indices).clone()
            except Exception:
                flat.index_copy_(0, torch_indices, before)
                raise

        effective = (after.float() - before.float()).cpu().numpy()
        self._history.append((name, indices.copy(), before))
        self._staged = None
        payload = name.encode("utf-8") + indices.tobytes() + effective.tobytes()
        absolute = np.abs(effective)
        return EffectiveEdit(
            tensor=name,
            requested_count=len(indices),
            effective_count=int(np.count_nonzero(effective)),
            changed_codes=0,
            changed_scales=0,
            max_abs_requested_delta=float(np.max(np.abs(deltas))),
            max_abs_effective_delta=float(absolute.max(initial=0.0)),
            touched_blocks=(),
            audit_sha256=hashlib.sha256(payload).hexdigest(),
            effective_l2=float(math.sqrt(float(np.dot(effective, effective)))),
            collateral_count=0,
        )

    def revert_staged(self) -> None:
        self._staged = None

    def restore_last_commit(self) -> None:
        if not self._history:
            raise NoCommitToRestore("No commit to restore")
        name, indices, before = self._history.pop()
        parameter = self._parameter(name)
        torch_indices = self._torch.as_tensor(
            indices, dtype=self._torch.long, device=parameter.device
        )
        with self._torch.no_grad():
            parameter.view(-1).index_copy_(0, torch_indices, before)


__all__ = ["TorchModelTensorStore"]
