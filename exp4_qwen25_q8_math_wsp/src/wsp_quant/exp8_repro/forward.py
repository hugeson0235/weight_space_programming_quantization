"""Metered native-Q8 practice forward tool for the p10c reproduction.

Only this module executes the target model.  Validation happens before a model
is loaded, so invalid requests and unavailable internal-signal requests do not
consume a successful pass.  A durable ``done.json`` is the commit marker for a
successful invocation; this makes a completed invocation recoverable after an
orchestrator crash without running it twice.
"""

from __future__ import annotations

import dataclasses
import errno
import fcntl
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import shutil
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean, stdev
from typing import Any, Literal, Protocol

import numpy as np

from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.inference import ChatMessage, GenerationResult, LlamaCppBackend
from wsp_quant.math_v2_evaluation import math_output_telemetry
from wsp_quant.math_v2_generation import LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS

from .formal import last_boxed_answer, score_math_answer
from .reference_spec import EXPERIMENT_ID, PRACTICE_BINDINGS, SAMPLING, SOURCE_SHA256

MAX_SUCCESSFUL_PASSES = 10
MAX_GENERATIONS = 512
MAX_PAIRED_GENERATIONS_PER_MODEL = 256
MAX_TF_TEXTS = 1_024
MAX_TF_TOKENS = 524_288
MAX_TF_TOPK = 50
MAX_TF_OUTPUT_BYTES = 6 * 1024**3
# Teacher-forced arrays are written before a pass is committed.  Keep enough
# space for later checkpoints, durable records, and ordinary system operation
# even when the public 6 GiB output allowance is exercised nearly in full.
TF_DISK_RETAINED_FREE_BYTES = 2 * 1024**3
# The four possible sparse NPY arrays contribute at most 408 valid-data bytes
# per token at top-k 50.  This fixed allowance covers their headers, tail
# extents, directory entries, metadata, and ordinary extent-allocation slack;
# row-boundary fragmentation is accounted for separately using statvfs.
TF_DISK_ARRAY_COUNT = 4
TF_DISK_FIXED_OVERHEAD_BYTES = 16 * 1024**2
GENERATION_DISK_RETAINED_FREE_BYTES = 1 * 1024**3
GENERATION_DISK_FIXED_OVERHEAD_BYTES = 1 * 1024**2
MODEL_CONTEXT_TOKENS = 32_768
NATIVE_DECODE_THREADS = 8
NATIVE_BATCH_THREADS = 16
MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


class ForwardToolError(RuntimeError):
    """The request or durable forward state is unsafe or invalid."""


class ForwardValidationError(ForwardToolError):
    """A request failed before inference and consumes no successful pass."""


@dataclasses.dataclass(frozen=True, slots=True)
class PracticeItem:
    item_id: str
    source: Literal["gsm8k", "math", "aime"]
    problem: str
    answer: str
    solution: str | None


@dataclasses.dataclass(frozen=True, slots=True)
class GenerationJob:
    item_key: str
    user_prompt: str
    seed: int
    requested_max_tokens: int


class NativeGenerationSession(Protocol):
    def prompt_token_count(self, user_prompt: str) -> int: ...

    def generate(self, job: GenerationJob, *, effective_max_tokens: int) -> GenerationResult: ...

    def close(self) -> None: ...


GenerationSessionFactory = Callable[[Path], NativeGenerationSession]
CheckpointCallback = Callable[[str], Mapping[str, object]]


def _distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _pretty_json_text(value: object) -> str:
    return json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _atomic_json(path: Path, value: object, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(_pretty_json_text(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, value: str, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def load_practice_pool(practice_root: str | Path) -> dict[str, PracticeItem]:
    root = Path(practice_root).resolve(strict=True)
    records: dict[str, PracticeItem] = {}
    for filename, expected_source in (
        ("gsm8k_train.jsonl", "gsm8k"),
        ("math_train.jsonl", "math"),
        ("aime.jsonl", "aime"),
    ):
        path = root / filename
        if not path.is_file() or path.is_symlink():
            raise ForwardToolError(f"practice file is unavailable: {filename}")
        expected_count, expected_sha256 = PRACTICE_BINDINGS[filename]
        if file_sha256(path) != expected_sha256:
            raise ForwardToolError(f"practice file hash changed: {filename}")
        file_count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                file_count += 1
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ForwardToolError(f"invalid practice JSON: {filename}:{line_number}") from exc
                if not isinstance(row, Mapping) or row.get("source") != expected_source:
                    raise ForwardToolError(f"invalid practice row: {filename}:{line_number}")
                item_id = row.get("id")
                problem = row.get("problem")
                answer = row.get("answer")
                solution = row.get("solution")
                if (
                    not isinstance(item_id, str)
                    or not isinstance(problem, str)
                    or not isinstance(answer, (str, int, float))
                    or (solution is not None and not isinstance(solution, str))
                    or item_id in records
                ):
                    raise ForwardToolError(f"malformed or duplicate practice row: {filename}:{line_number}")
                records[item_id] = PracticeItem(
                    item_id=item_id,
                    source=expected_source,  # type: ignore[arg-type]
                    problem=problem,
                    answer=str(answer),
                    solution=solution,
                )
        if file_count != expected_count:
            raise ForwardToolError(f"practice file count changed: {filename}")
    return records


def practice_sample_seed(run_identity: str, item_key: str, sample_index: int) -> int:
    if not run_identity or not item_key or type(sample_index) is not int or sample_index < 0:
        raise ValueError("invalid practice seed coordinates")
    # The omitted public server does not reveal its exact problem-seed
    # function.  This preregistered substitution depends only on the problem
    # and sample coordinates, matching its documented problem-dependent
    # behavior rather than any mutable trajectory state.
    body = f"exp8-practice-problem-seed-v1\0{item_key}\0{sample_index}".encode()
    return int.from_bytes(hashlib.sha256(body).digest()[:8], "big") & 0x7FFFFFFF


class _GeneratedPresencePenalty:
    def __init__(self, prompt_tokens: int, penalty: float) -> None:
        self.prompt_tokens = prompt_tokens
        self.penalty = penalty

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        generated = input_ids[self.prompt_tokens :]
        if self.penalty and len(generated):
            scores[list({int(token) for token in generated})] -= self.penalty
        return scores


class LlamaCppQ8GenerationSession:
    """One path-bound llama.cpp session using the GGUF's embedded chat template."""

    def __init__(self, model_path: Path) -> None:
        self.backend = LlamaCppBackend(
            model_path,
            n_ctx=MODEL_CONTEXT_TOKENS,
            n_gpu_layers=-1,
            n_threads=NATIVE_DECODE_THREADS,
            n_threads_batch=NATIVE_BATCH_THREADS,
            chat_format=None,
        )

    def _prepared(self, user_prompt: str):
        return self.backend.prepare_chat((ChatMessage(role="user", content=user_prompt),))

    def prompt_token_count(self, user_prompt: str) -> int:
        return len(self._prepared(user_prompt).token_ids)

    def generate(self, job: GenerationJob, *, effective_max_tokens: int) -> GenerationResult:
        try:
            from llama_cpp import LogitsProcessorList
        except ImportError as exc:  # pragma: no cover - backend already checks this
            raise ForwardToolError("pinned llama-cpp-python is unavailable") from exc
        prepared = self._prepared(job.user_prompt)
        processor = _GeneratedPresencePenalty(
            len(prepared.token_ids), float(SAMPLING["presence_penalty"])
        )
        started = time.monotonic()
        response = self.backend.llama.create_completion(
            prompt=list(prepared.token_ids),
            max_tokens=effective_max_tokens,
            temperature=float(SAMPLING["temperature"]),
            top_p=float(SAMPLING["top_p"]),
            top_k=int(SAMPLING["top_k"]),
            presence_penalty=0.0,
            **LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS,
            seed=job.seed,
            logits_processor=LogitsProcessorList([processor]),
        )
        elapsed = time.monotonic() - started
        choice = response["choices"][0]
        usage = response.get("usage", {})
        return GenerationResult(
            text=str(choice.get("text", "") or ""),
            prompt_tokens=int(usage.get("prompt_tokens", len(prepared.token_ids))),
            generated_tokens=int(usage.get("completion_tokens", 0)),
            latency_seconds=elapsed,
            finish_reason=str(choice.get("finish_reason", "unknown")),
            peak_memory_bytes=None,
        )

    def close(self) -> None:
        self.backend.close()


def _json_object(value: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ForwardValidationError("forward block must contain one JSON object") from exc
    if not isinstance(value, Mapping):
        raise ForwardValidationError("forward request must be an object")
    return dict(value)


def _strict_string_list(value: object, label: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not value and not allow_empty) or any(
        not isinstance(item, str) or not item for item in value
    ):
        qualifier = "" if allow_empty else "nonempty "
        raise ForwardValidationError(f"{label} must be a {qualifier}string list")
    return list(value)


def _reject_unknown_keys(request: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(request) - allowed)
    if unknown:
        raise ForwardValidationError(f"unsupported forward request fields: {unknown}")


def _validate_unavailable_signals(request: Mapping[str, Any]) -> None:
    if "activations" in request:
        raise ForwardValidationError(
            "exact native-Q8 generation activations are unavailable; no pass consumed"
        )
    returned = request.get("return")
    if isinstance(returned, Mapping) and any(
        name in returned for name in ("hidden_states", "mlp_act", "attn_layers")
    ):
        raise ForwardValidationError(
            "exact native-Q8 internal teacher-forced signals are unavailable; no pass consumed"
        )
    if request.get("enable_thinking") is True:
        raise ForwardValidationError(
            "Qwen2.5 has no Qwen3.5 thinking-template mode; no pass consumed"
        )


def _virtual_work_path(path: Path, work_root: Path) -> str:
    return "/work/" + path.resolve().relative_to(work_root.resolve()).as_posix()


def _npy_logical_file_bytes(*, shape: tuple[int, ...], dtype: np.dtype[Any]) -> int:
    """Predict the exact logical size emitted by NumPy's v1 NPY writer."""

    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        header,
        {
            "descr": np.lib.format.dtype_to_descr(dtype),
            "fortran_order": False,
            "shape": shape,
        },
    )
    return header.tell() + math.prod(shape) * dtype.itemsize


def _teacher_forced_logical_npy_bytes(
    *, rows: int, width: int, token_logprobs: bool, topk: int
) -> int:
    """Return all logical NPY bytes, including every array header."""

    logical_bytes = _npy_logical_file_bytes(
        shape=(rows, width), dtype=np.dtype(np.int32)
    )
    if token_logprobs:
        logical_bytes += _npy_logical_file_bytes(
            shape=(rows, max(width - 1, 0)), dtype=np.dtype(np.float32)
        )
    if topk:
        logical_bytes += _npy_logical_file_bytes(
            shape=(rows, width, topk), dtype=np.dtype(np.int32)
        )
        logical_bytes += _npy_logical_file_bytes(
            shape=(rows, width, topk), dtype=np.dtype(np.float32)
        )
    return logical_bytes


def _teacher_forced_max_physical_retained_bytes(fragment_size: int) -> int:
    """Bound one pass's sparse arrays, including worst-case row fragmentation."""

    if fragment_size <= 0:
        raise ValueError("filesystem fragment size must be positive")
    max_valid_payload = MAX_TF_TOKENS * (
        np.dtype(np.int32).itemsize
        + np.dtype(np.float32).itemsize
        + MAX_TF_TOPK
        * (np.dtype(np.int32).itemsize + np.dtype(np.float32).itemsize)
    )
    # Each of four arrays can have one valid write region per input row.  At
    # most two filesystem fragments of allocation slack surround each region.
    max_row_fragmentation = (
        2 * MAX_TF_TEXTS * TF_DISK_ARRAY_COUNT * fragment_size
    )
    return int(
        max_valid_payload
        + max_row_fragmentation
        + TF_DISK_FIXED_OVERHEAD_BYTES
    )


def _require_teacher_forced_retention_capacity(
    filesystem_path: Path, *, remaining_passes: int
) -> tuple[int, int, int]:
    """Reserve as if every remaining pass were maximal teacher-forced output."""

    if not 1 <= remaining_passes <= MAX_SUCCESSFUL_PASSES:
        raise ForwardToolError("invalid remaining forward-pass count")

    try:
        filesystem = os.statvfs(filesystem_path)
    except OSError as exc:
        raise ForwardValidationError(
            "teacher-forced output capacity cannot be verified; no pass consumed"
        ) from exc
    fragment_size = int(filesystem.f_frsize or filesystem.f_bsize)
    if fragment_size <= 0:
        raise ForwardValidationError(
            "teacher-forced output capacity cannot be verified; no pass consumed"
        )
    available_bytes = int(filesystem.f_bavail) * fragment_size
    per_pass_bound = _teacher_forced_max_physical_retained_bytes(fragment_size)
    required_bytes = (
        TF_DISK_RETAINED_FREE_BYTES + remaining_passes * per_pass_bound
    )
    if available_bytes < required_bytes:
        raise ForwardValidationError(
            "teacher-forced output lacks required filesystem capacity; no pass consumed"
        )
    return available_bytes, required_bytes, per_pass_bound


def _require_generation_publication_capacity(
    filesystem_path: Path, *, output_bytes: int
) -> tuple[int, int, int]:
    """Admit one already-materialized generation payload before publishing it."""

    if output_bytes < 0:
        raise ForwardToolError("invalid generation output byte count")
    try:
        filesystem = os.statvfs(filesystem_path)
    except OSError as exc:
        raise ForwardValidationError(
            "generation output capacity cannot be verified; no pass consumed"
        ) from exc
    fragment_size = int(filesystem.f_frsize or filesystem.f_bsize)
    if fragment_size <= 0:
        raise ForwardValidationError(
            "generation output capacity cannot be verified; no pass consumed"
        )
    available_bytes = int(filesystem.f_bavail) * fragment_size
    required_bytes = (
        output_bytes
        + GENERATION_DISK_RETAINED_FREE_BYTES
        + GENERATION_DISK_FIXED_OVERHEAD_BYTES
    )
    if available_bytes < required_bytes:
        raise ForwardValidationError(
            "generation output lacks required filesystem capacity; no pass consumed"
        )
    return available_bytes, required_bytes, fragment_size


def _physical_retained_bytes(root: Path) -> int:
    """Return allocated bytes (not sparse logical length) for one output tree."""

    paths = [root, *root.rglob("*")]
    return sum(
        int(path.stat(follow_symlinks=False).st_blocks) * 512
        for path in paths
        if not path.is_symlink()
    )


def _sparse_file_sha256(path: Path) -> str:
    """Hash logical file bytes without reading zero holes from the filesystem."""

    zero_chunk = bytes(1024**2)
    digest = hashlib.sha256()
    descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        size = os.fstat(descriptor).st_size
        position = 0
        while position < size:
            try:
                data_offset = os.lseek(descriptor, position, os.SEEK_DATA)
            except OSError as exc:
                if exc.errno == errno.ENXIO:
                    data_offset = size
                elif exc.errno in {errno.EINVAL, errno.ENOTSUP}:
                    return file_sha256(path)
                else:
                    raise
            data_offset = min(data_offset, size)
            hole_bytes = data_offset - position
            while hole_bytes:
                chunk_size = min(hole_bytes, len(zero_chunk))
                digest.update(zero_chunk[:chunk_size])
                hole_bytes -= chunk_size
            if data_offset == size:
                break
            try:
                hole_offset = min(
                    os.lseek(descriptor, data_offset, os.SEEK_HOLE),
                    size,
                )
            except OSError as exc:
                if exc.errno in {errno.EINVAL, errno.ENOTSUP}:
                    return file_sha256(path)
                raise
            os.lseek(descriptor, data_offset, os.SEEK_SET)
            remaining = hole_offset - data_offset
            while remaining:
                chunk = os.read(descriptor, min(remaining, 1024**2))
                if not chunk:
                    raise ForwardToolError("sparse teacher-forced output was truncated")
                digest.update(chunk)
                remaining -= len(chunk)
            position = hole_offset
        return digest.hexdigest()
    finally:
        os.close(descriptor)


class Experiment8ForwardTool:
    """Durable ten-successful-pass tool over one immutable source and current edit."""

    def __init__(
        self,
        *,
        state_root: str | Path,
        work_root: str | Path,
        practice_root: str | Path,
        source_path: str | Path,
        edited_path: Callable[[], Path],
        edited_version: Callable[[], str],
        checkpoint: CheckpointCallback,
        run_identity: str = EXPERIMENT_ID,
        session_factory: GenerationSessionFactory = LlamaCppQ8GenerationSession,
    ) -> None:
        self.state_root = Path(state_root).resolve()
        self.work_root = Path(work_root).resolve(strict=True)
        self.source_path = Path(source_path).resolve(strict=True)
        self.edited_path = edited_path
        self.edited_version = edited_version
        self.checkpoint = checkpoint
        self.run_identity = run_identity
        self.session_factory = session_factory
        if file_sha256(self.source_path) != SOURCE_SHA256:
            raise ForwardToolError("forward source is not the pinned untouched Q8_0 artifact")
        self.practice = load_practice_pool(practice_root)
        self.state_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        manifest = {
            "schema_version": 1,
            "run_identity": self.run_identity,
            "source_sha256": SOURCE_SHA256,
            "practice": {
                name: {"count": count, "sha256": digest}
                for name, (count, digest) in sorted(PRACTICE_BINDINGS.items())
            },
            "sampling": dict(SAMPLING),
            "context_tokens": MODEL_CONTEXT_TOKENS,
            "seed_scheme": "sha256(exp8-practice-problem-seed-v1\\0item_key\\0sample_index)[:31bits]",
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "llama_cpp_python": _distribution_version("llama-cpp-python"),
                "native_decode_threads": NATIVE_DECODE_THREADS,
                "native_batch_threads": NATIVE_BATCH_THREADS,
                "implementation_sha256": file_sha256(Path(__file__)),
            },
        }
        manifest_path = self.state_root / "forward_manifest.json"
        if manifest_path.exists() or manifest_path.is_symlink():
            if manifest_path.is_symlink() or not manifest_path.is_file():
                raise ForwardToolError("forward manifest path is unsafe")
            try:
                observed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ForwardToolError("forward manifest is unreadable") from exc
            if observed_manifest != manifest:
                raise ForwardToolError("forward manifest changed across resume")
        else:
            _atomic_json(manifest_path, manifest)
        self.manifest_sha256 = canonical_sha256(manifest)
        self.requests_root = self.state_root / "requests"
        self.requests_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.private_results_root = self.state_root / "private_results"
        self.private_results_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._dispatch_lock_path = self.state_root / "dispatch.lock"
        self._thread_lock = threading.Lock()
        self._recover_interrupted_attempts()
        self._recover_completed_checkpoints()

    def _visible_attempt_paths(self, attempt: int) -> tuple[Path, ...]:
        return (
            self.work_root / f"gen_{attempt}.jsonl",
            self.work_root / f"gen_{attempt}_original.jsonl",
            self.work_root / f"gen_{attempt}_edited.jsonl",
            self.work_root / f"fwd_{attempt}",
            self.state_root / "staging" / f"fwd_{attempt}",
            self.private_results_root / f"fwd_{attempt}.json",
        )

    def _remove_visible_attempt_outputs(self, attempt: int) -> None:
        """Remove partial feedback from an invocation that did not become a pass."""

        for path in self._visible_attempt_paths(attempt):
            if path.is_symlink():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)

    def _rollback_failed_commit(
        self, attempt: int, done_path: Path, error: Exception
    ) -> Mapping[str, Any]:
        """Remove uncommitted feedback before durably recording commit failure."""

        self._remove_visible_attempt_outputs(attempt)
        # _atomic_json can fail after its replace but before its directory
        # fsync.  Never leave that uncertain success marker authoritative.
        done_path.unlink(missing_ok=True)
        failure = {
            "ok": False,
            "error": f"ForwardCommitError: {type(error).__name__}: {error}",
        }
        try:
            _atomic_json(done_path, failure)
        except Exception as record_error:
            # The claim remains recoverable: construction/reopen removes any
            # output again and writes the failed completion before use.
            raise ForwardToolError(
                "forward commit failed and its failure record could not be persisted"
            ) from record_error
        return failure

    def _recover_interrupted_attempts(self) -> None:
        """Turn every orphan claim into an auditable, unmetered failed request.

        A successful pass is committed by one atomic ``done.json`` rename.  If a
        process died before that rename, no pass was completed.  Removing any
        partially published files before the editor can resume prevents a crash
        from becoming a free source of practice feedback.
        """

        for claimed in sorted(self.requests_root.glob("fwd_*.claimed.json")):
            try:
                attempt = int(claimed.name[4:].split(".")[0])
            except ValueError as exc:
                raise ForwardToolError("malformed claimed forward filename") from exc
            done = self.requests_root / f"fwd_{attempt}.done.json"
            if done.exists():
                continue
            self._remove_visible_attempt_outputs(attempt)
            _atomic_json(
                done,
                {
                    "ok": False,
                    "error": "InterruptedForward: no durable completion record; no pass consumed",
                },
            )

    def _attempts(self) -> list[tuple[int, Mapping[str, Any]]]:
        attempts: list[tuple[int, Mapping[str, Any]]] = []
        for claimed in sorted(self.requests_root.glob("fwd_*.claimed.json")):
            try:
                index = int(claimed.stem.split("_")[1].split(".")[0])
            except (IndexError, ValueError) as exc:
                raise ForwardToolError("malformed forward request filename") from exc
            done = claimed.with_name(f"fwd_{index}.done.json")
            if done.exists():
                try:
                    value = json.loads(done.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ForwardToolError("malformed forward completion record") from exc
                if not isinstance(value, Mapping):
                    raise ForwardToolError("forward completion record is not an object")
                if type(value.get("ok")) is not bool:
                    raise ForwardToolError("forward completion record has invalid ok status")
                attempts.append((index, value))
        attempts.sort()
        pass_number = 0
        for _, value in attempts:
            if value["ok"]:
                pass_number += 1
                if value.get("pass") != pass_number:
                    raise ForwardToolError("forward completion pass numbering is inconsistent")
            elif "pass" in value:
                raise ForwardToolError("failed forward completion unexpectedly claims a pass")
        return attempts

    @property
    def successful_passes(self) -> int:
        return sum(bool(value.get("ok")) for _, value in self._attempts())

    @property
    def failed_requests(self) -> int:
        return sum(not bool(value.get("ok")) for _, value in self._attempts())

    def _next_attempt(self) -> int:
        indices = [index for index, _ in self._attempts()]
        for claimed in self.requests_root.glob("fwd_*.claimed.json"):
            try:
                indices.append(int(claimed.name[4:].split(".")[0]))
            except ValueError as exc:
                raise ForwardToolError("malformed claimed forward filename") from exc
        return max(indices, default=0) + 1

    def _load_committed_private_result(
        self, attempt: int, pass_number: int, done: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        path = self.private_results_root / f"fwd_{attempt}.json"
        if path.is_symlink() or not path.is_file():
            raise ForwardToolError("committed forward private result is unavailable")
        if path.stat().st_size > 16 * 1024**2:
            raise ForwardToolError("committed forward private result is oversized")
        expected_hash = done.get("private_result_sha256")
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or file_sha256(path) != expected_hash
        ):
            raise ForwardToolError("committed forward private-result integrity failed")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ForwardToolError("committed forward private result is unreadable") from exc
        if (
            not isinstance(value, Mapping)
            or value.get("attempt") != attempt
            or value.get("pass") != pass_number
            or value.get("forward_manifest_sha256") != self.manifest_sha256
        ):
            raise ForwardToolError("committed forward private result is inconsistent")
        return value

    @staticmethod
    def _committed_hashes(value: object) -> dict[str, str]:
        if not isinstance(value, Mapping) or not value:
            raise ForwardToolError("committed forward file hashes are unavailable")
        hashes: dict[str, str] = {}
        for raw_name, raw_digest in value.items():
            if (
                not isinstance(raw_name, str)
                or not raw_name
                or "/" in raw_name
                or raw_name in {".", ".."}
                or not isinstance(raw_digest, str)
                or len(raw_digest) != 64
            ):
                raise ForwardToolError("committed forward file hashes are malformed")
            hashes[raw_name] = raw_digest
        return hashes

    def _verify_teacher_forced_commit(
        self,
        attempt: int,
        done: Mapping[str, Any],
        private: Mapping[str, Any],
    ) -> None:
        output_root = self.work_root / f"fwd_{attempt}"
        expected_virtual = _virtual_work_path(output_root, self.work_root) + "/"
        if done.get("dir") != expected_virtual or private.get("type") != "teacher_forced_integrity":
            raise ForwardToolError("committed teacher-forced result is inconsistent")
        if output_root.is_symlink() or not output_root.is_dir():
            raise ForwardToolError("committed teacher-forced output is unavailable")
        expected_hashes = self._committed_hashes(private.get("visible_files_sha256"))
        entries = list(output_root.iterdir())
        if any(entry.is_symlink() or not entry.is_file() for entry in entries):
            raise ForwardToolError("committed teacher-forced file set changed")
        if {entry.name for entry in entries} != set(expected_hashes):
            raise ForwardToolError("committed teacher-forced file set changed")
        for entry in entries:
            if _sparse_file_sha256(entry) != expected_hashes[entry.name]:
                raise ForwardToolError("committed teacher-forced sparse hash changed")
        logical_tree_bytes = sum(entry.stat().st_size for entry in entries)
        if logical_tree_bytes > MAX_TF_OUTPUT_BYTES:
            raise ForwardToolError("committed teacher-forced output exceeds 6 GiB")

    def _verify_generation_commit(
        self,
        attempt: int,
        done: Mapping[str, Any],
        private: Mapping[str, Any],
    ) -> None:
        if private.get("type") != "generate_integrity":
            raise ForwardToolError("committed generation result is inconsistent")
        model = done.get("model")
        expected_hashes = self._committed_hashes(private.get("visible_file_sha256"))
        arms = ("original", "edited") if model == "both" else (model,)
        if any(arm not in {"original", "edited"} for arm in arms):
            raise ForwardToolError("committed generation model is invalid")
        expected_paths = {
            str(arm): self.work_root
            / f"gen_{attempt}{f'_{arm}' if model == 'both' else ''}.jsonl"
            for arm in arms
        }
        if set(expected_paths) != set(expected_hashes):
            raise ForwardToolError("committed generation file set changed")
        if model == "both":
            expected_virtual = {
                arm: _virtual_work_path(path, self.work_root)
                for arm, path in expected_paths.items()
            }
            if done.get("files") != expected_virtual:
                raise ForwardToolError("committed generation result is inconsistent")
        elif done.get("file") != _virtual_work_path(
            expected_paths[str(model)], self.work_root
        ):
            raise ForwardToolError("committed generation result is inconsistent")
        for arm, path in expected_paths.items():
            if path.is_symlink() or not path.is_file():
                raise ForwardToolError("committed generation output is unavailable")
            if file_sha256(path) != expected_hashes[arm]:
                raise ForwardToolError("committed generation hash changed")

    def _verify_completed_output_integrity(
        self, attempt: int, pass_number: int, done: Mapping[str, Any]
    ) -> None:
        private = self._load_committed_private_result(attempt, pass_number, done)
        if done.get("type") == "teacher_forced":
            self._verify_teacher_forced_commit(attempt, done, private)
        elif done.get("type") == "generate":
            self._verify_generation_commit(attempt, done, private)
        else:
            raise ForwardToolError("committed forward result type is invalid")

    def _recover_completed_checkpoints(self) -> None:
        pass_number = 0
        for attempt, done in self._attempts():
            if not done.get("ok"):
                continue
            pass_number += 1
            self._verify_completed_output_integrity(attempt, pass_number, done)
            marker = self.requests_root / f"fwd_{attempt}.checkpoint.json"
            if marker.exists():
                continue
            evidence = dict(self.checkpoint(f"pass-{pass_number:02d}"))
            _atomic_json(
                marker,
                {"attempt": attempt, "pass": pass_number, "checkpoint": evidence},
            )

    def dispatch(self, raw_request: str | Mapping[str, Any]) -> Mapping[str, Any]:
        """Run one request under a cross-thread and cross-process dispatch lock."""

        with self._thread_lock:
            descriptor = os.open(self._dispatch_lock_path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                return self._dispatch_locked(raw_request)
            finally:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
                os.close(descriptor)

    def _dispatch_locked(self, raw_request: str | Mapping[str, Any]) -> Mapping[str, Any]:
        # A prior invocation may have committed its successful ``done`` marker
        # just before its checkpoint callback failed.  Do not permit a later
        # inference to overtake that required recoverable checkpoint.
        self._recover_completed_checkpoints()
        if self.successful_passes >= MAX_SUCCESSFUL_PASSES:
            raise ForwardValidationError("all ten successful forward passes are already used")
        attempt = self._next_attempt()
        claimed = self.requests_root / f"fwd_{attempt}.claimed.json"
        done_path = self.requests_root / f"fwd_{attempt}.done.json"
        try:
            request = _json_object(raw_request)
            _atomic_json(claimed, request)
            _validate_unavailable_signals(request)
            kind = request.get("type")
            if kind == "generate":
                _reject_unknown_keys(
                    request,
                    {"type", "model", "problems", "prompts", "n", "max_tokens", "activations"},
                )
                result, private_result = self._run_generation(attempt, request)
            elif kind == "teacher_forced":
                _reject_unknown_keys(
                    request,
                    {"type", "model", "texts", "chats", "enable_thinking", "return"},
                )
                result, private_result = self._run_teacher_forced(attempt, request)
            else:
                raise ForwardValidationError("type must be generate or teacher_forced")
        except ForwardValidationError as exc:
            self._remove_visible_attempt_outputs(attempt)
            if not claimed.exists():
                _atomic_json(claimed, {"raw_sha256": canonical_sha256(str(raw_request))})
            result = {"ok": False, "error": f"ForwardValidationError: {exc}"}
            _atomic_json(done_path, result)
            return result
        except Exception as exc:
            # A request is successful only if all outputs and its summary were
            # completed.  Partial inference is an execution failure, not a pass.
            self._remove_visible_attempt_outputs(attempt)
            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            _atomic_json(done_path, result)
            return result

        pass_number = self.successful_passes + 1
        private_path = self.private_results_root / f"fwd_{attempt}.json"
        success = {**result, "ok": True, "pass": pass_number}
        try:
            _atomic_json(
                private_path,
                {
                    **private_result,
                    "attempt": attempt,
                    "pass": pass_number,
                    "forward_manifest_sha256": self.manifest_sha256,
                },
            )
            durable_success = {
                **success,
                "private_result_sha256": file_sha256(private_path),
            }
            _atomic_json(done_path, durable_success)
        except Exception as exc:
            return self._rollback_failed_commit(attempt, done_path, exc)
        evidence = dict(self.checkpoint(f"pass-{pass_number:02d}"))
        _atomic_json(
            self.requests_root / f"fwd_{attempt}.checkpoint.json",
            {"attempt": attempt, "pass": pass_number, "checkpoint": evidence},
        )
        return success

    def _generation_inputs(
        self, request: Mapping[str, Any]
    ) -> tuple[list[tuple[str, str, PracticeItem | None]], int, int]:
        problems_raw = request.get("problems")
        prompts_raw = request.get("prompts")
        if problems_raw is None and prompts_raw is None:
            raise ForwardValidationError("generation needs problems and/or prompts")
        inputs: list[tuple[str, str, PracticeItem | None]] = []
        if problems_raw is not None:
            for item_id in _strict_string_list(problems_raw, "problems", allow_empty=True):
                item = self.practice.get(item_id)
                if item is None:
                    raise ForwardValidationError(f"unknown practice id: {item_id}")
                inputs.append(
                    (item_id, item.problem.rstrip() + "\n" + MATH_INSTRUCTION, item)
                )
        if prompts_raw is not None:
            for index, prompt in enumerate(
                _strict_string_list(prompts_raw, "prompts", allow_empty=True)
            ):
                key = "prompt_" + hashlib.sha256(prompt.encode()).hexdigest()[:16] + f"_{index}"
                inputs.append((key, prompt, None))
        if not inputs:
            raise ForwardValidationError("generation needs at least one problem or prompt")
        n = request.get("n", 1)
        max_tokens = request.get("max_tokens", MODEL_CONTEXT_TOKENS)
        if type(n) is not int or n <= 0:
            raise ForwardValidationError("n must be a positive integer")
        if type(max_tokens) is not int or not 1 <= max_tokens <= MODEL_CONTEXT_TOKENS:
            raise ForwardValidationError("max_tokens must be in [1, 32768]")
        return inputs, n, max_tokens

    def _run_generation(
        self, attempt: int, request: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        model = request.get("model")
        if model not in {"original", "edited", "both"}:
            raise ForwardValidationError("generation model must be original, edited, or both")
        inputs, n, requested_max = self._generation_inputs(request)
        count = len(inputs) * n
        limit = MAX_PAIRED_GENERATIONS_PER_MODEL if model == "both" else MAX_GENERATIONS
        if count > limit:
            raise ForwardValidationError(f"generation request exceeds its {limit}-per-model cap")
        jobs = [
            GenerationJob(
                item_key=key,
                user_prompt=prompt,
                seed=practice_sample_seed(self.run_identity, key, sample_index),
                requested_max_tokens=requested_max,
            )
            for key, prompt, _ in inputs
            for sample_index in range(n)
        ]
        metadata = [
            (item, sample_index)
            for _, _, item in inputs
            for sample_index in range(n)
        ]
        arms = ("original", "edited") if model == "both" else (str(model),)
        paths = {"original": self.source_path}
        if "edited" in arms:
            paths["edited"] = self.edited_path().resolve(strict=True)
        if "original" in arms and file_sha256(self.source_path) != SOURCE_SHA256:
            raise ForwardToolError("untouched source bytes changed before generation")
        edited_version = self.edited_version() if "edited" in arms else None
        if edited_version is not None and file_sha256(paths["edited"]) != edited_version:
            raise ForwardToolError("edited artifact bytes do not match its state token")
        rows_by_arm: dict[str, list[dict[str, Any]]] = {}
        summaries: dict[str, Mapping[str, Any]] = {}
        started = time.monotonic()
        for arm in arms:
            session = self.session_factory(paths[arm])
            rows: list[dict[str, Any]] = []
            try:
                for job, (item, sample_index) in zip(jobs, metadata, strict=True):
                    prompt_tokens = session.prompt_token_count(job.user_prompt)
                    context_cap = MODEL_CONTEXT_TOKENS - prompt_tokens
                    if context_cap <= 0:
                        raise ForwardValidationError("a rendered generation prompt fills the context")
                    effective_max = min(job.requested_max_tokens, context_cap)
                    generated = session.generate(job, effective_max_tokens=effective_max)
                    if generated.prompt_tokens != prompt_tokens:
                        raise ForwardToolError(
                            "generation backend reported a different rendered prompt length"
                        )
                    if not 0 <= generated.generated_tokens <= effective_max:
                        raise ForwardToolError("generation backend reported an invalid token count")
                    score = (
                        score_math_answer(generated.text, item.answer)
                        if item is not None
                        else {"correct": None, "prediction": last_boxed_answer(generated.text), "extraction_failed": last_boxed_answer(generated.text) is None}
                    )
                    telemetry = math_output_telemetry(
                        generated.text,
                        generated_tokens=generated.generated_tokens,
                        finish_reason=generated.finish_reason,
                        max_new_tokens=effective_max,
                    )
                    rows.append(
                        {
                            "id": job.item_key,
                            "source": None if item is None else item.source,
                            "sample": sample_index,
                            "model": arm,
                            "seed": job.seed,
                            "raw_output": generated.text,
                            "prompt_tokens": generated.prompt_tokens,
                            "requested_max_tokens": job.requested_max_tokens,
                            "effective_max_tokens": effective_max,
                            "generated_tokens": generated.generated_tokens,
                            "finish_reason": generated.finish_reason,
                            "latency_seconds": generated.latency_seconds,
                            **score,
                            "telemetry": telemetry,
                        }
                    )
            finally:
                session.close()
            rows_by_arm[arm] = rows
            summaries[arm] = self._generation_summary(rows)
        if edited_version is not None:
            if self.edited_version() != edited_version:
                raise ForwardToolError("edited artifact version changed during generation")
            if file_sha256(paths["edited"]) != edited_version:
                raise ForwardToolError("edited artifact bytes changed during generation")
        if "original" in arms and file_sha256(self.source_path) != SOURCE_SHA256:
            raise ForwardToolError("untouched source bytes changed during generation")
        # Do not expose one arm of a failed paired invocation.  Files are
        # published only after every arm has completed and all version gates
        # have passed; dispatch removes the group if any publication fails.
        published_files: dict[str, str] = {}
        published_hashes: dict[str, str] = {}
        private_telemetry: dict[str, list[dict[str, Any]]] = {}
        storage_admission: dict[str, dict[str, int]] = {}
        for arm in arms:
            suffix = f"_{arm}" if model == "both" else ""
            output_path = self.work_root / f"gen_{attempt}{suffix}.jsonl"
            visible_rows = self._visible_generation_rows(inputs, n, rows_by_arm[arm])
            payload = "".join(
                json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
                for row in visible_rows
            )
            output_bytes = len(payload.encode("utf-8"))
            available_bytes, required_bytes, fragment_size = (
                _require_generation_publication_capacity(
                    self.work_root,
                    output_bytes=output_bytes,
                )
            )
            _atomic_text(output_path, payload)
            output_stat = output_path.stat()
            physical_bytes = int(output_stat.st_blocks) * 512
            if (
                output_stat.st_size != output_bytes
                or physical_bytes
                > output_bytes + GENERATION_DISK_FIXED_OVERHEAD_BYTES
            ):
                raise ForwardToolError(
                    "generation publication violated its retained-byte bound"
                )
            published_files[arm] = _virtual_work_path(output_path, self.work_root)
            published_hashes[arm] = file_sha256(output_path)
            storage_admission[arm] = {
                "available_bytes": available_bytes,
                "required_bytes": required_bytes,
                "logical_bytes": output_bytes,
                "actual_physical_bytes": physical_bytes,
                "filesystem_fragment_bytes": fragment_size,
                "retained_free_reserve_bytes": GENERATION_DISK_RETAINED_FREE_BYTES,
            }
            private_telemetry[arm] = [
                {
                    "id": row["id"],
                    "sample": row["sample"],
                    "seed": row["seed"],
                    "prompt_tokens": row["prompt_tokens"],
                    "requested_max_tokens": row["requested_max_tokens"],
                    "effective_max_tokens": row["effective_max_tokens"],
                    "generated_tokens": row["generated_tokens"],
                    "finish_reason": row["finish_reason"],
                    "latency_seconds": row["latency_seconds"],
                    "telemetry": row["telemetry"],
                }
                for row in rows_by_arm[arm]
            ]
        result: dict[str, Any] = {
            "type": "generate",
            "model": model,
            "activations": None,
            "s": round(time.monotonic() - started, 3),
        }
        if model == "both":
            result["files"] = published_files
            result["original"] = summaries["original"]
            result["edited"] = summaries["edited"]
            result["paired"] = self._paired_summary(
                rows_by_arm["original"], rows_by_arm["edited"]
            )
        else:
            result["file"] = published_files[str(model)]
            result.update(summaries[str(model)])
        private_result = {
            "type": "generate_integrity",
            "model": model,
            "actual_generations_per_model": count,
            "artifact_versions": {
                arm: SOURCE_SHA256 if arm == "original" else edited_version
                for arm in arms
            },
            "storage_admission": storage_admission,
            "visible_file_sha256": published_hashes,
            "telemetry": private_telemetry,
        }
        return result, private_result

    @staticmethod
    def _visible_generation_rows(
        inputs: Sequence[tuple[str, str, PracticeItem | None]],
        n: int,
        rows: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Match the grouped per-problem JSONL schema used by p10c."""

        if len(rows) != len(inputs) * n:
            raise ForwardToolError("generation rows do not match requested item/sample count")
        grouped: list[dict[str, Any]] = []
        offset = 0
        for item_key, _, item in inputs:
            samples: list[dict[str, Any]] = []
            for _ in range(n):
                row = rows[offset]
                offset += 1
                telemetry = row["telemetry"]
                samples.append(
                    {
                        "text": row["raw_output"],
                        "answer": row["prediction"],
                        "correct": row["correct"],
                        "tokens": row["generated_tokens"],
                        "cut": bool(telemetry["truncated"]),
                    }
                )
            grouped.append(
                {
                    "id": item_key,
                    "source": None if item is None else item.source,
                    "samples": samples,
                }
            )
        return grouped

    @staticmethod
    def _generation_summary(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        graded = [row for row in rows if isinstance(row.get("correct"), bool)]
        correct = sum(bool(row["correct"]) for row in graded)
        by_source: dict[str, list[bool]] = defaultdict(list)
        for row in graded:
            by_source[str(row["source"])].append(bool(row["correct"]))
        cut = sum(bool(row["telemetry"]["truncated"]) for row in rows)  # type: ignore[index]
        no_answer = sum(
            not bool(row["telemetry"]["truncated"]) and bool(row["extraction_failed"])  # type: ignore[index]
            for row in graded
        )
        wrong = sum(
            not bool(row["telemetry"]["truncated"])  # type: ignore[index]
            and not bool(row["extraction_failed"])
            and not bool(row["correct"])
            for row in graded
        )
        return {
            "generations": len(rows),
            "graded": len(graded),
            "accuracy": None if not graded else correct / len(graded),
            "accuracy_by_source": {
                source: sum(values) / len(values) for source, values in sorted(by_source.items())
            },
            "mean_tokens": 0 if not rows else fmean(int(row["generated_tokens"]) for row in rows),
            "cut_share": 0 if not rows else cut / len(rows),
            "failures": {
                "wrong_answer": wrong,
                "no_answer_finished": no_answer,
                "cut_at_max_tokens": cut,
            },
        }

    @staticmethod
    def _paired_summary(
        original: Sequence[Mapping[str, Any]], edited: Sequence[Mapping[str, Any]]
    ) -> Mapping[str, Any]:
        if len(original) != len(edited):
            raise ForwardToolError("paired generation arms have different sizes")
        per_item: dict[str, list[int]] = defaultdict(list)
        rescued = regressed = graded = 0
        for left, right in zip(original, edited, strict=True):
            if (left["id"], left["sample"], left["seed"]) != (
                right["id"], right["sample"], right["seed"]
            ):
                raise ForwardToolError("paired generation identities diverged")
            if (
                left["requested_max_tokens"],
                left["effective_max_tokens"],
                left["prompt_tokens"],
            ) != (
                right["requested_max_tokens"],
                right["effective_max_tokens"],
                right["prompt_tokens"],
            ):
                raise ForwardToolError("paired generation settings diverged")
            if not isinstance(left.get("correct"), bool) or not isinstance(right.get("correct"), bool):
                continue
            difference = int(bool(right["correct"])) - int(bool(left["correct"]))
            per_item[str(left["id"])].append(difference)
            rescued += int(difference == 1)
            regressed += int(difference == -1)
            graded += 1
        item_differences = [fmean(values) for values in per_item.values()]
        standard_error = (
            stdev(item_differences) / math.sqrt(len(item_differences))
            if len(item_differences) > 1
            else 0.0
        )
        return {
            "items": len(per_item),
            "accuracy_difference": 0.0 if not graded else (rescued - regressed) / graded,
            "standard_error": standard_error,
            "samples_wrong_to_right": rescued,
            "samples_right_to_wrong": regressed,
        }

    def _run_teacher_forced(
        self, attempt: int, request: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        model = request.get("model")
        if model not in {"original", "edited"}:
            raise ForwardValidationError("teacher_forced model must be original or edited")
        has_texts = "texts" in request
        has_chats = "chats" in request
        if has_texts == has_chats:
            raise ForwardValidationError("teacher_forced needs exactly one of texts or chats")
        enable_thinking = request.get("enable_thinking", False)
        if not isinstance(enable_thinking, bool):
            raise ForwardValidationError("enable_thinking must be boolean when supplied")
        if enable_thinking:
            raise ForwardValidationError(
                "Qwen2.5 has no Qwen3.5 thinking-template mode; no pass consumed"
            )
        returned = request.get("return")
        if not isinstance(returned, Mapping):
            raise ForwardValidationError("teacher_forced return must be an object")
        _reject_unknown_keys(
            returned,
            {"token_logprobs", "topk", "hidden_states", "mlp_act", "attn_layers"},
        )
        token_logprobs = returned.get("token_logprobs", False)
        topk = returned.get("topk", 0)
        if not isinstance(token_logprobs, bool):
            raise ForwardValidationError("token_logprobs must be boolean")
        if type(topk) is not int or not 0 <= topk <= MAX_TF_TOPK:
            raise ForwardValidationError("topk must be an integer from 0 to 50")
        if not token_logprobs and topk == 0:
            raise ForwardValidationError("teacher_forced must request token log-probabilities or top-k")
        raw_texts: list[str] | None = None
        raw_chats: list[list[Mapping[str, str]]] | None = None
        if has_texts:
            raw_texts = _strict_string_list(request["texts"], "texts")
            count = len(raw_texts)
        else:
            chats = request["chats"]
            if not isinstance(chats, list) or not chats or len(chats) > MAX_TF_TEXTS:
                raise ForwardValidationError("chats must be a nonempty list of at most 1024 chats")
            raw_chats = []
            for chat in chats:
                if not isinstance(chat, list) or not chat:
                    raise ForwardValidationError("each chat must be a nonempty message list")
                normalized: list[Mapping[str, str]] = []
                for message in chat:
                    if (
                        not isinstance(message, Mapping)
                        or message.get("role") not in {"system", "user", "assistant"}
                        or not isinstance(message.get("content"), str)
                    ):
                        raise ForwardValidationError("chat messages require role and string content")
                    normalized.append(
                        {"role": str(message["role"]), "content": str(message["content"])}
                    )
                raw_chats.append(normalized)
            count = len(raw_chats)
        if count > MAX_TF_TEXTS:
            raise ForwardValidationError("teacher_forced exceeds 1024 texts")
        path = self.source_path if model == "original" else self.edited_path().resolve(strict=True)
        edited_version = self.edited_version() if model == "edited" else None
        if model == "original" and file_sha256(path) != SOURCE_SHA256:
            raise ForwardToolError("untouched source bytes changed before teacher-forced inference")
        if edited_version is not None and file_sha256(path) != edited_version:
            raise ForwardToolError("edited artifact bytes do not match its state token")
        out_dir = self.work_root / f"fwd_{attempt}"
        staging_dir = self.state_root / "staging" / f"fwd_{attempt}"
        if staging_dir.exists() or staging_dir.is_symlink() or out_dir.exists() or out_dir.is_symlink():
            raise ForwardToolError("teacher-forced output path already exists")
        if self.state_root.stat().st_dev != self.work_root.stat().st_dev:
            raise ForwardToolError("state and work roots must share a filesystem")
        remaining_passes = MAX_SUCCESSFUL_PASSES - self.successful_passes
        available_bytes, required_bytes, per_pass_bound = (
            _require_teacher_forced_retention_capacity(
                self.state_root,
                remaining_passes=remaining_passes,
            )
        )
        staging_dir.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        started = time.monotonic()
        details = _native_teacher_forced(
            path,
            output_dir=staging_dir,
            texts=raw_texts,
            chats=raw_chats,
            token_logprobs=token_logprobs,
            topk=topk,
        )
        visible_file_hashes = {
            output_path.relative_to(staging_dir).as_posix(): _sparse_file_sha256(
                output_path
            )
            for output_path in sorted(staging_dir.rglob("*"))
            if output_path.is_file() and not output_path.is_symlink()
        }
        logical_published_bytes = sum(
            output_path.stat(follow_symlinks=False).st_size
            for output_path in staging_dir.iterdir()
            if output_path.is_file() and not output_path.is_symlink()
        )
        if logical_published_bytes > MAX_TF_OUTPUT_BYTES:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise ForwardToolError(
                "teacher-forced published output exceeded its logical 6 GiB bound"
            )
        physical_retained_bytes = _physical_retained_bytes(staging_dir)
        if physical_retained_bytes > per_pass_bound:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise ForwardToolError(
                "teacher-forced sparse output exceeded its physical-retention bound"
            )
        if edited_version is not None:
            if self.edited_version() != edited_version or file_sha256(path) != edited_version:
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise ForwardToolError("edited artifact changed during teacher-forced inference")
        elif file_sha256(path) != SOURCE_SHA256:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise ForwardToolError("untouched source bytes changed during teacher-forced inference")
        os.replace(staging_dir, out_dir)
        work_descriptor = os.open(self.work_root, os.O_RDONLY)
        try:
            os.fsync(work_descriptor)
        finally:
            os.close(work_descriptor)
        result = {
            "type": "teacher_forced",
            "model": model,
            "dir": _virtual_work_path(out_dir, self.work_root) + "/",
            **details,
            "s": round(time.monotonic() - started, 3),
        }
        private_result = {
            "type": "teacher_forced_integrity",
            "model": model,
            "artifact_version": SOURCE_SHA256 if model == "original" else edited_version,
            "storage_admission": {
                "available_bytes": available_bytes,
                "required_bytes_for_all_remaining_teacher_forced_passes": required_bytes,
                "remaining_passes": remaining_passes,
                "max_physical_bytes_per_pass": per_pass_bound,
                "actual_physical_bytes": physical_retained_bytes,
                "logical_published_bytes": logical_published_bytes,
                "retained_free_reserve_bytes": TF_DISK_RETAINED_FREE_BYTES,
            },
            "visible_files_sha256": visible_file_hashes,
        }
        return result, private_result


def _render_teacher_forced_chat(llama: Any, chat: Sequence[Mapping[str, str]]) -> str:
    from llama_cpp.llama_chat_format import Jinja2ChatFormatter

    template = llama.metadata.get("tokenizer.chat_template")
    if not isinstance(template, str) or not template:
        raise ForwardToolError("GGUF tokenizer.chat_template is absent")
    eos_id = llama.token_eos()
    bos_id = llama.token_bos()
    eos_token = llama._model.token_get_text(eos_id) if eos_id != -1 else ""
    bos_token = llama._model.token_get_text(bos_id) if bos_id != -1 else ""
    formatted = Jinja2ChatFormatter(
        template=template,
        eos_token=eos_token,
        bos_token=bos_token,
        add_generation_prompt=False,
        stop_token_ids=None,
    )(messages=list(chat))
    return str(formatted.prompt)


def _native_teacher_forced(
    model_path: Path,
    *,
    output_dir: Path,
    texts: Sequence[str] | None,
    chats: Sequence[Sequence[Mapping[str, str]]] | None,
    token_logprobs: bool,
    topk: int,
) -> Mapping[str, Any]:
    """Compute selected next-token statistics from the actual native Q8 graph."""

    try:
        from llama_cpp import Llama
    except ImportError as exc:  # pragma: no cover
        raise ForwardToolError("pinned llama-cpp-python is unavailable") from exc
    llama = Llama(
        model_path=str(model_path),
        n_ctx=MODEL_CONTEXT_TOKENS,
        n_batch=512,
        n_ubatch=512,
        n_gpu_layers=-1,
        n_threads=NATIVE_DECODE_THREADS,
        n_threads_batch=NATIVE_BATCH_THREADS,
        logits_all=True,
        chat_format=None,
        verbose=False,
    )
    try:
        rendered = list(texts) if texts is not None else [
            _render_teacher_forced_chat(llama, chat) for chat in (chats or ())
        ]
        tokenized = [
            list(llama.tokenize(text.encode("utf-8"), add_bos=False, special=True))
            for text in rendered
        ]
        lengths = [len(tokens) for tokens in tokenized]
        if any(length == 0 or length > MODEL_CONTEXT_TOKENS for length in lengths):
            raise ForwardValidationError("teacher-forced text has invalid token length")
        if sum(lengths) > MAX_TF_TOKENS:
            raise ForwardValidationError("teacher-forced request exceeds 524288 total tokens")
        rows = len(tokenized)
        width = max(lengths)
        logical_npy_bytes = _teacher_forced_logical_npy_bytes(
            rows=rows,
            width=width,
            token_logprobs=token_logprobs,
            topk=topk,
        )
        # meta.json is always nonempty, so an NPY total at the cap cannot be a
        # legal complete published tree.  This early check avoids creating a
        # multi-gigabyte logical sparse tree for an inevitably invalid request.
        if logical_npy_bytes >= MAX_TF_OUTPUT_BYTES:
            raise ForwardValidationError("teacher-forced output would exceed 6 GiB")
        output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
        input_ids = np.lib.format.open_memmap(
            output_dir / "input_ids.npy", mode="w+", dtype=np.int32, shape=(rows, width)
        )
        logprobs = None
        if token_logprobs:
            logprobs = np.lib.format.open_memmap(
                output_dir / "token_logprobs.npy",
                mode="w+",
                dtype=np.float32,
                shape=(rows, max(width - 1, 0)),
            )
        top_ids = top_values = None
        if topk:
            top_ids = np.lib.format.open_memmap(
                output_dir / "topk_ids.npy",
                mode="w+",
                dtype=np.int32,
                shape=(rows, width, topk),
            )
            top_values = np.lib.format.open_memmap(
                output_dir / "topk_logprobs.npy",
                mode="w+",
                dtype=np.float32,
                shape=(rows, width, topk),
            )
        means: list[float | None] = []
        for row, ids in enumerate(tokenized):
            llama.reset()
            llama.eval(ids)
            input_ids[row, : len(ids)] = ids
            logits = np.asarray(llama.scores[: len(ids), :], dtype=np.float32)
            maxima = np.max(logits, axis=1, keepdims=True)
            normalizers = maxima[:, 0] + np.log(
                np.exp(logits - maxima).sum(axis=1, dtype=np.float64)
            )
            if logprobs is not None and len(ids) > 1:
                prediction_rows = np.arange(len(ids) - 1, dtype=np.int64)
                target_ids = np.asarray(ids[1:], dtype=np.int64)
                values = logits[prediction_rows, target_ids] - normalizers[:-1]
                logprobs[row, : len(values)] = values
                means.append(float(np.mean(values)))
            else:
                means.append(None)
            if topk and top_ids is not None and top_values is not None:
                candidates = np.argpartition(logits, -topk, axis=1)[:, -topk:]
                candidate_logits = np.take_along_axis(logits, candidates, axis=1)
                order = np.argsort(candidate_logits, axis=1)[:, ::-1]
                selected_ids = np.take_along_axis(candidates, order, axis=1)
                selected_logits = np.take_along_axis(candidate_logits, order, axis=1)
                top_ids[row, : len(ids), :] = selected_ids
                top_values[row, : len(ids), :] = selected_logits - normalizers[:, None]
        files: dict[str, list[int]] = {"input_ids": [rows, width]}
        if logprobs is not None:
            files["token_logprobs"] = [rows, max(width - 1, 0)]
        if topk:
            files["topk_logprobs"] = [rows, width, topk]
            files["topk_ids"] = [rows, width, topk]
        arrays = [input_ids, logprobs, top_ids, top_values]
        for array in arrays:
            if array is not None:
                array.flush()
        for filename in ("input_ids.npy", "token_logprobs.npy", "topk_ids.npy", "topk_logprobs.npy"):
            path = output_dir / filename
            if not path.exists():
                continue
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        meta = {
            "schema_version": 1,
            "native_q8": True,
            "model_sha256": file_sha256(model_path),
            "lengths": lengths,
            "files": files,
            "mean_token_logprob": means,
            "right_padding_input_id": 0,
            "right_padding_float": 0.0,
            "sparse_right_padding": True,
        }
        _atomic_json(output_dir / "meta.json", meta)
        logical_tree_bytes = sum(
            output_path.stat(follow_symlinks=False).st_size
            for output_path in output_dir.iterdir()
            if output_path.is_file() and not output_path.is_symlink()
        )
        if logical_tree_bytes > MAX_TF_OUTPUT_BYTES:
            raise ForwardValidationError(
                "teacher-forced output tree would exceed 6 GiB"
            )
        return {"lengths": lengths, "files": files, "mean_token_logprob": means}
    finally:
        llama.close()


__all__ = [
    "MAX_SUCCESSFUL_PASSES",
    "Experiment8ForwardTool",
    "ForwardToolError",
    "ForwardValidationError",
    "GenerationJob",
    "LlamaCppQ8GenerationSession",
    "PracticeItem",
    "load_practice_pool",
    "practice_sample_seed",
]
