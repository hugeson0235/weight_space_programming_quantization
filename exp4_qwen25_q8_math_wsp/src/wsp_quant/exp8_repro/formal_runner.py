"""Crash-resumable native-GGUF evaluation for the Experiment 8 reproduction.

This module is deliberately separate from the editor and practice-forward
harness.  It can open held-out data only after the caller supplies a durable
freeze binding for the untouched and round-10 artifacts.  Production sampling
uses :class:`LlamaCppQ8GenerationSession`, so logits come from the native GGUF
Q8_0 graph rather than a floating-point surrogate.

Each raw generation is an atomic, owner-only record.  This costs more directory
entries than one append-only JSONL file, but makes the important crash boundary
unambiguous: after a crash a coordinate is either complete and content-checked,
or pending.  No partially appended generation is ever accepted on resume.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from statistics import fmean, median, stdev
from typing import Any, Protocol

from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.evaluation import output_telemetry
from wsp_quant.inference import GenerationResult
from wsp_quant.math_v2_evaluation import math_output_telemetry

from .formal import (
    FORMAL_BENCHMARK_ORDER,
    FORMAL_BOOTSTRAP_RESAMPLES,
    FORMAL_CONFIDENCE,
    FORMAL_SEED_PROTOCOL,
    FORMAL_STATISTICS_SEED,
    MISSING_FORMAL_RESULTS,
    MMLU_PRO_REFERENCE_COMPATIBILITY,
    SAMPLES_PER_PROBLEM,
    SAMPLING,
    build_formal_protocol_commitment,
    deterministic_sample_seed,
    evaluate_ifeval_sample,
    max_new_tokens_for_prompt,
    open_formal_records,
    render_formal_user_prompt,
    score_math_answer,
    score_mc_answer,
    verify_formal_data,
)
from .forward import (
    NATIVE_BATCH_THREADS,
    NATIVE_DECODE_THREADS,
    GenerationJob,
    LlamaCppQ8GenerationSession,
)
from .reference_spec import SAMPLING as PRACTICE_SAMPLING

SCHEMA_VERSION = 1
ARMS = ("source", "edited")
AVAILABLE_BENCHMARKS = tuple(
    benchmark for benchmark in FORMAL_BENCHMARK_ORDER if benchmark not in MISSING_FORMAL_RESULTS
)
DEFAULT_BOOTSTRAP_RESAMPLES = FORMAL_BOOTSTRAP_RESAMPLES
DEFAULT_CONFIDENCE = FORMAL_CONFIDENCE
REFERENCE_FINISH_REASONS = frozenset({"stop", "length"})


def _distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


class FormalRunnerError(RuntimeError):
    """A freeze binding, artifact, journal, generation, or score is invalid."""


class NativeGenerationSession(Protocol):
    """The narrow native session surface used by the formal evaluator."""

    def prompt_token_count(self, user_prompt: str) -> int: ...

    def generate(self, job: GenerationJob, *, effective_max_tokens: int) -> GenerationResult: ...

    def close(self) -> None: ...


SessionFactory = Callable[[Path], NativeGenerationSession]
IFEvalScorer = Callable[
    [str | Path, Sequence[Mapping[str, object]], Mapping[str, object]],
    dict[str, object],
]


def _atomic_json(path: Path, value: object, *, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2, ensure_ascii=False)
            handle.write("\n")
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


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FormalRunnerError(f"invalid formal-evaluation record: {path}") from exc
    if not isinstance(value, dict):
        raise FormalRunnerError(f"formal-evaluation record is not an object: {path}")
    return value


def _validate_sha256(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


@dataclasses.dataclass(frozen=True, slots=True)
class ArtifactBinding:
    """A path and its preregistered immutable content digest."""

    arm: str
    path: Path
    sha256: str

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"artifact arm must be one of {ARMS}")
        supplied = Path(self.path).expanduser()
        if supplied.is_symlink():
            raise ValueError(f"{self.arm} artifact path cannot be a symlink")
        object.__setattr__(self, "path", supplied.resolve(strict=True))
        _validate_sha256(self.sha256, f"{self.arm}.sha256")

    def verify(self) -> None:
        if not self.path.is_file() or self.path.is_symlink():
            raise FormalRunnerError(f"{self.arm} artifact is not a regular non-symlink file")
        if self.path.stat().st_mode & 0o222:
            raise FormalRunnerError(f"{self.arm} artifact is not frozen read-only")
        observed = file_sha256(self.path)
        if observed != self.sha256:
            raise FormalRunnerError(
                f"{self.arm} artifact hash changed: expected {self.sha256}, found {observed}"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class FrozenArtifactSet:
    """Freeze-before-held-out evidence supplied by the trajectory orchestrator."""

    source_sha256: str
    edited_sha256: str
    checkpoint_name: str
    successful_passes: int
    frozen: bool
    edits_locked: bool

    def __post_init__(self) -> None:
        _validate_sha256(self.source_sha256, "source_sha256")
        _validate_sha256(self.edited_sha256, "edited_sha256")
        if not self.checkpoint_name:
            raise ValueError("checkpoint_name must be non-empty")
        if self.successful_passes != 10:
            raise ValueError("formal evaluation requires exactly ten successful passes")
        if not self.frozen or not self.edits_locked:
            raise ValueError("round-10 artifact must be frozen and edit-locked")

    def verify_bindings(self, source: ArtifactBinding, edited: ArtifactBinding) -> None:
        if source.arm != "source" or edited.arm != "edited":
            raise FormalRunnerError("freeze bindings require source then edited artifacts")
        if source.sha256 != self.source_sha256 or edited.sha256 != self.edited_sha256:
            raise FormalRunnerError("artifact hashes do not match the frozen trajectory")


@dataclasses.dataclass(frozen=True, slots=True, order=True)
class SampleCoordinate:
    item_id: str
    sample_index: int
    seed: int

    def __post_init__(self) -> None:
        if not self.item_id:
            raise ValueError("item_id must be non-empty")
        if type(self.sample_index) is not int or self.sample_index < 0:
            raise ValueError("sample_index must be non-negative")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be non-negative")

    @property
    def key(self) -> tuple[str, int]:
        return self.item_id, self.sample_index


class CrashSafeSampleJournal:
    """Atomic per-sample raw journal with exact idempotent resume semantics."""

    def __init__(
        self,
        root: str | Path,
        *,
        benchmark: str,
        arm: str,
        artifact_sha256: str,
        dataset_sha256: str,
        run_seed: int,
        coordinates: Sequence[SampleCoordinate],
        session_implementation: str,
        create: bool = True,
    ) -> None:
        if benchmark not in AVAILABLE_BENCHMARKS:
            raise ValueError(f"unsupported available benchmark {benchmark!r}")
        if arm not in ARMS:
            raise ValueError(f"unsupported arm {arm!r}")
        _validate_sha256(artifact_sha256, "artifact_sha256")
        _validate_sha256(dataset_sha256, "dataset_sha256")
        if type(run_seed) is not int or run_seed < 0:
            raise ValueError("run_seed must be non-negative")
        if not coordinates:
            raise ValueError("journal coordinates cannot be empty")
        indexed = {coordinate.key: coordinate for coordinate in coordinates}
        if len(indexed) != len(coordinates):
            raise ValueError("journal coordinates are duplicated")
        self.root = Path(root).expanduser().resolve()
        self.records_root = self.root / "records"
        self.benchmark = benchmark
        self.arm = arm
        self.artifact_sha256 = artifact_sha256
        self.dataset_sha256 = dataset_sha256
        self.run_seed = run_seed
        self._coordinates = indexed
        coordinate_manifest = [dataclasses.asdict(value) for value in sorted(coordinates)]
        self._header: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "benchmark": benchmark,
            "arm": arm,
            "artifact_sha256": artifact_sha256,
            "dataset_sha256": dataset_sha256,
            "run_seed": run_seed,
            "seed_protocol": dict(FORMAL_SEED_PROTOCOL),
            "samples_per_problem": SAMPLES_PER_PROBLEM[benchmark],
            "sampling": dict(SAMPLING),
            "session_implementation": session_implementation,
            "coordinate_count": len(coordinates),
            "coordinates_sha256": canonical_sha256(coordinate_manifest),
            "storage": "atomic_per_sample_json_v1",
        }
        header_path = self.root / "header.json"
        if not self.root.exists():
            if not create:
                raise FormalRunnerError(f"formal journal does not exist: {self.root}")
            self.records_root.mkdir(parents=True, mode=0o700)
            _atomic_json(header_path, self._header)
        else:
            if self.root.is_symlink() or not self.root.is_dir():
                raise FormalRunnerError("formal journal root is not a regular directory")
            if _read_json_object(header_path) != self._header:
                raise FormalRunnerError("formal journal header conflicts with this evaluation")
            self.records_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.root, 0o700)
        os.chmod(self.records_root, 0o700)
        self._validate_all_records()

    @staticmethod
    def _coordinate_name(item_id: str, sample_index: int) -> str:
        digest = hashlib.sha256(f"{item_id}\0{sample_index}".encode()).hexdigest()
        return f"{digest}.json"

    def _path(self, key: tuple[str, int]) -> Path:
        return self.records_root / self._coordinate_name(*key)

    def _validate_payload(
        self, value: Mapping[str, Any], *, expected: SampleCoordinate | None = None
    ) -> dict[str, Any]:
        payload = dict(value)
        claimed = payload.pop("record_sha256", None)
        if claimed != canonical_sha256(payload):
            raise FormalRunnerError("formal sample record hash mismatch")
        try:
            coordinate = SampleCoordinate(
                item_id=str(payload["item_id"]),
                sample_index=int(payload["sample_index"]),
                seed=int(payload["seed"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise FormalRunnerError("formal sample identity is malformed") from exc
        registered = self._coordinates.get(coordinate.key)
        if (
            registered is None
            or registered != coordinate
            or (expected is not None and coordinate != expected)
        ):
            raise FormalRunnerError("formal sample is outside the preregistered coordinates")
        if payload.get("benchmark") != self.benchmark or payload.get("arm") != self.arm:
            raise FormalRunnerError("formal sample benchmark or arm changed")
        if payload.get("artifact_sha256") != self.artifact_sha256:
            raise FormalRunnerError("formal sample artifact binding changed")
        if not isinstance(payload.get("raw_output"), str):
            raise FormalRunnerError("formal sample raw output must be text")
        if payload.get("finish_reason") not in REFERENCE_FINISH_REASONS:
            raise FormalRunnerError(
                "formal sample finish_reason must be exactly 'stop' or 'length'"
            )
        for name in ("prompt_tokens", "effective_max_tokens", "generated_tokens"):
            value_number = payload.get(name)
            if type(value_number) is not int or value_number < 0:
                raise FormalRunnerError(f"formal sample {name} is invalid")
        latency = payload.get("latency_seconds")
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or not math.isfinite(float(latency))
            or float(latency) <= 0
        ):
            raise FormalRunnerError("formal sample latency is invalid")
        return {**payload, "record_sha256": claimed}

    def _validate_all_records(self) -> None:
        expected_names = {
            self._coordinate_name(*key): coordinate for key, coordinate in self._coordinates.items()
        }
        for path in self.records_root.iterdir():
            if path.is_symlink() or not path.is_file() or path.name not in expected_names:
                raise FormalRunnerError(f"unexpected file in formal journal: {path.name}")
            self._validate_payload(_read_json_object(path), expected=expected_names[path.name])
            if (path.stat().st_mode & 0o077) != 0:
                raise FormalRunnerError(f"formal raw record is not owner-only: {path}")

    @property
    def expected_count(self) -> int:
        return len(self._coordinates)

    @property
    def completed_count(self) -> int:
        return sum(self._path(key).exists() for key in self._coordinates)

    def pending(self) -> tuple[SampleCoordinate, ...]:
        return tuple(
            coordinate
            for key, coordinate in sorted(self._coordinates.items())
            if not self._path(key).exists()
        )

    def append(self, value: Mapping[str, Any]) -> bool:
        validated = self._validate_payload(value)
        key = (str(validated["item_id"]), int(validated["sample_index"]))
        path = self._path(key)
        if path.exists():
            if _read_json_object(path) != validated:
                raise FormalRunnerError("conflicting formal sample on resume")
            return False
        _atomic_json(path, validated)
        return True

    def rows(self) -> tuple[dict[str, Any], ...]:
        missing = self.pending()
        if missing:
            raise FormalRunnerError(
                f"formal journal is incomplete: {len(missing)} of {self.expected_count} pending"
            )
        return tuple(
            self._validate_payload(_read_json_object(self._path(key)), expected=coordinate)
            for key, coordinate in sorted(self._coordinates.items())
        )

    def seal(self) -> dict[str, object]:
        rows = self.rows()
        body: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "header_sha256": canonical_sha256(self._header),
            "sample_count": len(rows),
            "records_sha256": canonical_sha256(rows),
            "benchmark": self.benchmark,
            "arm": self.arm,
            "artifact_sha256": self.artifact_sha256,
        }
        sealed = {**body, "seal_sha256": canonical_sha256(body)}
        path = self.root / "seal.json"
        if path.exists() and _read_json_object(path) != sealed:
            raise FormalRunnerError("formal journal seal conflicts with completed records")
        _atomic_json(path, sealed)
        return sealed


def _item_id(record: Mapping[str, Any], benchmark: str) -> str:
    raw = record.get("item_id" if benchmark == "ifeval" else "id")
    if not isinstance(raw, str) or not raw:
        raise FormalRunnerError(f"{benchmark} record has no valid item ID")
    return raw


def _coordinates(
    records: Sequence[Mapping[str, Any]], *, benchmark: str, run_seed: int
) -> tuple[SampleCoordinate, ...]:
    samples = SAMPLES_PER_PROBLEM[benchmark]
    result = tuple(
        SampleCoordinate(
            _item_id(record, benchmark),
            sample_index,
            deterministic_sample_seed(
                run_seed, benchmark, _item_id(record, benchmark), sample_index
            ),
        )
        for record in records
        for sample_index in range(samples)
    )
    if len({coordinate.key for coordinate in result}) != len(result):
        raise FormalRunnerError(f"duplicate formal coordinates for {benchmark}")
    return result


def _score_non_ifeval(
    benchmark: str, record: Mapping[str, Any], raw_output: str
) -> dict[str, object] | None:
    if benchmark == "ifeval":
        return None
    kind = record.get("kind")
    gold = record.get("answer")
    if not isinstance(gold, str):
        raise FormalRunnerError(f"{benchmark} record has no string answer")
    if kind == "math":
        return score_math_answer(raw_output, gold)
    if kind == "mc":
        return score_mc_answer(raw_output, gold)
    raise FormalRunnerError(f"unknown formal record kind for {benchmark}")


def _validated_prompt_plan(journal: CrashSafeSampleJournal) -> Mapping[str, object]:
    plan = _read_json_object(journal.root / "prompt_context_plan.json")
    claimed = plan.pop("plan_sha256", None)
    if claimed != canonical_sha256(plan):
        raise FormalRunnerError("prompt context plan hash mismatch")
    if (
        plan.get("schema_version") != SCHEMA_VERSION
        or plan.get("benchmark") != journal.benchmark
        or plan.get("arm") != journal.arm
        or plan.get("artifact_sha256") != journal.artifact_sha256
        or plan.get("requested_max_tokens") != int(SAMPLING["requested_max_new_tokens"])
    ):
        raise FormalRunnerError("prompt context plan binding changed")
    items = plan.get("items")
    if (
        not isinstance(items, Mapping)
        or len(items) * SAMPLES_PER_PROBLEM[journal.benchmark] != journal.expected_count
    ):
        raise FormalRunnerError("prompt context plan item coverage changed")
    return items


def _record_body(
    *,
    benchmark: str,
    arm: ArtifactBinding,
    coordinate: SampleCoordinate,
    user_prompt: str,
    result: GenerationResult,
    effective_max_tokens: int,
    score: Mapping[str, object] | None,
) -> dict[str, Any]:
    quality = output_telemetry(
        result.text,
        item_id=coordinate.item_id,
        finish_reason=result.finish_reason,
        token_count=result.generated_tokens,
    ).to_dict()
    math_quality = math_output_telemetry(
        result.text,
        generated_tokens=result.generated_tokens,
        finish_reason=result.finish_reason,
        max_new_tokens=effective_max_tokens,
    )
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": benchmark,
        "arm": arm.arm,
        "artifact_sha256": arm.sha256,
        "item_id": coordinate.item_id,
        "sample_index": coordinate.sample_index,
        "seed": coordinate.seed,
        "user_prompt_sha256": hashlib.sha256(user_prompt.encode()).hexdigest(),
        "raw_output": result.text,
        "score": None if score is None else dict(score),
        "prompt_tokens": result.prompt_tokens,
        "requested_max_tokens": int(SAMPLING["requested_max_new_tokens"]),
        "effective_max_tokens": effective_max_tokens,
        "generated_tokens": result.generated_tokens,
        "finish_reason": result.finish_reason,
        "latency_seconds": float(result.latency_seconds),
        "peak_memory_bytes": result.peak_memory_bytes,
        "telemetry": {
            **quality,
            "box_count": math_quality["box_count"],
            "answer_extracted": math_quality["answer_extracted"],
            "verbatim_loop_end": math_quality["verbatim_loop_end"],
            "repetitive_tail": math_quality["repetitive_tail"],
        },
    }
    return {**body, "record_sha256": canonical_sha256(body)}


def run_arm_records(
    *,
    records: Sequence[Mapping[str, Any]],
    benchmark: str,
    arm: ArtifactBinding,
    data_root: str | Path,
    journal_root: str | Path,
    dataset_sha256: str,
    run_seed: int,
    session_factory: SessionFactory = LlamaCppQ8GenerationSession,
    allow_non_native_test_session: bool = False,
    expected_prompt_plan: Mapping[str, object] | None = None,
) -> CrashSafeSampleJournal:
    """Generate every pending coordinate for one benchmark/arm.

    The non-native escape hatch exists only for focused unit tests.  Production
    callers cannot silently replace the native GGUF session.
    """

    del data_root  # The parameter keeps the low-level call bound to the suite layout.
    if benchmark not in AVAILABLE_BENCHMARKS:
        raise FormalRunnerError(f"benchmark {benchmark!r} is unavailable")
    if session_factory is not LlamaCppQ8GenerationSession and not allow_non_native_test_session:
        raise FormalRunnerError("formal production evaluation requires native llama.cpp GGUF")
    arm.verify()
    coordinates = _coordinates(records, benchmark=benchmark, run_seed=run_seed)
    implementation = f"{session_factory.__module__}.{session_factory.__qualname__}"
    journal = CrashSafeSampleJournal(
        journal_root,
        benchmark=benchmark,
        arm=arm.arm,
        artifact_sha256=arm.sha256,
        dataset_sha256=dataset_sha256,
        run_seed=run_seed,
        coordinates=coordinates,
        session_implementation=implementation,
    )
    indexed = {_item_id(record, benchmark): record for record in records}
    if len(indexed) != len(records):
        raise FormalRunnerError(f"{benchmark} records have duplicate IDs")
    pending = journal.pending()
    if not pending:
        _validated_prompt_plan(journal)
        journal.seal()
        return journal
    session = session_factory(arm.path)
    try:
        # Seal every prompt-dependent context cap before this arm produces any
        # output.  The plan contains hashes and token counts, never held-out
        # prompt text or answers.
        prompt_plan: dict[str, object] = {}
        for item_id, record in sorted(indexed.items()):
            user_prompt = render_formal_user_prompt(record)
            prompt_tokens = session.prompt_token_count(user_prompt)
            prompt_plan[item_id] = {
                "user_prompt_sha256": hashlib.sha256(user_prompt.encode()).hexdigest(),
                "prompt_tokens": prompt_tokens,
                "effective_max_tokens": max_new_tokens_for_prompt(prompt_tokens),
            }
        if expected_prompt_plan is not None and prompt_plan != dict(expected_prompt_plan):
            raise FormalRunnerError(
                "edited prompt tokenization/context caps differ from the untouched source"
            )
        plan_body: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "benchmark": benchmark,
            "arm": arm.arm,
            "artifact_sha256": arm.sha256,
            "requested_max_tokens": int(SAMPLING["requested_max_new_tokens"]),
            "items": prompt_plan,
        }
        sealed_plan = {**plan_body, "plan_sha256": canonical_sha256(plan_body)}
        plan_path = journal.root / "prompt_context_plan.json"
        if plan_path.exists() and _read_json_object(plan_path) != sealed_plan:
            raise FormalRunnerError("prompt context plan changed on resume")
        if not plan_path.exists():
            _atomic_json(plan_path, sealed_plan)
        for coordinate in pending:
            record = indexed[coordinate.item_id]
            user_prompt = render_formal_user_prompt(record)
            planned = prompt_plan[coordinate.item_id]
            if not isinstance(planned, Mapping):  # pragma: no cover - constructed above
                raise FormalRunnerError("prompt context plan is malformed")
            prompt_tokens = int(planned["prompt_tokens"])
            effective_max = int(planned["effective_max_tokens"])
            job = GenerationJob(
                item_key=coordinate.item_id,
                user_prompt=user_prompt,
                seed=coordinate.seed,
                requested_max_tokens=int(SAMPLING["requested_max_new_tokens"]),
            )
            result = session.generate(job, effective_max_tokens=effective_max)
            if result.finish_reason not in REFERENCE_FINISH_REASONS:
                # Reference evaluate.py rejects the complete result rather than
                # scoring or saving a partial generation when vLLM reports any
                # reason other than stop/length.  The current coordinate is
                # likewise never scored or journaled.
                raise FormalRunnerError(
                    "native generation ended without stop or length; result was not saved"
                )
            if result.prompt_tokens != prompt_tokens:
                raise FormalRunnerError(
                    "native session prompt-token count changed during generation"
                )
            if not 0 <= result.generated_tokens <= effective_max:
                raise FormalRunnerError(
                    "native session reported a generation length outside its context cap"
                )
            score = _score_non_ifeval(benchmark, record, result.text)
            journal.append(
                _record_body(
                    benchmark=benchmark,
                    arm=arm,
                    coordinate=coordinate,
                    user_prompt=user_prompt,
                    result=result,
                    effective_max_tokens=effective_max,
                    score=score,
                )
            )
    finally:
        session.close()
    arm.verify()
    journal.seal()
    return journal


def _score_sidecar_path(journal: CrashSafeSampleJournal) -> Path:
    return journal.root / "official_ifeval_scores.json"


def scored_rows(
    journal: CrashSafeSampleJournal,
    records: Sequence[Mapping[str, Any]],
    *,
    data_root: str | Path,
    ifeval_scorer: IFEvalScorer = evaluate_ifeval_sample,
) -> tuple[dict[str, Any], ...]:
    """Return complete scored rows, materializing official IFEval sidecars."""

    rows = journal.rows()
    if journal.benchmark != "ifeval":
        if any(not isinstance(row.get("score"), Mapping) for row in rows):
            raise FormalRunnerError("non-IFEval journal has missing scores")
        return rows

    path = _score_sidecar_path(journal)
    score_body: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "ifeval",
        "arm": journal.arm,
        "records_sha256": canonical_sha256(rows),
        "samples": {},
    }
    by_sample: dict[int, dict[str, str]] = defaultdict(dict)
    for row in rows:
        by_sample[int(row["sample_index"])][str(row["item_id"])] = str(row["raw_output"])
    samples: dict[str, object] = {}
    for sample_index in range(SAMPLES_PER_PROBLEM["ifeval"]):
        outputs = by_sample.get(sample_index)
        if outputs is None or len(outputs) != len(records):
            raise FormalRunnerError("IFEval sample lacks complete prompt coverage")
        samples[str(sample_index)] = ifeval_scorer(data_root, records, outputs)
    score_body["samples"] = samples
    sealed_scores = {**score_body, "scores_sha256": canonical_sha256(score_body)}
    if path.exists():
        if _read_json_object(path) != sealed_scores:
            raise FormalRunnerError("official IFEval score sidecar changed on resume")
    else:
        _atomic_json(path, sealed_scores)

    result: list[dict[str, Any]] = []
    for row in rows:
        score = samples[str(row["sample_index"])]
        if not isinstance(score, Mapping):
            raise FormalRunnerError("official IFEval sample score is malformed")
        judgment = score.get(str(row["item_id"]))
        if not isinstance(judgment, Mapping):
            raise FormalRunnerError("official IFEval judgment is missing")
        result.append({**row, "score": dict(judgment)})
    return tuple(result)


def _primary_score(row: Mapping[str, Any], benchmark: str) -> float:
    score = row.get("score")
    if not isinstance(score, Mapping):
        raise FormalRunnerError("formal row has no score")
    field = "prompt_strict" if benchmark == "ifeval" else "correct"
    value = score.get(field)
    if type(value) is not bool:
        raise FormalRunnerError(f"formal primary score {field} is not boolean")
    return float(value)


def summarize_arm(
    rows: Sequence[Mapping[str, Any]], *, benchmark: str, arm: str
) -> dict[str, object]:
    if not rows:
        raise FormalRunnerError("cannot summarize an empty formal arm")
    primary = [_primary_score(row, benchmark) for row in rows]
    per_item: dict[str, list[float]] = defaultdict(list)
    for row, value in zip(rows, primary, strict=True):
        per_item[str(row["item_id"])].append(value)
    telemetry = [row.get("telemetry") for row in rows]
    if any(not isinstance(value, Mapping) for value in telemetry):
        raise FormalRunnerError("formal row telemetry is malformed")
    typed_telemetry = [value for value in telemetry if isinstance(value, Mapping)]
    generated = [int(row["generated_tokens"]) for row in rows]
    latencies = [float(row["latency_seconds"]) for row in rows]
    finish_reasons = Counter(str(row["finish_reason"]) for row in rows)
    result: dict[str, object] = {
        "benchmark": benchmark,
        "arm": arm,
        "items": len(per_item),
        "samples": len(rows),
        "score": fmean(primary),
        "item_mean_score": fmean(fmean(values) for values in per_item.values()),
        "generation": {
            "prompt_tokens_total": sum(int(row["prompt_tokens"]) for row in rows),
            "generated_tokens_total": sum(generated),
            "generated_tokens_mean": fmean(generated),
            "latency_seconds_total": sum(latencies),
            "latency_seconds_mean": fmean(latencies),
            "latency_seconds_median": median(latencies),
            "finish_reason_counts": dict(sorted(finish_reasons.items())),
        },
        "telemetry": {
            "mean_characters": fmean(int(value["length"]) for value in typed_telemetry),
            "mean_words": fmean(int(value["word_count"]) for value in typed_telemetry),
            "cutoff_rate": fmean(float(bool(value["truncated"])) for value in typed_telemetry),
            "repetition_rate": fmean(
                float(
                    bool(value["repetition"])
                    or bool(value["verbatim_loop_end"])
                    or bool(value["repetitive_tail"])
                )
                for value in typed_telemetry
            ),
            "refusal_rate": fmean(float(bool(value["refusal"])) for value in typed_telemetry),
            "empty_rate": fmean(float(bool(value["invalid"])) for value in typed_telemetry),
            "extraction_failure_rate": (
                None
                if benchmark == "ifeval"
                else fmean(
                    float(bool(row["score"]["extraction_failed"]))  # type: ignore[index]
                    for row in rows
                )
            ),
        },
        "per_item_scores": [
            {
                "item_id": item_id,
                "sample_scores": values,
                "mean_score": fmean(values),
            }
            for item_id, values in sorted(per_item.items())
        ],
    }
    if benchmark == "ifeval":
        judgments = [row["score"] for row in rows]
        instruction_strict = [
            bool(value)
            for judgment in judgments
            for value in judgment["instruction_strict"]  # type: ignore[index]
        ]
        instruction_loose = [
            bool(value)
            for judgment in judgments
            for value in judgment["instruction_loose"]  # type: ignore[index]
        ]
        result["ifeval_official"] = {
            "prompt_strict": result["score"],
            "prompt_loose": fmean(
                float(bool(judgment["prompt_loose"]))
                for judgment in judgments  # type: ignore[index]
            ),
            "instruction_strict": fmean(map(float, instruction_strict)),
            "instruction_loose": fmean(map(float, instruction_loose)),
            "instruction_judgments": len(instruction_strict),
        }
    return result


def _percentile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires values")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _mcnemar_p(positive: int, negative: int) -> float:
    discordant = positive + negative
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, value) for value in range(min(positive, negative) + 1)) / (
        2**discordant
    )
    return min(1.0, 2.0 * tail)


def paired_comparison(
    source_rows: Sequence[Mapping[str, Any]],
    edited_rows: Sequence[Mapping[str, Any]],
    *,
    benchmark: str,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = FORMAL_STATISTICS_SEED,
) -> dict[str, object]:
    """Paired flips, item bootstrap CI, McNemar, and item sign-flip test."""

    if not source_rows or len(source_rows) != len(edited_rows):
        raise FormalRunnerError("formal arms must have equal nonzero sample coverage")
    if type(n_resamples) is not int or n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    source = {(str(row["item_id"]), int(row["sample_index"])): row for row in source_rows}
    edited = {(str(row["item_id"]), int(row["sample_index"])): row for row in edited_rows}
    if len(source) != len(source_rows) or set(source) != set(edited):
        raise FormalRunnerError("formal arms have mismatched or duplicate coordinates")
    keys = sorted(source)
    for key in keys:
        left, right = source[key], edited[key]
        paired_fields = (
            "seed",
            "user_prompt_sha256",
            "prompt_tokens",
            "requested_max_tokens",
            "effective_max_tokens",
        )
        if any(left.get(field) != right.get(field) for field in paired_fields):
            raise FormalRunnerError(f"formal pairing diverged at {key}")
    before = [_primary_score(source[key], benchmark) for key in keys]
    after = [_primary_score(edited[key], benchmark) for key in keys]
    positive = sum(left == 0.0 and right == 1.0 for left, right in zip(before, after))
    negative = sum(left == 1.0 and right == 0.0 for left, right in zip(before, after))
    per_item: dict[str, list[float]] = defaultdict(list)
    for key, left, right in zip(keys, before, after, strict=True):
        per_item[key[0]].append(right - left)
    item_differences = [fmean(values) for _, values in sorted(per_item.items())]
    estimate = fmean(item_differences)
    rng = random.Random(seed)
    bootstrap = [
        fmean(item_differences[rng.randrange(len(item_differences))] for _ in item_differences)
        for _ in range(n_resamples)
    ]
    alpha = (1.0 - confidence) / 2.0
    observed_absolute = abs(estimate)
    extreme = 0
    for _ in range(n_resamples):
        permuted = fmean(value if rng.getrandbits(1) else -value for value in item_differences)
        extreme += int(abs(permuted) >= observed_absolute - 1e-15)
    item_positive = sum(value > 0 for value in item_differences)
    item_negative = sum(value < 0 for value in item_differences)
    return {
        "benchmark": benchmark,
        "n_items": len(item_differences),
        "n_samples": len(keys),
        "source_score": fmean(before),
        "edited_score": fmean(after),
        "absolute_delta": fmean(after) - fmean(before),
        "sample_positive_flips": positive,
        "sample_negative_flips": negative,
        "sample_discordant": positive + negative,
        "item_improved": item_positive,
        "item_regressed": item_negative,
        "item_tied": len(item_differences) - item_positive - item_negative,
        "item_cluster_bootstrap_ci": {
            "estimate": estimate,
            "lower": _percentile(bootstrap, alpha),
            "upper": _percentile(bootstrap, 1.0 - alpha),
            "standard_error": stdev(bootstrap) if len(bootstrap) > 1 else 0.0,
            "confidence": confidence,
            "n_resamples": n_resamples,
            "seed": seed,
        },
        "paired_item_sign_flip": {
            "p_value_two_sided": (extreme + 1) / (n_resamples + 1),
            "method": "fixed-seed Monte Carlo sign-flip over item-mean differences",
            "n_resamples": n_resamples,
            "seed": seed,
        },
        "sample_exact_mcnemar": {
            "p_value_two_sided": _mcnemar_p(positive, negative),
            "note": (
                "Descriptive sample-level test; item-cluster bootstrap and item sign-flip "
                "preserve the problem-level sampling unit."
            ),
        },
    }


class FormalSuiteRunner:
    """Execute and summarize all available Experiment 8 formal benchmarks."""

    def __init__(
        self,
        *,
        data_root: str | Path,
        output_root: str | Path,
        source: ArtifactBinding,
        edited: ArtifactBinding,
        frozen: FrozenArtifactSet,
        run_seed: int,
        session_factory: SessionFactory = LlamaCppQ8GenerationSession,
        bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
        statistics_seed: int = FORMAL_STATISTICS_SEED,
        expected_protocol_commitment_sha256: str | None = None,
        allow_non_native_test_session: bool = False,
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve(strict=True)
        self.output_root = Path(output_root).expanduser().resolve()
        self.source = source
        self.edited = edited
        self.frozen = frozen
        self.run_seed = run_seed
        self.session_factory = session_factory
        self.bootstrap_resamples = bootstrap_resamples
        self.statistics_seed = statistics_seed
        self.expected_protocol_commitment_sha256 = expected_protocol_commitment_sha256
        self.allow_non_native_test_session = allow_non_native_test_session
        if type(run_seed) is not int or run_seed < 0:
            raise ValueError("run_seed must be non-negative")
        if type(bootstrap_resamples) is not int or bootstrap_resamples <= 0:
            raise ValueError("bootstrap_resamples must be positive")
        if type(statistics_seed) is not int or statistics_seed < 0:
            raise ValueError("statistics_seed must be non-negative")
        if expected_protocol_commitment_sha256 is not None:
            _validate_sha256(
                expected_protocol_commitment_sha256,
                "expected_protocol_commitment_sha256",
            )
        if (
            session_factory is LlamaCppQ8GenerationSession
            and expected_protocol_commitment_sha256 is None
        ):
            raise FormalRunnerError(
                "production formal evaluation requires a pre-trajectory protocol commitment"
            )
        frozen.verify_bindings(source, edited)
        source.verify()
        edited.verify()
        if session_factory is not LlamaCppQ8GenerationSession and not allow_non_native_test_session:
            raise FormalRunnerError("formal production evaluation requires native llama.cpp GGUF")
        common_sampling = ("temperature", "top_p", "top_k", "presence_penalty")
        if any(SAMPLING[key] != PRACTICE_SAMPLING[key] for key in common_sampling):
            raise FormalRunnerError("practice and formal native sampling settings diverged")

    def _suite_manifest(self, data_manifest: Mapping[str, Any]) -> dict[str, object]:
        protocol_commitment = build_formal_protocol_commitment(
            self.data_root,
            run_seed=self.run_seed,
            statistics_seed=self.statistics_seed,
            bootstrap_resamples=self.bootstrap_resamples,
            confidence=DEFAULT_CONFIDENCE,
        )
        observed_commitment = str(protocol_commitment["commitment_sha256"])
        if (
            self.expected_protocol_commitment_sha256 is not None
            and observed_commitment != self.expected_protocol_commitment_sha256
        ):
            raise FormalRunnerError(
                "formal protocol differs from the pre-trajectory commitment"
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "title": (
                "A model-substitution reproduction of Experiment 8 using "
                "Qwen2.5-0.5B-Instruct-GGUF Q8_0."
            ),
            "data_manifest_sha256": file_sha256(self.data_root / "manifest.json"),
            "data_protocol": data_manifest.get("protocol"),
            "run_seed": self.run_seed,
            "protocol_commitment": protocol_commitment,
            "protocol_commitment_sha256": observed_commitment,
            "seed_protocol": {
                **FORMAL_SEED_PROTOCOL,
                "preregistered_before_first_formal_generation": True,
            },
            "sampling": dict(SAMPLING),
            "source_sha256": self.source.sha256,
            "edited_sha256": self.edited.sha256,
            "frozen_checkpoint": dataclasses.asdict(self.frozen),
            "session_implementation": (
                f"{self.session_factory.__module__}.{self.session_factory.__qualname__}"
            ),
            "runtime": {
                "python": platform.python_version(),
                "llama_cpp_python": _distribution_version("llama-cpp-python"),
                "numpy": _distribution_version("numpy"),
                "math_verify": _distribution_version("math-verify"),
                "native_decode_threads": NATIVE_DECODE_THREADS,
                "native_batch_threads": NATIVE_BATCH_THREADS,
                "implementation_sha256": file_sha256(Path(__file__)),
            },
            "benchmark_order": list(FORMAL_BENCHMARK_ORDER),
            "gpqa": {
                **MISSING_FORMAL_RESULTS["gpqa"],
            },
            "mmlupro1k": dict(MMLU_PRO_REFERENCE_COMPATIBILITY),
            "unavoidable_formal_deviations": [
                (
                    "Formal sampling uses explicit per-coordinate paired llama.cpp seeds; "
                    "the original used vLLM SamplingParams(seed=0, n=...) and did not "
                    "publish its per-output random-stream scheduling."
                ),
                (
                    "MMLU-Pro is an explicit missing result with no substitute because "
                    "byte identity with the unavailable private weightenv wrapper cannot "
                    "be established."
                ),
            ],
        }

    def run(self) -> dict[str, object]:
        """Resume available arms, score them, and atomically write summaries."""

        data_manifest = verify_formal_data(self.data_root)
        self.output_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.output_root, 0o700)
        manifest = self._suite_manifest(data_manifest)
        manifest_path = self.output_root / "suite_manifest.json"
        if manifest_path.exists():
            if _read_json_object(manifest_path) != manifest:
                raise FormalRunnerError("formal suite manifest conflicts with this run")
        else:
            _atomic_json(manifest_path, manifest)

        summaries: dict[str, object] = {}
        started = time.monotonic()
        benchmark_manifest = data_manifest.get("benchmarks")
        if not isinstance(benchmark_manifest, Mapping):
            raise FormalRunnerError("formal data manifest has no benchmark records")
        for benchmark in FORMAL_BENCHMARK_ORDER:
            if benchmark in MISSING_FORMAL_RESULTS:
                summaries[benchmark] = dict(manifest[benchmark])  # type: ignore[arg-type]
                continue
            data_record = benchmark_manifest.get(benchmark)
            if not isinstance(data_record, Mapping) or data_record.get("status") != "ready":
                raise FormalRunnerError(f"available benchmark {benchmark} is not ready")
            dataset_sha = data_record.get("sha256")
            if not isinstance(dataset_sha, str):
                raise FormalRunnerError(f"available benchmark {benchmark} has no data hash")
            with open_formal_records(self.data_root, benchmark) as opened:
                records = tuple(opened)
            arm_rows: dict[str, tuple[dict[str, Any], ...]] = {}
            arm_summaries: dict[str, dict[str, object]] = {}
            source_prompt_plan: Mapping[str, object] | None = None
            for arm in (self.source, self.edited):
                journal = run_arm_records(
                    records=records,
                    benchmark=benchmark,
                    arm=arm,
                    data_root=self.data_root,
                    journal_root=self.output_root / "journals" / arm.arm / benchmark,
                    dataset_sha256=dataset_sha,
                    run_seed=self.run_seed,
                    session_factory=self.session_factory,
                    allow_non_native_test_session=self.allow_non_native_test_session,
                    expected_prompt_plan=(source_prompt_plan if arm.arm == "edited" else None),
                )
                raw_plan = _validated_prompt_plan(journal)
                if arm.arm == "source":
                    source_prompt_plan = raw_plan
                rows = scored_rows(journal, records, data_root=self.data_root)
                arm_rows[arm.arm] = rows
                arm_summaries[arm.arm] = summarize_arm(rows, benchmark=benchmark, arm=arm.arm)
            comparison = paired_comparison(
                arm_rows["source"],
                arm_rows["edited"],
                benchmark=benchmark,
                n_resamples=self.bootstrap_resamples,
                seed=self.statistics_seed
                + int.from_bytes(hashlib.sha256(benchmark.encode()).digest()[:4], "big"),
            )
            benchmark_summary: dict[str, object] = {
                "status": "complete",
                "source": arm_summaries["source"],
                "edited": arm_summaries["edited"],
                "paired": comparison,
            }
            summary_path = self.output_root / "summaries" / f"{benchmark}.json"
            if summary_path.exists() and _read_json_object(summary_path) != benchmark_summary:
                raise FormalRunnerError(f"formal summary changed on resume for {benchmark}")
            _atomic_json(summary_path, benchmark_summary)
            summaries[benchmark] = benchmark_summary

        available = [
            value
            for name, value in summaries.items()
            if name in AVAILABLE_BENCHMARKS and isinstance(value, Mapping)
        ]
        completed_samples_per_arm = sum(
            int(value["source"]["samples"])  # type: ignore[index]
            for value in available
        )
        suite: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "title": manifest["title"],
            "status": "complete_with_explicit_missing_results",
            "benchmarks": summaries,
            "available_benchmarks_complete": len(available),
            "completed_samples_per_arm": completed_samples_per_arm,
            "gpqa": manifest["gpqa"],
            "mmlupro1k": manifest["mmlupro1k"],
            "missing_results": {
                name: manifest[name] for name in MISSING_FORMAL_RESULTS
            },
            "protocol_commitment_sha256": manifest["protocol_commitment_sha256"],
            "seed_protocol": manifest["seed_protocol"],
            "unavoidable_formal_deviations": manifest[
                "unavoidable_formal_deviations"
            ],
            "wall_seconds_this_call": time.monotonic() - started,
        }
        # Wall time is intentionally not used for idempotence comparisons.
        _atomic_json(self.output_root / "suite_summary.json", suite)
        self.source.verify()
        self.edited.verify()
        return suite


__all__ = [
    "ARMS",
    "AVAILABLE_BENCHMARKS",
    "ArtifactBinding",
    "CrashSafeSampleJournal",
    "FormalRunnerError",
    "FormalSuiteRunner",
    "FrozenArtifactSet",
    "SampleCoordinate",
    "build_formal_protocol_commitment",
    "paired_comparison",
    "run_arm_records",
    "scored_rows",
    "summarize_arm",
]
