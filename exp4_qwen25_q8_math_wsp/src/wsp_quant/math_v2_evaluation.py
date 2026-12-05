"""Isolated formal evaluation, durable raw journals, and paired math statistics.

The gate in this module is intentionally stricter than the historical study
runner: neither formal dataset can be opened until the sole GGUF Q8_0 round-10
WSP artifact is frozen.  It then authorizes only untouched round 0 references
and the matching frozen round 10 artifact.  No API/editor code is imported.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import secrets
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Literal

from .config import canonical_json, file_sha256
from .math_v2_data import (
    EVALUATOR_DISTRIBUTIONS,
    PREREGISTERED_SAMPLING,
    MathRecord,
    MathSamplingConfig,
    deterministic_sample_seed,
    load_formal_records_for_evaluator,
    load_manifest,
    seal_formal_data_tree,
    unlock_formal_data_tree_for_evaluator,
)

EXPECTED_WSP_CONDITIONS = ("gguf_q8_0",)
ALLOWED_FORMAL_CONDITIONS = frozenset({"bf16", *EXPECTED_WSP_CONDITIONS})
ALLOWED_FORMAL_ROUNDS = frozenset({0, 10})
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class FormalEvaluationError(RuntimeError):
    """Base class for formal-evaluation protocol violations."""


class FormalEvaluationLocked(FormalEvaluationError):
    """Raised before every WSP trajectory has been frozen."""


class FormalJournalError(FormalEvaluationError):
    """Raised for a conflicting or incomplete raw-output journal."""


class MathScorerError(FormalEvaluationError):
    """Raised when the pinned symbolic scorer is unavailable or malformed."""


def _sha256(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _validate_sha256(value: str, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return value


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


@dataclasses.dataclass(frozen=True, slots=True)
class FrozenTrajectory:
    condition: str
    round: int
    artifact_sha256: str
    checkpoint_name: str
    probe_rounds_completed: int
    frozen_at_unix: float

    def __post_init__(self) -> None:
        if self.condition not in EXPECTED_WSP_CONDITIONS:
            raise ValueError(f"unexpected WSP condition {self.condition!r}")
        if self.round != 10 or self.probe_rounds_completed != 10:
            raise ValueError("a formal WSP artifact requires exactly ten successful probes")
        _validate_sha256(self.artifact_sha256, "artifact_sha256")
        if not self.checkpoint_name:
            raise ValueError("checkpoint_name must be non-empty")

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True, slots=True)
class FormalEvaluationPermit:
    """Opaque, one-task capability issued only by :class:`FormalEvaluationGate`."""

    run_identity: str
    condition: str
    round: int
    task: Literal["gsm8k", "math500"]
    artifact_sha256: str
    gate_state_sha256: str
    data_manifest_sha256: str
    nonce: str
    permit_sha256: str

    def __post_init__(self) -> None:
        if self.round not in ALLOWED_FORMAL_ROUNDS:
            raise ValueError("formal permits are restricted to rounds 0 and 10")
        if self.task not in {"gsm8k", "math500"}:
            raise ValueError("unsupported formal task")
        for name in ("artifact_sha256", "gate_state_sha256", "data_manifest_sha256"):
            _validate_sha256(str(getattr(self, name)), name)
        if not self.run_identity or not self.condition or not self.nonce:
            raise ValueError("formal permit identity fields must be non-empty")
        _validate_sha256(self.permit_sha256, "permit_sha256")

    def unsigned(self) -> dict[str, object]:
        return {
            "run_identity": self.run_identity,
            "condition": self.condition,
            "round": self.round,
            "task": self.task,
            "artifact_sha256": self.artifact_sha256,
            "gate_state_sha256": self.gate_state_sha256,
            "data_manifest_sha256": self.data_manifest_sha256,
            "nonce": self.nonce,
        }


class FormalEvaluationGate:
    """Durable freeze-before-open gate for the sole preregistered trajectory."""

    def __init__(
        self,
        state_path: str | Path,
        *,
        data_root: str | Path,
        run_identity: str,
        baseline_artifacts: Mapping[str, str],
        create: bool = False,
    ) -> None:
        self.state_path = Path(state_path).expanduser().resolve()
        self.data_root = Path(data_root).expanduser().resolve()
        self.run_identity = run_identity
        self._secret = ""
        normalized_baselines = {
            str(name): _validate_sha256(str(digest), f"baseline_artifacts[{name!r}]")
            for name, digest in baseline_artifacts.items()
        }
        missing = set(EXPECTED_WSP_CONDITIONS) - set(normalized_baselines)
        if missing:
            raise ValueError(f"baseline artifact map is missing conditions: {sorted(missing)}")
        if set(normalized_baselines) != set(ALLOWED_FORMAL_CONDITIONS):
            raise ValueError("baseline artifact map must contain exactly BF16 and GGUF Q8_0")
        if not run_identity:
            raise ValueError("run_identity must be non-empty")
        if create:
            if self.state_path.exists():
                raise FormalEvaluationError("formal gate state already exists")
            manifest_path = self.data_root / "manifest.json"
            manifest = load_manifest(self.data_root)
            state: dict[str, object] = {
                "schema_version": 3,
                "run_identity": run_identity,
                "data_root": str(self.data_root),
                "data_manifest_sha256": file_sha256(manifest_path),
                "data_protocol": manifest.get("protocol"),
                "expected_wsp_conditions": list(EXPECTED_WSP_CONDITIONS),
                "baseline_artifacts": normalized_baselines,
                "frozen_trajectories": {},
                "heldout_opened": False,
                "heldout_opened_at_unix": None,
                "permits_issued": 0,
                "issued_permits": {},
                # Owner-only durable signing material permits an interrupted
                # evaluator process to reopen the exact same journal header.
                "permit_secret_hex": secrets.token_hex(32),
            }
            self._save(state)
        state = self._load()
        if state.get("run_identity") != run_identity:
            raise FormalEvaluationError("formal gate run identity mismatch")
        if state.get("schema_version") != 3:
            raise FormalEvaluationError("formal gate schema mismatch")
        if state.get("expected_wsp_conditions") != list(EXPECTED_WSP_CONDITIONS):
            raise FormalEvaluationError("formal gate condition scope mismatch")
        if state.get("data_root") != str(self.data_root):
            raise FormalEvaluationError("formal gate data root mismatch")
        if state.get("baseline_artifacts") != normalized_baselines:
            raise FormalEvaluationError("formal gate baseline artifact binding mismatch")
        secret = state.get("permit_secret_hex")
        if not isinstance(secret, str) or re.fullmatch(r"[0-9a-f]{64}", secret) is None:
            raise FormalEvaluationError("formal gate permit secret is malformed")
        self._secret = secret

    @property
    def all_trajectories_frozen(self) -> bool:
        frozen = self._load().get("frozen_trajectories")
        return isinstance(frozen, Mapping) and set(frozen) == set(EXPECTED_WSP_CONDITIONS)

    @property
    def heldout_opened(self) -> bool:
        return self._load().get("heldout_opened") is True

    def freeze_trajectory(
        self,
        *,
        condition: str,
        artifact_sha256: str,
        checkpoint_name: str,
        successful_probe_rounds: int,
    ) -> FrozenTrajectory:
        frozen = FrozenTrajectory(
            condition=condition,
            round=10,
            artifact_sha256=artifact_sha256,
            checkpoint_name=checkpoint_name,
            probe_rounds_completed=successful_probe_rounds,
            frozen_at_unix=time.time(),
        )
        state = self._load()
        trajectories = state.get("frozen_trajectories")
        if not isinstance(trajectories, dict):
            raise FormalEvaluationError("malformed frozen trajectory state")
        existing = trajectories.get(condition)
        if existing is not None:
            # Idempotent resume is allowed only for the exact same checkpoint.
            stable_fields = {
                "condition": condition,
                "round": 10,
                "artifact_sha256": artifact_sha256,
                "checkpoint_name": checkpoint_name,
                "probe_rounds_completed": successful_probe_rounds,
            }
            if any(existing.get(key) != value for key, value in stable_fields.items()):
                raise FormalEvaluationError(f"condition {condition!r} is already frozen")
            return FrozenTrajectory(**existing)
        if state.get("heldout_opened") is True:
            raise FormalEvaluationError("no trajectory may be frozen or edited after held-out open")
        trajectories[condition] = frozen.to_dict()
        self._save(state)
        return frozen

    def issue_permit(
        self,
        *,
        condition: str,
        round: int,
        artifact_sha256: str,
        task: Literal["gsm8k", "math500"],
    ) -> FormalEvaluationPermit:
        if condition not in ALLOWED_FORMAL_CONDITIONS:
            raise FormalEvaluationError(f"unexpected formal condition {condition!r}")
        if round not in ALLOWED_FORMAL_ROUNDS:
            raise FormalEvaluationError("held-out evaluation is allowed only at rounds 0 and 10")
        if not self.all_trajectories_frozen:
            raise FormalEvaluationLocked(
                "freeze the GGUF Q8_0 round-10 WSP trajectory before opening held-out data"
            )
        artifact_sha256 = _validate_sha256(artifact_sha256, "artifact_sha256")
        state = self._load()
        baselines = state.get("baseline_artifacts")
        frozen = state.get("frozen_trajectories")
        if not isinstance(baselines, Mapping) or not isinstance(frozen, Mapping):
            raise FormalEvaluationError("malformed formal gate bindings")
        if round == 0:
            expected = baselines.get(condition)
        else:
            trajectory = frozen.get(condition)
            expected = (
                trajectory.get("artifact_sha256") if isinstance(trajectory, Mapping) else None
            )
        if expected != artifact_sha256:
            raise FormalEvaluationError("formal artifact does not match its preregistered binding")

        permit_key = f"{condition}|{round}|{task}"
        issued = state.get("issued_permits")
        if not isinstance(issued, dict):
            raise FormalEvaluationError("formal gate permit registry is malformed")
        existing = issued.get(permit_key)
        if existing is not None:
            if not isinstance(existing, Mapping):
                raise FormalEvaluationError("stored formal permit is malformed")
            try:
                permit = FormalEvaluationPermit(**existing)
            except (TypeError, ValueError) as exc:
                raise FormalEvaluationError("stored formal permit is invalid") from exc
            if permit.artifact_sha256 != artifact_sha256:
                raise FormalEvaluationError("stored permit artifact binding changed")
            expected_permit_hash = hashlib.sha256(
                (self._secret + canonical_json(permit.unsigned())).encode("utf-8")
            ).hexdigest()
            if not secrets.compare_digest(expected_permit_hash, permit.permit_sha256):
                raise FormalEvaluationError("stored formal permit signature mismatch")
            return permit

        # This immutable binding hash deliberately excludes the mutable permit
        # counter, avoiding a circular state-hash/header dependency.
        binding_hash = _sha256(
            {
                "run_identity": self.run_identity,
                "data_manifest_sha256": state["data_manifest_sha256"],
                "baseline_artifacts": baselines,
                "frozen_trajectories": frozen,
            }
        )
        unsigned = {
            "run_identity": self.run_identity,
            "condition": condition,
            "round": round,
            "task": task,
            "artifact_sha256": artifact_sha256,
            "gate_state_sha256": binding_hash,
            "data_manifest_sha256": str(state["data_manifest_sha256"]),
            "nonce": secrets.token_hex(24),
        }
        # The in-memory gate secret makes casual permit construction fail even
        # if a caller can import the dataclass.  The editor sandbox cannot
        # import this module or access the gate state in the first place.
        permit_hash = hashlib.sha256(
            (self._secret + canonical_json(unsigned)).encode("utf-8")
        ).hexdigest()
        permit = FormalEvaluationPermit(  # type: ignore[arg-type]
            **unsigned, permit_sha256=permit_hash
        )
        issued[permit_key] = dataclasses.asdict(permit)
        if not state.get("heldout_opened"):
            state["heldout_opened"] = True
            state["heldout_opened_at_unix"] = time.time()
        state["permits_issued"] = len(issued)
        self._save(state)
        return permit

    def open_records(
        self,
        *,
        condition: str,
        round: int,
        artifact_sha256: str,
        task: Literal["gsm8k", "math500"],
    ) -> tuple[FormalEvaluationPermit, tuple[MathRecord, ...]]:
        permit = self.issue_permit(
            condition=condition,
            round=round,
            artifact_sha256=artifact_sha256,
            task=task,
        )
        expected = hashlib.sha256(
            (self._secret + canonical_json(permit.unsigned())).encode("utf-8")
        ).hexdigest()
        if not secrets.compare_digest(expected, permit.permit_sha256):
            raise FormalEvaluationError("invalid formal-evaluation permit")
        try:
            unlock_formal_data_tree_for_evaluator(self.data_root)
            records = load_formal_records_for_evaluator(
                self.data_root, task, evaluator_capability=permit
            )
        finally:
            seal_formal_data_tree(self.data_root)
        return permit, records

    def _load(self) -> dict[str, object]:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FormalEvaluationError("cannot read formal gate state") from exc
        if not isinstance(state, dict) or state.get("schema_version") != 3:
            raise FormalEvaluationError("malformed formal gate state")
        claimed = state.get("state_sha256")
        body = {key: value for key, value in state.items() if key != "state_sha256"}
        if claimed != _sha256(body):
            raise FormalEvaluationError("formal gate state hash mismatch")
        manifest_path = self.data_root / "manifest.json"
        if file_sha256(manifest_path) != state.get("data_manifest_sha256"):
            raise FormalEvaluationError("math data manifest changed after gate creation")
        return state

    def _save(self, state: Mapping[str, object]) -> None:
        body = {key: value for key, value in state.items() if key != "state_sha256"}
        sealed = {**body, "state_sha256": _sha256(body)}
        _atomic_json(self.state_path, sealed)


def assert_evaluator_versions() -> Mapping[str, str]:
    installed: dict[str, str] = {}
    for distribution, expected in EVALUATOR_DISTRIBUTIONS.items():
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as exc:
            raise MathScorerError(f"required evaluator package is absent: {distribution}") from exc
        if actual != expected:
            raise MathScorerError(
                f"evaluator version mismatch for {distribution}: expected {expected}, found {actual}"
            )
        installed[distribution] = actual
    return installed


_BOX_RE = re.compile(r"\\boxed|\\fbox")


def _box_at(text: str, index: int) -> str | None:
    key = "\\boxed" if text.startswith("\\boxed", index) else "\\fbox"
    rest = text[index + len(key) :]
    stripped = rest.lstrip()
    if stripped.startswith("{"):
        depth = 0
        for offset, character in enumerate(stripped):
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    value = stripped[1:offset].strip()
                    return value or None
        return None
    if key == "\\boxed" and rest.startswith(" "):
        value = rest.strip().split("$")[0].split("\n")[0].strip()
        return value or None
    return None


def last_boxed_answer(text: str) -> str | None:
    """Extract the last boxed answer using the original public WSP policy."""

    if not isinstance(text, str):
        return None
    answer_text = text.split("</think>")[-1].strip() if "</think>" in text else text
    index = answer_text.rfind("\\boxed")
    if index < 0:
        index = answer_text.rfind("\\fbox")
    return None if index < 0 else _box_at(answer_text, index)


def gold_answer(record: MathRecord) -> str:
    if record.answer is not None and record.answer.strip():
        return record.answer.strip()
    extracted = last_boxed_answer(record.solution)
    if extracted is None:
        raise MathScorerError(f"practice gold has no boxed answer: {record.item_id}")
    return extracted


@dataclasses.dataclass(frozen=True, slots=True)
class MathScore:
    correct: bool
    extracted_answer: str | None
    extraction_failed: bool
    scorer_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


def score_math_output(record: MathRecord, raw_output: str) -> MathScore:
    """Grade the last box with exactly math-verify 0.9.0, failing closed."""

    assert_evaluator_versions()
    from math_verify import LatexExtractionConfig, parse, verify

    predicted = last_boxed_answer(raw_output)
    if predicted is None:
        return MathScore(False, None, True)
    gold = gold_answer(record)
    try:
        config = [LatexExtractionConfig()]
        parsed_gold = parse(
            f"\\boxed{{{gold}}}",
            extraction_config=config,
            fallback_mode="no_fallback",
            extraction_mode="first_match",
        )
        parsed_prediction = parse(
            f"\\boxed{{{predicted}}}",
            extraction_config=config,
            fallback_mode="no_fallback",
            extraction_mode="first_match",
        )
        if not parsed_gold or not parsed_prediction:
            return MathScore(False, predicted, False, "math_verify_parse_empty")
        correct = bool(verify(parsed_gold, parsed_prediction, strict=True))
        return MathScore(correct, predicted, False)
    except Exception as exc:  # math-verify intentionally treats parser errors as wrong.
        return MathScore(False, predicted, False, f"{type(exc).__name__}: {exc}")


def _verbatim_loop_end(text: str) -> bool:
    words = text.split()[:-1]
    count = len(words)
    for period in range(1, 201):
        repeats = max(3, -(-40 // period))
        if repeats * period > count:
            break
        block = words[count - period :]
        if all(
            words[count - (index + 1) * period : count - index * period] == block
            for index in range(1, repeats)
        ):
            return True
    return False


def _repetitive_tail(text: str) -> bool:
    words = text.split()[-200:]
    if len(words) < 16:
        return False
    grams = [tuple(words[index : index + 4]) for index in range(len(words) - 3)]
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for gram in grams:
        counts[gram] += 1
    repeated_positions = sum(counts[gram] >= 3 for gram in grams)
    return repeated_positions >= len(grams) / 2


def math_output_telemetry(
    raw_output: str,
    *,
    generated_tokens: int,
    finish_reason: str,
    max_new_tokens: int,
) -> dict[str, object]:
    extracted = last_boxed_answer(raw_output)
    truncated = finish_reason == "length" or generated_tokens >= max_new_tokens
    return {
        "characters": len(raw_output),
        "words": len(raw_output.split()),
        "generated_tokens": generated_tokens,
        "finish_reason": finish_reason,
        "truncated": truncated,
        "answer_extracted": extracted is not None,
        "box_count": len(_BOX_RE.findall(raw_output)),
        "verbatim_loop_end": _verbatim_loop_end(raw_output),
        "repetitive_tail": _repetitive_tail(raw_output),
        "empty_or_whitespace": not bool(raw_output.strip()),
    }


@dataclasses.dataclass(frozen=True, slots=True)
class FormalSample:
    item_id: str
    task: Literal["gsm8k", "math500"]
    sample_index: int
    seed: int
    raw_output: str
    score: MathScore
    telemetry: Mapping[str, object]
    latency_seconds: float
    prompt_tokens: int

    def __post_init__(self) -> None:
        if not self.item_id or self.task not in {"gsm8k", "math500"}:
            raise ValueError("invalid formal sample identity")
        if self.sample_index < 0 or self.seed < 0:
            raise ValueError("formal sample index and seed must be non-negative")
        if not isinstance(self.raw_output, str):
            raise ValueError("raw_output must be a string")
        if not math.isfinite(self.latency_seconds) or self.latency_seconds <= 0:
            raise ValueError("latency_seconds must be finite and positive")
        if self.prompt_tokens < 0:
            raise ValueError("prompt_tokens cannot be negative")

    def to_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "task": self.task,
            "sample_index": self.sample_index,
            "seed": self.seed,
            "raw_output": self.raw_output,
            "score": self.score.to_dict(),
            "telemetry": dict(self.telemetry),
            "latency_seconds": self.latency_seconds,
            "prompt_tokens": self.prompt_tokens,
        }


class FormalPredictionJournal:
    """Append-only raw-output journal with exact resume and coverage checks."""

    def __init__(
        self,
        path: str | Path,
        *,
        permit: FormalEvaluationPermit,
        records: Sequence[MathRecord],
        run_seed: int,
        sampling: MathSamplingConfig = PREREGISTERED_SAMPLING,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.permit = permit
        self.records = tuple(records)
        self.run_seed = run_seed
        self.sampling = sampling
        if any(record.task != permit.task or record.split != "formal" for record in records):
            raise FormalJournalError("journal records do not match the formal permit")
        ids = [record.item_id for record in records]
        if len(ids) != len(set(ids)):
            raise FormalJournalError("formal journal records have duplicate IDs")
        self._expected = {
            (record.item_id, sample_index): deterministic_sample_seed(
                run_seed=run_seed,
                run_identity=permit.run_identity,
                task=permit.task,
                item_id=record.item_id,
                sample_index=sample_index,
            )
            for record in records
            for sample_index in range(sampling.samples_for(permit.task))
        }
        self._header = {
            "event": "header",
            "schema_version": 2,
            "run_identity": permit.run_identity,
            "condition": permit.condition,
            "round": permit.round,
            "task": permit.task,
            "artifact_sha256": permit.artifact_sha256,
            "data_manifest_sha256": permit.data_manifest_sha256,
            "gate_state_sha256": permit.gate_state_sha256,
            "dataset_count": len(records),
            "dataset_ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest(),
            "sampling": sampling.to_dict(),
            "sampling_sha256": sampling.fingerprint,
            "run_seed": run_seed,
            "expected_samples": len(self._expected),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.path.exists():
            self._append_raw(self._header)
            self.path.chmod(0o600)
        self._rows = self._read_and_validate()

    @property
    def completed_count(self) -> int:
        return len(self._rows)

    @property
    def expected_count(self) -> int:
        return len(self._expected)

    @property
    def generation_provenance_path(self) -> Path:
        return self.path.with_suffix(self.path.suffix + ".generation.json")

    def bind_generation_provenance(self, provenance: Mapping[str, object]) -> Mapping[str, object]:
        """Bind exact backend/tokenizer/runtime evidence before generation.

        Reissuing after a crash is idempotent only when every provenance byte
        is unchanged.  The journal header hash prevents attaching evidence from
        a different condition, round, task, artifact, or sampling contract.
        """

        if not isinstance(provenance, Mapping) or not provenance:
            raise FormalJournalError("generation provenance must be a non-empty mapping")
        detached = json.loads(canonical_json(dict(provenance)))
        body = {
            "schema_version": 1,
            "header_sha256": _sha256(self._header),
            "provenance": detached,
            "provenance_sha256": _sha256(detached),
        }
        path = self.generation_provenance_path
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise FormalJournalError("generation provenance sidecar is malformed") from exc
            if existing != body:
                raise FormalJournalError("generation provenance changed on resume")
        else:
            _atomic_json(path, body)
        return body

    def pending(self) -> tuple[tuple[str, int, int], ...]:
        return tuple(
            (item_id, sample_index, seed)
            for (item_id, sample_index), seed in self._expected.items()
            if (item_id, sample_index) not in self._rows
        )

    def append(self, sample: FormalSample) -> bool:
        if sample.task != self.permit.task:
            raise FormalJournalError("formal sample task does not match journal")
        key = (sample.item_id, sample.sample_index)
        expected_seed = self._expected.get(key)
        if expected_seed is None or expected_seed != sample.seed:
            raise FormalJournalError("formal sample key/seed is outside the preregistered plan")
        row = {"event": "sample", **sample.to_dict()}
        existing = self._rows.get(key)
        if existing is not None:
            if existing != row:
                raise FormalJournalError("conflicting formal sample on resume")
            return False
        self._append_raw(row)
        self._rows[key] = row
        return True

    def seal(self) -> Mapping[str, object]:
        missing = self.pending()
        if missing:
            raise FormalJournalError(
                f"cannot seal incomplete formal journal ({len(missing)} samples missing)"
            )
        ordered = [self._rows[key] for key in sorted(self._rows)]
        body = {
            "schema_version": 2,
            "journal_path": self.path.name,
            "journal_sha256": file_sha256(self.path),
            "header_sha256": _sha256(self._header),
            "sample_count": len(ordered),
            "samples_sha256": _sha256(ordered),
            "condition": self.permit.condition,
            "round": self.permit.round,
            "task": self.permit.task,
            "artifact_sha256": self.permit.artifact_sha256,
            "generation_provenance_sha256": (
                None
                if not self.generation_provenance_path.exists()
                else file_sha256(self.generation_provenance_path)
            ),
        }
        sealed = {**body, "seal_sha256": _sha256(body)}
        _atomic_json(self.path.with_suffix(self.path.suffix + ".seal.json"), sealed)
        return sealed

    def rows(self) -> tuple[Mapping[str, object], ...]:
        return tuple(self._rows[key] for key in sorted(self._rows))

    def _append_raw(self, value: Mapping[str, object]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            handle.write(canonical_json(value))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _read_and_validate(self) -> dict[tuple[str, int], dict[str, object]]:
        rows: dict[tuple[str, int], dict[str, object]] = {}
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise FormalJournalError("cannot read formal journal") from exc
        if not lines:
            raise FormalJournalError("formal journal is empty")
        try:
            header = json.loads(lines[0])
        except json.JSONDecodeError as exc:
            raise FormalJournalError("formal journal header is malformed") from exc
        if header != self._header:
            raise FormalJournalError("formal journal header does not match this run")
        for line_number, line in enumerate(lines[1:], start=2):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("event") != "sample":
                    raise TypeError("not a sample event")
                key = (str(row["item_id"]), int(row["sample_index"]))
                seed = int(row["seed"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise FormalJournalError(f"malformed journal row {line_number}") from exc
            if self._expected.get(key) != seed:
                raise FormalJournalError(f"unexpected formal sample at row {line_number}")
            if key in rows:
                if rows[key] != row:
                    raise FormalJournalError("conflicting duplicate rows in formal journal")
                continue
            rows[key] = row
        return rows


def summarize_formal_journal(journal: FormalPredictionJournal) -> Mapping[str, object]:
    rows = journal.rows()
    if not rows:
        raise FormalJournalError("cannot summarize an empty formal journal")
    correct = [bool(row["score"]["correct"]) for row in rows]  # type: ignore[index]
    by_item: dict[str, list[float]] = defaultdict(list)
    for row, passed in zip(rows, correct, strict=True):
        by_item[str(row["item_id"])].append(float(passed))
    telemetry_fields = (
        "truncated",
        "answer_extracted",
        "verbatim_loop_end",
        "repetitive_tail",
        "empty_or_whitespace",
    )
    telemetry = {
        field: sum(bool(row["telemetry"][field]) for row in rows)  # type: ignore[index]
        for field in telemetry_fields
    }
    return {
        "condition": journal.permit.condition,
        "round": journal.permit.round,
        "task": journal.permit.task,
        "samples": len(rows),
        "items": len(by_item),
        "sample_accuracy": fmean(map(float, correct)),
        "item_mean_accuracy": fmean(fmean(values) for values in by_item.values()),
        "telemetry_counts": telemetry,
        "generated_tokens": sum(
            int(row["telemetry"]["generated_tokens"])
            for row in rows  # type: ignore[index]
        ),
        "latency_seconds": sum(float(row["latency_seconds"]) for row in rows),
    }


def paired_formal_statistics(
    round0: FormalPredictionJournal,
    round10: FormalPredictionJournal,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 20261129,
) -> Mapping[str, object]:
    """Paired flips, exact McNemar, sign-flip test, and item-cluster bootstrap."""

    if round0.permit.condition != round10.permit.condition:
        raise ValueError("paired journals must have the same condition")
    if round0.permit.task != round10.permit.task:
        raise ValueError("paired journals must have the same task")
    if (round0.permit.round, round10.permit.round) != (0, 10):
        raise ValueError("paired journals must be ordered round 0 then round 10")
    before_rows = {(str(row["item_id"]), int(row["sample_index"])): row for row in round0.rows()}
    after_rows = {(str(row["item_id"]), int(row["sample_index"])): row for row in round10.rows()}
    if set(before_rows) != set(after_rows):
        raise ValueError("paired journals do not have identical sample coverage")
    keys = sorted(before_rows)
    for key in keys:
        if before_rows[key]["seed"] != after_rows[key]["seed"]:
            raise ValueError("paired journals do not have identical sample seeds")
    before = [bool(before_rows[key]["score"]["correct"]) for key in keys]  # type: ignore[index]
    after = [bool(after_rows[key]["score"]["correct"]) for key in keys]  # type: ignore[index]
    positive = sum((not left) and right for left, right in zip(before, after, strict=True))
    negative = sum(left and (not right) for left, right in zip(before, after, strict=True))
    discordant = positive + negative
    mcnemar_p = (
        1.0
        if discordant == 0
        else min(
            1.0,
            2.0
            * sum(math.comb(discordant, value) for value in range(0, min(positive, negative) + 1))
            / (2**discordant),
        )
    )

    item_differences: dict[str, list[float]] = defaultdict(list)
    for key, left, right in zip(keys, before, after, strict=True):
        item_differences[key[0]].append(float(right) - float(left))
    clusters = [fmean(values) for _, values in sorted(item_differences.items())]
    estimate = fmean(clusters)
    rng = random.Random(seed)
    boot = [
        fmean(clusters[rng.randrange(len(clusters))] for _ in clusters) for _ in range(n_resamples)
    ]
    boot.sort()
    alpha = (1.0 - confidence) / 2.0
    lower = boot[max(0, min(len(boot) - 1, int(alpha * len(boot))))]
    upper = boot[max(0, min(len(boot) - 1, int((1.0 - alpha) * len(boot)) - 1))]

    # Exact sign-flip enumeration becomes impossible at benchmark scale.  A
    # fixed-seed Monte Carlo randomization is preregistered and deterministic.
    absolute_observed = abs(estimate)
    extreme = 0
    for _ in range(n_resamples):
        permuted = fmean(value if rng.getrandbits(1) else -value for value in clusters)
        extreme += int(abs(permuted) >= absolute_observed - 1e-15)
    permutation_p = (extreme + 1) / (n_resamples + 1)
    return {
        "condition": round0.permit.condition,
        "task": round0.permit.task,
        "n_items": len(clusters),
        "n_samples": len(keys),
        "round0_accuracy": fmean(map(float, before)),
        "round10_accuracy": fmean(map(float, after)),
        "absolute_delta": fmean(map(float, after)) - fmean(map(float, before)),
        "positive_flips": positive,
        "negative_flips": negative,
        "discordant": discordant,
        "exact_mcnemar_p": mcnemar_p,
        "cluster_bootstrap": {
            "estimate": estimate,
            "lower": lower,
            "upper": upper,
            "confidence": confidence,
            "n_resamples": n_resamples,
            "seed": seed,
        },
        "paired_sign_flip_p": permutation_p,
    }
