"""Pinned, math-only data boundary for the second WSP experiment.

The editor-facing API in this module can only open the two training pools.  The
official GSM8K test split and MATH-500 are written beneath ``formal_locked`` and
are intentionally opened only by :mod:`wsp_quant.math_v2_evaluation` after the
sole GGUF Q8_0 trajectory has been frozen.

This module contains dataset identifiers and transformations, but no benchmark
examples.  Importing it never downloads or opens a dataset.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.metadata
import importlib.resources
import importlib.util
import json
import os
import re
import tempfile
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml

from .config import canonical_json, file_sha256

DATA_SCHEMA_VERSION = 2

GSM8K_REPO_ID = "openai/gsm8k"
GSM8K_CONFIG = "main"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_EXPECTED_TRAIN = 7_473
GSM8K_EXPECTED_TEST = 1_319

MATH_TRAIN_REPO_ID = "DigitalLearningGmbH/MATH-lighteval"
MATH_TRAIN_REVISION = "0530c78699ea5e8eb5530600900e1f328b48acad"
MATH_TRAIN_EXPECTED = 7_500

MATH500_REPO_ID = "HuggingFaceH4/MATH-500"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH500_EXPECTED_TEST = 500

LM_EVAL_VERSION = "0.4.9"

EVALUATOR_DISTRIBUTIONS = {
    "math-verify": "0.9.0",
    "latex2sympy2_extended": "1.11.0",
    "antlr4-python3-runtime": "4.13.2",
}

ORIGINAL_WSP_MATH_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)
PROMPT_SEPARATOR = "\n"

TaskName = Literal["gsm8k", "math", "math500"]
SplitName = Literal["practice", "formal"]


class MathDataError(RuntimeError):
    """Raised when the pinned corpus or its leakage boundary is invalid."""


class FormalDataAccessError(PermissionError):
    """Raised when code outside the formal evaluator asks for held-out data."""


@dataclasses.dataclass(frozen=True, slots=True)
class MathSamplingConfig:
    """Preregistered substitution for the original Experiment 8 sampler.

    Qwen2.5-0.5B has a much shorter useful generation horizon than the original
    target model, so ``max_new_tokens=2048`` is fixed before any held-out result
    is observed.  All other sampling fields and per-problem sample counts match
    the public Experiment 8 setup.
    """

    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.5
    max_new_tokens: int = 2_048
    gsm8k_samples_per_problem: int = 2
    math500_samples_per_problem: int = 4
    do_sample: bool = True

    def __post_init__(self) -> None:
        if not (0.0 < self.temperature <= 2.0):
            raise ValueError("temperature must be in (0, 2]")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k <= 0 or self.max_new_tokens <= 0:
            raise ValueError("top_k and max_new_tokens must be positive")
        if self.gsm8k_samples_per_problem != 2:
            raise ValueError("GSM8K must use exactly two samples per problem")
        if self.math500_samples_per_problem != 4:
            raise ValueError("MATH-500 must use exactly four samples per problem")
        if not self.do_sample:
            raise ValueError("the preregistered formal sampler requires sampling")

    def samples_for(self, task: TaskName) -> int:
        if task == "gsm8k":
            return self.gsm8k_samples_per_problem
        if task == "math":
            return 1
        if task == "math500":
            return self.math500_samples_per_problem
        raise ValueError(f"unsupported math task: {task!r}")

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()


PREREGISTERED_SAMPLING = MathSamplingConfig()


@dataclasses.dataclass(frozen=True, slots=True)
class MathRecord:
    item_id: str
    task: TaskName
    split: SplitName
    problem: str
    answer: str | None
    solution: str
    metadata: Mapping[str, object] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.item_id or not self.problem.strip() or not self.solution.strip():
            raise MathDataError("math records require non-empty IDs, problems, and solutions")
        if self.task not in {"gsm8k", "math", "math500"}:
            raise MathDataError(f"unsupported task {self.task!r}")
        if self.split not in {"practice", "formal"}:
            raise MathDataError(f"unsupported split {self.split!r}")

    def to_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "task": self.task,
            "split": self.split,
            "problem": self.problem,
            "answer": self.answer,
            "solution": self.solution,
            "metadata": dict(self.metadata),
        }

    def editor_view(self) -> dict[str, object]:
        """Return a complete *training* example as in original Experiment 8.

        Only practice records can reach this method through
        :class:`MathPracticePool`.  The original editor could read practice
        answers and reference solutions; the held-out loader is a separate
        capability and is never part of this object.
        """

        return {
            "item_id": self.item_id,
            "task": self.task,
            "problem": self.problem,
            "answer": self.answer,
            "solution": self.solution,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "MathRecord":
        metadata = value.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise MathDataError("record metadata must be a mapping")
        answer = value.get("answer")
        return cls(
            item_id=str(value["item_id"]),
            task=str(value["task"]),  # type: ignore[arg-type]
            split=str(value["split"]),  # type: ignore[arg-type]
            problem=str(value["problem"]),
            answer=None if answer is None else str(answer),
            solution=str(value["solution"]),
            metadata=dict(metadata),
        )


def render_original_math_prompt(problem: str) -> str:
    """Render the exact public Experiment 8 user-prompt suffix."""

    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("problem must be a non-empty string")
    return f"{problem.strip()}{PROMPT_SEPARATOR}{ORIGINAL_WSP_MATH_INSTRUCTION}"


def deterministic_sample_seed(
    *,
    run_seed: int,
    run_identity: str,
    task: TaskName,
    item_id: str,
    sample_index: int,
) -> int:
    """Return a paired seed that is deliberately independent of round/artifact.

    Using the same seed at round 0 and round 10 makes within-condition sample
    comparisons paired.  The preregistered run identity is part of the seed;
    checkpoint names and output paths are not.
    """

    if isinstance(run_seed, bool) or not isinstance(run_seed, int) or run_seed < 0:
        raise ValueError("run_seed must be a non-negative integer")
    if not run_identity or not item_id:
        raise ValueError("run_identity and item_id must be non-empty")
    if task not in {"gsm8k", "math", "math500"}:
        raise ValueError(f"unsupported task {task!r}")
    if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
        raise ValueError("sample_index must be a non-negative integer")
    material = canonical_json(
        {
            "item_id": item_id,
            "run_identity": run_identity,
            "run_seed": run_seed,
            "sample_index": sample_index,
            "task": task,
        }
    ).encode("utf-8")
    # llama.cpp accepts a 32-bit seed while PyTorch accepts wider seeds.  Keep
    # the common schedule in the non-negative signed-32-bit range so the value
    # written to the raw journal is the value both backends actually receive.
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") & ((1 << 31) - 1)


def sample_plan(
    records: Sequence[MathRecord],
    *,
    run_seed: int,
    run_identity: str,
    sampling: MathSamplingConfig = PREREGISTERED_SAMPLING,
) -> tuple[dict[str, object], ...]:
    """Create the deterministic item/sample schedule used at rounds 0 and 10."""

    plan: list[dict[str, object]] = []
    for record in records:
        for sample_index in range(sampling.samples_for(record.task)):
            plan.append(
                {
                    "item_id": record.item_id,
                    "task": record.task,
                    "sample_index": sample_index,
                    "seed": deterministic_sample_seed(
                        run_seed=run_seed,
                        run_identity=run_identity,
                        task=record.task,
                        item_id=record.item_id,
                        sample_index=sample_index,
                    ),
                }
            )
    return tuple(plan)


def normalize_problem(problem: str) -> str:
    normalized = unicodedata.normalize("NFKC", problem)
    return re.sub(r"\s+", " ", normalized).strip().casefold()


def stable_problem_id(prefix: str, problem: str, *, source_id: str | None = None) -> str:
    payload = normalize_problem(problem)
    if source_id is not None:
        payload = f"{source_id.strip()}\0{payload}"
    return f"{prefix}-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"


def _gsm_final_answer(solution: str) -> str | None:
    matches = re.findall(r"####\s*([^\n\r]+)", solution)
    return matches[-1].strip() if matches else None


def gsm8k_records(
    rows: Sequence[Mapping[str, Any]], *, split: SplitName
) -> list[MathRecord]:
    result: list[MathRecord] = []
    for row in rows:
        problem = row.get("question")
        solution = row.get("answer")
        if not isinstance(problem, str) or not isinstance(solution, str):
            raise MathDataError("GSM8K rows require string question and answer fields")
        result.append(
            MathRecord(
                item_id=stable_problem_id("gsm8k", problem),
                task="gsm8k",
                split=split,
                problem=problem,
                answer=_gsm_final_answer(solution),
                solution=solution,
            )
        )
    return result


def math_train_records(rows: Sequence[Mapping[str, Any]]) -> list[MathRecord]:
    result: list[MathRecord] = []
    for source_index, row in enumerate(rows):
        problem = row.get("problem")
        solution = row.get("solution")
        if not isinstance(problem, str) or not isinstance(solution, str):
            raise MathDataError("MATH train rows require string problem and solution fields")
        result.append(
            MathRecord(
                # The pinned source contains one repeated normalized problem.
                # Preserve the full official train split while keeping row IDs
                # unique and stable for this exact revision.
                item_id=stable_problem_id(
                    "math-train", problem, source_id=f"row-{source_index}"
                ),
                task="math",
                split="practice",
                problem=problem,
                answer=None,
                solution=solution,
                metadata={
                    "source_index": source_index,
                    "level": str(row.get("level", "")),
                    "subject": str(row.get("type", "")),
                },
            )
        )
    return result


def math500_records(rows: Sequence[Mapping[str, Any]]) -> list[MathRecord]:
    result: list[MathRecord] = []
    for row in rows:
        problem = row.get("problem")
        solution = row.get("solution")
        answer = row.get("answer")
        source_id = row.get("unique_id")
        if not all(isinstance(value, str) for value in (problem, solution, answer, source_id)):
            raise MathDataError(
                "MATH-500 rows require string problem, solution, answer, and unique_id fields"
            )
        assert isinstance(problem, str)
        assert isinstance(solution, str)
        assert isinstance(answer, str)
        assert isinstance(source_id, str)
        result.append(
            MathRecord(
                item_id=stable_problem_id("math500", problem, source_id=source_id),
                task="math500",
                split="formal",
                problem=problem,
                answer=answer,
                solution=solution,
                metadata={
                    "source_unique_id": source_id,
                    "level": int(row.get("level", 0)),
                    "subject": str(row.get("subject", "")),
                },
            )
        )
    return result


def load_fixed_gsm8k_demo_questions() -> tuple[str, ...]:
    """Load the eight fixed ``gsm8k_cot`` demos from pinned lm-eval.

    The formal protocol is zero-shot.  These questions are nevertheless a
    deny-list so that a future prompt-template change cannot silently turn a
    practice item into an evaluation demonstration.
    """

    if importlib.util.find_spec("lm_eval") is None:
        raise MathDataError("lm-eval==0.4.9 is required to construct the demo deny-list")
    try:
        installed = importlib.metadata.version("lm_eval")
    except importlib.metadata.PackageNotFoundError as exc:
        raise MathDataError("lm-eval package metadata is unavailable") from exc
    if installed != LM_EVAL_VERSION:
        raise MathDataError(f"expected lm-eval=={LM_EVAL_VERSION}, found {installed!r}")
    resource = importlib.resources.files("lm_eval.tasks.gsm8k").joinpath("gsm8k-cot.yaml")
    try:
        data = yaml.safe_load(resource.read_text(encoding="utf-8"))
        questions = tuple(str(row["question"]).strip() for row in data["fewshot_config"]["samples"])
    except (KeyError, OSError, TypeError, yaml.YAMLError) as exc:
        raise MathDataError("pinned lm-eval GSM8K demo schema changed") from exc
    if len(questions) != 8 or len(set(map(normalize_problem, questions))) != 8:
        raise MathDataError("expected exactly eight unique fixed GSM8K demos")
    return questions


def exclude_fixed_demos(
    records: Sequence[MathRecord], demo_questions: Iterable[str]
) -> tuple[list[MathRecord], tuple[str, ...]]:
    deny = {normalize_problem(question) for question in demo_questions}
    kept: list[MathRecord] = []
    excluded: list[str] = []
    for record in records:
        if normalize_problem(record.problem) in deny:
            excluded.append(record.item_id)
        else:
            kept.append(record)
    return kept, tuple(sorted(excluded))


def assert_no_formal_overlap(
    practice: Sequence[MathRecord],
    formal: Sequence[MathRecord],
    *,
    demo_questions: Iterable[str] = (),
) -> dict[str, object]:
    """Reject prompt duplication across the editor/formal boundary."""

    practice_prompts = [normalize_problem(row.problem) for row in practice]
    formal_prompts = [normalize_problem(row.problem) for row in formal]
    practice_duplicates = len(practice_prompts) - len(set(practice_prompts))
    formal_duplicates = len(formal_prompts) - len(set(formal_prompts))
    overlap = set(practice_prompts) & set(formal_prompts)
    if overlap:
        raise MathDataError(f"practice/formal problem overlap detected ({len(overlap)} rows)")
    deny = {normalize_problem(question) for question in demo_questions}
    formal_demo_overlap = deny & set(formal_prompts)
    if formal_demo_overlap:
        raise MathDataError("a fixed evaluation demonstration overlaps formal test data")
    practice_demo_overlap = deny & set(practice_prompts)
    if practice_demo_overlap:
        raise MathDataError("fixed evaluation demonstrations remain in the practice pool")
    return {
        "practice_count": len(practice),
        "formal_count": len(formal),
        "practice_formal_overlap_count": 0,
        "practice_duplicate_count": practice_duplicates,
        "formal_duplicate_count": formal_duplicates,
        "fixed_demo_overlap_count": 0,
    }


def records_fingerprint(records: Sequence[MathRecord]) -> str:
    payload = "\n".join(canonical_json(record.to_dict()) for record in records)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ids_fingerprint(records: Sequence[MathRecord]) -> str:
    return hashlib.sha256("\n".join(row.item_id for row in records).encode("utf-8")).hexdigest()


def distribution_record_provenance(
    distribution_name: str,
    *,
    expected_version: str | None = None,
) -> Mapping[str, object]:
    """Return content-addressed provenance for one installed distribution.

    A version string alone does not identify a wheel or installed tree.  A
    wheel's ``RECORD`` carries installed-file hashes and sizes, so this retains
    both its byte hash and a canonical hash of parsed RECORD rows.  The latter
    is stable across newline conventions and install locations.
    """

    try:
        distribution = importlib.metadata.distribution(distribution_name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise MathDataError(
            f"required distribution is unavailable: {distribution_name}"
        ) from exc
    version = distribution.version
    if expected_version is not None and version != expected_version:
        raise MathDataError(
            f"expected {distribution_name}=={expected_version}, found {version!r}"
        )
    record_text = distribution.read_text("RECORD")
    if not record_text:
        raise MathDataError(f"{distribution_name} has no installed RECORD metadata")
    rows = [tuple(row) for row in csv.reader(record_text.splitlines())]
    if any(len(row) != 3 for row in rows):
        raise MathDataError(f"{distribution_name} has a malformed RECORD file")
    metadata_text = distribution.read_text("METADATA")
    direct_url_text = distribution.read_text("direct_url.json")
    return {
        "distribution": distribution.metadata.get("Name", distribution_name),
        "version": version,
        "record_sha256": hashlib.sha256(record_text.encode("utf-8")).hexdigest(),
        "record_rows_sha256": hashlib.sha256(
            canonical_json(sorted(rows)).encode("utf-8")
        ).hexdigest(),
        "record_row_count": len(rows),
        "metadata_sha256": (
            None
            if metadata_text is None
            else hashlib.sha256(metadata_text.encode("utf-8")).hexdigest()
        ),
        "direct_url_sha256": (
            None
            if direct_url_text is None
            else hashlib.sha256(direct_url_text.encode("utf-8")).hexdigest()
        ),
    }


def optional_distribution_record_provenance(
    distribution_name: str,
) -> Mapping[str, object]:
    """Record a library exactly when installed, or an explicit absent marker."""

    try:
        return distribution_record_provenance(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        # Defensive: distribution_record_provenance currently wraps this, but
        # retain this branch if its error policy changes later.
        return {"distribution": distribution_name, "installed": False}
    except MathDataError as exc:
        if "unavailable" not in str(exc):
            raise
        return {"distribution": distribution_name, "installed": False}


def _write_jsonl_atomic(path: Path, records: Sequence[MathRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(canonical_json(record.to_dict()))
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


def _write_json_atomic(path: Path, value: object) -> None:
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


def seal_formal_data_tree(data_root: str | Path) -> None:
    """Remove read/search permission from the held-out subtree.

    The formal evaluator briefly restores owner-only access while copying a
    permitted dataset into memory, then reseals it.  This is defense in depth:
    the editor sandbox also has no filesystem capability for this subtree.
    """

    formal = Path(data_root).expanduser().resolve() / "formal_locked"
    if formal.is_symlink() or not formal.is_dir():
        raise MathDataError("formal_locked must be a real directory")
    for child in formal.iterdir():
        if child.is_symlink() or not child.is_file():
            raise MathDataError("formal_locked may contain only regular files")
        child.chmod(0o000)
    formal.chmod(0o000)


def unlock_formal_data_tree_for_evaluator(data_root: str | Path) -> None:
    """Restore owner-only access; callers must reseal in a ``finally`` block."""

    formal = Path(data_root).expanduser().resolve() / "formal_locked"
    # chmod does not require search permission on the directory itself when the
    # caller owns the path and can reach it from its parent.
    formal.chmod(0o700)
    for child in formal.iterdir():
        if child.is_symlink() or not child.is_file():
            raise MathDataError("formal_locked may contain only regular files")
        child.chmod(0o600)


def _file_entry(root: Path, path: Path, records: Sequence[MathRecord]) -> dict[str, object]:
    return {
        "path": str(path.relative_to(root)),
        "count": len(records),
        "sha256": file_sha256(path),
        "records_sha256": records_fingerprint(records),
        "ids_sha256": ids_fingerprint(records),
    }


def build_math_data_v2(
    output_root: str | Path,
    *,
    gsm8k_train_rows: Sequence[Mapping[str, Any]],
    gsm8k_test_rows: Sequence[Mapping[str, Any]],
    math_train_rows_raw: Sequence[Mapping[str, Any]],
    math500_test_rows: Sequence[Mapping[str, Any]],
    fixed_gsm8k_demos: Sequence[str],
    require_pinned_counts: bool = True,
) -> Mapping[str, object]:
    """Transform already-loaded rows and write the separated v2 data bundle."""

    root = Path(output_root).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise MathDataError(f"data output directory is not empty: {root}")
    root.mkdir(parents=True, mode=0o700, exist_ok=True)

    if require_pinned_counts:
        counts = {
            "GSM8K train": (len(gsm8k_train_rows), GSM8K_EXPECTED_TRAIN),
            "GSM8K test": (len(gsm8k_test_rows), GSM8K_EXPECTED_TEST),
            "MATH train": (len(math_train_rows_raw), MATH_TRAIN_EXPECTED),
            "MATH-500 test": (len(math500_test_rows), MATH500_EXPECTED_TEST),
        }
        changed = [f"{name}={actual} (expected {expected})" for name, (actual, expected) in counts.items() if actual != expected]
        if changed:
            raise MathDataError("pinned dataset sizes changed: " + ", ".join(changed))

    gsm_train_all = gsm8k_records(gsm8k_train_rows, split="practice")
    gsm_train, excluded_demo_ids = exclude_fixed_demos(gsm_train_all, fixed_gsm8k_demos)
    gsm_test = gsm8k_records(gsm8k_test_rows, split="formal")
    math_train = math_train_records(math_train_rows_raw)
    math500_test = math500_records(math500_test_rows)

    # Check both within-task and cross-task leakage.  Cross-task checking is
    # cheap and protects against copied word problems under a different label.
    gsm_overlap = assert_no_formal_overlap(
        gsm_train, gsm_test, demo_questions=fixed_gsm8k_demos
    )
    math_overlap = assert_no_formal_overlap(math_train, math500_test)
    global_overlap = assert_no_formal_overlap(
        [*gsm_train, *math_train],
        [*gsm_test, *math500_test],
        demo_questions=fixed_gsm8k_demos,
    )

    practice_dir = root / "practice"
    formal_dir = root / "formal_locked"
    practice_dir.mkdir(mode=0o700)
    formal_dir.mkdir(mode=0o700)
    paths = {
        "gsm8k_train": practice_dir / "gsm8k-train.jsonl",
        "math_train": practice_dir / "math-train.jsonl",
        "gsm8k_test": formal_dir / "gsm8k-test.jsonl",
        "math500_test": formal_dir / "math500-test.jsonl",
    }
    rows_by_name = {
        "gsm8k_train": gsm_train,
        "math_train": math_train,
        "gsm8k_test": gsm_test,
        "math500_test": math500_test,
    }
    for name, path in paths.items():
        _write_jsonl_atomic(path, rows_by_name[name])

    demo_hashes = sorted(
        hashlib.sha256(normalize_problem(question).encode("utf-8")).hexdigest()
        for question in fixed_gsm8k_demos
    )
    manifest: dict[str, object] = {
        "schema_version": DATA_SCHEMA_VERSION,
        "protocol": "wsp-math-astra-v2",
        "sources": {
            "gsm8k": {
                "repo_id": GSM8K_REPO_ID,
                "config": GSM8K_CONFIG,
                "revision": GSM8K_REVISION,
                "practice_split": "train",
                "formal_split": "test",
            },
            "math_train": {
                "repo_id": MATH_TRAIN_REPO_ID,
                "revision": MATH_TRAIN_REVISION,
                "practice_split": "train",
            },
            "math500": {
                "repo_id": MATH500_REPO_ID,
                "revision": MATH500_REVISION,
                "formal_split": "test",
            },
        },
        "prompt": {
            "instruction": ORIGINAL_WSP_MATH_INSTRUCTION,
            "separator_repr": repr(PROMPT_SEPARATOR),
            "sha256": hashlib.sha256(
                ORIGINAL_WSP_MATH_INSTRUCTION.encode("utf-8")
            ).hexdigest(),
        },
        "sampling": {
            **PREREGISTERED_SAMPLING.to_dict(),
            "sha256": PREREGISTERED_SAMPLING.fingerprint,
            "substitution": (
                "max_new_tokens=2048 replaces the original 32768-token horizon for "
                "Qwen2.5-0.5B/backend feasibility; fixed before formal evaluation"
            ),
        },
        "fixed_evaluation_demo_denylist": {
            "source": f"lm-eval=={LM_EVAL_VERSION} gsm8k_cot",
            "count": len(demo_hashes),
            "normalized_prompt_sha256": demo_hashes,
            "excluded_practice_ids": list(excluded_demo_ids),
        },
        "overlap_checks": {
            "gsm8k": gsm_overlap,
            "math": math_overlap,
            "global": global_overlap,
        },
        "files": {
            name: _file_entry(root, path, rows_by_name[name]) for name, path in paths.items()
        },
        "access_policy": {
            "editor_visible": ["gsm8k_train", "math_train"],
            "formal_only": ["gsm8k_test", "math500_test"],
            "formal_open_condition": "GGUF Q8_0 round-10 trajectory frozen",
            "allowed_formal_rounds": [0, 10],
        },
        "evaluator": {
            "scoring_contract": "last_box_then_math_verify_strict_v1",
            "distributions": {
                name: distribution_record_provenance(name, expected_version=version)
                for name, version in EVALUATOR_DISTRIBUTIONS.items()
            },
        },
        "data_preparation_environment": {
            name: optional_distribution_record_provenance(name)
            for name in (
                "datasets",
                "huggingface-hub",
                "pyarrow",
                "lm-eval",
                "PyYAML",
            )
        },
    }
    _write_json_atomic(root / "manifest.json", manifest)

    # The editor-side manifest deliberately contains no held-out path, count,
    # ID digest, or dataset fingerprint.
    practice_manifest = {
        "schema_version": DATA_SCHEMA_VERSION,
        "protocol": "wsp-math-astra-v2-practice-only",
        "files": {
            name: manifest["files"][name]  # type: ignore[index]
            for name in ("gsm8k_train", "math_train")
        },
        "formal_data_present": False,
    }
    _write_json_atomic(practice_dir / "manifest.json", practice_manifest)
    seal_formal_data_tree(root)
    return manifest


def prepare_pinned_math_data_v2(output_root: str | Path) -> Mapping[str, object]:
    """Download the three exact revisions and construct the v2 data bundle."""

    if importlib.util.find_spec("datasets") is None:
        raise MathDataError("the datasets package is required to prepare pinned math data")
    from datasets import load_dataset

    gsm = load_dataset(GSM8K_REPO_ID, GSM8K_CONFIG, revision=GSM8K_REVISION)
    math = load_dataset(MATH_TRAIN_REPO_ID, revision=MATH_TRAIN_REVISION)
    math500 = load_dataset(MATH500_REPO_ID, revision=MATH500_REVISION)
    if set(gsm) != {"train", "test"}:
        raise MathDataError(f"unexpected GSM8K splits: {sorted(gsm)}")
    if "train" not in math:
        raise MathDataError(f"MATH-lighteval has no train split: {sorted(math)}")
    if set(math500) != {"test"}:
        raise MathDataError(f"unexpected MATH-500 splits: {sorted(math500)}")
    return build_math_data_v2(
        output_root,
        gsm8k_train_rows=list(gsm["train"]),
        gsm8k_test_rows=list(gsm["test"]),
        math_train_rows_raw=list(math["train"]),
        math500_test_rows=list(math500["test"]),
        fixed_gsm8k_demos=load_fixed_gsm8k_demo_questions(),
        require_pinned_counts=True,
    )


def _read_records(path: Path) -> tuple[MathRecord, ...]:
    result: list[MathRecord] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                    if not isinstance(value, Mapping):
                        raise TypeError("row is not a mapping")
                    result.append(MathRecord.from_mapping(value))
                except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise MathDataError(f"malformed math data at {path}:{line_number}") from exc
    except OSError as exc:
        raise MathDataError(f"cannot read math data file {path}") from exc
    return tuple(result)


def load_manifest(data_root: str | Path) -> Mapping[str, object]:
    root = Path(data_root).expanduser().resolve()
    path = root / "manifest.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MathDataError(f"cannot read math v2 manifest {path}") from exc
    if not isinstance(value, Mapping) or value.get("schema_version") != DATA_SCHEMA_VERSION:
        raise MathDataError("unsupported or malformed math v2 manifest")
    return value


def _verified_manifest_file(
    data_root: Path, manifest: Mapping[str, object], name: str
) -> Path:
    files = manifest.get("files")
    if not isinstance(files, Mapping) or not isinstance(files.get(name), Mapping):
        raise MathDataError(f"manifest has no file entry {name!r}")
    entry = files[name]
    assert isinstance(entry, Mapping)
    relative = entry.get("path")
    expected_hash = entry.get("sha256")
    if not isinstance(relative, str) or not isinstance(expected_hash, str):
        raise MathDataError(f"invalid manifest file entry {name!r}")
    path = (data_root / relative).resolve()
    try:
        path.relative_to(data_root)
    except ValueError as exc:
        raise MathDataError("manifest path escapes the data root") from exc
    if path.is_symlink() or not path.is_file():
        raise MathDataError(f"invalid math data file {path}")
    if file_sha256(path) != expected_hash:
        raise MathDataError(f"math data hash mismatch for {name}")
    return path


class MathPracticePool:
    """Read-only capability exposing training examples and never formal data."""

    _ALLOWED = frozenset({"gsm8k_train", "math_train"})

    def __init__(self, data_root: str | Path) -> None:
        self._root = Path(data_root).expanduser().resolve()
        self._manifest = load_manifest(self._root)
        self._catalog_records: tuple[MathRecord, ...] | None = None

    def records(self, name: str) -> tuple[MathRecord, ...]:
        if name not in self._ALLOWED:
            raise FormalDataAccessError("the editor practice capability cannot open formal data")
        path = _verified_manifest_file(self._root, self._manifest, name)
        rows = _read_records(path)
        if any(row.split != "practice" for row in rows):
            raise MathDataError("a practice file contains a non-practice record")
        return rows

    def editor_examples(self, name: str) -> tuple[dict[str, object], ...]:
        return tuple(row.editor_view() for row in self.records(name))

    def editor_catalog(
        self,
        offset: int,
        count: int,
        *,
        task: TaskName | None = None,
    ) -> tuple[dict[str, object], ...]:
        """Return answer-free train-only discovery metadata for Astra."""

        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0 or count > 512:
            raise ValueError("catalog count must be in [1, 512]")
        if task is not None and task not in {"gsm8k", "math"}:
            raise ValueError("practice task must be gsm8k, math, or omitted")
        if self._catalog_records is None:
            self._catalog_records = (
                *self.records("gsm8k_train"),
                *self.records("math_train"),
            )
        records = self._catalog_records
        if task is not None:
            records = tuple(record for record in records if record.task == task)
        return tuple(
            {
                "item_id": record.item_id,
                "task": record.task,
                "pool": "gsm8k_train" if record.task == "gsm8k" else "math_train",
                "problem": record.problem,
                "metadata": dict(record.metadata),
            }
            for record in records[offset : offset + count]
        )


def load_formal_records_for_evaluator(
    data_root: str | Path,
    name: str,
    *,
    evaluator_capability: object,
) -> tuple[MathRecord, ...]:
    """Internal formal loader requiring an opaque capability from the gate.

    Callers cannot self-assert an ``actor`` string.  The capability's class and
    validation are owned by ``math_v2_evaluation`` and imported lazily to avoid
    exposing the formal loader through the editor's practice object.
    """

    from .math_v2_evaluation import FormalEvaluationPermit

    if not isinstance(evaluator_capability, FormalEvaluationPermit):
        raise FormalDataAccessError("a valid formal-evaluation permit is required")
    mapping = {"gsm8k": "gsm8k_test", "math500": "math500_test"}
    if name not in mapping:
        raise MathDataError(f"unsupported formal task {name!r}")
    root = Path(data_root).expanduser().resolve()
    manifest = load_manifest(root)
    path = _verified_manifest_file(root, manifest, mapping[name])
    rows = _read_records(path)
    if any(row.split != "formal" or row.task != name for row in rows):
        raise MathDataError("formal data file contains a mismatched record")
    return rows
