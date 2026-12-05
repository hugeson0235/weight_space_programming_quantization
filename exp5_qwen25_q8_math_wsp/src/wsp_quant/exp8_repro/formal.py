"""Pinned formal data and scorers for the Experiment 8 reproduction.

This module is intentionally usable without importing a model backend.  Its
``prepare`` command downloads immutable public dataset files, reconstructs the
exact p10c problem order from *IDs only*, writes normalized held-out files to a
new run-independent tree, and seals that tree.  Historical scores and
generations are neither copied nor serialized.

GPQA Diamond and the private MMLU-Pro ``weightenv`` evaluator are fail-closed.
Their historical identities may be recorded for provenance, but both remain
explicit missing results and neither is replaced by a convenient substitute.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from wsp_quant.ifeval_official import evaluate_official_ifeval

SCHEMA_VERSION = 1
DEFAULT_DATA_ROOT = Path("data/exp8_repro_formal_v1")
DEFAULT_REFERENCE_ROOT = Path("lm_understand-logs-main/exp8_math")
MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
MODEL_CONTEXT_TOKENS = 32_768

FORMAL_BENCHMARK_ORDER = (
    "math500",
    "gsm8k",
    "amc23",
    "minerva",
    "olympiad",
    "mmlupro1k",
    "gpqa",
    "ifeval",
)

SAMPLES_PER_PROBLEM = {
    "math500": 4,
    "gsm8k": 2,
    "amc23": 16,
    "minerva": 4,
    "olympiad": 4,
    "mmlupro1k": 1,
    "gpqa": 4,
    "ifeval": 2,
}

EXPECTED_COUNTS = {
    "math500": 500,
    "gsm8k": 1_319,
    "amc23": 40,
    "minerva": 272,
    "olympiad": 674,
    "mmlupro1k": 1_000,
    "gpqa": 198,
    "ifeval": 541,
}

SAMPLING = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 1.5,
    "requested_max_new_tokens": 32_768,
}

# The reference evaluator passed ``seed=0`` once to vLLM's SamplingParams for
# a batched ``n``-sample request.  llama.cpp exposes a seed for each individual
# generation instead, so the reproduction must make the otherwise implicit
# engine scheduling explicit.  This record is sealed before any formal output
# is generated; it is a documented backend substitution, not a claim of an
# identical random stream.
FORMAL_SEED_PROTOCOL = {
    "protocol_id": "sha256_coordinate_seed_v1",
    "reference": (
        "vLLM SamplingParams(seed=0, n=samples_per_problem) over each "
        "evaluation batch or shard; the reference does not record per-output seeds"
    ),
    "implementation": (
        "one llama.cpp generation per coordinate, seeded by the low 31 bits of "
        "SHA-256('exp8-repro-v1\\0' + run_seed + benchmark + item_id + sample_index)"
    ),
    "pairing": "the source and edited arm use the identical coordinate seed",
    "exact_random_stream_reproduction": False,
    "reason": (
        "the pinned llama.cpp API does not reproduce vLLM's batched n-sample "
        "seed scheduling"
    ),
}

MMLU_PRO_REFERENCE_COMPATIBILITY = {
    "status": "missing_private_weightenv_wrapper",
    "formal_scoring_permitted": False,
    "substitution": None,
    "reason": (
        "the private weightenv prompt/evaluator wrapper used by the reference "
        "experiment is absent, so byte-identical evaluator parity cannot be established"
    ),
    "fixed_reference_subset": (
        "the 1,000 historical p10c IDs are reconstructed in their original order"
    ),
    "public_reconstruction_available_but_not_scored": (
        "a pinned public MMLU-Pro prompt/extractor reconstruction exists only for "
        "provenance tests and is not used as the formal Experiment 8 result"
    ),
    "private_weightenv_wrapper_available": False,
    "private_weightenv_wrapper_byte_identity_resolved": False,
    "interpretation": (
        "no MMLU-Pro score is reported; the public reconstruction must not be "
        "used as a substitute for the unavailable private wrapper"
    ),
    "substitute_dataset_or_checker_used": False,
}

MISSING_FORMAL_RESULTS = {
    "mmlupro1k": MMLU_PRO_REFERENCE_COMPATIBILITY,
    "gpqa": {
        "status": "gated_missing",
        "substitution": None,
        "reason": "no authorized GPQA Diamond dataset credential or local cache",
    },
}

TARGET_CHAT_TEMPLATE_SHA256 = "d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4"
FORMAL_BOOTSTRAP_RESAMPLES = 10_000
FORMAL_CONFIDENCE = 0.95
FORMAL_STATISTICS_SEED = 20_261_129


class FormalDataError(RuntimeError):
    """A source, historical ID manifest, normalized file, or scorer is invalid."""


@dataclasses.dataclass(frozen=True, slots=True)
class SourceFile:
    filename: str
    sha256: str


@dataclasses.dataclass(frozen=True, slots=True)
class SourceSpec:
    repo_id: str
    revision: str
    files: tuple[SourceFile, ...]
    license: str | None
    repo_type: Literal["dataset", "model"] = "dataset"


# Revisions and raw-file hashes were resolved before trajectory execution.
# The first four public datasets not present in the old local cache are pinned
# here just like the already-pinned sources.
SOURCES: dict[str, SourceSpec] = {
    "math500": SourceSpec(
        "HuggingFaceH4/MATH-500",
        "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        (SourceFile("test.jsonl", "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),),
        None,
    ),
    "gsm8k": SourceSpec(
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        (
            SourceFile(
                "main/test-00000-of-00001.parquet",
                "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59",
            ),
        ),
        "MIT",
    ),
    "amc23": SourceSpec(
        "math-ai/amc23",
        "80815d37005feb82cd7f8fbc6901d5d3eff43057",
        (
            SourceFile(
                "test-00000-of-00001.parquet",
                "b696e87ba47be4e879a60fd4ef1d4aa522ba78c5ae013c6aff5cc9788a397c5e",
            ),
        ),
        None,
    ),
    "minerva": SourceSpec(
        "math-ai/minervamath",
        "ee46ddc498933b1977577953250ca5c66be64f96",
        (SourceFile("test.jsonl", "e04ec2bc1d8f80a0091b4b1989f1ffb366f3583f5bae381546a066d4ccc26e3d"),),
        None,
    ),
    "olympiad": SourceSpec(
        "math-ai/olympiadbench",
        "4faaf1e6ec17d11a4218a9bf4c049ecaf954dd84",
        (SourceFile("test.parquet", "0d6dd8ef573dab3510ada86d2e050e7efe30768b27f3b92609753947462a85b6"),),
        None,
    ),
    "mmlupro1k": SourceSpec(
        "TIGER-Lab/MMLU-Pro",
        "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        (
            SourceFile(
                "data/test-00000-of-00001.parquet",
                "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
            ),
            SourceFile(
                "data/validation-00000-of-00001.parquet",
                "139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078",
            ),
        ),
        "MIT",
    ),
    "ifeval": SourceSpec(
        "google/IFEval",
        "966cd89545d6b6acfd7638bc708b98261ca58e84",
        (SourceFile("ifeval_input_data.jsonl", "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),),
        "Apache-2.0",
    ),
}

PUNKT_TAB_SOURCE = SourceSpec(
    "RedHatAI/nltk-punkt-tab",
    "c677a47506d03f8873bd35d77333dd18915beb7f",
    (
        SourceFile("english/abbrev_types.txt", "92a3e070f43d9b4c5534758ca40ad7343b04e7e29bfe0c2eb658a39445a4f779"),
        SourceFile("english/collocations.tab", "8e2da1225e4dd2cc9dba261ee231ccb134859e21b46006e7f472c5ee269af0cf"),
        SourceFile("english/ortho_context.tab", "4bbcca25ed3d3f06c02402abf8419b9f033b8adc06e7b482eca4e45f81a5dc4c"),
        SourceFile("english/sent_starters.txt", "f3f8535483e1dba487241b764945168123bca3209a9645e59acd1225dc76edac"),
    ),
    # nltk_data is distributed under the licenses of its individual packages;
    # this mirror does not declare a machine-readable license.
    None,
    repo_type="model",
)

PUBLIC_RAW_OUTPUT_BENCHMARKS = frozenset({"gsm8k", "ifeval"})
PRIVATE_RAW_OUTPUT_REASONS = {
    "math500": "source card has no machine-readable license",
    "amc23": "source card has no machine-readable license",
    "minerva": "source card has no machine-readable license",
    "olympiad": "source card has no machine-readable license",
    "mmlupro1k": "formal result is missing because the private reference wrapper is unavailable",
    "gpqa": "GPQA requests that question text not be published",
}

_SHARD_RE = re.compile(r"^(?P<name>[a-z0-9]+)_s(?P<index>\d+)of(?P<count>\d+)$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CHOICES = tuple("ABCDEFGHIJ")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _version_or_unavailable(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def build_formal_protocol_commitment(
    data_root: str | Path,
    *,
    run_seed: int,
    statistics_seed: int = FORMAL_STATISTICS_SEED,
    bootstrap_resamples: int = FORMAL_BOOTSTRAP_RESAMPLES,
    confidence: float = FORMAL_CONFIDENCE,
) -> dict[str, Any]:
    """Build the deterministic pre-trajectory formal-protocol commitment.

    Only ``manifest.json`` is read.  In particular, this function never opens
    the mode-000 held-out records.  The returned digest can therefore be bound
    into run preregistration before the editor starts without leaking formal
    prompts or outcomes.
    """

    if type(run_seed) is not int or run_seed < 0:
        raise ValueError("run_seed must be a non-negative integer")
    if type(statistics_seed) is not int or statistics_seed < 0:
        raise ValueError("statistics_seed must be a non-negative integer")
    if type(bootstrap_resamples) is not int or bootstrap_resamples <= 0:
        raise ValueError("bootstrap_resamples must be a positive integer")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be numeric")
    if not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between zero and one")

    root = Path(data_root).expanduser().resolve()
    manifest = _load_manifest(root)
    manifest_path = root / "manifest.json"
    benchmarks = manifest.get("benchmarks")
    if not isinstance(benchmarks, Mapping):
        raise FormalDataError("formal manifest has no benchmark records")

    benchmark_commitments: dict[str, object] = {}
    for benchmark in FORMAL_BENCHMARK_ORDER:
        raw = benchmarks.get(benchmark)
        if not isinstance(raw, Mapping):
            raise FormalDataError(f"formal manifest record is missing for {benchmark}")
        if benchmark in MISSING_FORMAL_RESULTS:
            benchmark_commitments[benchmark] = dict(MISSING_FORMAL_RESULTS[benchmark])
            continue
        if raw.get("status") != "ready":
            raise FormalDataError(f"available formal benchmark is not ready: {benchmark}")
        dataset_sha256 = raw.get("sha256")
        if not isinstance(dataset_sha256, str) or not _SHA256_RE.fullmatch(dataset_sha256):
            raise FormalDataError(f"formal data digest is invalid for {benchmark}")
        benchmark_commitments[benchmark] = {
            "status": "available",
            "dataset_sha256": dataset_sha256,
            "expected_count": EXPECTED_COUNTS[benchmark],
            "samples_per_problem": SAMPLES_PER_PROBLEM[benchmark],
            "historical_id_order_sha256": raw.get("historical_id_order_sha256"),
        }

    module_root = Path(__file__).resolve().parent
    source_files = {
        "formal_data_prompt_and_scorers": Path(__file__).resolve(),
        "formal_runner_and_statistics": module_root / "formal_runner.py",
        "native_generation_adapter": module_root / "forward.py",
        "official_ifeval_wrapper": module_root.parent / "ifeval_official.py",
    }
    source_hashes: dict[str, str] = {}
    for name, path in source_files.items():
        if not path.is_file() or path.is_symlink():
            raise FormalDataError(f"formal protocol source is unavailable: {name}")
        source_hashes[name] = _sha256_file(path)

    instruction_sha256 = hashlib.sha256(MATH_INSTRUCTION.encode("utf-8")).hexdigest()
    body: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": "exp8_qwen25_q8_formal_commitment_v1",
        "data_manifest_sha256": _sha256_file(manifest_path),
        "data_protocol": manifest.get("protocol"),
        "run_seed": run_seed,
        "benchmark_order": list(FORMAL_BENCHMARK_ORDER),
        "available_benchmarks": [
            name for name in FORMAL_BENCHMARK_ORDER if name not in MISSING_FORMAL_RESULTS
        ],
        "benchmarks": benchmark_commitments,
        "sampling": dict(SAMPLING),
        "context_policy": {
            "model_context_tokens": MODEL_CONTEXT_TOKENS,
            "effective_max_new_tokens": (
                "min(requested_max_new_tokens, model_context_tokens - rendered_prompt_tokens)"
            ),
            "rope_scaling_or_context_extension": False,
        },
        "seed_protocol": dict(FORMAL_SEED_PROTOCOL),
        "prompt_identities": {
            "official_chat_template_sha256": TARGET_CHAT_TEMPLATE_SHA256,
            "math": {
                "composition": "problem + '\\n' + instruction",
                "instruction": MATH_INSTRUCTION,
                "instruction_utf8_sha256": instruction_sha256,
            },
            "ifeval": {
                "composition": "verbatim official per-item prompt",
                "per_item_prompts_bound_by_dataset_sha256": benchmark_commitments["ifeval"][
                    "dataset_sha256"
                ],
            },
            "mmlupro1k": {
                "status": "not_rendered_or_scored",
                "reason": MMLU_PRO_REFERENCE_COMPATIBILITY["reason"],
            },
        },
        "scorers": {
            "math": {
                "extraction": "last boxed/fbox answer after optional final </think>",
                "math_verify_required": "0.9.0",
            },
            "ifeval": "official strict and loose prompt/instruction checkers",
            "mmlupro1k": None,
            "gpqa": None,
            "source_code_sha256": source_hashes,
            "runtime_distribution_versions": {
                name: _version_or_unavailable(name)
                for name in (
                    "math-verify",
                    "latex2sympy2-extended",
                    "antlr4-python3-runtime",
                    "lm-eval",
                )
            },
        },
        "statistics": {
            "bootstrap_resamples": bootstrap_resamples,
            "confidence": float(confidence),
            "base_seed": statistics_seed,
            "benchmark_seed_derivation": (
                "base_seed + int.from_bytes(SHA256(benchmark UTF-8)[:4], 'big')"
            ),
            "paired_tests": [
                "item-cluster bootstrap confidence interval",
                "Monte Carlo item sign-flip test",
                "exact sample-level McNemar test (descriptive)",
            ],
        },
        "formal_outputs_observed_when_built": False,
    }
    return {**body, "commitment_sha256": _sha256_json(body)}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise FormalDataError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise FormalDataError(f"non-object JSON at {path}:{line_number}")
            rows.append(value)
    return rows


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise FormalDataError("formal preparation requires pyarrow") from exc
    return [dict(value) for value in pq.read_table(path).to_pylist()]


def _download_source(
    spec: SourceSpec,
    *,
    cache_dir: Path | None,
    local_files_only: bool,
) -> dict[str, Path]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise FormalDataError("formal preparation requires huggingface_hub") from exc
    resolved: dict[str, Path] = {}
    for source_file in spec.files:
        try:
            raw_path = hf_hub_download(
                repo_id=spec.repo_id,
                filename=source_file.filename,
                repo_type=spec.repo_type,
                revision=spec.revision,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            raise FormalDataError(
                f"cannot resolve {spec.repo_id}@{spec.revision}:{source_file.filename}"
            ) from exc
        path = Path(raw_path).resolve(strict=True)
        observed = _sha256_file(path)
        if observed != source_file.sha256:
            raise FormalDataError(
                f"source hash mismatch for {spec.repo_id}:{source_file.filename}; "
                f"expected {source_file.sha256}, found {observed}"
            )
        resolved[source_file.filename] = path
    return resolved


def reconstruct_reference_ids(reference_root: str | Path, benchmark: str) -> list[str]:
    """Reconstruct pre-sharding row order while reading only the historical IDs."""

    if benchmark not in FORMAL_BENCHMARK_ORDER:
        raise FormalDataError(f"unknown benchmark {benchmark!r}")
    parts = Path(reference_root).expanduser().resolve() / "eval" / "p10c" / "parts"
    paths = list(parts.glob(f"{benchmark}_s*of*/{benchmark}_per_problem.json"))
    if not paths:
        raise FormalDataError(f"no historical p10c ID manifests for {benchmark}")
    shards: dict[int, list[str]] = {}
    shard_count: int | None = None
    for path in paths:
        match = _SHARD_RE.fullmatch(path.parent.name)
        if match is None or match.group("name") != benchmark:
            raise FormalDataError(f"malformed historical shard directory: {path.parent.name}")
        index = int(match.group("index"))
        count = int(match.group("count"))
        if shard_count is None:
            shard_count = count
        if count != shard_count or index in shards:
            raise FormalDataError(f"inconsistent historical shards for {benchmark}")
        try:
            raw_rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FormalDataError(f"cannot read historical ID manifest {path}") from exc
        if not isinstance(raw_rows, list):
            raise FormalDataError(f"historical ID manifest is not a list: {path}")
        ids: list[str] = []
        for raw_row in raw_rows:
            item_id = raw_row.get("id") if isinstance(raw_row, Mapping) else None
            if not isinstance(item_id, str) or not item_id:
                raise FormalDataError(f"invalid historical ID in {path}")
            ids.append(item_id)
        shards[index] = ids
    assert shard_count is not None
    if set(shards) != set(range(shard_count)):
        raise FormalDataError(f"historical shards are incomplete for {benchmark}")
    if max(map(len, shards.values())) - min(map(len, shards.values())) > 1:
        raise FormalDataError(f"historical shard sizes are inconsistent for {benchmark}")

    ordered: list[str] = []
    for original_position in range(sum(map(len, shards.values()))):
        index = original_position % shard_count
        offset = original_position // shard_count
        if offset >= len(shards[index]):
            raise FormalDataError(f"historical slicing layout is invalid for {benchmark}")
        ordered.append(shards[index][offset])
    if len(ordered) != EXPECTED_COUNTS[benchmark] or len(set(ordered)) != len(ordered):
        raise FormalDataError(f"historical IDs have wrong count or duplicates for {benchmark}")
    return ordered


def _order_rows(
    rows: Iterable[dict[str, Any]], reference_ids: Sequence[str], *, allow_reference_subset: bool = False
) -> list[dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id or item_id in indexed:
            raise FormalDataError("normalized source IDs are missing or duplicated")
        indexed[item_id] = row
    reference_set = set(reference_ids)
    if not reference_set.issubset(indexed):
        raise FormalDataError(f"source is missing historical IDs: {sorted(reference_set - indexed)[:10]}")
    if not allow_reference_subset and set(indexed) != reference_set:
        raise FormalDataError("source and historical ID sets differ")
    return [indexed[item_id] for item_id in reference_ids]


def _format_mmlu_example(row: Mapping[str, Any], *, including_answer: bool) -> str:
    question = row.get("question")
    options = row.get("options")
    if not isinstance(question, str) or not isinstance(options, list) or not options:
        raise FormalDataError("malformed MMLU-Pro question/options")
    if len(options) > len(_CHOICES) or not all(isinstance(option, str) for option in options):
        raise FormalDataError("MMLU-Pro options must be one to ten strings")
    prompt = "Question:\n" + question + "\nOptions:\n"
    prompt += "".join(f"{_CHOICES[index]}. {option}\n" for index, option in enumerate(options))
    if including_answer:
        cot = row.get("cot_content")
        if not isinstance(cot, str):
            raise FormalDataError("MMLU-Pro demonstration has no cot_content")
        prompt += cot.replace(
            "A: Let's think step by step.", "Answer: Let's think step by step."
        )
        return prompt + "\n\n"
    return prompt + "Answer: Let's think step by step."


def format_mmlu_pro_prompt(
    row: Mapping[str, Any], validation_rows: Sequence[Mapping[str, Any]]
) -> str:
    """Render the public official MMLU-Pro five-shot CoT prompt.

    The private ``weightenv`` wrapper imported by the reference evaluator is not
    in the snapshot.  Its documented behavior is reconstructed from MMLU-Pro's
    public ``evaluate_from_local.py`` and ``cot_prompt_lib/initial_prompt.txt``;
    byte identity with the omitted wrapper remains unresolved.
    """

    category = row.get("category")
    if not isinstance(category, str) or not category:
        raise FormalDataError("MMLU-Pro row has no category")
    demonstrations = [value for value in validation_rows if value.get("category") == category]
    if len(demonstrations) < 5:
        raise FormalDataError(f"MMLU-Pro category {category!r} has fewer than five demos")
    description = (
        "The following are multiple choice questions (with answers) about "
        f'{category}. Think step by step and then finish your answer with "the answer is (X)" '
        "where X is the correct letter choice.\n"
    )
    examples = "".join(_format_mmlu_example(value, including_answer=True) for value in demonstrations[:5])
    return description + examples + _format_mmlu_example(row, including_answer=False)


def extract_mc_answer(text: str) -> str | None:
    """Apply the official MMLU-Pro three-stage answer extraction, without guessing."""

    if not isinstance(text, str):
        return None
    response = text.split("</think>")[-1].strip() if "</think>" in text else text
    match = re.search(r"answer is \(?([A-J])\)?", response)
    if match is not None:
        return match.group(1)
    match = re.search(r".*[aA]nswer:\s*([A-J])", response)
    if match is not None:
        return match.group(1)
    match = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", response, flags=re.DOTALL)
    return match.group(0) if match is not None else None


def _normalize_sources(
    downloaded: Mapping[str, Mapping[str, Path]],
    reference_ids: Mapping[str, Sequence[str]],
) -> dict[str, list[dict[str, Any]]]:
    normalized: dict[str, list[dict[str, Any]]] = {}

    rows = _read_jsonl(downloaded["math500"]["test.jsonl"])
    normalized["math500"] = _order_rows(
        [
            {
                "id": str(row["unique_id"]),
                "kind": "math",
                "problem": str(row["problem"]),
                "answer": str(row["answer"]),
            }
            for row in rows
        ],
        reference_ids["math500"],
    )

    rows = _read_parquet(downloaded["gsm8k"]["main/test-00000-of-00001.parquet"])
    normalized["gsm8k"] = _order_rows(
        [
            {
                "id": f"gsm8k_test_{index}",
                "kind": "math",
                "problem": str(row["question"]),
                "answer": str(row["answer"]).split("####")[-1].strip().replace(",", ""),
            }
            for index, row in enumerate(rows)
        ],
        reference_ids["gsm8k"],
    )

    rows = _read_parquet(downloaded["amc23"]["test-00000-of-00001.parquet"])
    normalized["amc23"] = _order_rows(
        [
            {
                "id": f"amc23_{row['id']}",
                "kind": "math",
                "problem": str(row["question"]),
                "answer": str(row["answer"]),
            }
            for row in rows
        ],
        reference_ids["amc23"],
    )

    rows = _read_jsonl(downloaded["minerva"]["test.jsonl"])
    normalized["minerva"] = _order_rows(
        [
            {
                "id": f"minerva_{index}",
                "kind": "math",
                "problem": str(row["question"]),
                "answer": str(row["answer"]),
            }
            for index, row in enumerate(rows)
        ],
        reference_ids["minerva"],
    )

    rows = _read_parquet(downloaded["olympiad"]["test.parquet"])
    olympiad_rows: list[dict[str, Any]] = []
    for row in rows:
        if (
            row.get("language") != "English"
            or row.get("modality") != "Text-only"
            or row.get("question_type") != "Open-ended"
        ):
            continue
        answer = row.get("final_answer")
        if isinstance(answer, str):
            if answer.startswith("["):
                try:
                    answer = ast.literal_eval(answer)
                except (SyntaxError, ValueError) as exc:
                    raise FormalDataError("invalid OlympiadBench final_answer list") from exc
            else:
                answer = [answer]
        if not isinstance(answer, list):
            answer = [answer]
        olympiad_rows.append(
            {
                "id": f"olympiad_{row['id']}",
                "kind": "math",
                "problem": str(row["question"]),
                "answer": ", ".join(str(value) for value in answer),
            }
        )
    normalized["olympiad"] = _order_rows(
        olympiad_rows,
        reference_ids["olympiad"],
    )

    test_rows = _read_parquet(
        downloaded["mmlupro1k"]["data/test-00000-of-00001.parquet"]
    )
    validation_rows = _read_parquet(
        downloaded["mmlupro1k"]["data/validation-00000-of-00001.parquet"]
    )
    mmlu_rows = []
    for row in test_rows:
        answer = row.get("answer")
        if not isinstance(answer, str) or answer not in _CHOICES:
            raise FormalDataError("invalid MMLU-Pro answer label")
        mmlu_rows.append(
            {
                "id": f"mmlupro_{row['question_id']}",
                "kind": "mc",
                "prompt": format_mmlu_pro_prompt(row, validation_rows),
                "answer": answer,
                "question_id": int(row["question_id"]),
                "category": str(row["category"]),
            }
        )
    normalized["mmlupro1k"] = _order_rows(
        mmlu_rows,
        reference_ids["mmlupro1k"],
        allow_reference_subset=True,
    )

    rows = _read_jsonl(downloaded["ifeval"]["ifeval_input_data.jsonl"])
    ifeval_rows = []
    for row in rows:
        key = row.get("key")
        if type(key) is not int:
            raise FormalDataError("IFEval key must be an integer")
        ifeval_rows.append(
            {
                "item_id": f"ifeval_{key}",
                "key": key,
                "prompt": row.get("prompt"),
                "instruction_id_list": row.get("instruction_id_list"),
                "kwargs": row.get("kwargs"),
            }
        )
    # The official checker requires item_id, while all other normalized rows
    # use id.  Add id only for preparation ordering, then remove it.
    ordered_ifeval = _order_rows(
        [{"id": row["item_id"], **row} for row in ifeval_rows],
        reference_ids["ifeval"],
    )
    for row in ordered_ifeval:
        del row["id"]
    normalized["ifeval"] = ordered_ifeval
    return normalized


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
    finally:
        temporary.unlink(missing_ok=True)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o400)


def _source_manifest(spec: SourceSpec) -> dict[str, Any]:
    return {
        "repo_id": spec.repo_id,
        "repo_type": spec.repo_type,
        "revision": spec.revision,
        "files": [dataclasses.asdict(value) for value in spec.files],
        "declared_license": spec.license,
    }


def prepare_formal_data(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    *,
    reference_root: str | Path = DEFAULT_REFERENCE_ROOT,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Prepare and seal the exact formal benchmark order outside any run.

    An existing valid tree is returned unchanged.  An existing invalid tree is
    never overwritten.
    """

    target = Path(data_root).expanduser().resolve()
    reference = Path(reference_root).expanduser().resolve()
    cache = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
    if target.exists():
        return verify_formal_data(target)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.prepare-", dir=target.parent))
    try:
        staging.chmod(0o700)
        reference_ids = {
            benchmark: reconstruct_reference_ids(reference, benchmark)
            for benchmark in FORMAL_BENCHMARK_ORDER
        }
        downloaded = {
            benchmark: _download_source(
                spec,
                cache_dir=cache,
                local_files_only=local_files_only,
            )
            for benchmark, spec in SOURCES.items()
        }
        normalized = _normalize_sources(downloaded, reference_ids)
        formal_dir = staging / "formal_locked"
        formal_dir.mkdir(mode=0o700)
        benchmark_manifest: dict[str, Any] = {}
        for benchmark in FORMAL_BENCHMARK_ORDER:
            ids = reference_ids[benchmark]
            if benchmark == "gpqa":
                benchmark_manifest[benchmark] = {
                    "status": "gated_missing",
                    "expected_count": EXPECTED_COUNTS[benchmark],
                    "samples_per_problem": SAMPLES_PER_PROBLEM[benchmark],
                    "historical_id_order_sha256": _sha256_json(ids),
                    "source": {
                        "repo_id": "Idavidrein/gpqa",
                        "configuration": "gpqa_diamond",
                        "revision": None,
                        "access": "gated; no authorized local credential or cache",
                    },
                    "substitution": None,
                    "raw_output_policy": "private_only",
                }
                continue
            rows = normalized[benchmark]
            if len(rows) != EXPECTED_COUNTS[benchmark]:
                raise FormalDataError(f"wrong normalized row count for {benchmark}")
            output = formal_dir / f"{benchmark}.jsonl"
            _write_jsonl(output, rows)
            benchmark_manifest[benchmark] = {
                "status": "ready",
                "kind": "ifeval" if benchmark == "ifeval" else rows[0]["kind"],
                "expected_count": EXPECTED_COUNTS[benchmark],
                "samples_per_problem": SAMPLES_PER_PROBLEM[benchmark],
                "path": f"formal_locked/{benchmark}.jsonl",
                "sha256": _sha256_file(output),
                "historical_id_order_sha256": _sha256_json(ids),
                "source": _source_manifest(SOURCES[benchmark]),
                "raw_output_policy": (
                    "public_permitted" if benchmark in PUBLIC_RAW_OUTPUT_BENCHMARKS else "private_pending_license"
                ),
                **(
                    {
                        "reference_compatibility": dict(MMLU_PRO_REFERENCE_COMPATIBILITY),
                        "formal_scoring_permitted": False,
                    }
                    if benchmark == "mmlupro1k"
                    else {}
                ),
            }

        punkt_paths = _download_source(
            PUNKT_TAB_SOURCE,
            cache_dir=cache,
            local_files_only=local_files_only,
        )
        punkt_root = staging / "resources" / "nltk" / "tokenizers" / "punkt_tab"
        for filename, source_path in punkt_paths.items():
            destination = punkt_root / filename
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.copyfile(source_path, destination)
            destination.chmod(0o444)

        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "protocol": "experiment8_model_substitution_qwen25_05b_gguf_q8_0_v1",
            "benchmark_order": list(FORMAL_BENCHMARK_ORDER),
            "sampling": dict(SAMPLING),
            "formal_seed_protocol": dict(FORMAL_SEED_PROTOCOL),
            "model_context_tokens": MODEL_CONTEXT_TOKENS,
            "math_prompt_instruction": MATH_INSTRUCTION,
            "reference_id_source": {
                "experiment": "exp8_math/runs/p10c",
                "method": "interleave per_problem IDs from historical rows[i::k] shards",
                "historical_scores_or_generations_copied": False,
            },
            "benchmarks": benchmark_manifest,
            "resources": {
                "nltk_punkt_tab": {
                    **_source_manifest(PUNKT_TAB_SOURCE),
                    "path": "resources/nltk/tokenizers/punkt_tab",
                    "scope": "English model files required by the official IFEval checker",
                    "provenance_note": (
                        "content-addressed Hugging Face mirror used because the execution environment "
                        "blocks the canonical nltk_data GitHub endpoint"
                    ),
                }
            },
            "scorers": {
                "math_verify": "0.9.0",
                "latex2sympy2_extended": "1.11.0",
                "antlr4_python3_runtime": "4.13.2",
                "lm_eval_official_ifeval": "0.4.9",
                "multiple_choice": None,
            },
            "deviations": [
                "The private weightenv MMLU-Pro wrapper is unavailable; MMLU-Pro remains an explicit missing result with no substitute. A public reconstruction retained for provenance is not scored.",
                "GPQA is gated and remains a missing result; no substitute is used.",
                "Original dataset revisions were not recorded; immutable revisions above were pinned before the new trajectory and validated against all historical IDs.",
            ],
            "raw_output_privacy": {
                "public_benchmarks": sorted(PUBLIC_RAW_OUTPUT_BENCHMARKS),
                "private_reasons": dict(PRIVATE_RAW_OUTPUT_REASONS),
            },
        }
        _atomic_json(staging / "manifest.json", manifest, mode=0o400)
        # Held-out records are inaccessible until explicitly opened by the
        # post-freeze evaluator.  Resources remain readable by that evaluator.
        formal_dir.chmod(0o000)
        for directory in sorted((staging / "resources").rglob("*"), reverse=True):
            if directory.is_dir():
                directory.chmod(0o500)
        (staging / "resources").chmod(0o500)
        os.replace(staging, target)
        return verify_formal_data(target)
    except Exception:
        # Only the uniquely-created staging directory is removed; an existing
        # target is never modified or replaced.
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _load_manifest(data_root: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FormalDataError(f"cannot read formal manifest at {data_root}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise FormalDataError("formal manifest schema mismatch")
    if manifest.get("benchmark_order") != list(FORMAL_BENCHMARK_ORDER):
        raise FormalDataError("formal benchmark order changed")
    return manifest


@contextlib.contextmanager
def _temporarily_open_formal(data_root: Path) -> Iterator[Path]:
    formal = data_root / "formal_locked"
    try:
        mode = stat.S_IMODE(formal.stat().st_mode)
    except OSError as exc:
        raise FormalDataError("formal data directory is absent") from exc
    if mode not in {0o000, 0o700}:
        raise FormalDataError(f"unexpected formal data mode {mode:o}")
    formal.chmod(0o700)
    try:
        yield formal
    finally:
        formal.chmod(0o000)


def verify_formal_data(data_root: str | Path = DEFAULT_DATA_ROOT) -> dict[str, Any]:
    """Verify all ready normalized files and pinned punkt resources, then reseal."""

    root = Path(data_root).expanduser().resolve()
    manifest = _load_manifest(root)
    benchmarks = manifest.get("benchmarks")
    if not isinstance(benchmarks, Mapping) or set(benchmarks) != set(FORMAL_BENCHMARK_ORDER):
        raise FormalDataError("formal benchmark manifest is incomplete")
    with _temporarily_open_formal(root) as formal:
        for benchmark in FORMAL_BENCHMARK_ORDER:
            record = benchmarks[benchmark]
            if not isinstance(record, Mapping):
                raise FormalDataError(f"malformed manifest record for {benchmark}")
            if benchmark == "gpqa":
                if record.get("status") != "gated_missing" or record.get("substitution") is not None:
                    raise FormalDataError("GPQA must remain gated and unsubstituted")
                continue
            if record.get("status") != "ready":
                raise FormalDataError(f"ready benchmark marked unavailable: {benchmark}")
            path = formal / f"{benchmark}.jsonl"
            if _sha256_file(path) != record.get("sha256"):
                raise FormalDataError(f"normalized data hash changed for {benchmark}")
            rows = _read_jsonl(path)
            if len(rows) != EXPECTED_COUNTS[benchmark]:
                raise FormalDataError(f"normalized count changed for {benchmark}")
            ids = [row["item_id"] if benchmark == "ifeval" else row["id"] for row in rows]
            if len(set(ids)) != len(ids):
                raise FormalDataError(f"normalized IDs duplicated for {benchmark}")
            if _sha256_json(ids) != record.get("historical_id_order_sha256"):
                raise FormalDataError(f"normalized ID order changed for {benchmark}")
    resource = root / "resources" / "nltk" / "tokenizers" / "punkt_tab"
    for source_file in PUNKT_TAB_SOURCE.files:
        path = resource / source_file.filename
        if _sha256_file(path) != source_file.sha256:
            raise FormalDataError(f"punkt_tab resource hash changed: {source_file.filename}")
    return manifest


@contextlib.contextmanager
def open_formal_records(
    data_root: str | Path, benchmark: str
) -> Iterator[list[dict[str, Any]]]:
    """Open one verified held-out set; orchestration must enforce freeze-first use."""

    if benchmark in MISSING_FORMAL_RESULTS:
        reason = MISSING_FORMAL_RESULTS[benchmark]["reason"]
        raise FormalDataError(f"{benchmark} is an explicit missing formal result: {reason}")
    if benchmark not in FORMAL_BENCHMARK_ORDER:
        raise FormalDataError(f"unknown benchmark {benchmark!r}")
    root = Path(data_root).expanduser().resolve()
    manifest = _load_manifest(root)
    record = manifest["benchmarks"][benchmark]
    with _temporarily_open_formal(root) as formal:
        path = formal / f"{benchmark}.jsonl"
        if _sha256_file(path) != record["sha256"]:
            raise FormalDataError(f"normalized data hash changed for {benchmark}")
        yield _read_jsonl(path)


def activate_punkt_tab(data_root: str | Path) -> Path:
    """Prepend the pinned local NLTK resource tree used by official IFEval."""

    root = Path(data_root).expanduser().resolve()
    nltk_root = root / "resources" / "nltk"
    for source_file in PUNKT_TAB_SOURCE.files:
        path = nltk_root / "tokenizers" / "punkt_tab" / source_file.filename
        if _sha256_file(path) != source_file.sha256:
            raise FormalDataError(f"punkt_tab resource hash changed: {source_file.filename}")
    try:
        import nltk
    except ImportError as exc:
        raise FormalDataError("official IFEval requires NLTK") from exc
    value = str(nltk_root)
    if value in nltk.data.path:
        nltk.data.path.remove(value)
    nltk.data.path.insert(0, value)
    return nltk_root


def evaluate_ifeval_sample(
    data_root: str | Path,
    records: Sequence[Mapping[str, object]],
    outputs: Mapping[str, object] | Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Run the reference IFEval answer extraction and official strict checker.

    Experiment 8 grades only the answer after the final ``</think>`` marker
    when one is present, and otherwise grades the stripped response for a
    non-thinking model.  Qwen2.5 has no thinking protocol, but retaining this
    extraction rule is part of reproducing the original evaluator rather than
    relying on the target never to emit that literal text.
    """

    activate_punkt_tab(data_root)

    def answer_text(value: str) -> str:
        return value.split("</think>")[-1].strip()

    if isinstance(outputs, Mapping):
        normalized: Mapping[str, object] | list[Mapping[str, object]] = {}
        mapped: dict[str, object] = {}
        for item_id, value in outputs.items():
            if isinstance(value, str):
                mapped[item_id] = answer_text(value)
            elif isinstance(value, Mapping):
                row = dict(value)
                if isinstance(row.get("output"), str):
                    row["output"] = answer_text(row["output"])
                mapped[item_id] = row
            else:
                mapped[item_id] = value
        normalized = mapped
    else:
        rows: list[Mapping[str, object]] = []
        for value in outputs:
            if not isinstance(value, Mapping):
                # Preserve the official wrapper's fail-closed type error.
                rows.append(value)  # type: ignore[arg-type]
                continue
            row = dict(value)
            if isinstance(row.get("output"), str):
                row["output"] = answer_text(row["output"])
            rows.append(row)
        normalized = rows
    judgments = evaluate_official_ifeval(records, normalized)
    return {item_id: judgment.to_dict() for item_id, judgment in judgments.items()}


def render_formal_user_prompt(record: Mapping[str, Any]) -> str:
    kind = record.get("kind")
    if kind == "math":
        problem = record.get("problem")
        if not isinstance(problem, str):
            raise FormalDataError("math record has no problem")
        return problem + "\n" + MATH_INSTRUCTION
    if kind == "mc":
        prompt = record.get("prompt")
        if not isinstance(prompt, str):
            raise FormalDataError("multiple-choice record has no prompt")
        return prompt
    # Official IFEval rows intentionally have no synthetic kind field.
    if "instruction_id_list" in record:
        prompt = record.get("prompt")
        if not isinstance(prompt, str):
            raise FormalDataError("IFEval record has no prompt")
        return prompt
    raise FormalDataError("unknown formal record kind")


def last_boxed_answer(text: str) -> str | None:
    """Exact public Experiment 8 last-boxed extraction behavior."""

    if not isinstance(text, str):
        return None
    answer_text = text.split("</think>")[-1].strip() if "</think>" in text else text
    index = answer_text.rfind("\\boxed")
    if index < 0:
        index = answer_text.rfind("\\fbox")
    if index < 0:
        return None
    key = "\\boxed" if answer_text.startswith("\\boxed", index) else "\\fbox"
    rest = answer_text[index + len(key) :]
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


def score_math_answer(raw_output: str, gold: str) -> dict[str, object]:
    """Score with the exact pinned math-verify call used by public Exp8 code."""

    try:
        version = importlib.metadata.version("math-verify")
    except importlib.metadata.PackageNotFoundError as exc:
        raise FormalDataError("math-verify==0.9.0 is required") from exc
    if version != "0.9.0":
        raise FormalDataError(f"math-verify==0.9.0 is required; found {version}")
    prediction = last_boxed_answer(raw_output)
    if prediction is None:
        return {"correct": False, "prediction": None, "extraction_failed": True}
    from math_verify import parse, verify

    try:
        parsed_gold = parse("\\boxed{" + gold + "}", parsing_timeout=5)
        parsed_prediction = parse("\\boxed{" + prediction + "}", parsing_timeout=5)
        correct = bool(
            parsed_gold
            and parsed_prediction
            and verify(parsed_gold, parsed_prediction, timeout_seconds=5)
        )
    except Exception:
        correct = False
    return {"correct": correct, "prediction": prediction, "extraction_failed": False}


def score_mc_answer(raw_output: str, gold: str) -> dict[str, object]:
    prediction = extract_mc_answer(raw_output)
    return {
        "correct": prediction == gold,
        "prediction": prediction,
        "extraction_failed": prediction is None,
    }


def deterministic_sample_seed(
    run_seed: int, benchmark: str, item_id: str, sample_index: int
) -> int:
    """Stable paired seed implementing ``FORMAL_SEED_PROTOCOL``.

    This intentionally does not claim to reproduce the reference vLLM random
    stream.  It removes batch/resume order from the llama.cpp result and gives
    the two model arms identical random coordinates.
    """

    if benchmark not in FORMAL_BENCHMARK_ORDER or sample_index < 0:
        raise ValueError("invalid formal seed coordinates")
    payload = f"exp8-repro-v1\0{run_seed}\0{benchmark}\0{item_id}\0{sample_index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7FFFFFFF


def max_new_tokens_for_prompt(prompt_tokens: int) -> int:
    """Largest valid Qwen2.5 generation cap without context or RoPE extension."""

    if type(prompt_tokens) is not int or not 0 <= prompt_tokens < MODEL_CONTEXT_TOKENS:
        raise FormalDataError("prompt must occupy between 0 and 32,767 tokens")
    return MODEL_CONTEXT_TOKENS - prompt_tokens


def assert_raw_output_publication_allowed(benchmark: str) -> None:
    """Fail closed when raw text might reproduce data without a clear license."""

    if benchmark not in FORMAL_BENCHMARK_ORDER:
        raise FormalDataError(f"unknown benchmark {benchmark!r}")
    if benchmark not in PUBLIC_RAW_OUTPUT_BENCHMARKS:
        reason = PRIVATE_RAW_OUTPUT_REASONS[benchmark]
        raise FormalDataError(f"raw-output publication prohibited for {benchmark}: {reason}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="download, normalize, validate, and seal")
    prepare.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    prepare.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    prepare.add_argument("--cache-dir", type=Path)
    prepare.add_argument("--local-files-only", action="store_true")
    verify = subparsers.add_parser("verify", help="verify and reseal a prepared tree")
    verify.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _build_parser().parse_args(argv)
    if arguments.command == "prepare":
        manifest = prepare_formal_data(
            arguments.data_root,
            reference_root=arguments.reference_root,
            cache_dir=arguments.cache_dir,
            local_files_only=arguments.local_files_only,
        )
    else:
        manifest = verify_formal_data(arguments.data_root)
    summary = {
        "data_root": str(arguments.data_root.expanduser().resolve()),
        "schema_version": manifest["schema_version"],
        "benchmarks": {
            name: value["status"] for name, value in manifest["benchmarks"].items()
        },
    }
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
