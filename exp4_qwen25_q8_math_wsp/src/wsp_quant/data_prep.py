"""Explicit, pinned benchmark preparation outside the editor process."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import importlib.resources
import importlib.util
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from .config import canonical_json
from .datasets import (
    Example,
    deterministic_partition,
    fingerprint_examples,
    generate_synthetic_ifeval,
    write_jsonl_atomic,
)
from .ifeval_official import LMEVAL_IFEVAL_VERSION

GSM8K_REPO_ID = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
IFEVAL_REPO_ID = "google/IFEval"
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"


class DataPreparationError(RuntimeError):
    """Raised before producing an incomplete or non-reproducible data split."""


def stable_example_id(prefix: str, prompt: str) -> str:
    digest = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:20]
    return f"{prefix}-{digest}"


def load_gsm8k_fewshot_questions() -> tuple[str, ...]:
    """Read the exact eight lm-eval `gsm8k_cot` demonstrations."""

    if importlib.util.find_spec("lm_eval") is None:
        raise DataPreparationError("lm-eval is required to identify the fixed GSM8K shots")
    try:
        installed_version = importlib.metadata.version("lm_eval")
    except importlib.metadata.PackageNotFoundError as exc:
        raise DataPreparationError("lm-eval package metadata is unavailable") from exc
    if installed_version != LMEVAL_IFEVAL_VERSION:
        raise DataPreparationError(
            "GSM8K few-shot preparation requires exactly "
            f"lm_eval=={LMEVAL_IFEVAL_VERSION}; found {installed_version!r}"
        )
    resource = importlib.resources.files("lm_eval.tasks.gsm8k").joinpath("gsm8k-cot.yaml")
    try:
        value = yaml.safe_load(resource.read_text(encoding="utf-8"))
        samples = value["fewshot_config"]["samples"]
        questions = tuple(str(item["question"]).strip() for item in samples)
    except (KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        raise DataPreparationError("Installed lm-eval GSM8K task has an unexpected schema") from exc
    if len(questions) != 8 or len(set(questions)) != 8:
        raise DataPreparationError("Expected exactly eight unique gsm8k_cot demonstrations")
    return questions


def gsm8k_examples(records: Sequence[Mapping[str, Any]]) -> list[Example]:
    examples: list[Example] = []
    for record in records:
        question = record.get("question")
        answer = record.get("answer")
        if not isinstance(question, str) or not isinstance(answer, str):
            raise DataPreparationError("GSM8K records require string question and answer fields")
        examples.append(
            Example(
                example_id=stable_example_id("gsm8k", question),
                prompt=question,
                target=answer,
            )
        )
    return examples


def ifeval_examples(records: Sequence[Mapping[str, Any]]) -> list[Example]:
    examples: list[Example] = []
    for index, record in enumerate(records):
        prompt = record.get("prompt")
        if not isinstance(prompt, str):
            raise DataPreparationError("IFEval records require a string prompt field")
        raw = json.loads(canonical_json(record))
        examples.append(
            Example(
                example_id=stable_example_id("ifeval", prompt),
                prompt=prompt,
                metadata={"source_index": index, "official_record": raw},
            )
        )
    return examples


def prepare_pinned_data(
    output_root: str | Path,
    *,
    seed: int = 20261126,
) -> Mapping[str, Any]:
    """Download pinned datasets and create separated dev/final files.

    This function is intentionally not called by import, install, or run setup.
    The CLI requires `--execute` because it reads official final prompts and writes
    a locked local final-data directory.
    """

    if importlib.util.find_spec("datasets") is None:
        raise DataPreparationError("Install wsp-quant[models] for Hugging Face datasets")
    from datasets import load_dataset

    root = Path(output_root).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise DataPreparationError(f"Data output directory is not empty: {root}")
    development = root / "development"
    final = root / "final_locked"
    development.mkdir(parents=True, mode=0o700)
    final.mkdir(parents=True, mode=0o700)

    gsm = load_dataset(GSM8K_REPO_ID, "main", revision=GSM8K_REVISION)
    train = gsm8k_examples(list(gsm["train"]))
    test = gsm8k_examples(list(gsm["test"]))
    fewshot_questions = set(load_gsm8k_fewshot_questions())
    # lm-eval's fixed demonstrations are a separate, hand-written set in the
    # currently pinned task definition; they are not guaranteed to be rows in
    # the pinned GSM8K train split.  Treat all eight prompts as a deny-list,
    # exclude any overlap that does exist, and make final-test overlap a hard
    # leakage failure.  Requiring eight *matched rows* incorrectly rejected the
    # exact revisions registered by this study (their train overlap is zero).
    excluded_ids = {item.example_id for item in train if item.prompt.strip() in fewshot_questions}
    final_fewshot_overlap = {
        item.example_id for item in test if item.prompt.strip() in fewshot_questions
    }
    if final_fewshot_overlap:
        raise DataPreparationError(
            "A fixed GSM8K few-shot demonstration overlaps the pinned final test split"
        )
    visible, hidden, unused = deterministic_partition(
        train,
        visible_count=1024,
        hidden_count=512,
        seed=seed,
        excluded_ids=excluded_ids,
    )

    synthetic = generate_synthetic_ifeval(1536, seed=seed)
    synthetic_visible, synthetic_hidden, synthetic_unused = deterministic_partition(
        synthetic,
        visible_count=1024,
        hidden_count=512,
        seed=seed,
    )
    if synthetic_unused:
        raise AssertionError("Synthetic IFEval split unexpectedly left unused examples")

    official_ifeval = load_dataset(IFEVAL_REPO_ID, revision=IFEVAL_REVISION)
    split_names = list(official_ifeval.keys())
    if len(split_names) != 1:
        raise DataPreparationError(f"Expected one IFEval split, found {split_names}")
    ifeval_final = ifeval_examples(list(official_ifeval[split_names[0]]))
    if len(test) != 1319 or len(ifeval_final) != 541:
        raise DataPreparationError(
            f"Final benchmark sizes changed: GSM8K={len(test)}, IFEval={len(ifeval_final)}"
        )

    outputs = {
        "gsm8k_visible": (development / "gsm8k-visible.jsonl", visible, "visible"),
        "gsm8k_hidden": (development / "gsm8k-hidden.jsonl", hidden, "hidden"),
        "gsm8k_unused": (development / "gsm8k-unused.jsonl", unused, "hidden"),
        "ifeval_synthetic_visible": (
            development / "ifeval-synthetic-visible.jsonl",
            synthetic_visible,
            "visible",
        ),
        "ifeval_synthetic_hidden": (
            development / "ifeval-synthetic-hidden.jsonl",
            synthetic_hidden,
            "hidden",
        ),
        "gsm8k_final": (final / "gsm8k-test.jsonl", test, "final"),
        "ifeval_final": (final / "ifeval.jsonl", ifeval_final, "final"),
    }
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "seed": seed,
        "sources": {
            "gsm8k": {"repo_id": GSM8K_REPO_ID, "revision": GSM8K_REVISION},
            "ifeval": {"repo_id": IFEVAL_REPO_ID, "revision": IFEVAL_REVISION},
        },
        "gsm8k_fewshot_denylist": {
            "count": len(fewshot_questions),
            "prompt_sha256": hashlib.sha256(
                "\n".join(sorted(fewshot_questions)).encode("utf-8")
            ).hexdigest(),
            "train_overlap_count": len(excluded_ids),
            "excluded_train_ids": sorted(excluded_ids),
            "final_overlap_count": 0,
        },
        "files": {},
    }
    for name, (path, examples, split) in outputs.items():
        write_jsonl_atomic(path, examples)
        if split == "final":
            path.chmod(0o600)
        manifest["files"][name] = {
            "path": str(path.relative_to(root)),
            **dataclasses.asdict(fingerprint_examples(name, split, examples)),
        }
    manifest_path = root / "dataset-manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest_path.chmod(0o600)
    return manifest
