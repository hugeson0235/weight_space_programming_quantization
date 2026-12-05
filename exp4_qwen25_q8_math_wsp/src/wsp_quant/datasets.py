"""Dataset splitting, locking, and leakage-resistant synthetic IFEval probes."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import re
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from .config import canonical_json

SplitName = Literal["visible", "hidden", "final"]


class DatasetError(RuntimeError):
    """Raised for a malformed dataset or an attempted leakage boundary violation."""


class FinalDatasetLocked(DatasetError):
    """Raised when final data is opened before patches are frozen."""


@dataclasses.dataclass(frozen=True, slots=True)
class Example:
    example_id: str
    prompt: str
    target: str | None = None
    metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def public_editor_view(self) -> Mapping[str, Any]:
        return {
            "id": self.example_id,
            "prompt": self.prompt,
            "metadata": dict(self.metadata),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class DatasetFingerprint:
    name: str
    split: SplitName
    count: int
    sha256: str
    id_sha256: str


def _example_payload(example: Example) -> Mapping[str, Any]:
    return {
        "id": example.example_id,
        "prompt": example.prompt,
        "target": example.target,
        "metadata": dict(example.metadata),
    }


def fingerprint_examples(
    name: str, split: SplitName, examples: Sequence[Example]
) -> DatasetFingerprint:
    ids = [item.example_id for item in examples]
    if len(ids) != len(set(ids)):
        raise DatasetError(f"Duplicate example IDs in {name}/{split}")
    payload_digest = hashlib.sha256(
        "\n".join(canonical_json(_example_payload(item)) for item in examples).encode("utf-8")
    ).hexdigest()
    id_digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    return DatasetFingerprint(name, split, len(examples), payload_digest, id_digest)


def deterministic_partition(
    examples: Sequence[Example],
    *,
    visible_count: int,
    hidden_count: int,
    seed: int,
    excluded_ids: Iterable[str] = (),
) -> tuple[list[Example], list[Example], list[Example]]:
    """Partition by a stable seeded hash, independent of input ordering."""

    excluded = set(excluded_ids)
    candidates = [item for item in examples if item.example_id not in excluded]
    if visible_count < 0 or hidden_count < 0:
        raise DatasetError("Split sizes cannot be negative")
    if visible_count + hidden_count > len(candidates):
        raise DatasetError("Not enough examples for requested visible and hidden splits")

    def rank(item: Example) -> bytes:
        material = f"{seed}\0{item.example_id}".encode("utf-8")
        return hashlib.sha256(material).digest()

    ranked = sorted(candidates, key=lambda item: (rank(item), item.example_id))
    visible = ranked[:visible_count]
    hidden = ranked[visible_count : visible_count + hidden_count]
    unused = ranked[visible_count + hidden_count :]
    return visible, hidden, unused


def write_jsonl_atomic(path: str | Path, examples: Sequence[Example]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for item in examples:
                handle.write(canonical_json(_example_payload(item)))
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def read_jsonl(path: str | Path) -> list[Example]:
    result: list[Example] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                result.append(
                    Example(
                        example_id=str(value["id"]),
                        prompt=str(value["prompt"]),
                        target=(None if value.get("target") is None else str(value["target"])),
                        metadata=dict(value.get("metadata", {})),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise DatasetError(f"Malformed JSONL at {path}:{line_number}") from exc
    return result


class DatasetVault:
    """Separates editor-visible, selector-hidden, and final benchmark material."""

    def __init__(self) -> None:
        self._datasets: dict[tuple[str, SplitName], tuple[Example, ...]] = {}
        self._patches_frozen = False
        self._final_opened = False

    def add(self, name: str, split: SplitName, examples: Sequence[Example]) -> DatasetFingerprint:
        key = (name, split)
        if key in self._datasets:
            raise DatasetError(f"Dataset already registered: {name}/{split}")
        frozen = tuple(examples)
        fingerprint = fingerprint_examples(name, split, frozen)
        self._datasets[key] = frozen
        return fingerprint

    def freeze_patches(self) -> None:
        self._patches_frozen = True

    @property
    def final_opened(self) -> bool:
        return self._final_opened

    def editor_examples(self, name: str) -> Iterator[Mapping[str, Any]]:
        for item in self._get(name, "visible"):
            yield item.public_editor_view()

    def selector_examples(self, name: str) -> tuple[Example, ...]:
        return self._get(name, "hidden")

    def final_examples(self, name: str) -> tuple[Example, ...]:
        if not self._patches_frozen:
            raise FinalDatasetLocked("Freeze every candidate patch before opening final data")
        self._final_opened = True
        return self._get(name, "final")

    def _get(self, name: str, split: SplitName) -> tuple[Example, ...]:
        try:
            return self._datasets[(name, split)]
        except KeyError as exc:
            raise DatasetError(f"Dataset not registered: {name}/{split}") from exc


_TOPICS = (
    "urban gardens",
    "battery recycling",
    "public libraries",
    "ocean currents",
    "bicycle safety",
    "sleep routines",
    "volcanic rocks",
    "local history",
    "renewable energy",
    "team communication",
    "food preservation",
    "night photography",
)

_KEYWORDS = ("amber", "cedar", "delta", "lumen", "orbit", "quartz")


def _constraint_for(index: int, rng: random.Random) -> tuple[str, str, Mapping[str, Any]]:
    """Return a family name, natural-language instruction, and machine-checkable spec."""

    family = index % 25
    keyword = _KEYWORDS[index % len(_KEYWORDS)]
    n = 2 + (index % 4)
    options: tuple[tuple[str, str, Mapping[str, Any]], ...] = (
        ("include", f'Include the word "{keyword}".', {"op": "include", "value": keyword}),
        ("exclude", 'Do not use the word "very".', {"op": "exclude", "value": "very"}),
        ("prefix", 'Begin exactly with "Summary:".', {"op": "prefix", "value": "Summary:"}),
        ("suffix", 'End exactly with "Done."', {"op": "suffix", "value": "Done."}),
        ("word_min", f"Use at least {8 + n} words.", {"op": "word_min", "value": 8 + n}),
        ("word_max", f"Use no more than {18 + n} words.", {"op": "word_max", "value": 18 + n}),
        ("sentence_exact", f"Write exactly {n} sentences.", {"op": "sentence_exact", "value": n}),
        (
            "bullets",
            f"Use exactly {n} bullet points beginning with '- '.",
            {"op": "bullets", "value": n},
        ),
        ("numbered", f"Use exactly {n} numbered list items.", {"op": "numbered", "value": n}),
        ("uppercase", "Write the entire answer in uppercase letters.", {"op": "uppercase"}),
        ("lowercase", "Write the entire answer in lowercase letters.", {"op": "lowercase"}),
        (
            "json",
            'Return one JSON object with exactly the keys "topic" and "tip".',
            {"op": "json_keys", "value": ["tip", "topic"]},
        ),
        ("paragraphs", f"Use exactly {n} nonempty paragraphs.", {"op": "paragraphs", "value": n}),
        (
            "questions",
            f"Use exactly {n} question marks.",
            {"op": "char_count", "char": "?", "value": n},
        ),
        (
            "exclamations",
            f"Use exactly {n} exclamation marks.",
            {"op": "char_count", "char": "!", "value": n},
        ),
        ("no_comma", "Do not use commas.", {"op": "char_count", "char": ",", "value": 0}),
        (
            "quoted",
            "Include at least one phrase inside double quotation marks.",
            {"op": "regex", "value": r'"[^"\n]+"'},
        ),
        (
            "parentheses",
            "Include at least one parenthetical phrase.",
            {"op": "regex", "value": r"\([^()]+\)"},
        ),
        ("first_letter", 'The first character must be "A".', {"op": "first_char", "value": "A"}),
        ("last_letter", 'The final character must be "Z".', {"op": "last_char", "value": "Z"}),
        (
            "heading",
            'Start with a Markdown heading "## Response".',
            {"op": "prefix", "value": "## Response"},
        ),
        (
            "repeat",
            f'Use the token "{keyword}" exactly {n} times.',
            {"op": "token_count", "token": keyword, "value": n},
        ),
        ("lines", f"Use exactly {n} nonempty lines.", {"op": "lines", "value": n}),
        ("colon", f"Use exactly {n} colons.", {"op": "char_count", "char": ":", "value": n}),
        (
            "brackets",
            "Include one square-bracketed note.",
            {"op": "regex", "value": r"\[[^\[\]\n]+\]"},
        ),
    )
    _ = rng  # Reserved for deterministic family parameter expansion.
    return options[family]


def generate_synthetic_ifeval(count: int, *, seed: int = 20261126) -> list[Example]:
    """Generate constraint-following development prompts without copying IFEval tests."""

    if count <= 0:
        raise DatasetError("Synthetic IFEval count must be positive")
    rng = random.Random(seed)
    result: list[Example] = []
    for index in range(count):
        family, instruction, spec = _constraint_for(index, rng)
        topic = _TOPICS[(index * 7 + seed) % len(_TOPICS)]
        prompt = f"Give one useful observation about {topic}. {instruction}"
        result.append(
            Example(
                example_id=f"synthetic-ifeval-{seed}-{index:05d}",
                prompt=prompt,
                metadata={"constraint_family": family, "constraints": [dict(spec)]},
            )
        )
    return result


_WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)
_SENTENCE_RE = re.compile(r"[.!?](?:\s|$)")


def check_constraint(text: str, spec: Mapping[str, Any]) -> bool:
    op = spec.get("op")
    stripped = text.strip()
    if op == "include":
        return str(spec["value"]).casefold() in stripped.casefold()
    if op == "exclude":
        return str(spec["value"]).casefold() not in stripped.casefold()
    if op == "prefix":
        return stripped.startswith(str(spec["value"]))
    if op == "suffix":
        return stripped.endswith(str(spec["value"]))
    if op == "word_min":
        return len(_WORD_RE.findall(stripped)) >= int(spec["value"])
    if op == "word_max":
        return len(_WORD_RE.findall(stripped)) <= int(spec["value"])
    if op == "sentence_exact":
        return len(_SENTENCE_RE.findall(stripped)) == int(spec["value"])
    if op == "bullets":
        return sum(line.startswith("- ") for line in stripped.splitlines()) == int(spec["value"])
    if op == "numbered":
        return sum(bool(re.match(r"^\d+[.)]\s", line)) for line in stripped.splitlines()) == int(
            spec["value"]
        )
    if op == "uppercase":
        letters = [char for char in stripped if char.isalpha()]
        return bool(letters) and all(char.isupper() for char in letters)
    if op == "lowercase":
        letters = [char for char in stripped if char.isalpha()]
        return bool(letters) and all(char.islower() for char in letters)
    if op == "json_keys":
        try:
            value = json.loads(stripped)
        except (TypeError, ValueError):
            return False
        return isinstance(value, dict) and sorted(value) == sorted(spec["value"])
    if op == "paragraphs":
        return len([part for part in re.split(r"\n\s*\n", stripped) if part.strip()]) == int(
            spec["value"]
        )
    if op == "char_count":
        return stripped.count(str(spec["char"])) == int(spec["value"])
    if op == "regex":
        return re.search(str(spec["value"]), stripped) is not None
    if op == "first_char":
        return bool(stripped) and stripped[0] == str(spec["value"])
    if op == "last_char":
        return bool(stripped) and stripped[-1] == str(spec["value"])
    if op == "token_count":
        token = re.escape(str(spec["token"]))
        return len(re.findall(rf"(?<!\w){token}(?!\w)", stripped, re.IGNORECASE)) == int(
            spec["value"]
        )
    if op == "lines":
        return len([line for line in stripped.splitlines() if line.strip()]) == int(spec["value"])
    raise DatasetError(f"Unknown synthetic constraint operation: {op}")


def score_synthetic_ifeval(example: Example, response: str) -> Mapping[str, Any]:
    constraints = example.metadata.get("constraints")
    if not isinstance(constraints, list) or not constraints:
        raise DatasetError(f"No constraints for {example.example_id}")
    instruction_results = [check_constraint(response, spec) for spec in constraints]
    return {
        "example_id": example.example_id,
        "prompt_strict": all(instruction_results),
        "instruction_strict": instruction_results,
    }
