"""Lazy, fail-closed bridge to the pinned official IFEval checker.

The benchmark implementation is not copied into this package.  At evaluation
time we require exactly ``lm_eval==0.4.9`` and call its task-level
``process_results`` function for every registered prompt/output pair.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import inspect
import math
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from types import ModuleType

LMEVAL_IFEVAL_VERSION = "0.4.9"
OFFICIAL_IFEVAL_PROMPT_COUNT = 541

_OFFICIAL_ROW_FIELDS = frozenset({"item_id", "key", "prompt", "instruction_id_list", "kwargs"})
_RESULT_FIELDS = frozenset(
    {
        "prompt_level_strict_acc",
        "inst_level_strict_acc",
        "prompt_level_loose_acc",
        "inst_level_loose_acc",
    }
)


class OfficialIFEvalError(RuntimeError):
    """The official checker dependency, input, or result failed validation."""


@dataclasses.dataclass(frozen=True, slots=True)
class OfficialIFEvalJudgment:
    """Official prompt- and instruction-level judgments for one output."""

    item_id: str
    prompt_strict: bool
    prompt_loose: bool
    instruction_strict: tuple[bool, ...]
    instruction_loose: tuple[bool, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "prompt_strict": self.prompt_strict,
            "prompt_loose": self.prompt_loose,
            "instruction_strict": list(self.instruction_strict),
            "instruction_loose": list(self.instruction_loose),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class _OfficialUtilities:
    module: ModuleType
    process_results: object
    instruction_ids: frozenset[str]


@lru_cache(maxsize=1)
def _load_official_utilities() -> _OfficialUtilities:
    """Import and validate lm-eval only when official scoring is requested."""

    try:
        installed_version = importlib.metadata.version("lm_eval")
    except importlib.metadata.PackageNotFoundError as exc:
        raise OfficialIFEvalError(
            "official IFEval scoring requires lm_eval==0.4.9 with its ifeval extra"
        ) from exc
    if installed_version != LMEVAL_IFEVAL_VERSION:
        raise OfficialIFEvalError(
            "official IFEval scoring requires exactly "
            f"lm_eval=={LMEVAL_IFEVAL_VERSION}; found {installed_version!r}"
        )
    try:
        module = importlib.import_module("lm_eval.tasks.ifeval.utils")
    except (ImportError, ModuleNotFoundError) as exc:
        raise OfficialIFEvalError(
            "lm_eval.tasks.ifeval.utils could not be imported; install the pinned ifeval extra"
        ) from exc
    if not isinstance(module, ModuleType) or module.__name__ != "lm_eval.tasks.ifeval.utils":
        raise OfficialIFEvalError("loaded IFEval checker module has an unexpected identity")

    expected_dataclasses = {
        "InputExample": ("key", "instruction_id_list", "prompt", "kwargs"),
        "OutputExample": (
            "instruction_id_list",
            "prompt",
            "response",
            "follow_all_instructions",
            "follow_instruction_list",
        ),
    }
    for name, expected_fields in expected_dataclasses.items():
        value = getattr(module, name, None)
        if not isinstance(value, type) or not dataclasses.is_dataclass(value):
            raise OfficialIFEvalError(f"official IFEval utility lacks {name}")
        observed_fields = tuple(field.name for field in dataclasses.fields(value))
        if observed_fields != expected_fields:
            raise OfficialIFEvalError(f"official IFEval {name} schema changed")

    functions = {
        "test_instruction_following_strict": 2,
        "test_instruction_following_loose": 2,
        "process_results": 2,
        "agg_inst_level_acc": 1,
    }
    for name, positional_count in functions.items():
        function = getattr(module, name, None)
        if not callable(function) or not _accepts_positional_arguments(function, positional_count):
            raise OfficialIFEvalError(f"official IFEval utility {name} has changed")

    registry_module = getattr(module, "instructions_registry", None)
    registry = getattr(registry_module, "INSTRUCTION_DICT", None)
    if not isinstance(registry, Mapping) or not registry:
        raise OfficialIFEvalError("official IFEval instruction registry is unavailable")
    instruction_ids = frozenset(registry)
    if not all(isinstance(value, str) and value for value in instruction_ids):
        raise OfficialIFEvalError("official IFEval instruction registry is malformed")
    return _OfficialUtilities(module, module.process_results, instruction_ids)


def evaluate_official_ifeval(
    records: Sequence[Mapping[str, object]],
    outputs: Mapping[str, object] | Iterable[Mapping[str, object]],
    *,
    id_field: str = "item_id",
    output_field: str = "output",
) -> dict[str, OfficialIFEvalJudgment]:
    """Evaluate exact official IFEval rows and raw generations with lm-eval.

    The registered split must contain all 541 prompts with the unmodified
    official row schema plus ``item_id``.  Outputs must cover those IDs exactly
    and contain string-valued raw generations.  Input and output ordering do
    not affect the returned judgments.
    """

    if id_field != "item_id":
        raise OfficialIFEvalError("official IFEval rows must use item_id")
    if output_field != "output":
        raise OfficialIFEvalError("official IFEval generations must use output")
    utilities = _load_official_utilities()
    official_rows = _validate_official_rows(records, utilities.instruction_ids)
    indexed_outputs = _index_outputs(outputs, id_field=id_field, output_field=output_field)
    expected_ids = set(official_rows)
    supplied_ids = set(indexed_outputs)
    if supplied_ids != expected_ids:
        missing = sorted(expected_ids - supplied_ids)
        extra = sorted(supplied_ids - expected_ids)
        raise OfficialIFEvalError(
            "raw outputs do not exactly cover registered IFEval rows; "
            f"missing={missing}, extra={extra}"
        )

    judgments: dict[str, OfficialIFEvalJudgment] = {}
    for item_id, record in official_rows.items():
        output = indexed_outputs[item_id][output_field]
        assert isinstance(output, str)
        document = {
            "key": record["key"],
            "instruction_id_list": list(record["instruction_id_list"]),
            "prompt": record["prompt"],
            "kwargs": [dict(value) for value in record["kwargs"]],
        }
        try:
            raw_result = utilities.process_results(document, [output])  # type: ignore[operator]
        except Exception as exc:
            raise OfficialIFEvalError(
                f"official IFEval checker failed for item {item_id!r}"
            ) from exc
        judgments[item_id] = _validate_result(
            item_id,
            raw_result,
            instruction_count=len(record["instruction_id_list"]),
        )
    return judgments


def _accepts_positional_arguments(function: object, count: int) -> bool:
    try:
        signature = inspect.signature(function)  # type: ignore[arg-type]
        signature.bind(*([object()] * count))
    except (TypeError, ValueError):
        return False
    return True


def _validate_official_rows(
    records: Sequence[Mapping[str, object]], instruction_ids: frozenset[str]
) -> dict[str, dict[str, object]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise OfficialIFEvalError("registered IFEval rows must be a sequence")
    if len(records) != OFFICIAL_IFEVAL_PROMPT_COUNT:
        raise OfficialIFEvalError(
            "registered IFEval split must contain exactly "
            f"{OFFICIAL_IFEVAL_PROMPT_COUNT} prompts; found {len(records)}"
        )
    indexed: dict[str, dict[str, object]] = {}
    seen_keys: set[int] = set()
    for position, raw_record in enumerate(records):
        if not isinstance(raw_record, Mapping):
            raise OfficialIFEvalError(f"IFEval row {position} is not a mapping")
        if set(raw_record) != _OFFICIAL_ROW_FIELDS:
            raise OfficialIFEvalError(
                f"IFEval row {position} does not match the pinned official schema"
            )
        item_id = raw_record["item_id"]
        key = raw_record["key"]
        prompt = raw_record["prompt"]
        raw_instruction_ids = raw_record["instruction_id_list"]
        raw_kwargs = raw_record["kwargs"]
        if not isinstance(item_id, str) or not item_id or item_id in indexed:
            raise OfficialIFEvalError("registered IFEval item IDs are invalid or duplicated")
        if type(key) is not int or key in seen_keys:
            raise OfficialIFEvalError("registered IFEval keys are invalid or duplicated")
        if not isinstance(prompt, str) or not prompt:
            raise OfficialIFEvalError(f"IFEval prompt for {item_id!r} must be nonempty text")
        if (
            not isinstance(raw_instruction_ids, list)
            or not raw_instruction_ids
            or not all(isinstance(value, str) and value for value in raw_instruction_ids)
        ):
            raise OfficialIFEvalError(f"instruction_id_list for {item_id!r} is malformed")
        unknown = sorted(set(raw_instruction_ids).difference(instruction_ids))
        if unknown:
            raise OfficialIFEvalError(
                f"IFEval row {item_id!r} uses unknown instruction IDs: {unknown}"
            )
        if not isinstance(raw_kwargs, list) or len(raw_kwargs) != len(raw_instruction_ids):
            raise OfficialIFEvalError(f"kwargs for {item_id!r} do not align with its instructions")
        normalized_kwargs: list[dict[str, object]] = []
        for value in raw_kwargs:
            if not isinstance(value, Mapping) or not all(isinstance(name, str) for name in value):
                raise OfficialIFEvalError(f"kwargs for {item_id!r} are malformed")
            normalized = dict(value)
            if not _is_json_value(normalized):
                raise OfficialIFEvalError(f"kwargs for {item_id!r} are not finite JSON")
            normalized_kwargs.append(normalized)
        indexed[item_id] = {
            "item_id": item_id,
            "key": key,
            "prompt": prompt,
            "instruction_id_list": list(raw_instruction_ids),
            "kwargs": normalized_kwargs,
        }
        seen_keys.add(key)
    return indexed


def _index_outputs(
    outputs: Mapping[str, object] | Iterable[Mapping[str, object]],
    *,
    id_field: str,
    output_field: str,
) -> dict[str, dict[str, object]]:
    rows: list[Mapping[str, object]] = []
    if isinstance(outputs, Mapping):
        for raw_item_id, value in outputs.items():
            if not isinstance(raw_item_id, str) or not raw_item_id:
                raise OfficialIFEvalError("raw output IDs must be nonempty strings")
            if isinstance(value, Mapping):
                row = dict(value)
                supplied_id = row.setdefault(id_field, raw_item_id)
                if supplied_id != raw_item_id:
                    raise OfficialIFEvalError("raw output mapping key and item_id differ")
            else:
                row = {id_field: raw_item_id, output_field: value}
            rows.append(row)
    else:
        try:
            rows = list(outputs)
        except TypeError as exc:
            raise OfficialIFEvalError("raw outputs must be a mapping or iterable") from exc

    indexed: dict[str, dict[str, object]] = {}
    for position, raw_row in enumerate(rows):
        if not isinstance(raw_row, Mapping):
            raise OfficialIFEvalError(f"raw output row {position} is not a mapping")
        row = dict(raw_row)
        item_id = row.get(id_field)
        output = row.get(output_field)
        if not isinstance(item_id, str) or not item_id or item_id in indexed:
            raise OfficialIFEvalError("raw output IDs are invalid or duplicated")
        if not isinstance(output, str):
            raise OfficialIFEvalError(f"raw output for {item_id!r} must be a string")
        indexed[item_id] = row
    return indexed


def _validate_result(
    item_id: str, raw_result: object, *, instruction_count: int
) -> OfficialIFEvalJudgment:
    if not isinstance(raw_result, Mapping) or set(raw_result) != _RESULT_FIELDS:
        raise OfficialIFEvalError(
            f"official IFEval checker returned an unexpected schema for {item_id!r}"
        )
    prompt_strict = raw_result["prompt_level_strict_acc"]
    prompt_loose = raw_result["prompt_level_loose_acc"]
    instruction_strict = raw_result["inst_level_strict_acc"]
    instruction_loose = raw_result["inst_level_loose_acc"]
    if type(prompt_strict) is not bool or type(prompt_loose) is not bool:
        raise OfficialIFEvalError(
            f"official IFEval prompt judgments are not booleans for {item_id!r}"
        )
    strict_values = _exact_bool_list(instruction_strict, instruction_count, item_id, "strict")
    loose_values = _exact_bool_list(instruction_loose, instruction_count, item_id, "loose")
    if prompt_strict != all(strict_values) or prompt_loose != all(loose_values):
        raise OfficialIFEvalError(
            f"official IFEval prompt/instruction judgments disagree for {item_id!r}"
        )
    if any(strict and not loose for strict, loose in zip(strict_values, loose_values)):
        raise OfficialIFEvalError(f"official IFEval loose judgment is below strict for {item_id!r}")
    return OfficialIFEvalJudgment(
        item_id=item_id,
        prompt_strict=prompt_strict,
        prompt_loose=prompt_loose,
        instruction_strict=strict_values,
        instruction_loose=loose_values,
    )


def _exact_bool_list(
    value: object, expected_length: int, item_id: str, label: str
) -> tuple[bool, ...]:
    if (
        not isinstance(value, list)
        or len(value) != expected_length
        or any(type(item) is not bool for item in value)
    ):
        raise OfficialIFEvalError(
            f"official IFEval {label} instruction judgments are malformed for {item_id!r}"
        )
    return tuple(value)


def _is_json_value(value: object) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(key, str) and _is_json_value(item) for key, item in value.items())
    return False


__all__ = [
    "LMEVAL_IFEVAL_VERSION",
    "OFFICIAL_IFEVAL_PROMPT_COUNT",
    "OfficialIFEvalError",
    "OfficialIFEvalJudgment",
    "evaluate_official_ifeval",
]
