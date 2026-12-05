from __future__ import annotations

import dataclasses
from types import ModuleType, SimpleNamespace

import pytest

import wsp_quant.ifeval_official as official
from wsp_quant.ifeval_official import (
    OFFICIAL_IFEVAL_PROMPT_COUNT,
    OfficialIFEvalError,
    evaluate_official_ifeval,
)


def _records() -> list[dict[str, object]]:
    return [
        {
            "item_id": f"ifeval-{index:04d}",
            "key": 1000 + index,
            "prompt": f"Return fixture response {index}",
            "instruction_id_list": ["fixture:instruction"],
            "kwargs": [{}],
        }
        for index in range(OFFICIAL_IFEVAL_PROMPT_COUNT)
    ]


def _fake_utils() -> tuple[ModuleType, list[tuple[dict[str, object], list[str]]]]:
    module = ModuleType("lm_eval.tasks.ifeval.utils")
    calls: list[tuple[dict[str, object], list[str]]] = []

    @dataclasses.dataclass
    class InputExample:
        key: int
        instruction_id_list: list[str]
        prompt: str
        kwargs: list[dict[str, object]]

    @dataclasses.dataclass
    class OutputExample:
        instruction_id_list: list[str]
        prompt: str
        response: str
        follow_all_instructions: bool
        follow_instruction_list: list[bool]

    def strict(inp, response):
        return None

    def loose(inp, response):
        return None

    def process_results(doc, results):
        calls.append((doc, results))
        strict_pass = results[0] == "strict-pass"
        loose_pass = strict_pass or results[0] == "loose-pass"
        return {
            "prompt_level_strict_acc": strict_pass,
            "inst_level_strict_acc": [strict_pass],
            "prompt_level_loose_acc": loose_pass,
            "inst_level_loose_acc": [loose_pass],
        }

    def aggregate(items):
        return 0.0

    module.InputExample = InputExample
    module.OutputExample = OutputExample
    module.test_instruction_following_strict = strict
    module.test_instruction_following_loose = loose
    module.process_results = process_results
    module.agg_inst_level_acc = aggregate
    module.instructions_registry = SimpleNamespace(INSTRUCTION_DICT={"fixture:instruction": object})
    return module, calls


@pytest.fixture
def fake_lm_eval(monkeypatch: pytest.MonkeyPatch):
    module, calls = _fake_utils()
    official._load_official_utilities.cache_clear()
    monkeypatch.setattr(official.importlib.metadata, "version", lambda name: "0.4.9")
    monkeypatch.setattr(official.importlib, "import_module", lambda name: module)
    yield module, calls
    official._load_official_utilities.cache_clear()


def test_official_checker_scores_all_rows_from_raw_outputs(fake_lm_eval) -> None:
    _, calls = fake_lm_eval
    records = _records()
    outputs = {
        row["item_id"]: {
            "output": (
                "strict-pass" if row["item_id"] in {"ifeval-0000", "ifeval-0540"} else "loose-pass"
            ),
            "ignored_telemetry": index,
        }
        for index, row in enumerate(reversed(records))
    }

    judgments = evaluate_official_ifeval(records, outputs)

    assert list(judgments) == [row["item_id"] for row in records]
    assert judgments["ifeval-0000"].prompt_strict is True
    assert judgments["ifeval-0000"].instruction_strict == (True,)
    assert judgments["ifeval-0540"].prompt_strict is True
    assert judgments["ifeval-0001"].prompt_strict is False
    assert judgments["ifeval-0001"].prompt_loose is True
    assert len(calls) == OFFICIAL_IFEVAL_PROMPT_COUNT
    assert set(calls[0][0]) == {"key", "instruction_id_list", "prompt", "kwargs"}
    assert calls[0][1] == ["strict-pass"]


def test_official_checker_requires_exact_dependency_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    official._load_official_utilities.cache_clear()
    monkeypatch.setattr(official.importlib.metadata, "version", lambda name: "0.4.9.1")
    with pytest.raises(OfficialIFEvalError, match="exactly lm_eval==0.4.9"):
        evaluate_official_ifeval(_records(), {})
    official._load_official_utilities.cache_clear()


def test_official_checker_rejects_schema_and_coverage_drift(fake_lm_eval) -> None:
    records = _records()
    outputs = {row["item_id"]: "strict-pass" for row in records}

    malformed = [dict(row) for row in records]
    malformed[0].pop("kwargs")
    with pytest.raises(OfficialIFEvalError, match="pinned official schema"):
        evaluate_official_ifeval(malformed, outputs)

    missing = dict(outputs)
    missing.pop("ifeval-0000")
    with pytest.raises(OfficialIFEvalError, match="do not exactly cover"):
        evaluate_official_ifeval(records, missing)

    non_text = dict(outputs)
    non_text["ifeval-0000"] = {"output": None}
    with pytest.raises(OfficialIFEvalError, match="must be a string"):
        evaluate_official_ifeval(records, non_text)


def test_official_checker_rejects_changed_lm_eval_result_schema(fake_lm_eval) -> None:
    module, _ = fake_lm_eval

    def changed_process_results(doc, results):
        return {"prompt_level_strict_acc": True}

    module.process_results = changed_process_results
    official._load_official_utilities.cache_clear()
    outputs = {row["item_id"]: "strict-pass" for row in _records()}
    with pytest.raises(OfficialIFEvalError, match="unexpected schema"):
        evaluate_official_ifeval(_records(), outputs)
