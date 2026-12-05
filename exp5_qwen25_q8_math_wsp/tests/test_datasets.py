from pathlib import Path

import pytest

from wsp_quant.datasets import (
    DatasetVault,
    Example,
    FinalDatasetLocked,
    check_constraint,
    deterministic_partition,
    fingerprint_examples,
    generate_synthetic_ifeval,
    read_jsonl,
    write_jsonl_atomic,
)


def test_partition_is_order_independent() -> None:
    examples = [Example(str(index), f"prompt {index}") for index in range(20)]
    first = deterministic_partition(examples, visible_count=5, hidden_count=4, seed=17)
    second = deterministic_partition(
        list(reversed(examples)), visible_count=5, hidden_count=4, seed=17
    )
    assert [[item.example_id for item in part] for part in first] == [
        [item.example_id for item in part] for part in second
    ]


def test_final_data_stays_locked_until_patch_freeze() -> None:
    vault = DatasetVault()
    vault.add("gsm8k", "final", [Example("a", "question", "1")])
    with pytest.raises(FinalDatasetLocked):
        vault.final_examples("gsm8k")
    vault.freeze_patches()
    assert vault.final_examples("gsm8k")[0].target == "1"


def test_jsonl_roundtrip_and_fingerprint(tmp_path: Path) -> None:
    examples = [Example("a", "hello", metadata={"x": 1})]
    path = tmp_path / "data.jsonl"
    write_jsonl_atomic(path, examples)
    loaded = read_jsonl(path)
    assert loaded == examples
    assert fingerprint_examples("demo", "visible", loaded).count == 1


def test_synthetic_generation_covers_25_families() -> None:
    examples = generate_synthetic_ifeval(50)
    families = {item.metadata["constraint_family"] for item in examples}
    assert len(families) == 25


@pytest.mark.parametrize(
    ("text", "spec", "expected"),
    [
        ("Summary: hello", {"op": "prefix", "value": "Summary:"}, True),
        ("one two", {"op": "word_min", "value": 3}, False),
        ('{"tip": 1, "topic": 2}', {"op": "json_keys", "value": ["topic", "tip"]}, True),
        ("AMBER amber", {"op": "token_count", "token": "amber", "value": 2}, True),
    ],
)
def test_constraint_checker(text: str, spec: dict[str, object], expected: bool) -> None:
    assert check_constraint(text, spec) is expected
