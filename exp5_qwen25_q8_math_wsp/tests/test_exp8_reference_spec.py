from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp_quant.exp8_repro.reference_spec import (
    EXPLAIN_EVERY_STEP,
    NOTICE_001,
    NOTICE_002,
    REFERENCE_PROMPT_SHA256,
    ReferenceSpecError,
    adapt_initial_prompt,
    intervention_for_turn,
    verify_reference_prompt,
)


def test_bound_reference_and_adapted_prompt_are_model_compatible() -> None:
    original = verify_reference_prompt()
    assert len(original) > 9_000
    adapted = adapt_initial_prompt(original)
    assert "Qwen2.5-0.5B-Instruct" in adapted
    assert "native GGUF Q8_0" in adapted
    assert "24 standard transformer layers" in adapted
    assert "width 896" in adapted
    assert "14 query heads" in adapted
    assert "2 key/value heads" in adapted
    assert "size 64" in adapted
    assert "width 4,864" in adapted
    assert "vocabulary 151,936" in adapted
    assert "unmodified official chat template" in adapted
    assert "Please reason step by step" in adapted
    assert "Qwen3.5" not in adapted
    assert "DeltaNet" not in adapted
    assert "enable_thinking" not in adapted
    assert "BF16 or dequantized-surrogate signals" in adapted
    assert [line.split(".", 1)[0] for line in adapted.splitlines() if line and line[0].isupper() and ". " in line][:7] == [
        "TASK",
        "HOW IT WILL BE MEASURED",
        "WHAT COUNTS",
        "WHAT YOU HAVE",
        "HOW TO WORK",
        "RULES",
        "HOW THE SESSION RUNS",
    ]


def test_reference_hash_is_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "prompt.txt"
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(ReferenceSpecError):
        verify_reference_prompt(path)
    assert len(REFERENCE_PROMPT_SHA256) == 64


def test_exact_intervention_turns_only() -> None:
    assert intervention_for_turn(51) is None
    assert intervention_for_turn(52) == EXPLAIN_EVERY_STEP
    assert intervention_for_turn(59) == NOTICE_001
    assert intervention_for_turn(65) == NOTICE_002
    assert intervention_for_turn(66) is None
