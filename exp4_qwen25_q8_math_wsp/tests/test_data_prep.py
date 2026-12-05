import pytest

import wsp_quant.data_prep as data_prep
from wsp_quant.data_prep import (
    DataPreparationError,
    gsm8k_examples,
    ifeval_examples,
    stable_example_id,
)


def test_stable_ids_do_not_depend_on_row_position() -> None:
    assert stable_example_id("x", " hello ") == stable_example_id("x", "hello")


def test_record_conversion() -> None:
    gsm = gsm8k_examples([{"question": "1+1?", "answer": "#### 2"}])
    assert gsm[0].target == "#### 2"
    instruction = ifeval_examples([{"prompt": "Say x", "instruction_id_list": ["x"]}])
    assert instruction[0].metadata["official_record"]["instruction_id_list"] == ["x"]


def test_gsm8k_fewshots_require_pinned_lm_eval_version(monkeypatch) -> None:
    monkeypatch.setattr(data_prep.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(data_prep.importlib.metadata, "version", lambda name: "0.4.10")

    with pytest.raises(DataPreparationError, match="exactly lm_eval==0.4.9"):
        data_prep.load_gsm8k_fewshot_questions()


def test_pinned_fewshots_are_a_denylist_not_required_train_rows() -> None:
    """The real pinned lm-eval demonstrations need not occur in GSM8K train."""

    shots = data_prep.load_gsm8k_fewshot_questions()
    assert len(shots) == 8
    assert len(set(shots)) == 8
