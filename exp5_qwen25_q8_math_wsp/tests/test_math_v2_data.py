import json
import stat

import pytest

from wsp_quant.math_v2_data import (
    ORIGINAL_WSP_MATH_INSTRUCTION,
    PREREGISTERED_SAMPLING,
    FormalDataAccessError,
    MathDataError,
    MathPracticePool,
    assert_no_formal_overlap,
    build_math_data_v2,
    deterministic_sample_seed,
    distribution_record_provenance,
    gsm8k_records,
    math500_records,
    math_train_records,
    render_original_math_prompt,
    unlock_formal_data_tree_for_evaluator,
)


def _rows():
    return {
        "gsm_train": [
            {"question": "A fixed demonstration.", "answer": "work\n#### 1"},
            {"question": "A train-only arithmetic problem.", "answer": "work\n#### 2"},
        ],
        "gsm_test": [
            {"question": "An official evaluation arithmetic problem.", "answer": "work\n#### 3"}
        ],
        "math_train": [
            {
                "problem": "A train-only algebra problem.",
                "solution": "Reasoning gives \\boxed{4}.",
                "level": "Level 1",
                "type": "Algebra",
            }
        ],
        "math500": [
            {
                "problem": "An official evaluation geometry problem.",
                "solution": "Reasoning gives \\boxed{5}.",
                "answer": "5",
                "unique_id": "fixture-formal-1",
                "level": 1,
                "subject": "Geometry",
            }
        ],
    }


@pytest.fixture()
def math_data_root(tmp_path):
    values = _rows()
    root = tmp_path / "data"
    build_math_data_v2(
        root,
        gsm8k_train_rows=values["gsm_train"],
        gsm8k_test_rows=values["gsm_test"],
        math_train_rows_raw=values["math_train"],
        math500_test_rows=values["math500"],
        fixed_gsm8k_demos=["A fixed demonstration."],
        require_pinned_counts=False,
    )
    try:
        yield root
    finally:
        unlock_formal_data_tree_for_evaluator(root)


def test_original_prompt_and_preregistered_sampling_are_exact():
    problem = "What is 1 + 1?"
    assert render_original_math_prompt(problem) == (
        problem + "\n" + ORIGINAL_WSP_MATH_INSTRUCTION
    )
    assert PREREGISTERED_SAMPLING.to_dict() == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 1.5,
        "max_new_tokens": 2048,
        "gsm8k_samples_per_problem": 2,
        "math500_samples_per_problem": 4,
        "do_sample": True,
    }


def test_manifest_requires_only_the_gguf_q8_0_freeze(math_data_root):
    manifest = json.loads((math_data_root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["access_policy"]["formal_open_condition"] == (
        "GGUF Q8_0 round-10 trajectory frozen"
    )


def test_sample_seed_is_paired_backend_safe_and_item_specific():
    arguments = {
        "run_seed": 20261129,
        "run_identity": "fixture-run",
        "task": "gsm8k",
        "item_id": "train-1",
        "sample_index": 0,
    }
    first = deterministic_sample_seed(**arguments)
    assert first == deterministic_sample_seed(**arguments)
    assert 0 <= first < 2**31
    assert first != deterministic_sample_seed(**{**arguments, "sample_index": 1})


def test_visible_math_train_has_distinct_task_name():
    record = math_train_records(_rows()["math_train"])[0]
    assert record.task == "math"
    assert record.split == "practice"
    assert record.editor_view()["task"] == "math"


def test_practice_capability_has_no_formal_paths_answers_or_ids(math_data_root):
    pool = MathPracticePool(math_data_root)
    catalog = pool.editor_catalog(0, 16)
    assert {row["pool"] for row in catalog} == {"gsm8k_train", "math_train"}
    assert {row["task"] for row in catalog} == {"gsm8k", "math"}
    assert all("answer" not in row and "solution" not in row for row in catalog)
    serialized = json.dumps(catalog, sort_keys=True).lower()
    assert "formal_locked" not in serialized
    assert "gsm8k_test" not in serialized
    assert "math500" not in serialized
    with pytest.raises(FormalDataAccessError):
        pool.records("gsm8k_test")
    with pytest.raises(FormalDataAccessError):
        pool.records("math500_test")


def test_formal_tree_is_os_sealed_and_practice_manifest_is_redacted(math_data_root):
    formal = math_data_root / "formal_locked"
    assert stat.S_IMODE(formal.stat().st_mode) == 0
    practice_manifest = json.loads(
        (math_data_root / "practice" / "manifest.json").read_text(encoding="utf-8")
    )
    assert set(practice_manifest["files"]) == {"gsm8k_train", "math_train"}
    assert practice_manifest["formal_data_present"] is False


def test_normalized_practice_formal_overlap_is_rejected():
    practice = gsm8k_records(
        [{"question": "Same   prompt", "answer": "#### 1"}], split="practice"
    )
    formal = gsm8k_records(
        [{"question": "same prompt", "answer": "#### 1"}], split="formal"
    )
    with pytest.raises(MathDataError, match="overlap"):
        assert_no_formal_overlap(practice, formal)


def test_fixture_formal_records_are_labeled_only_as_formal():
    gsm = gsm8k_records(_rows()["gsm_test"], split="formal")
    math500 = math500_records(_rows()["math500"])
    assert all(row.split == "formal" for row in [*gsm, *math500])
    assert {row.task for row in [*gsm, *math500]} == {"gsm8k", "math500"}


def test_evaluator_distribution_has_content_addressed_record():
    provenance = distribution_record_provenance("math-verify", expected_version="0.9.0")
    assert provenance["version"] == "0.9.0"
    assert len(str(provenance["record_sha256"])) == 64
    assert len(str(provenance["record_rows_sha256"])) == 64
