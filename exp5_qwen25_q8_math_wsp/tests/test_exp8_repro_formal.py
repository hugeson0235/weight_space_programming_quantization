import json
import stat

import pytest

import wsp_quant.exp8_repro.formal as formal_module
from wsp_quant.exp8_repro.formal import (
    EXPECTED_COUNTS,
    FORMAL_BENCHMARK_ORDER,
    FORMAL_SEED_PROTOCOL,
    MMLU_PRO_REFERENCE_COMPATIBILITY,
    FormalDataError,
    assert_raw_output_publication_allowed,
    build_formal_protocol_commitment,
    deterministic_sample_seed,
    evaluate_ifeval_sample,
    extract_mc_answer,
    format_mmlu_pro_prompt,
    last_boxed_answer,
    max_new_tokens_for_prompt,
    open_formal_records,
    reconstruct_reference_ids,
    render_formal_user_prompt,
    score_math_answer,
)


def test_ifeval_uses_reference_answer_after_optional_think_marker(
    tmp_path, monkeypatch
):
    captured = {}

    def fake_activate(root):
        captured["root"] = root

    def fake_evaluate(records, outputs):
        captured["records"] = records
        captured["outputs"] = outputs
        return {}

    monkeypatch.setattr(formal_module, "activate_punkt_tab", fake_activate)
    monkeypatch.setattr(formal_module, "evaluate_official_ifeval", fake_evaluate)
    records = [{"item_id": "ifeval-1"}, {"item_id": "ifeval-2"}]
    result = evaluate_ifeval_sample(
        tmp_path,
        records,
        {
            "ifeval-1": " private reasoning </think>  final answer  ",
            "ifeval-2": {"output": "  ordinary answer  ", "extra": 1},
        },
    )
    assert result == {}
    assert captured["records"] == records
    assert captured["outputs"] == {
        "ifeval-1": "final answer",
        "ifeval-2": {"output": "ordinary answer", "extra": 1},
    }


def test_reference_ids_reconstruct_rows_i_stride_k_without_scores(tmp_path):
    parts = tmp_path / "eval" / "p10c" / "parts"
    original = [f"amc23_{index}" for index in range(7)]
    for shard in range(3):
        directory = parts / f"amc23_s{shard}of3"
        directory.mkdir(parents=True)
        # Extra historical fields must not affect the reconstructed output.
        rows = [
            {"id": item_id, "correct": [1, 0], "pred_first": "not-copied"}
            for item_id in original[shard::3]
        ]
        (directory / "amc23_per_problem.json").write_text(json.dumps(rows))
    with pytest.raises(FormalDataError, match="wrong count"):
        reconstruct_reference_ids(tmp_path, "amc23")

    # Exercise the same interleave with the protocol's exact 40-row count.
    original = [f"amc23_{index}" for index in range(EXPECTED_COUNTS["amc23"])]
    for shard in range(3):
        path = parts / f"amc23_s{shard}of3" / "amc23_per_problem.json"
        path.write_text(json.dumps([{"id": value} for value in original[shard::3]]))
    assert reconstruct_reference_ids(tmp_path, "amc23") == original


def test_mmlu_public_reconstruction_is_retained_but_formal_scoring_is_forbidden():
    demos = [
        {
            "question": f"Demo {index}?",
            "options": ["no", "yes"],
            "answer": "B",
            "cot_content": "A: Let's think step by step. The answer is (B)",
            "category": "math",
        }
        for index in range(6)
    ]
    row = {"question": "Target?", "options": ["one", "two"], "category": "math"}
    prompt = format_mmlu_pro_prompt(row, demos)
    assert prompt.startswith("The following are multiple choice questions")
    assert prompt.count("Demo ") == 5
    assert "Demo 5?" not in prompt
    assert prompt.endswith("A. one\nB. two\nAnswer: Let's think step by step.")
    assert extract_mc_answer("reasoning; the answer is (B)") == "B"
    assert extract_mc_answer("the answer is (A); correction: the answer is C") == "A"
    assert extract_mc_answer("reasoning\nAnswer: C") == "C"
    assert extract_mc_answer("reasoning mentions A and finishes with D") == "D"
    assert MMLU_PRO_REFERENCE_COMPATIBILITY["status"] == "missing_private_weightenv_wrapper"
    assert MMLU_PRO_REFERENCE_COMPATIBILITY["formal_scoring_permitted"] is False
    assert MMLU_PRO_REFERENCE_COMPATIBILITY["substitution"] is None
    assert (
        MMLU_PRO_REFERENCE_COMPATIBILITY[
            "private_weightenv_wrapper_byte_identity_resolved"
        ]
        is False
    )
    assert MMLU_PRO_REFERENCE_COMPATIBILITY["substitute_dataset_or_checker_used"] is False


def test_formal_protocol_commitment_is_deterministic_and_binds_all_choices(tmp_path):
    benchmarks = {}
    for index, name in enumerate(FORMAL_BENCHMARK_ORDER):
        if name == "gpqa":
            benchmarks[name] = {"status": "gated_missing", "substitution": None}
        else:
            benchmarks[name] = {
                "status": "ready",
                "sha256": f"{index + 1:064x}",
                "historical_id_order_sha256": f"{index + 11:064x}",
            }
    manifest = {
        "schema_version": 1,
        "protocol": "fixture",
        "benchmark_order": list(FORMAL_BENCHMARK_ORDER),
        "benchmarks": benchmarks,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    first = build_formal_protocol_commitment(tmp_path, run_seed=17)
    second = build_formal_protocol_commitment(tmp_path, run_seed=17)
    changed = build_formal_protocol_commitment(tmp_path, run_seed=18)
    assert first == second
    assert first["commitment_sha256"] != changed["commitment_sha256"]
    assert first["formal_outputs_observed_when_built"] is False
    assert first["seed_protocol"]["exact_random_stream_reproduction"] is False
    assert first["benchmarks"]["mmlupro1k"]["status"] == (
        "missing_private_weightenv_wrapper"
    )
    assert first["benchmarks"]["mmlupro1k"]["substitution"] is None
    assert first["benchmarks"]["gpqa"]["substitution"] is None
    assert first["prompt_identities"]["official_chat_template_sha256"]
    assert first["scorers"]["source_code_sha256"]["formal_runner_and_statistics"]
    assert first["statistics"]["base_seed"] == 20_261_129


def test_last_boxed_and_math_verify_match_reference_behavior():
    assert last_boxed_answer("first \\boxed{1}; last \\boxed {\\frac{4}{2}}") == "\\frac{4}{2}"
    assert last_boxed_answer("reason \\boxed 5\nnext") == "5"
    assert last_boxed_answer("reason \\boxed{5") is None
    assert last_boxed_answer("\\boxed{wrong}</think>final \\boxed{2}") == "2"
    assert score_math_answer("work \\boxed{\\frac{4}{2}}", "2")["correct"] is True
    assert score_math_answer("the answer is 2", "2") == {
        "correct": False,
        "prediction": None,
        "extraction_failed": True,
    }


def test_prompt_context_seed_and_privacy_guards():
    math_prompt = render_formal_user_prompt({"kind": "math", "problem": "1+1?"})
    assert math_prompt.endswith("put your final answer within \\boxed{}.")
    assert render_formal_user_prompt({"kind": "mc", "prompt": "fixed"}) == "fixed"
    assert max_new_tokens_for_prompt(100) == 32_668
    with pytest.raises(FormalDataError):
        max_new_tokens_for_prompt(32_768)
    seed = deterministic_sample_seed(7, "gsm8k", "gsm8k_test_0", 0)
    assert seed == deterministic_sample_seed(7, "gsm8k", "gsm8k_test_0", 0)
    assert seed != deterministic_sample_seed(7, "gsm8k", "gsm8k_test_0", 1)
    assert FORMAL_SEED_PROTOCOL["exact_random_stream_reproduction"] is False
    assert "SamplingParams(seed=0" in FORMAL_SEED_PROTOCOL["reference"]
    assert_raw_output_publication_allowed("ifeval")
    with pytest.raises(FormalDataError, match="publication prohibited"):
        assert_raw_output_publication_allowed("gpqa")


def test_mmlu_and_gpqa_formal_records_are_fail_closed(tmp_path):
    with pytest.raises(FormalDataError, match="explicit missing"):
        with open_formal_records(tmp_path, "mmlupro1k"):
            pass
    with pytest.raises(FormalDataError, match="explicit missing"):
        with open_formal_records(tmp_path, "gpqa"):
            pass


def test_real_reference_id_manifests_have_exact_required_coverage():
    reference = "lm_understand-logs-main/exp8_math"
    reconstructed = {
        benchmark: reconstruct_reference_ids(reference, benchmark)
        for benchmark in FORMAL_BENCHMARK_ORDER
    }
    assert {name: len(rows) for name, rows in reconstructed.items()} == EXPECTED_COUNTS
    assert reconstructed["amc23"][:3] == ["amc23_0", "amc23_1", "amc23_2"]
    assert reconstructed["ifeval"][:3] == ["ifeval_1000", "ifeval_1001", "ifeval_1005"]


def test_prepared_tree_is_sealed_and_verifiable_when_present():
    from pathlib import Path

    from wsp_quant.exp8_repro.formal import DEFAULT_DATA_ROOT, verify_formal_data

    root = Path(DEFAULT_DATA_ROOT)
    if not root.exists():
        pytest.skip("run the formal prepare command to create the pinned data tree")
    manifest = verify_formal_data(root)
    assert manifest["benchmarks"]["gpqa"]["status"] == "gated_missing"
    assert stat.S_IMODE((root / "formal_locked").stat().st_mode) == 0
