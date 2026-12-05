import hashlib
import json
import stat

import pytest

from wsp_quant.math_v2_data import (
    PREREGISTERED_SAMPLING,
    build_math_data_v2,
    unlock_formal_data_tree_for_evaluator,
)
from wsp_quant.math_v2_evaluation import (
    EXPECTED_WSP_CONDITIONS,
    FormalEvaluationError,
    FormalEvaluationGate,
    FormalEvaluationLocked,
    FormalJournalError,
    FormalPredictionJournal,
    FormalSample,
    MathScore,
    last_boxed_answer,
    math_output_telemetry,
    score_math_output,
)


def test_preregistered_scope_is_only_gguf_q8_0():
    assert EXPECTED_WSP_CONDITIONS == ("gguf_q8_0",)


def _digest(label):
    return hashlib.sha256(label.encode()).hexdigest()


@pytest.fixture()
def formal_fixture(tmp_path):
    root = tmp_path / "data"
    build_math_data_v2(
        root,
        gsm8k_train_rows=[{"question": "Train arithmetic.", "answer": "#### 2"}],
        gsm8k_test_rows=[{"question": "Evaluation arithmetic.", "answer": "#### 2"}],
        math_train_rows_raw=[{"problem": "Train algebra.", "solution": "\\boxed{3}"}],
        math500_test_rows=[
            {
                "problem": "Evaluation algebra.",
                "solution": "\\boxed{3}",
                "answer": "3",
                "unique_id": "fixture-eval",
                "level": 1,
                "subject": "Algebra",
            }
        ],
        fixed_gsm8k_demos=[],
        require_pinned_counts=False,
    )
    baselines = {
        condition: _digest(f"baseline-{condition}") for condition in EXPECTED_WSP_CONDITIONS
    }
    baselines["bf16"] = _digest("baseline-bf16")
    gate_path = tmp_path / "gate.json"
    gate = FormalEvaluationGate(
        gate_path,
        data_root=root,
        run_identity="fixture-run",
        baseline_artifacts=baselines,
        create=True,
    )
    try:
        yield root, gate_path, gate, baselines
    finally:
        unlock_formal_data_tree_for_evaluator(root)


def _freeze_all(gate):
    frozen = {}
    for condition in EXPECTED_WSP_CONDITIONS:
        digest = _digest(f"frozen-{condition}")
        gate.freeze_trajectory(
            condition=condition,
            artifact_sha256=digest,
            checkpoint_name="frozen-round-0010",
            successful_probe_rounds=10,
        )
        frozen[condition] = digest
    return frozen


def test_gate_blocks_early_and_nonboundary_evaluation(formal_fixture):
    _, _, gate, baselines = formal_fixture
    with pytest.raises(FormalEvaluationLocked):
        gate.issue_permit(
            condition="gguf_q8_0",
            round=0,
            artifact_sha256=baselines["gguf_q8_0"],
            task="gsm8k",
        )
    _freeze_all(gate)
    with pytest.raises(FormalEvaluationError, match="only at rounds 0 and 10"):
        gate.issue_permit(
            condition="gguf_q8_0",
            round=5,
            artifact_sha256=baselines["gguf_q8_0"],
            task="gsm8k",
        )


def test_gate_open_temporarily_unlocks_then_reseals(formal_fixture):
    root, _, gate, baselines = formal_fixture
    _freeze_all(gate)
    permit, records = gate.open_records(
        condition="gguf_q8_0",
        round=0,
        artifact_sha256=baselines["gguf_q8_0"],
        task="gsm8k",
    )
    assert permit.task == "gsm8k"
    assert len(records) == 1 and records[0].split == "formal"
    formal = root / "formal_locked"
    assert stat.S_IMODE(formal.stat().st_mode) == 0


def test_gate_reseals_formal_tree_when_unlock_fails_partway(
    formal_fixture,
    monkeypatch,
):
    from wsp_quant import math_v2_evaluation as evaluation

    root, _, gate, baselines = formal_fixture
    _freeze_all(gate)
    formal = root / "formal_locked"

    def partial_unlock_then_fail(data_root):
        assert data_root == root
        formal.chmod(0o700)
        raise OSError("fixture partial unlock")

    monkeypatch.setattr(
        evaluation,
        "unlock_formal_data_tree_for_evaluator",
        partial_unlock_then_fail,
    )
    with pytest.raises(OSError, match="partial unlock"):
        gate.open_records(
            condition="gguf_q8_0",
            round=0,
            artifact_sha256=baselines["gguf_q8_0"],
            task="gsm8k",
        )
    assert stat.S_IMODE(formal.stat().st_mode) == 0


def test_gate_authorizes_exactly_three_preregistered_states(formal_fixture):
    _, _, gate, baselines = formal_fixture
    frozen = _freeze_all(gate)
    permits = (
        gate.issue_permit(
            condition="bf16",
            round=0,
            artifact_sha256=baselines["bf16"],
            task="gsm8k",
        ),
        gate.issue_permit(
            condition="gguf_q8_0",
            round=0,
            artifact_sha256=baselines["gguf_q8_0"],
            task="gsm8k",
        ),
        gate.issue_permit(
            condition="gguf_q8_0",
            round=10,
            artifact_sha256=frozen["gguf_q8_0"],
            task="gsm8k",
        ),
    )
    assert {(permit.condition, permit.round) for permit in permits} == {
        ("bf16", 0),
        ("gguf_q8_0", 0),
        ("gguf_q8_0", 10),
    }
    with pytest.raises(FormalEvaluationError, match="does not match"):
        gate.issue_permit(
            condition="bf16",
            round=10,
            artifact_sha256=baselines["bf16"],
            task="gsm8k",
        )
    with pytest.raises(FormalEvaluationError, match="unexpected formal condition"):
        gate.issue_permit(
            condition="gptq_int4",
            round=0,
            artifact_sha256=_digest("baseline-gptq-int4"),
            task="gsm8k",
        )


def test_permit_reissue_survives_process_restart(formal_fixture):
    root, gate_path, gate, baselines = formal_fixture
    _freeze_all(gate)
    first = gate.issue_permit(
        condition="gguf_q8_0",
        round=0,
        artifact_sha256=baselines["gguf_q8_0"],
        task="math500",
    )
    reopened = FormalEvaluationGate(
        gate_path,
        data_root=root,
        run_identity="fixture-run",
        baseline_artifacts=baselines,
        create=False,
    )
    second = reopened.issue_permit(
        condition="gguf_q8_0",
        round=0,
        artifact_sha256=baselines["gguf_q8_0"],
        task="math500",
    )
    assert second == first
    state = json.loads(gate_path.read_text(encoding="utf-8"))
    assert state["permits_issued"] == 1


def test_exact_frozen_binding_can_be_reopened_after_heldout_but_not_changed(
    formal_fixture,
):
    root, gate_path, gate, baselines = formal_fixture
    frozen = _freeze_all(gate)
    gate.issue_permit(
        condition="gguf_q8_0",
        round=0,
        artifact_sha256=baselines["gguf_q8_0"],
        task="gsm8k",
    )
    reopened = FormalEvaluationGate(
        gate_path,
        data_root=root,
        run_identity="fixture-run",
        baseline_artifacts=baselines,
    )
    exact = reopened.freeze_trajectory(
        condition="gguf_q8_0",
        artifact_sha256=frozen["gguf_q8_0"],
        checkpoint_name="frozen-round-0010",
        successful_probe_rounds=10,
    )
    assert exact.artifact_sha256 == frozen["gguf_q8_0"]
    with pytest.raises(FormalEvaluationError, match="already frozen"):
        reopened.freeze_trajectory(
            condition="gguf_q8_0",
            artifact_sha256=_digest("different-frozen-checkpoint"),
            checkpoint_name="frozen-round-0010",
            successful_probe_rounds=10,
        )


def _sample(item_id, task, sample_index, seed):
    return FormalSample(
        item_id=item_id,
        task=task,
        sample_index=sample_index,
        seed=seed,
        raw_output="Reasoning. \\boxed{2}",
        score=MathScore(True, "2", False),
        telemetry=math_output_telemetry(
            "Reasoning. \\boxed{2}",
            generated_tokens=4,
            finish_reason="stop",
            max_new_tokens=2048,
        ),
        latency_seconds=0.01,
        prompt_tokens=10,
    )


def test_journal_is_append_only_resumable_and_provenance_bound(formal_fixture, tmp_path):
    root, gate_path, gate, baselines = formal_fixture
    _freeze_all(gate)
    permit, records = gate.open_records(
        condition="gguf_q8_0",
        round=0,
        artifact_sha256=baselines["gguf_q8_0"],
        task="gsm8k",
    )
    path = tmp_path / "predictions.jsonl"
    journal = FormalPredictionJournal(
        path,
        permit=permit,
        records=records,
        run_seed=20261129,
    )
    first = journal.pending()[0]
    assert journal.append(_sample(first[0], "gsm8k", first[1], first[2]))
    provenance = journal.bind_generation_provenance(
        {"backend": "fixture", "sampling": PREREGISTERED_SAMPLING.to_dict()}
    )
    assert len(str(provenance["provenance_sha256"])) == 64
    reopened_gate = FormalEvaluationGate(
        gate_path,
        data_root=root,
        run_identity="fixture-run",
        baseline_artifacts=baselines,
    )
    resumed_permit, resumed_records = reopened_gate.open_records(
        condition="gguf_q8_0",
        round=0,
        artifact_sha256=baselines["gguf_q8_0"],
        task="gsm8k",
    )
    resumed = FormalPredictionJournal(
        path,
        permit=resumed_permit,
        records=resumed_records,
        run_seed=20261129,
    )
    assert resumed.completed_count == 1
    with pytest.raises(FormalJournalError, match="incomplete"):
        resumed.seal()
    for item_id, sample_index, seed in resumed.pending():
        resumed.append(_sample(item_id, "gsm8k", sample_index, seed))
    seal = resumed.seal()
    assert seal["sample_count"] == 2
    assert seal["generation_provenance_sha256"] is not None


def test_box_extraction_scoring_and_telemetry_are_fail_closed():
    assert last_boxed_answer("first \\boxed{1}; last \\boxed{\\frac{4}{2}}") == "\\frac{4}{2}"
    record = __import__("wsp_quant.math_v2_data", fromlist=["gsm8k_records"]).gsm8k_records(
        [{"question": "fixture", "answer": "#### 2"}], split="formal"
    )[0]
    assert score_math_output(record, "work \\boxed{2}").correct is True
    missing = score_math_output(record, "The answer is 2")
    assert missing.correct is False and missing.extraction_failed is True
    telemetry = math_output_telemetry(
        "", generated_tokens=2048, finish_reason="length", max_new_tokens=2048
    )
    assert telemetry["truncated"] is True
    assert telemetry["empty_or_whitespace"] is True
