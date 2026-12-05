import numpy as np
import pytest

from wsp_quant.formats.base import SafetyGateError
from wsp_quant.harness import (
    EditorToolbox,
    HarnessError,
    IneligibleTensor,
    NoCommitToRestore,
    NumpyTensorStore,
    QuotaExceeded,
    RecoverableToolRejection,
    ToolQuota,
    primary_tensor_eligible,
)


class Probe:
    visible_count = 100

    def run_visible(self, offset: int, count: int) -> dict[str, object]:
        return {"offset": offset, "count": count, "accuracy": 0.5}


def toolbox(*, rounds: int = 2, fraction: float = 0.1) -> EditorToolbox:
    store = NumpyTensorStore(
        {
            "model.layers.0.self_attn.q_proj.weight": np.zeros((4, 4)),
            "model.embed_tokens.weight": np.zeros((4, 4)),
        }
    )
    return EditorToolbox(
        store,
        Probe(),
        ToolQuota(max_probe_rounds=rounds, max_logical_edit_fraction=fraction),
        total_non_embedding_weights=100,
    )


def test_eligibility_excludes_embeddings_and_norms() -> None:
    assert primary_tensor_eligible("model.layers.0.mlp.down_proj.weight")
    assert not primary_tensor_eligible("model.embed_tokens.weight")
    assert not primary_tensor_eligible("model.layers.0.input_layernorm.weight")


def test_sparse_edit_commit_and_repeated_restore_is_audited_no_op() -> None:
    tools = toolbox()
    restore_tool = next(
        item for item in tools.tool_definitions if item["name"] == "restore_last_commit"
    )
    assert restore_tool["description"] == "Undo the most recent committed patch."
    staged = tools.dispatch(
        "stage_sparse_delta",
        {"name": "model.layers.0.self_attn.q_proj.weight", "indices": [1], "deltas": [0.5]},
    )
    assert staged["staged"] == 1
    committed = tools.dispatch("commit_native_patch", {})
    assert committed["effective_count"] == 1
    assert tools.dispatch("restore_last_commit", {}) == {"restored": "last_commit"}
    read = tools.dispatch(
        "read_tensor_values",
        {"name": "model.layers.0.self_attn.q_proj.weight", "indices": [1]},
    )
    assert read["values"] == [0.0]

    checkpoint_after_restore = tools.checkpoint_state()
    audit_after_restore = tools.dispatch("audit_summary", {})
    assert tools.dispatch("restore_last_commit", {}) == {
        "restored": "none",
        "no_op": True,
        "reason": "no_commit_to_restore",
    }
    assert tools.checkpoint_state() == checkpoint_after_restore
    assert tools.dispatch("audit_summary", {}) == audit_after_restore
    with pytest.raises(NoCommitToRestore, match="No commit to restore"):
        tools.store.restore_last_commit()


def test_stage_rejections_are_recoverable_and_state_preserving() -> None:
    tools = toolbox()
    name = "model.layers.0.self_attn.q_proj.weight"
    pristine = tools.checkpoint_state()

    with pytest.raises(RecoverableToolRejection, match="equal length"):
        tools.dispatch(
            "stage_sparse_delta",
            {"name": name, "indices": [1, 2], "deltas": [0.5]},
        )

    assert tools.checkpoint_state() == pristine
    tools.dispatch(
        "stage_sparse_delta",
        {"name": name, "indices": [1], "deltas": [0.5]},
    )
    unique_after_first_stage = set(tools.quota.unique_edited)
    with pytest.raises(RecoverableToolRejection, match="existing staged edit"):
        tools.dispatch(
            "stage_sparse_delta",
            {"name": name, "indices": [2], "deltas": [0.75]},
        )

    assert tools.store.has_staged_edit is True
    assert tools.quota.unique_edited == unique_after_first_stage
    tools.dispatch("commit_native_patch", {})
    assert tools.store.read_flat(name, [1, 2]).tolist() == [0.5, 0.0]


@pytest.mark.parametrize(
    ("error_type", "message"),
    [
        (HarnessError, "Revert the staged edit before restoring a version"),
        (SafetyGateError, "copy-on-write history is inconsistent"),
    ],
)
def test_restore_no_op_does_not_swallow_other_store_failures(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
    message: str,
) -> None:
    tools = toolbox()

    def reject_restore() -> None:
        raise error_type(message)

    monkeypatch.setattr(tools.store, "restore_last_commit", reject_restore)
    with pytest.raises(error_type, match=message):
        tools.dispatch("restore_last_commit", {})


def test_probe_round_and_sequence_quotas() -> None:
    tools = toolbox(rounds=1)
    tools.dispatch("probe_visible_dev", {"offset": 0, "count": 10})
    with pytest.raises(QuotaExceeded):
        tools.dispatch("probe_visible_dev", {"offset": 10, "count": 1})


def test_out_of_range_probe_is_recoverable_and_state_preserving() -> None:
    class CountingProbe:
        visible_count = 2048

        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def run_visible(self, offset: int, count: int) -> dict[str, object]:
            self.calls.append((offset, count))
            return {"offset": offset, "count": count, "accuracy": 0.5}

    probe = CountingProbe()
    tools = EditorToolbox(
        NumpyTensorStore({"model.layers.0.self_attn.q_proj.weight": np.zeros((4, 4))}),
        probe,
        ToolQuota(max_probe_rounds=2, total_sequence_multiplier=512),
        total_non_embedding_weights=100,
    )
    before = tools.checkpoint_state()

    with pytest.raises(
        RecoverableToolRejection,
        match="Probe range is outside visible development data",
    ):
        tools.dispatch("probe_visible_dev", {"offset": 2048, "count": 512})

    assert tools.checkpoint_state() == before
    assert probe.calls == []
    result = tools.dispatch("probe_visible_dev", {"offset": 1536, "count": 512})
    assert result == {"offset": 1536, "count": 512, "accuracy": 0.5}
    assert probe.calls == [(1536, 512)]
    assert tools.quota.probe_rounds == 1
    assert tools.quota.probe_sequences == 512


def test_runtime_probe_sequence_cap_narrows_schema_dispatch_and_evidence() -> None:
    tools = toolbox(rounds=2)
    registered_cap = tools.quota.max_sequences_per_round
    tools.set_probe_sequence_cap(8)

    probe_tool = next(
        item for item in tools.tool_definitions if item["name"] == "probe_visible_dev"
    )
    assert probe_tool["parameters"]["properties"]["count"]["maximum"] == 8
    assert tools.quota.max_sequences_per_round == registered_cap
    assert tools.probe_execution_policy == {
        "schema_version": 1,
        "policy": "runtime-probe-sequence-cap/v1",
        "preregistered_max_sequences_per_call": registered_cap,
        "effective_max_sequences_per_call": 8,
    }

    with pytest.raises(QuotaExceeded, match="Effective per-probe sequence cap"):
        tools.dispatch("probe_visible_dev", {"offset": 0, "count": 10})
    assert tools.quota.probe_rounds == 0
    tools.dispatch("probe_visible_dev", {"offset": 0, "count": 8})
    assert tools.quota.probe_rounds == 1
    assert tools.quota.probe_sequences == 8
    assert tools.checkpoint_state()["probe_execution_policy"] == tools.probe_execution_policy
    with pytest.raises(HarnessError, match="before trajectory work begins"):
        tools.set_probe_sequence_cap(6)


def test_checkpoint_probe_cap_requires_match_or_explicit_evaluator_adoption() -> None:
    original = toolbox(rounds=2)
    original.set_probe_sequence_cap(8)
    checkpoint = original.checkpoint_state()

    resumed = toolbox(rounds=3)
    with pytest.raises(HarnessError, match="execution policy differs"):
        resumed.restore_checkpoint_state(checkpoint)
    resumed.restore_checkpoint_state(checkpoint, allow_probe_policy_adoption=True)
    assert resumed.probe_sequence_cap == 8

    legacy = dict(toolbox(rounds=2).checkpoint_state())
    del legacy["probe_execution_policy"]
    default_resume = toolbox(rounds=3)
    default_resume.restore_checkpoint_state(legacy)
    assert default_resume.probe_sequence_cap == default_resume.quota.max_sequences_per_round


def test_finalizer_discards_staged_work_and_binds_receipt() -> None:
    tools = toolbox(rounds=1)
    tools.dispatch(
        "stage_sparse_delta",
        {
            "name": "model.layers.0.self_attn.q_proj.weight",
            "indices": [1],
            "deltas": [0.5],
        },
    )
    tools.dispatch("probe_visible_dev", {"offset": 0, "count": 2})

    result = tools.dispatch("finalize_best_observed_state", {"decision": "keep_active"})

    assert tools.finalized is True
    assert tools.store.has_staged_edit is False
    assert result["restore_result"] == "not_requested"
    receipt = result["finalization_receipt"]
    assert receipt["horizon"] == 1
    assert receipt["active_store_token"] is None
    assert receipt["audit_sha256"] == result["audit_summary"]["audit_sha256"]
    assert tools.checkpoint_state()["finalization_receipt"] == receipt
    with pytest.raises(HarnessError, match="already been finalized"):
        tools.dispatch("probe_visible_dev", {"offset": 2, "count": 2})


def test_final_checkpoint_durably_contains_exact_retained_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = toolbox(rounds=1)
    exact = {
        "schema_version": 1,
        "method": "exact-immutable-root-vs-active-logical-and-native",
        "active_store_token": None,
        "exact_net_retained_logical_weights": 3,
    }
    monkeypatch.setattr(
        tools.store,
        "exact_retained_delta_audit",
        lambda: exact,
        raising=False,
    )
    tools.dispatch("probe_visible_dev", {"offset": 0, "count": 2})
    result = tools.dispatch("finalize_best_observed_state", {"decision": "keep_active"})

    assert result["final_edit_summary"]["exact_retained_delta"] == exact
    checkpoint = tools.checkpoint_state()
    assert checkpoint["exact_final_retained_delta"] == exact

    resumed = toolbox(rounds=1)
    resumed.restore_checkpoint_state(checkpoint)
    assert resumed.checkpoint_state()["exact_final_retained_delta"] == exact
    assert resumed.dispatch("audit_summary", {})["final_edit_summary"][
        "exact_retained_delta"
    ] == exact


def test_finalizer_applies_at_most_one_restore_and_seals_no_undo() -> None:
    tools = toolbox(rounds=1)
    tools.dispatch(
        "stage_sparse_delta",
        {
            "name": "model.layers.0.self_attn.q_proj.weight",
            "indices": [1],
            "deltas": [0.5],
        },
    )
    tools.dispatch("commit_native_patch", {})
    tools.dispatch("probe_visible_dev", {"offset": 0, "count": 2})

    result = tools.dispatch("finalize_best_observed_state", {"decision": "restore_last_commit"})

    assert result["restore_result"] == "restored_last_commit"
    assert tools.store.read_flat("model.layers.0.self_attn.q_proj.weight", [1]).tolist() == [0.0]
    assert result["audit_summary"]["committed_edits"][-1]["action"] == (
        "finalize_best_observed_state"
    )
    with pytest.raises(HarnessError, match="already been finalized"):
        tools.dispatch("finalize_best_observed_state", {"decision": "restore_last_commit"})

    no_undo = toolbox(rounds=1)
    no_undo.dispatch("probe_visible_dev", {"offset": 0, "count": 2})
    no_undo_result = no_undo.dispatch(
        "finalize_best_observed_state", {"decision": "restore_last_commit"}
    )
    assert no_undo_result["restore_result"] == "no_commit_to_restore"
    assert no_undo_result["reason"] == "no_commit_to_restore"
    assert no_undo_result["finalization_receipt"]["restore_result"] == ("no_commit_to_restore")
    assert no_undo_result["finalization_receipt"]["reason"] == "no_commit_to_restore"


def test_new_probe_horizon_resets_boundary_finalization() -> None:
    tools = toolbox(rounds=2)
    tools.set_active_probe_horizon(1)
    tools.dispatch("probe_visible_dev", {"offset": 0, "count": 2})
    tools.dispatch("finalize_best_observed_state", {"decision": "keep_active"})
    tools.set_active_probe_horizon(2)

    assert tools.finalized is False
    tools.dispatch("probe_visible_dev", {"offset": 2, "count": 2})
    tools.dispatch("finalize_best_observed_state", {"decision": "keep_active"})
    assert tools.finalized is True


def test_checkpoint_restore_rejects_tampered_finalization_receipt() -> None:
    original = toolbox(rounds=1)
    original.dispatch("probe_visible_dev", {"offset": 0, "count": 2})
    original.dispatch("finalize_best_observed_state", {"decision": "keep_active"})
    checkpoint = dict(original.checkpoint_state())
    checkpoint["finalization_receipt"] = dict(checkpoint["finalization_receipt"])
    checkpoint["finalization_receipt"]["audit_sha256"] = "0" * 64

    with pytest.raises(HarnessError, match="audit digest mismatch"):
        toolbox(rounds=2).restore_checkpoint_state(checkpoint)


def test_only_successful_json_safe_probes_consume_the_pass_budget() -> None:
    class FailingProbe:
        visible_count = 100

        def __init__(self) -> None:
            self.calls = 0

        def run_visible(self, offset: int, count: int):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("injected backend failure")
            if self.calls == 2:
                return {"accuracy": float("nan")}
            return {"offset": offset, "count": count, "accuracy": 0.5}

    probe = FailingProbe()
    tools = toolbox(rounds=1)
    tools.probes = probe
    with pytest.raises(RuntimeError, match="injected"):
        tools.dispatch("probe_visible_dev", {"offset": 0, "count": 2})
    assert tools.quota.probe_rounds == 0
    assert tools.quota.probe_sequences == 0
    with pytest.raises(HarnessError, match="non-finite"):
        tools.dispatch("probe_visible_dev", {"offset": 0, "count": 2})
    assert tools.quota.probe_rounds == 0
    assert tools.quota.probe_sequences == 0
    tools.dispatch("probe_visible_dev", {"offset": 0, "count": 2})
    assert tools.quota.probe_rounds == 1
    assert tools.quota.probe_sequences == 2


def test_diagnostics_do_not_consume_probe_passes_and_active_horizon_lifts() -> None:
    tools = toolbox(rounds=25)
    for _ in range(11):
        tools.dispatch("list_tensors", {})
        tools.dispatch("tensor_stats", {"name": "model.layers.0.self_attn.q_proj.weight"})
        tools.dispatch("audit_summary", {})
    assert tools.quota.probe_rounds == 0

    tools.set_active_probe_horizon(10)
    for index in range(10):
        tools.dispatch("probe_visible_dev", {"offset": index * 2, "count": 2})
    with pytest.raises(QuotaExceeded, match="Active successful-probe horizon"):
        tools.dispatch("probe_visible_dev", {"offset": 20, "count": 2})
    assert tools.quota.probe_rounds == 10

    tools.set_active_probe_horizon(25)
    for index in range(10, 25):
        tools.dispatch("probe_visible_dev", {"offset": index * 2, "count": 2})
    assert tools.quota.probe_rounds == 25
    assert tools.quota.probe_sequences == 50


def test_joint_probe_requires_balanced_pairs() -> None:
    tools = toolbox(rounds=1)
    with pytest.raises(HarnessError, match="even sequence count"):
        tools.dispatch("probe_visible_dev", {"offset": 0, "count": 3})


def test_excluded_tensor_cannot_be_read() -> None:
    tools = toolbox()
    with pytest.raises(IneligibleTensor):
        tools.dispatch("tensor_stats", {"name": "model.embed_tokens.weight"})


def test_logical_edit_fraction_is_enforced() -> None:
    tools = toolbox(fraction=0.01)
    with pytest.raises(QuotaExceeded):
        tools.dispatch(
            "stage_sparse_delta",
            {
                "name": "model.layers.0.self_attn.q_proj.weight",
                "indices": [0, 1],
                "deltas": [0.1, 0.1],
            },
        )


def test_toolbox_checkpoint_restores_quota_unique_edits_and_audit() -> None:
    original = toolbox(rounds=2)
    original.dispatch("probe_visible_dev", {"offset": 0, "count": 2})
    original.dispatch("tensor_stats", {"name": "model.layers.0.self_attn.q_proj.weight"})
    original.dispatch(
        "stage_sparse_delta",
        {
            "name": "model.layers.0.self_attn.q_proj.weight",
            "indices": [3],
            "deltas": [0.5],
        },
    )
    original.dispatch("commit_native_patch", {})
    checkpoint = original.checkpoint_state()

    resumed = toolbox(rounds=3)
    resumed.store.stage_sparse_delta("model.layers.0.self_attn.q_proj.weight", [3], [0.5])
    resumed.store.commit()
    resumed.restore_checkpoint_state(checkpoint)

    assert resumed.dispatch("audit_summary", {}) == original.dispatch("audit_summary", {})
    assert resumed.quota.probe_rounds == 1
    assert resumed.quota.analysis_calls == 1
    assert resumed.quota.commits == 1
    assert resumed.quota.unique_edited == {("model.layers.0.self_attn.q_proj.weight", 3)}
    resumed.dispatch("probe_visible_dev", {"offset": 2, "count": 2})
    assert resumed.quota.probe_rounds == 2


def test_toolbox_checkpoint_rejects_tampered_audit() -> None:
    original = toolbox()
    checkpoint = dict(original.checkpoint_state())
    checkpoint["audit"] = {"sha256": "0" * 64, "entries": [{"forged": True}]}
    with pytest.raises(HarnessError, match="audit hash"):
        toolbox(rounds=3).restore_checkpoint_state(checkpoint)


def test_toolbox_checkpoint_requires_complete_contract_and_counters() -> None:
    original = toolbox()
    checkpoint = dict(original.checkpoint_state())
    checkpoint["quota_contract"] = dict(checkpoint["quota_contract"])
    del checkpoint["quota_contract"]["max_commits"]
    with pytest.raises(HarnessError, match="contract is incomplete"):
        toolbox(rounds=3).restore_checkpoint_state(checkpoint)

    checkpoint = dict(original.checkpoint_state())
    checkpoint["quota_counters"] = dict(checkpoint["quota_counters"])
    del checkpoint["quota_counters"]["analysis_calls"]
    with pytest.raises(HarnessError, match="counters are incomplete"):
        toolbox(rounds=3).restore_checkpoint_state(checkpoint)
