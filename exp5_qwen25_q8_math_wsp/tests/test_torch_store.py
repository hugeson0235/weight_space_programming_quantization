from __future__ import annotations

import numpy as np
import pytest

from wsp_quant.formats.base import sha256_file
from wsp_quant.harness import HarnessError
from wsp_quant.torch_store import TorchModelTensorStore

torch = pytest.importorskip("torch")


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(8, 4)
        self.self_attn = torch.nn.Module()
        self.self_attn.q_proj = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
        self.self_attn.k_proj = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
        self.norm = torch.nn.LayerNorm(4)


def test_torch_store_only_exposes_live_projection_weights() -> None:
    model = TinyModel()
    store = TorchModelTensorStore(model, allow_test_fixtures=True)
    descriptors = store.descriptors()
    assert {item.name for item in descriptors} == {
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
    }
    assert all(item.storage_dtype == "bfloat16" for item in descriptors)
    assert all(item.shape == (3, 4) for item in descriptors)


def test_torch_store_commit_rounding_and_restore_are_live() -> None:
    model = TinyModel()
    store = TorchModelTensorStore(model, allow_test_fixtures=True)
    name = "self_attn.q_proj.weight"
    before = store.read_flat(name, [0, 5])
    store.stage_sparse_delta(name, [0, 5], [0.25, -0.5])
    effective = store.commit()
    after = model.self_attn.q_proj.weight.detach().view(-1)[[0, 5]].float().numpy()
    np.testing.assert_allclose(store.read_flat(name, [0, 5]), after)
    np.testing.assert_allclose(after - before, [0.25, -0.5], atol=0.01)
    assert effective.effective_count == 2
    assert effective.effective_l2 > 0
    assert effective.collateral_count == 0
    store.restore_last_commit()
    np.testing.assert_array_equal(store.read_flat(name, [0, 5]), before)


def test_torch_store_rejects_bad_and_overlapping_stages() -> None:
    store = TorchModelTensorStore(TinyModel(), allow_test_fixtures=True)
    name = "self_attn.q_proj.weight"
    with pytest.raises(HarnessError, match="unique"):
        store.stage_sparse_delta(name, [0, 0], [1.0, 1.0])
    store.stage_sparse_delta(name, [0], [1.0])
    with pytest.raises(HarnessError, match="existing staged"):
        store.stage_sparse_delta(name, [1], [1.0])
    store.revert_staged()
    with pytest.raises(HarnessError, match="No staged"):
        store.commit()


def test_torch_store_aggregate_is_bounded_summary() -> None:
    store = TorchModelTensorStore(TinyModel(), allow_test_fixtures=True)
    result = store.aggregate("self_attn.q_proj.weight")
    assert result["count"] == 12
    assert set(result) == {
        "count",
        "mean",
        "std",
        "min",
        "max",
        "l1",
        "l2",
        "zero_fraction",
    }


def test_torch_store_state_token_tracks_active_state_not_edit_history() -> None:
    store = TorchModelTensorStore(TinyModel(), allow_test_fixtures=True)
    name = "self_attn.q_proj.weight"
    baseline = store.current_state_evidence()
    assert baseline["changed_logical_values"] == 0

    store.stage_sparse_delta(name, [0], [1.0])
    with pytest.raises(HarnessError, match="uncommitted"):
        store.current_state_evidence()
    store.commit()
    edited = store.current_state_evidence()
    assert edited["store_token"] != baseline["store_token"]
    assert edited["changed_logical_values"] == 1

    store.restore_last_commit()
    restored = store.current_state_evidence()
    assert restored == baseline


def test_torch_store_checkpoint_restores_exact_state_and_undo(tmp_path) -> None:
    model = TinyModel()
    initial = {name: value.detach().clone() for name, value in model.state_dict().items()}
    store = TorchModelTensorStore(model, allow_test_fixtures=True)
    name = "self_attn.q_proj.weight"
    store.stage_sparse_delta(name, [0, 4], [0.25, -0.5])
    store.commit()
    after_first = store.read_flat(name, [0, 4]).copy()
    store.stage_sparse_delta(name, [0, 7], [0.5, 0.75])
    store.commit()
    expected = store.read_flat(name, [0, 4, 7]).copy()
    expected_token = store.current_state_evidence()["store_token"]

    path = tmp_path / "bf16-checkpoint.npz"
    exported = store.export_checkpoint(path)
    assert exported["sha256"] == sha256_file(path)
    assert exported["store_token"] == expected_token
    assert exported["history_depth"] == 2

    resumed_model = TinyModel()
    resumed_model.load_state_dict(initial)
    resumed = TorchModelTensorStore(resumed_model, allow_test_fixtures=True)
    resumed.restore_checkpoint(
        path,
        expected_sha256=exported["sha256"],
        expected_store_token=expected_token,
    )
    np.testing.assert_array_equal(resumed.read_flat(name, [0, 4, 7]), expected)
    assert resumed.current_state_evidence()["store_token"] == expected_token

    resumed.restore_last_commit()
    np.testing.assert_array_equal(resumed.read_flat(name, [0, 4]), after_first)
