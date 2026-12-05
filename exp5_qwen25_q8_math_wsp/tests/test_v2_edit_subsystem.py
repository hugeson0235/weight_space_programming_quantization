from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from wsp_quant.analysis_sandbox import AnalysisSession, SandboxError
from wsp_quant.formats.base import BytePatch, PatchPlan, sha256_file
from wsp_quant.harness import TensorDescriptor
from wsp_quant.replay import NativeReplayJournal
from wsp_quant.structured_edits import ProposalRegistry, StructuredEditError

TENSOR = "model.layers.0.mlp.down_proj.weight"


class _MatrixStore:
    def __init__(self, rows: int = 4, columns: int = 5) -> None:
        self.matrix = np.arange(rows * columns, dtype=np.float32).reshape(rows, columns)
        self.current_version_token = "a" * 64

    def read_matrix(self, name: str) -> np.ndarray:
        assert name == TENSOR
        return self.matrix.copy()

    def read_matrix_slice(
        self, name: str, row_start: int, row_stop: int, column_start: int, column_stop: int
    ) -> np.ndarray:
        assert name == TENSOR
        return self.matrix[row_start:row_stop, column_start:column_stop].copy()

    def read_flat(self, name: str, indices) -> np.ndarray:
        assert name == TENSOR
        return self.matrix.reshape(-1)[list(indices)].copy()


def _descriptor(rows: int = 4, columns: int = 5) -> TensorDescriptor:
    return TensorDescriptor(
        name=TENSOR,
        shape=(rows, columns),
        storage_dtype="GGUF/Q8_0",
        logical_dtype="float32",
        quantization={"kind": "ggml-block", "type": "Q8_0"},
        editable=True,
    )


def test_analysis_session_is_persistent_numerical_and_compiles_structured_edits() -> None:
    store = _MatrixStore()
    registry = ProposalRegistry(
        [_descriptor()], lambda: store.current_version_token, max_entries=5_000_000
    )
    session = AnalysisSession(store, [_descriptor()], registry)

    first = session.execute(
        f"w = weights.full('{TENSOR}')\n"
        "u, s, vh = np.linalg.svd(w)\n"
        "c = np.cosine(w[0], w[1])\n"
        f"proposal = edits.block('{TENSOR}', 1, 3, 2, 5, 0.25)\n"
        "proposal"
    )
    proposal_id = first["result"]
    assert first["variables"] == ["c", "proposal", "s", "u", "vh", "w"]
    proposal = registry.get(proposal_id)
    assert proposal.kind == "block"
    assert proposal.count == 6
    np.testing.assert_array_equal(proposal.indices, [7, 8, 9, 12, 13, 14])
    np.testing.assert_array_equal(proposal.deltas, np.full(6, 0.25))

    persisted = session.execute("np.linalg.norm(w)")
    assert persisted["result"] == pytest.approx(float(np.linalg.norm(store.matrix)))

    store.current_version_token = "b" * 64
    with pytest.raises(StructuredEditError, match="different model state"):
        registry.get(proposal_id)


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "open('/tmp/escape', 'w')",
        "weights.__class__",
        "np.__dict__",
        "torch.tensor([1], device='cuda')",
        "torch.autograd",
        "torch.load('model.pt')",
        "for x in [1]:\n    x",
        "eval('1 + 1')",
    ],
)
def test_analysis_session_rejects_escape_training_and_gpu_surfaces(source: str) -> None:
    store = _MatrixStore()
    registry = ProposalRegistry([_descriptor()], lambda: store.current_version_token, max_entries=100)
    session = AnalysisSession(store, [_descriptor()], registry)
    with pytest.raises(SandboxError):
        session.execute(source)


def test_analysis_failure_rolls_back_persistent_assignments() -> None:
    store = _MatrixStore()
    registry = ProposalRegistry([_descriptor()], lambda: store.current_version_token, max_entries=100)
    session = AnalysisSession(store, [_descriptor()], registry)
    session.execute("kept = np.ones((2, 2))")
    with pytest.raises(SandboxError):
        session.execute("transient = np.ones((2, 2))\nimport os")
    result = session.execute("kept")
    assert result["variables"] == ["kept"]


def test_direction_proposal_supports_original_scale_dense_edit() -> None:
    rows, columns = 512, 256
    store = _MatrixStore(rows, columns)
    descriptor = _descriptor(rows, columns)
    registry = ProposalRegistry(
        [descriptor], lambda: store.current_version_token, max_entries=5_000_000
    )
    proposal_id = registry.direction(
        TENSOR,
        np.ones(rows, dtype=np.float32),
        np.ones(columns, dtype=np.float32),
        scale=0.01,
    )
    proposal = registry.get(proposal_id)
    assert proposal.count == 131_072
    assert proposal.indices[0] == 0
    assert proposal.indices[-1] == 131_071
    assert np.all(proposal.deltas == -0.01)


def test_native_replay_restores_arbitrary_named_branches(tmp_path: Path) -> None:
    root = tmp_path / "root.gguf"
    root.write_bytes(b"abcdefgh")
    journal = NativeReplayJournal(root, tmp_path / "replay", format_id="gguf", codec_id="q8")

    first_bytes = b"aBcdefgh"
    first_token = hashlib.sha256(first_bytes).hexdigest()
    first_node = journal.record_transition(
        PatchPlan((BytePatch(1, b"b", b"B", "first"),)),
        parent_token=sha256_file(root),
        destination_token=first_token,
        metadata={"round": 1},
    )
    journal.publish_head(first_node, first_token)
    first = journal.save_named("round-1", store_token=first_token, metadata={"probe_round": 1})

    second_bytes = b"aBcdefGh"
    second_token = hashlib.sha256(second_bytes).hexdigest()
    second_node = journal.record_transition(
        PatchPlan((BytePatch(6, b"g", b"G", "second"),)),
        parent_token=first_token,
        destination_token=second_token,
        metadata={"round": 2},
    )
    journal.publish_head(second_node, second_token)
    journal.save_named("round-2", store_token=second_token, metadata={"probe_round": 2})

    restored_first = tmp_path / "restored-first.gguf"
    restored_second = tmp_path / "restored-second.gguf"
    journal.materialize_named("round-1", restored_first)
    journal.materialize_named("round-2", restored_second)
    assert restored_first.read_bytes() == first_bytes
    assert restored_second.read_bytes() == second_bytes

    journal.adopt_named_head(first)
    branch_bytes = b"aBCdefgh"
    branch_token = hashlib.sha256(branch_bytes).hexdigest()
    branch_node = journal.record_transition(
        PatchPlan((BytePatch(2, b"c", b"C", "branch"),)),
        parent_token=first_token,
        destination_token=branch_token,
        metadata={"round": 3},
    )
    journal.publish_head(branch_node, branch_token)
    journal.save_named("branch", store_token=branch_token)
    restored_branch = tmp_path / "restored-branch.gguf"
    journal.materialize_named("branch", restored_branch)
    assert restored_branch.read_bytes() == branch_bytes
    assert journal.active_chain_metadata() == ({"round": 1}, {"round": 3})
