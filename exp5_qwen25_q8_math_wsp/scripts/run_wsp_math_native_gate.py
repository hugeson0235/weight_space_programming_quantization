#!/usr/bin/env python3
"""Exercise the real immutable Q8 artifact and native editing stack."""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from wsp_quant.analysis_sandbox import AnalysisSession
from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.formats.ggml_native import GGMLBridge, GGUFNativeTensorStore
from wsp_quant.production import _default_ggml_bridge_path
from wsp_quant.structured_edits import ProposalRegistry
from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_run import MathRunStage, MathStudyRun


def _write_once(path: Path, value: object) -> None:
    encoded = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    config = load_math_study_config("configs/wsp_math_astra.yaml")
    run = MathStudyRun.open(config)
    if run.stage is not MathRunStage.DATA_READY or run.state.get("heldout_opened") is not False:
        raise RuntimeError("native preflight requires sealed data_ready state")
    if (run.root / "trajectories").exists():
        raise RuntimeError("native preflight refuses an existing trajectory namespace")

    root = run.root / "preflight" / "actual-native-q8-gate-v2"
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    source = run.artifact_path("gguf_q8_0")
    bridge_path = _default_ggml_bridge_path()
    store = GGUFNativeTensorStore(
        source,
        GGMLBridge(bridge_path),
        root / "native",
        artifact_id="gguf_q8_0",
    )
    source_token = store.current_version_token
    if source_token != config.artifact("gguf_q8_0").source_sha256:
        raise RuntimeError("source token mismatch")

    descriptors = tuple(store.descriptors())
    chosen = min(descriptors, key=lambda item: item.size)
    registry = ProposalRegistry(
        descriptors,
        lambda: store.current_version_token,
        max_entries=5_000_000,
    )
    sandbox = AnalysisSession(store, descriptors, registry)
    full = sandbox.execute(
        f"m = weights.full({chosen.name!r})\n"
        '{"shape": m.shape, "norm": np.linalg.norm(m), "mean": np.mean(m)}'
    )
    svd = sandbox.execute(
        'x = m[:64, :128]\n'
        'u, s, vh = np.linalg.svd(x, full_matrices=False)\n'
        '{"shape": x.shape, "top_singular": s[0], '
        '"cosine_self": np.cosine(u[:, 0], u[:, 0])}'
    )
    proposal_result = sandbox.execute(
        f"p = edits.block({chosen.name!r}, 0, 1, 0, 4, 0.25)\np"
    )
    proposal = registry.get(str(proposal_result["result"]))

    store.save_named_checkpoint("actual-root", metadata={"kind": "preflight-root"})
    preview = store.stage_sparse_delta(
        proposal.tensor,
        proposal.indices.tolist(),
        proposal.deltas.tolist(),
    )
    if preview["noop_request"] or preview["effective_if_committed"] <= 0:
        raise RuntimeError("actual structured edit did not survive Q8 repack")
    effective = store.commit()
    edited_token = store.current_version_token
    if edited_token == source_token:
        raise RuntimeError("actual edit did not change artifact bytes")
    store.save_named_checkpoint("actual-edited", metadata={"kind": "preflight-edited"})
    exact = store.exact_retained_delta_audit()
    if exact["exact_net_retained_logical_weights"] <= 0:
        raise RuntimeError("exact audit found no retained logical delta")

    store.restore_named_checkpoint("actual-root")
    root_restored = store.current_version_token == source_token and store.current_path == source
    if not root_restored:
        raise RuntimeError("arbitrary named root restoration failed")
    store.restore_named_checkpoint("actual-edited")
    edited_restored = store.current_version_token == edited_token
    if not edited_restored:
        raise RuntimeError("arbitrary named edited restoration failed")
    store.restore_named_checkpoint("actual-root")
    if store.current_version_token != source_token:
        raise RuntimeError("final scratch cleanup did not restore immutable root")

    body = {
        "schema_version": 2,
        "study_id": config.study_id,
        "condition": "gguf_q8_0",
        "source_sha256": source_token,
        "source_path": str(source.relative_to(run.root)),
        "official_source_verified": store.official_source_verified,
        "codec_id": store.codec_id,
        "bridge_path": str(bridge_path),
        "bridge_sha256": file_sha256(bridge_path),
        "llama_cpp_commit": store.codec.bridge.llama_cpp_commit,
        "descriptor_count": len(descriptors),
        "chosen_tensor": chosen.name,
        "chosen_shape": list(chosen.shape),
        "analysis_full_matrix": full,
        "analysis_svd_cosine": svd,
        "structured_proposal": {
            "proposal_id": proposal.proposal_id,
            "kind": proposal.kind,
            "count": proposal.count,
            "metadata": dict(proposal.metadata),
        },
        "native_preview": preview,
        "effective_edit": dataclasses.asdict(effective),
        "edited_sha256": edited_token,
        "exact_edited_delta_audit": exact,
        "named_root_restore_pass": root_restored,
        "named_edited_restore_pass": edited_restored,
        "final_active_sha256": store.current_version_token,
        "noop_roundtrip_bit_identical": store.source_sha256 == source_token,
        "implementation_sha256": {
            "ggml_native": file_sha256(
                Path(__file__).resolve().parents[1]
                / "src"
                / "wsp_quant"
                / "formats"
                / "ggml_native.py"
            ),
            "analysis_sandbox": file_sha256(
                Path(__file__).resolve().parents[1]
                / "src"
                / "wsp_quant"
                / "analysis_sandbox.py"
            ),
            "structured_edits": file_sha256(
                Path(__file__).resolve().parents[1]
                / "src"
                / "wsp_quant"
                / "structured_edits.py"
            ),
        },
        "status": "pass",
        "target_model_forward_passes": 0,
        "trajectory_probe_rounds_consumed": 0,
        "api_requests": 0,
    }
    record = {**body, "record_sha256": canonical_sha256(body)}
    evidence_path = root / "evidence.json"
    _write_once(evidence_path, record)
    print(
        json.dumps(
            {
                "status": "pass",
                "descriptor_count": len(descriptors),
                "chosen_tensor": chosen.name,
                "effective_count": effective.effective_count,
                "collateral_count": effective.collateral_count,
                "exact_net": exact["exact_net_retained_logical_weights"],
                "named_root_restore_pass": root_restored,
                "named_edited_restore_pass": edited_restored,
                "evidence_sha256": file_sha256(evidence_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
