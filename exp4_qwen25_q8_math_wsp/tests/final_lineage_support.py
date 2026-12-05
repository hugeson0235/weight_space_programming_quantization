from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.controls import validate_effective_sham_match
from wsp_quant.experiment import StudyRun
from wsp_quant.harness import EffectiveEdit


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _effective_entry(*, audit: str, with_commit_identity: bool) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "tensor": "model.layers.0.self_attn.q_proj.weight",
        "requested_count": 1,
        "effective_count": 2,
        "changed_codes": 1,
        "changed_scales": 0,
        "max_abs_requested_delta": 0.125,
        "max_abs_effective_delta": 0.125,
        "touched_blocks": [3],
        "audit_sha256": audit,
        "effective_l2": 0.25,
        "collateral_count": 1,
    }
    if with_commit_identity:
        entry = {"time_unix": 1.0, "commit_number": 1, **entry}
    return entry


def _as_effective(entry: Mapping[str, Any]) -> EffectiveEdit:
    return EffectiveEdit(
        tensor=str(entry["tensor"]),
        requested_count=int(entry["requested_count"]),
        effective_count=int(entry["effective_count"]),
        changed_codes=int(entry["changed_codes"]),
        changed_scales=int(entry["changed_scales"]),
        max_abs_requested_delta=float(entry["max_abs_requested_delta"]),
        max_abs_effective_delta=float(entry["max_abs_effective_delta"]),
        touched_blocks=tuple(entry["touched_blocks"]),
        audit_sha256=str(entry["audit_sha256"]),
        effective_l2=float(entry["effective_l2"]),
        collateral_count=int(entry["collateral_count"]),
    )


def materialize_lineage_patches(
    run: StudyRun,
    monkeypatch,
    *,
    selected_conditions: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], str], dict[str, Mapping[str, Any]]]:
    """Create compact, fully bound final-arm fixtures without model/API work."""

    artifact_root = run.root / "final_artifacts"
    derivation_root = run.root / "final_artifact_derivations"
    confirmed_root = run.root / "fake_confirmed_sources"
    artifact_root.mkdir(exist_ok=True)
    derivation_root.mkdir(exist_ok=True)
    confirmed_root.mkdir(exist_ok=True)

    source_entry = _effective_entry(audit="a" * 64, with_commit_identity=True)
    source_entries = [source_entry]
    lineages: dict[str, Mapping[str, Any]] = {}
    pinned: dict[str, str] = {}
    conditions = set(selected_conditions) | {"bf16"}
    if any(condition.startswith("gguf_") for condition in selected_conditions):
        conditions.add("gguf_fp16")
    for condition in sorted(conditions):
        pinned_bytes = f"pinned:{condition}".encode()
        pinned[condition] = hashlib.sha256(pinned_bytes).hexdigest()
        if condition == "gguf_fp16":
            continue
        terminal_path = confirmed_root / f"{condition}.bin"
        terminal_path.write_bytes(f"terminal:{condition}".encode())
        terminal_digest = file_sha256(terminal_path)
        selection = {
            "selection_rule": ("lowest_preregistered_replicate_then_run_id_then_trajectory_id/v1"),
            "condition": condition,
            "replicate": 1,
            "run_id": 31415,
            "source_trajectory_id": f"{condition}-r1-31415",
            "terminal_checkpoint_id": _sha(f"checkpoint:{condition}"),
            "terminal_checkpoint_sha256": _sha(f"checkpoint-record:{condition}"),
            "terminal_evidence_id": _sha(f"evidence:{condition}"),
            "terminal_evidence_sha256": _sha(f"evidence-record:{condition}"),
        }
        codec = {
            "schema_version": 1,
            "kind": "confirmed_checkpoint_codec_or_exporter",
            "condition": condition,
            "checkpoint_artifact_kind": (
                "reloadable_bf16" if condition == "bf16" else "reloadable_packed"
            ),
            "condition_provenance": {
                "condition": condition,
                "artifact_id": condition,
                "source_sha256": pinned[condition],
                "codec_id": f"codec:{condition}",
                "store_type": "FakeStore",
            },
        }
        codec["condition_provenance_sha256"] = canonical_sha256(codec["condition_provenance"])
        lineages[condition] = {
            **selection,
            "source_selection_sha256": canonical_sha256(selection),
            "source_artifact_sha256": pinned[condition],
            "terminal_artifact_path": str(terminal_path.relative_to(run.root)),
            "terminal_artifact_sha256": terminal_digest,
            "parent_artifact_sha256": pinned[condition],
            "edit_manifest_entries": source_entries,
            "edit_manifest_sha256": canonical_sha256(source_entries),
            "codec_or_exporter_provenance": codec,
        }

    monkeypatch.setattr(
        StudyRun,
        "_pinned_source_sha256",
        lambda unused_self, condition: pinned[condition],
    )
    monkeypatch.setattr(
        StudyRun,
        "_confirmed_source_lineages",
        lambda unused_self: lineages,
    )

    quant_arms = (
        "quant_untouched",
        "quant_noop_roundtrip",
        "quant_direct_wsp",
        "matched_random_edit",
        "float_wsp_then_quantize",
    )
    pairs = [(condition, arm) for condition in selected_conditions for arm in quant_arms] + [
        ("bf16", "float_untouched"),
        ("bf16", "float_wsp"),
    ]
    if any(condition.startswith("gguf_") for condition in selected_conditions):
        pairs.append(("gguf_fp16", "float_untouched"))

    patches: list[dict[str, Any]] = []
    digests: dict[tuple[str, str], str] = {}
    for format_id, arm in pairs:
        contract = run._arm_lineage_contract(format_id, arm, lineages)
        source = contract["source"]
        if contract["expected_artifact_sha256"] == pinned.get(format_id):
            contents = f"pinned:{format_id}".encode()
        elif contract["expected_artifact_sha256"] is not None:
            source_path = run.root / str(source["terminal_artifact_path"])
            contents = source_path.read_bytes()
        else:
            contents = f"derived:{format_id}:{arm}".encode()
        artifact_path = artifact_root / f"{format_id}--{arm}.bin"
        artifact_path.write_bytes(contents)
        artifact_digest = file_sha256(artifact_path)
        digests[(format_id, arm)] = artifact_digest

        if arm == "matched_random_edit":
            entries = [_effective_entry(audit="b" * 64, with_commit_identity=False)]
            source_effective = _as_effective(source_entry)
            sham_effective = _as_effective(entries[0])
            matching_audit: Mapping[str, Any] | None = validate_effective_sham_match(
                [source_effective], [sham_effective], l2_relative_tolerance=0.01
            )
        else:
            entries = list(contract["expected_edit_entries"] or [])
            matching_audit = None
        edit_path = derivation_root / f"{format_id}--{arm}.edits.json"
        edit_payload = {
            "schema_version": 1,
            "kind": contract["edit_kind"],
            "entries": entries,
        }
        edit_path.write_text(json.dumps(edit_payload, sort_keys=True) + "\n", encoding="utf-8")

        patch: dict[str, Any] = {
            "format_id": format_id,
            "arm": arm,
            "artifact_sha256": artifact_digest,
            "artifact_path": str(artifact_path.relative_to(run.root)),
            "source_selection_rule": source["selection_rule"],
            "source_selection_sha256": source["source_selection_sha256"],
            "source_trajectory_id": source["source_trajectory_id"],
            "terminal_checkpoint_id": source["terminal_checkpoint_id"],
            "terminal_checkpoint_sha256": source["terminal_checkpoint_sha256"],
            "terminal_evidence_id": source["terminal_evidence_id"],
            "terminal_evidence_sha256": source["terminal_evidence_sha256"],
            "parent_artifact_sha256": contract["parent_artifact_sha256"],
            "edit_manifest_path": str(edit_path.relative_to(run.root)),
            "edit_manifest_sha256": canonical_sha256(entries),
            "derivation_type": contract["derivation_type"],
            "codec_or_exporter_provenance": contract["codec_or_exporter_provenance"],
            "control_seed": contract["control_seed"],
            "matching_audit": matching_audit,
            "derivation_manifest_path": (f"final_artifact_derivations/{format_id}--{arm}.json"),
            "derivation_manifest_sha256": "",
        }
        derivation_path = run.root / patch["derivation_manifest_path"]
        derivation_payload = {
            "schema_version": 1,
            "study_id": run.config.study_id,
            "config_fingerprint": run.config.fingerprint,
            **{
                key: value
                for key, value in patch.items()
                if key not in {"derivation_manifest_path", "derivation_manifest_sha256"}
            },
        }
        derivation_path.write_text(
            json.dumps(derivation_payload, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        patch["derivation_manifest_sha256"] = file_sha256(derivation_path)
        patches.append(patch)
    return patches, digests, lineages
