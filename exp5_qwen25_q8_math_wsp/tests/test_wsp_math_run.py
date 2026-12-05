from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_run import MathRunError, MathRunStage, MathStudyRun

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_EVIDENCE = {
    "validation_record": "preflight/validation.json",
    "validation_record_sha256": "f" * 64,
}


def _fixture(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "configs" / "wsp_math_astra.yaml").read_text())
    raw["run_root"] = str(tmp_path / raw["study_id"])
    artifact_root = tmp_path / "history"
    for item in raw["trajectories"]["conditions"] + [raw["reference"]["bf16"]]:
        payload = f"immutable-{item['artifact_id']}".encode()
        directory = artifact_root / item["artifact_id"]
        directory.mkdir(parents=True)
        (directory / item["primary_file"]).write_bytes(payload)
        item["source_size"] = len(payload)
        item["source_sha256"] = hashlib.sha256(payload).hexdigest()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    research = tmp_path / "research.md"
    research.write_text("systematic", encoding="utf-8")
    return load_math_study_config(config_path), artifact_root, research


def test_initialize_creates_distinct_read_only_sources(tmp_path: Path) -> None:
    config, artifacts, research = _fixture(tmp_path)
    run = MathStudyRun.initialize(
        config, historical_artifact_root=artifacts, research_record=research
    )
    run.verify_integrity()
    assert run.stage is MathRunStage.PREREGISTERED
    source = artifacts / "gguf_q8_0" / "qwen2.5-0.5b-instruct-q8_0.gguf"
    copied = (
        run.root
        / "artifacts"
        / "original"
        / "gguf_q8_0"
        / "qwen2.5-0.5b-instruct-q8_0.gguf"
    )
    assert source.stat().st_ino != copied.stat().st_ino
    assert copied.stat().st_mode & 0o222 == 0


def test_heldout_cannot_open_before_q8_freeze(tmp_path: Path) -> None:
    config, artifacts, research = _fixture(tmp_path)
    run = MathStudyRun.initialize(
        config, historical_artifact_root=artifacts, research_record=research
    )
    run.transition(MathRunStage.DATA_READY, {"manifest": "x"})
    run.transition(MathRunStage.VALIDATED, VALIDATION_EVIDENCE)
    with pytest.raises(MathRunError):
        run.transition(MathRunStage.TRAJECTORIES_FROZEN, {"freeze_records": []})
    assert run.state["heldout_opened"] is False


def test_exact_q8_freeze_then_formal_open(tmp_path: Path) -> None:
    config, artifacts, research = _fixture(tmp_path)
    run = MathStudyRun.initialize(
        config, historical_artifact_root=artifacts, research_record=research
    )
    run.transition(MathRunStage.DATA_READY, {"manifest": "x"})
    run.transition(MathRunStage.VALIDATED, VALIDATION_EVIDENCE)
    records = [
        {
            "condition": condition,
            "run_id": f"{config.study_id}:{condition}:r1",
            "successful_probe_rounds": 10,
            "artifact_sha256": "a" * 64,
            "heldout_opened": False,
        }
        for condition in ("gguf_q8_0",)
    ]
    run.transition(MathRunStage.TRAJECTORIES_FROZEN, {"freeze_records": records})
    run.transition(MathRunStage.FORMAL_OPEN, {"formal_settings_sha256": "b" * 64})
    assert run.state["heldout_opened"] is True


def test_evaluated_transition_persists_formal_summary_binding(tmp_path: Path) -> None:
    config, artifacts, research = _fixture(tmp_path)
    run = MathStudyRun.initialize(
        config, historical_artifact_root=artifacts, research_record=research
    )
    run.transition(MathRunStage.DATA_READY, {"manifest": "x"})
    run.transition(MathRunStage.VALIDATED, VALIDATION_EVIDENCE)
    records = [
        {
            "condition": "gguf_q8_0",
            "run_id": f"{config.study_id}:gguf_q8_0:r1",
            "successful_probe_rounds": 10,
            "artifact_sha256": "a" * 64,
            "heldout_opened": False,
        }
    ]
    run.transition(MathRunStage.TRAJECTORIES_FROZEN, {"freeze_records": records})
    run.transition(MathRunStage.FORMAL_OPEN, {"formal_settings_sha256": "b" * 64})
    summary_path = run.root / "formal_evaluation" / "summary.json"
    summary_path.parent.mkdir()
    summary_path.write_text("{}\n", encoding="utf-8")
    summary_sha256 = hashlib.sha256(summary_path.read_bytes()).hexdigest()

    run.transition(
        MathRunStage.EVALUATED,
        {
            "formal_summary": "formal_evaluation/summary.json",
            "formal_summary_sha256": summary_sha256,
            "states": 3,
        },
    )

    assert run.state["formal_summary"] == "formal_evaluation/summary.json"
    assert run.state["formal_summary_sha256"] == summary_sha256


def test_validated_transition_persists_validation_file_binding(tmp_path: Path) -> None:
    config, artifacts, research = _fixture(tmp_path)
    run = MathStudyRun.initialize(
        config, historical_artifact_root=artifacts, research_record=research
    )
    run.transition(MathRunStage.DATA_READY, {"manifest": "x"})
    run.transition(MathRunStage.VALIDATED, VALIDATION_EVIDENCE)

    assert run.state["validation_record"] == "preflight/validation.json"
    assert run.state["validation_record_sha256"] == "f" * 64


def test_validated_transition_rejects_missing_validation_file_binding(
    tmp_path: Path,
) -> None:
    config, artifacts, research = _fixture(tmp_path)
    run = MathStudyRun.initialize(
        config, historical_artifact_root=artifacts, research_record=research
    )
    run.transition(MathRunStage.DATA_READY, {"manifest": "x"})

    with pytest.raises(MathRunError, match="sealed preflight validation binding"):
        run.transition(MathRunStage.VALIDATED, {"tests": "passed"})


def test_event_chain_detects_tamper(tmp_path: Path) -> None:
    config, artifacts, research = _fixture(tmp_path)
    run = MathStudyRun.initialize(
        config, historical_artifact_root=artifacts, research_record=research
    )
    event = json.loads(run.events_path.read_text().splitlines()[0])
    event["payload"] = {"tampered": True}
    run.events_path.write_text(json.dumps(event) + "\n")
    with pytest.raises(MathRunError):
        run.verify_event_chain()
