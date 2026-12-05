from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from wsp_quant.budget import BudgetManager
from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_production import (
    build_astra_smoke_editor,
    run_astra_access_smoke,
    write_budget_preflight_evidence,
)
from wsp_quant.wsp_math_run import MathRunStage, MathStudyRun

ROOT = Path(__file__).resolve().parents[1]


def _fixture(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "configs" / "wsp_math_astra.yaml").read_text())
    raw["run_root"] = str(tmp_path / raw["study_id"])
    raw["budget"]["ledger"] = str(tmp_path / "ledger.jsonl")
    artifacts = tmp_path / "history"
    for item in raw["trajectories"]["conditions"] + [raw["reference"]["bf16"]]:
        payload = f"immutable-{item['artifact_id']}".encode()
        directory = artifacts / item["artifact_id"]
        directory.mkdir(parents=True)
        (directory / item["primary_file"]).write_bytes(payload)
        item["source_size"] = len(payload)
        item["source_sha256"] = hashlib.sha256(payload).hexdigest()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    research = tmp_path / "research.md"
    research.write_text("systematic", encoding="utf-8")
    config = load_math_study_config(config_path)
    run = MathStudyRun.initialize(
        config, historical_artifact_root=artifacts, research_record=research
    )
    run.transition(MathRunStage.DATA_READY, {"manifest": "math-only"})
    run.transition(
        MathRunStage.VALIDATED,
        {
            "validation_record": "preflight/validation.json",
            "validation_record_sha256": "f" * 64,
        },
    )
    return run


class _Responses:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            nonce = kwargs["tools"][0]["parameters"]["properties"]["nonce"]["const"]
            return SimpleNamespace(
                id="smoke-response-1",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        name="protocol_smoke",
                        call_id="smoke-call-1",
                        arguments=json.dumps({"nonce": nonce}),
                    )
                ],
                usage=SimpleNamespace(
                    input_tokens=100,
                    input_tokens_details=SimpleNamespace(
                        cached_tokens=0, cache_write_tokens=0
                    ),
                    output_tokens=20,
                ),
            )
        return SimpleNamespace(
            id="smoke-response-2",
            output=[],
            output_text="OK",
            usage=SimpleNamespace(
                input_tokens=120,
                input_tokens_details=SimpleNamespace(
                    cached_tokens=0, cache_write_tokens=0
                ),
                output_tokens=5,
            ),
        )


class _Credentials:
    has_course = False

    def __init__(self, client) -> None:
        self.client = client

    def make_client(self, factory, source):
        return self.client


def test_budget_preflight_seals_live_chain_snapshot(tmp_path: Path) -> None:
    run = _fixture(tmp_path)
    budget = BudgetManager(
        run.config.budget.ledger,
        experiment_id=run.config.study_id,
        experiment_cap_usd=30,
    )
    path = write_budget_preflight_evidence(run, budget)
    record = json.loads(path.read_text())
    assert record["chain_valid"] is True
    assert record["global_active_reservations"] == 0
    assert record["no_active_ambiguous_reservations"] is True
    assert record["expected_cost_usd"] == ["3.0", "5.0"]
    assert record["conservative_cost_usd"] == "6.5"
    assert float(record["effective_remaining_cap_usd"]) == 30.0
    assert write_budget_preflight_evidence(run, budget) == path


def test_minimal_astra_smoke_uses_no_target_forward(tmp_path: Path) -> None:
    run = _fixture(tmp_path)
    budget = BudgetManager(
        run.config.budget.ledger,
        experiment_id=run.config.study_id,
        experiment_cap_usd=30,
    )
    client = SimpleNamespace(responses=_Responses())
    editor = build_astra_smoke_editor(
        run.config,
        credentials=_Credentials(client),
        budget=budget,
    )
    record_path = run_astra_access_smoke(run, editor)
    record = json.loads(record_path.read_text())
    assert record["status"] == "pass"
    assert record["target_model_forward_passes"] == 0
    assert record["wsp_conditions_consumed"] == 0
    assert record["tool_called"] is True
    assert record["requests"] == 2
    assert budget.snapshot().active_reservations == 0
