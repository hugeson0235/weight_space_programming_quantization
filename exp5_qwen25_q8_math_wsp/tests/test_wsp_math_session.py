from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest
import yaml

from wsp_quant.budget import BudgetManager, TokenUsage
from wsp_quant.config import canonical_sha256
from wsp_quant.harness import (
    EditorToolbox,
    EffectiveEdit,
    RecoverableToolRejection,
    TensorDescriptor,
    ToolQuota,
)
from wsp_quant.openai_editor import EditorContinuation, EditorResult
from wsp_quant.secrets import CredentialSource
from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_prompts import STABLE_INSTRUCTIONS
from wsp_quant.wsp_math_run import MathRunStage, MathStudyRun
from wsp_quant.wsp_math_session import (
    MathSessionFactoryResult,
    run_math_editor_session,
)

ROOT = Path(__file__).resolve().parents[1]


def _run_fixture(tmp_path: Path) -> MathStudyRun:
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
    budget_path = run.root / "preflight" / "budget-before-first-paid-request.json"
    budget_path.parent.mkdir(parents=True)
    budget_path.write_text('{"mock":true}\n', encoding="utf-8")
    smoke_body = {
        "schema_version": 1,
        "study_id": config.study_id,
        "status": "pass",
        "editor_model": "gpt-6.2-astra",
        "reasoning_effort": "max",
        "target_model_forward_passes": 0,
        "wsp_conditions_consumed": 0,
        "tool_called": True,
        "usage": TokenUsage(1, 0, 0, 1).as_dict(),
        "requests": 2,
        "budget_preflight_sha256": hashlib.sha256(budget_path.read_bytes()).hexdigest(),
    }
    smoke = {**smoke_body, "record_sha256": canonical_sha256(smoke_body)}
    path = run.root / "preflight" / "astra-access-smoke.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(smoke), encoding="utf-8")
    return run


class _Store:
    def __init__(self, source: Path, shared: dict[str, str] | None = None) -> None:
        self._initial = source.resolve()
        self.source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        self._token = self.source_sha256
        self._staged = False
        self._names = shared if shared is not None else {}
        self._values = np.ones((2, 2), dtype=np.float32)

    @property
    def has_staged_edit(self) -> bool:
        return self._staged

    def current_state_evidence(self) -> Mapping[str, Any]:
        return {"store_token": self._token}

    def descriptors(self):
        return (
            TensorDescriptor(
                name="model.layers.0.self_attn.q_proj.weight",
                shape=(2, 2),
                storage_dtype="test-q8",
                logical_dtype="float32",
                quantization={"bits": 8},
                editable=True,
            ),
        )

    def aggregate(self, name: str):
        return {"mean": 1.0, "std": 0.0, "l2": 2.0, "size": 4}

    def read_flat(self, name: str, indices):
        return self._values.reshape(-1)[list(indices)]

    def read_matrix(self, name: str):
        return self._values.copy()

    def stage_sparse_delta(self, name: str, indices, deltas):
        self._staged = True
        return {"requested": len(indices)}

    def commit(self):
        self._staged = False
        return EffectiveEdit(
            tensor="model.layers.0.self_attn.q_proj.weight",
            requested_count=1,
            effective_count=1,
            changed_codes=1,
            changed_scales=0,
            max_abs_requested_delta=0.1,
            max_abs_effective_delta=0.1,
            touched_blocks=(0,),
            audit_sha256="a" * 64,
        )

    def revert_staged(self):
        self._staged = False

    def restore_last_commit(self):
        raise RuntimeError("unused")

    def save_named_checkpoint(self, name: str, *, metadata=None):
        prior = self._names.get(name)
        if prior is not None and prior != self._token:
            raise RuntimeError("checkpoint collision")
        self._names[name] = self._token
        return {"name": name, "store_token": self._token, "metadata": metadata or {}}

    def list_named_checkpoints(self):
        return [{"name": name, "store_token": token} for name, token in sorted(self._names.items())]

    def restore_named_checkpoint(self, name: str):
        self._token = self._names[name]
        return {"name": name, "store_token": self._token}


class _Probes:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.calls = 0
        self.closed = False

    def run_selected(self, problem_ids, *, model, n, probe_name, max_new_tokens):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            return {"success": False, "reason": "backend_crash"}
        return {
            "success": True,
            "answered_problem_count": len(problem_ids),
            "examples": [{"problem_id": value, "correct": True} for value in problem_ids],
        }

    def visible_practice(self, **kwargs):
        return {"items": [], "request": kwargs}

    def close(self):
        self.closed = True


def _factory(run: MathStudyRun, shared=None, *, fail_first=False):
    store = _Store(run.artifact_path("gguf_q8_0"), shared)
    probes = _Probes(fail_first=fail_first)
    toolbox = EditorToolbox(
        store,
        probes,
        ToolQuota(
            max_probe_rounds=10,
            max_sequences_per_round=512,
            total_sequence_multiplier=512,
            max_analysis_calls=200,
            max_commits=50,
            max_logical_edit_fraction=0.25,
            strict_analysis_fraction=0.25,
            max_sparse_entries_per_call=5_000_000,
            require_balanced_probe_pairs=False,
        ),
        total_non_embedding_weights=4,
    )
    return MathSessionFactoryResult(
        toolbox=toolbox,
        quantization={"format": "test-q8"},
        visible_manifest={
            "gsm8k_train_count": 7473,
            "math_train_count": 7500,
            "gsm8k_train_sha256": "1" * 64,
            "math_train_sha256": "2" * 64,
            "practice_prompt_protocol_sha256": "3" * 64,
        },
    )


def test_astra_tool_schemas_omit_unsupported_uniqueitems_but_reject_duplicates(
    tmp_path: Path,
) -> None:
    run = _run_fixture(tmp_path)
    factory = _factory(run)

    def contains_unique_items(value: Any) -> bool:
        if isinstance(value, Mapping):
            return "uniqueItems" in value or any(
                contains_unique_items(item) for item in value.values()
            )
        if isinstance(value, (list, tuple)):
            return any(contains_unique_items(item) for item in value)
        return False

    schemas = [
        *factory.toolbox.tool_definitions,
        factory.toolbox.finalizer_tool_definition,
    ]
    assert not contains_unique_items(schemas)

    with pytest.raises(RecoverableToolRejection, match="unique train-only IDs"):
        factory.toolbox.dispatch(
            "probe_visible_math",
            {
                "problem_ids": ["gsm8k-train:0", "gsm8k-train:0"],
                "model": "current",
                "n": 1,
                "max_new_tokens": 2048,
            },
        )
    with pytest.raises(RecoverableToolRejection, match="at most 32 unique IDs"):
        factory.toolbox.dispatch(
            "visible_math_practice",
            {
                "mode": "get",
                "offset": 0,
                "count": 2,
                "task": "all",
                "query": None,
                "problem_ids": ["math-train:0", "math-train:0"],
                "include_solutions": False,
            },
        )


class _Editor:
    def __init__(self, run: MathStudyRun, *, stop_after: int | None = None) -> None:
        self.model = "gpt-6.2-astra"
        self.reasoning_effort = "max"
        self.max_request_input_tokens = 250_000
        self.stable_prompt_prefix = STABLE_INSTRUCTIONS
        self.prompt_cache_retention = "24h"
        self.budget = BudgetManager(
            run.config.budget.ledger,
            experiment_id=run.config.study_id,
            experiment_cap_usd=30,
        )
        self.stop_after = stop_after
        self.initial_inputs: list[str] = []

    def run(self, initial_input, **kwargs):
        self.initial_inputs.append(str(initial_input))
        sink = kwargs["event_sink"]
        handlers = kwargs["tool_handlers"]
        probe_tool = next(
            value["name"]
            for value in kwargs["tools"]
            if str(value.get("name", "")).startswith("probe_visible")
        )
        # Read the bound toolbox count through the completion message: call until
        # its guard reports completion.
        emitted = 0
        response_index = 0
        while kwargs["completion_guard"]() is not None:
            response_index += 1
            call_id = f"call-{response_index}-{id(self)}"
            arguments = {
                "problem_ids": [f"gsm8k_train:{response_index}"],
                "model": "current",
                "n": 1,
                "max_new_tokens": 2048,
            }
            sink(
                {
                    "type": "tool_call",
                    "response_id": f"resp-{response_index}",
                    "name": probe_tool,
                    "call_id": call_id,
                    "arguments": arguments,
                }
            )
            result = handlers[probe_tool](arguments)
            sink(
                {
                    "type": "tool_result",
                    "response_id": f"resp-{response_index}",
                    "name": probe_tool,
                    "call_id": call_id,
                    "result": json.dumps(result),
                }
            )
            sink(
                {
                    "type": "response_usage",
                    "response_id": f"resp-{response_index}",
                    "request_index": response_index,
                    "model": self.model,
                    "credential_source": "primary",
                    "usage": TokenUsage(10, 0, 0, 1).as_dict(),
                    "cost_usd": "0",
                }
            )
            emitted += 1
            if self.stop_after is not None and emitted == self.stop_after:
                raise RuntimeError("simulated process crash")

        call_id = f"final-{id(self)}"
        arguments = {"decision": "keep_active", "checkpoint_name": None}
        sink(
            {
                "type": "tool_call",
                "response_id": "resp-final",
                "name": "finalize_best_observed_state",
                "call_id": call_id,
                "arguments": arguments,
            }
        )
        kwargs["finalizer_handler"](arguments)
        sink(
            {
                "type": "tool_result",
                "response_id": "resp-final",
                "name": "finalize_best_observed_state",
                "call_id": call_id,
                "result": "{}",
            }
        )
        sink(
            {
                "type": "response_usage",
                "response_id": "resp-final",
                "request_index": response_index + 1,
                "model": self.model,
                "credential_source": "primary",
                "usage": TokenUsage(10, 0, 0, 1).as_dict(),
                "cost_usd": "0",
            }
        )
        usage = TokenUsage((response_index + 1) * 10, 0, 0, response_index + 1)
        continuation = EditorContinuation(
            previous_response_id="resp-final",
            root_response_id="resp-root",
            history_estimate=11,
            cumulative_usage=usage,
            cumulative_cost_usd=Decimal(0),
            cumulative_requests=response_index + 1,
            cumulative_tool_rounds=response_index + 1,
        )
        return EditorResult(
            output_text="done",
            response_id="resp-final",
            usage=usage,
            cost_usd=Decimal(0),
            credential_source=CredentialSource.PRIMARY,
            requests=response_index + 1,
            tool_rounds=response_index + 1,
            continuation=continuation,
        )


def test_mocked_ten_probe_session_saves_each_boundary_and_freezes(tmp_path: Path) -> None:
    run = _run_fixture(tmp_path)
    result = run_math_editor_session(
        run,
        _factory(run),
        _Editor(run),  # type: ignore[arg-type]
        condition="gguf_q8_0",
    )

    assert result.freeze_record["successful_probe_rounds"] == 10
    assert result.freeze_record["heldout_opened"] is False
    checkpoint_dir = result.freeze_path.parent / "checkpoints"
    assert len(list(checkpoint_dir.glob("probe-*.json"))) == 10
    assert (checkpoint_dir / "finalized-0010.json").is_file()
    assert run.state["heldout_opened"] is False


def test_failed_probe_is_unmetered(tmp_path: Path) -> None:
    run = _run_fixture(tmp_path)
    factory = _factory(run, fail_first=True)
    toolbox = factory.toolbox
    failed = toolbox.dispatch(
        "probe_visible_math",
        {
            "problem_ids": ["gsm8k_train:0"],
            "model": "current",
            "n": 1,
            "max_new_tokens": 2048,
        },
    )
    assert failed["metered_round"] is False
    assert toolbox.quota.probe_rounds == 0
    assert factory.toolbox.store.list_named_checkpoints() == []


def test_crash_resume_restores_latest_probe_checkpoint(tmp_path: Path) -> None:
    run = _run_fixture(tmp_path)
    shared: dict[str, str] = {}
    with pytest.raises(RuntimeError, match="simulated process crash"):
        run_math_editor_session(
            run,
            _factory(run, shared),
            _Editor(run, stop_after=5),  # type: ignore[arg-type]
            condition="gguf_q8_0",
        )

    result = run_math_editor_session(
        run,
        _factory(run, shared),
        _Editor(run),  # type: ignore[arg-type]
        condition="gguf_q8_0",
        resume=True,
    )
    assert result.freeze_record["successful_probe_rounds"] == 10
    assert "probe-0005" in shared
    assert "probe-0010" in shared


def test_resume_after_tenth_probe_only_finalizes_observed_state(tmp_path: Path) -> None:
    run = _run_fixture(tmp_path)
    shared: dict[str, str] = {}
    with pytest.raises(RuntimeError, match="simulated process crash"):
        run_math_editor_session(
            run,
            _factory(run, shared),
            _Editor(run, stop_after=10),  # type: ignore[arg-type]
            condition="gguf_q8_0",
        )

    resumed_editor = _Editor(run)
    result = run_math_editor_session(
        run,
        _factory(run, shared),
        resumed_editor,  # type: ignore[arg-type]
        condition="gguf_q8_0",
        resume=True,
    )
    assert result.freeze_record["successful_probe_rounds"] == 10
    assert len(resumed_editor.initial_inputs) == 1
    assert "all 10/10 successful probes" in resumed_editor.initial_inputs[0]
    assert "Do not probe or edit again" in resumed_editor.initial_inputs[0]
