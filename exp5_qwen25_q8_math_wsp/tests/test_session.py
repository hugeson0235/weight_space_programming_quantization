import json
from decimal import Decimal
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

import wsp_quant.checkpoint_evidence as checkpoint_evidence
import wsp_quant.session as session_module
from wsp_quant.budget import TokenUsage
from wsp_quant.config import canonical_sha256, file_sha256, load_study_config
from wsp_quant.experiment import RunStage, StudyRun
from wsp_quant.harness import EditorToolbox, NumpyTensorStore, ToolQuota
from wsp_quant.openai_editor import EditorContinuation, EditorResult
from wsp_quant.secrets import CredentialSource
from wsp_quant.session import (
    EditorFactoryResult,
    SessionError,
    _capture_final_artifact,
    _checkpoint_path,
    _continuation_for_parent_resume,
    _load_checkpoint_record,
    _publish_checkpoint,
    _validate_condition_provenance,
    _validate_toolbox_contract,
    evaluate_published_checkpoint,
)
from wsp_quant.versioned_probes import (
    CanonicalGGUFBackendLoader,
    VersionAwareLocalBackend,
)

ROOT = Path(__file__).resolve().parents[1]


class _Probes:
    visible_count = 100

    def run_visible(self, offset: int, count: int):
        return {"offset": offset, "count": count}


def _toolbox(
    *, weights: int = 8, analysis_calls: int = 100, rounds: int = 10
) -> EditorToolbox:
    store = NumpyTensorStore({"model.layers.0.self_attn.q_proj.weight": np.zeros((2, 4))})
    return EditorToolbox(
        store,
        _Probes(),
        ToolQuota(
            max_probe_rounds=rounds,
            max_sequences_per_round=512,
            total_sequence_multiplier=512,
            max_analysis_calls=analysis_calls,
            max_commits=50,
            max_logical_edit_fraction=0.001,
        ),
        total_non_embedding_weights=weights,
    )


def test_toolbox_contract_is_derived_from_preregistration() -> None:
    editor = load_study_config(ROOT / "configs" / "experiment.yaml").editor
    _validate_toolbox_contract(_toolbox(), editor, rounds=10)
    with pytest.raises(SessionError, match="quota contract"):
        _validate_toolbox_contract(_toolbox(analysis_calls=101), editor, rounds=10)
    with pytest.raises(SessionError, match="denominator"):
        _validate_toolbox_contract(_toolbox(weights=9), editor, rounds=10)


def test_paid_session_stage_gate_precedes_secret_loading(tmp_path: Path) -> None:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    assert run.stage is RunStage.PREREGISTERED
    # Validate the invariant directly without constructing a model/toolbox or reading keys.
    with pytest.raises(SessionError, match="require stage"):
        from wsp_quant.session import EditorFactoryResult, run_editor_session

        run_editor_session(
            run,
            EditorFactoryResult(toolbox=None, quantization={}, baseline_metrics={}),  # type: ignore[arg-type]
            phase="pilot",
            condition="bf16",
            replicate=1,
        )


def test_packed_paid_session_requires_canonical_production_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"fixture")
    digest = __import__("hashlib").sha256(b"fixture").hexdigest()

    class FakeGGUFStore:
        official_source_verified = True
        condition_id = "gguf_q2_k"
        source_sha256 = digest
        current_version_token = digest
        codec_id = "test-codec"
        artifact_id = "gguf_q2_k"
        current_path = artifact

    import wsp_quant.formats.ggml_native as ggml_native

    monkeypatch.setattr(ggml_native, "GGUFNativeTensorStore", FakeGGUFStore)
    store = FakeGGUFStore()
    trusted_backend = VersionAwareLocalBackend(store, CanonicalGGUFBackendLoader())
    provenance = _validate_condition_provenance(
        SimpleNamespace(store=store, probes=SimpleNamespace(backend=trusted_backend)),
        "gguf_q2_k",
    )
    assert provenance["artifact_loader"] == "CanonicalGGUFBackendLoader"

    injected_loader = CanonicalGGUFBackendLoader(backend_constructor=lambda **kwargs: None)
    untrusted_backend = VersionAwareLocalBackend(store, injected_loader)
    with pytest.raises(SessionError, match="canonical production"):
        _validate_condition_provenance(
            SimpleNamespace(
                store=store,
                probes=SimpleNamespace(backend=untrusted_backend),
            ),
            "gguf_q2_k",
        )


def test_final_artifact_capture_binds_packed_file_and_bf16_attestation(
    tmp_path: Path,
) -> None:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    packed_path = run.root / "work" / "packed.gguf"
    packed_path.parent.mkdir()
    packed_path.write_bytes(b"packed-state")
    packed_sha = file_sha256(packed_path)
    packed_store = SimpleNamespace(
        current_path=packed_path,
        current_version_token=packed_sha,
    )
    packed = _capture_final_artifact(
        run,
        "screen-gguf_q2_k-r1-31415",
        "gguf_q2_k",
        packed_store,
        {"source_sha256": "a" * 64},
    )
    assert packed == {
        "kind": "versioned_file",
        "path": "editor_artifacts/screen-gguf_q2_k-r1-31415.gguf",
        "sha256": packed_sha,
        "store_token": packed_sha,
    }
    assert (run.root / str(packed["path"])).stat().st_ino == packed_path.stat().st_ino

    store_token = "b" * 64
    float_store = SimpleNamespace(
        current_state_evidence=lambda: {
            "schema_version": 1,
            "kind": "torch_sparse_logical_state",
            "source_sha256": "a" * 64,
            "store_token": store_token,
            "changed_logical_values": 3,
        }
    )
    logical = _capture_final_artifact(
        run,
        "screen-bf16-r1-31415",
        "bf16",
        float_store,
        {"source_sha256": "a" * 64},
    )
    assert logical["kind"] == "logical_state_attestation"
    assert logical["store_token"] == store_token
    attestation = run.root / str(logical["path"])
    assert file_sha256(attestation) == logical["sha256"]


def test_final_artifact_capture_rejects_unowned_or_mismatched_file(tmp_path: Path) -> None:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(b"outside")
    with pytest.raises(SessionError, match="owned"):
        _capture_final_artifact(
            run,
            "screen-gguf_q2_k-r1-31415",
            "gguf_q2_k",
            SimpleNamespace(
                current_path=outside,
                current_version_token=file_sha256(outside),
            ),
            {"source_sha256": "a" * 64},
        )

    inside = run.root / "inside.gguf"
    inside.write_bytes(b"inside")
    with pytest.raises(SessionError, match="version token"):
        _capture_final_artifact(
            run,
            "screen-gguf_q2_k-r1-31415",
            "gguf_q2_k",
            SimpleNamespace(current_path=inside, current_version_token="0" * 64),
            {"source_sha256": "a" * 64},
        )


def test_checkpoint_records_form_write_once_measurement_ready_api_lineage(
    tmp_path: Path,
) -> None:
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    artifact = run.root / "work" / "fake.bin"
    artifact.parent.mkdir()
    artifact.write_bytes(b"exact-model-state")
    token = file_sha256(artifact)
    tools = _toolbox(weights=8)
    tools.store.current_path = artifact  # type: ignore[attr-defined]
    tools.store.current_version_token = token  # type: ignore[attr-defined]

    def checkpoint_resume_state(_self):
        return {
            "schema_version": 1,
            "kind": "packed_copy_on_write",
            "format": "test-packed",
            "source_sha256": token,
            "codec_id": "test-codec/v1",
            "condition_id": "test_condition",
            "current_path": artifact,
            "current_token": token,
            "version_number": 0,
            "undo": None,
            "codec_lineage": [],
        }

    tools.store.checkpoint_resume_state = MethodType(  # type: ignore[attr-defined]
        checkpoint_resume_state, tools.store
    )
    tools.set_probe_sequence_cap(128)
    root_checkpoint, root_reference = _publish_checkpoint(
        run,
        session_id="pilot-test_condition-r1-31415",
        phase="pilot",
        condition="test_condition",
        replicate=1,
        run_id=31415,
        trajectory_id="test_condition-r1-31415",
        round_start=0,
        round_target=0,
        parent=None,
        toolbox=tools,
        result=None,
        transcript=(),
    )
    assert root_checkpoint["api"]["continuation"] is None
    assert root_checkpoint["probe_execution_policy"] == {
        "schema_version": 1,
        "policy": "runtime-probe-sequence-cap/v1",
        "preregistered_max_sequences_per_call": 512,
        "effective_max_sequences_per_call": 128,
    }
    assert (
        root_checkpoint["toolbox_state"]["probe_execution_policy"]
        == root_checkpoint["probe_execution_policy"]
    )
    assert root_checkpoint["evaluation_binding"]["final_data_opened"] is False
    assert root_reference["round_target"] == 0

    with pytest.raises(SessionError, match="completed successful probe passes"):
        _publish_checkpoint(
            run,
            session_id="pilot-test_condition-r1-31415",
            phase="pilot",
            condition="test_condition",
            replicate=1,
            run_id=31415,
            trajectory_id="test_condition-r1-31415",
            round_start=0,
            round_target=10,
            parent=root_checkpoint,
            toolbox=tools,
            result=None,
            transcript=(),
        )
    assert not _checkpoint_path(run, "pilot-test_condition-r1-31415", 10).exists()

    tools.set_active_probe_horizon(10)
    for index in range(10):
        tools.dispatch("probe_visible_dev", {"offset": index * 2, "count": 2})
    tools.dispatch("finalize_best_observed_state", {"decision": "keep_active"})

    usage_10 = TokenUsage(100, 10, 0, 20)
    continuation_10 = EditorContinuation(
        previous_response_id="resp_10",
        root_response_id="resp_10",
        history_estimate=120,
        cumulative_usage=usage_10,
        cumulative_cost_usd=Decimal("0.001"),
        cumulative_requests=38,
        cumulative_tool_rounds=37,
    )
    result_10 = EditorResult(
        output_text="checkpoint 10",
        response_id="resp_10",
        usage=usage_10,
        cost_usd=Decimal("0.001"),
        credential_source=CredentialSource.PRIMARY,
        requests=38,
        tool_rounds=37,
        continuation=continuation_10,
    )
    checkpoint_10, reference_10 = _publish_checkpoint(
        run,
        session_id="pilot-test_condition-r1-31415",
        phase="pilot",
        condition="test_condition",
        replicate=1,
        run_id=31415,
        trajectory_id="test_condition-r1-31415",
        round_start=0,
        round_target=10,
        parent=root_checkpoint,
        toolbox=tools,
        result=result_10,
        transcript=(),
    )
    loaded = _load_checkpoint_record(
        run, _checkpoint_path(run, "pilot-test_condition-r1-31415", 10)
    )
    assert loaded["checkpoint_id"] == checkpoint_10["checkpoint_id"]
    assert loaded["parent"]["checkpoint_id"] == root_checkpoint["checkpoint_id"]
    assert loaded["api"]["segment"]["started_from_response_id"] is None
    assert reference_10["store_token"] == token
    assert loaded["round_target"] == 10
    assert loaded["toolbox_state"]["quota_counters"]["probe_rounds"] == 10
    assert loaded["api"]["cumulative"]["tool_rounds"] == 37

    tools_25 = _toolbox(weights=8, rounds=25)
    tools_25.store.current_path = artifact  # type: ignore[attr-defined]
    tools_25.store.current_version_token = token  # type: ignore[attr-defined]
    tools_25.store.checkpoint_resume_state = MethodType(  # type: ignore[attr-defined]
        checkpoint_resume_state, tools_25.store
    )
    tools_25.set_probe_sequence_cap(128)
    tools_25.restore_checkpoint_state(checkpoint_10["toolbox_state"])
    tools_25.set_active_probe_horizon(25)
    for index in range(10, 25):
        tools_25.dispatch("probe_visible_dev", {"offset": index * 2, "count": 2})
    tools_25.dispatch("finalize_best_observed_state", {"decision": "keep_active"})

    usage_25 = TokenUsage(200, 20, 0, 30)
    result_25 = EditorResult(
        output_text="checkpoint 25",
        response_id="resp_25",
        usage=usage_25,
        cost_usd=Decimal("0.002"),
        credential_source=CredentialSource.PRIMARY,
        requests=42,
        tool_rounds=41,
        continuation=EditorContinuation(
            previous_response_id="resp_25",
            root_response_id="resp_10",
            history_estimate=350,
            cumulative_usage=usage_10 + usage_25,
            cumulative_cost_usd=Decimal("0.003"),
            cumulative_requests=80,
            cumulative_tool_rounds=78,
        ),
    )
    _publish_checkpoint(
        run,
        session_id="screen-test_condition-r1-31415",
        phase="screen",
        condition="test_condition",
        replicate=1,
        run_id=31415,
        trajectory_id="test_condition-r1-31415",
        round_start=10,
        round_target=25,
        parent=checkpoint_10,
        toolbox=tools_25,
        result=result_25,
        transcript=(),
    )
    loaded_25 = _load_checkpoint_record(
        run, _checkpoint_path(run, "screen-test_condition-r1-31415", 25)
    )
    assert loaded_25["api"]["segment"]["started_from_response_id"] == "resp_10"
    assert loaded_25["api"]["cumulative"]["tool_rounds"] == 78
    assert loaded_25["toolbox_state"]["quota_counters"]["probe_rounds"] == 25

    with pytest.raises(SessionError, match="overwrite"):
        _publish_checkpoint(
            run,
            session_id="pilot-test_condition-r1-31415",
            phase="pilot",
            condition="test_condition",
            replicate=1,
            run_id=31415,
            trajectory_id="test_condition-r1-31415",
            round_start=0,
            round_target=10,
            parent=root_checkpoint,
            toolbox=tools,
            result=result_10,
            transcript=(),
        )

    path_25 = _checkpoint_path(run, "screen-test_condition-r1-31415", 25)
    tampered = json.loads(path_25.read_text(encoding="utf-8"))
    tampered["incremental_rounds"] = 14
    core = {
        key: value
        for key, value in tampered.items()
        if key not in {"checkpoint_id", "evaluation_binding"}
    }
    tampered["checkpoint_id"] = canonical_sha256(core)
    tampered["evaluation_binding"]["checkpoint_id"] = tampered["checkpoint_id"]
    path_25.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(SessionError, match="round arithmetic"):
        _load_checkpoint_record(run, path_25)


def _parent_checkpoint_with_terminal_usage(
    continuation: EditorContinuation,
    transcript: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "api": {
            "continuation": continuation.as_dict(),
            "segment": {"transcript": transcript},
        }
    }


def test_parent_resume_normalizes_legacy_history_from_terminal_api_usage() -> None:
    continuation = EditorContinuation(
        previous_response_id="resp_terminal",
        root_response_id="resp_root",
        history_estimate=223_558,
        cumulative_usage=TokenUsage(100_000, 90_000, 0, 5_000),
        cumulative_cost_usd=Decimal("0.1"),
        cumulative_requests=12,
        cumulative_tool_rounds=11,
    )
    checkpoint = _parent_checkpoint_with_terminal_usage(
        continuation,
        [
            {
                "type": "response_usage",
                "response_id": "resp_earlier",
                "usage": {
                    "input_tokens": 20_000,
                    "cached_input_tokens": 18_000,
                    "cache_write_tokens": 0,
                    "output_tokens": 500,
                },
            },
            {
                "type": "response_usage",
                "response_id": "resp_terminal",
                "usage": {
                    "input_tokens": 26_053,
                    "cached_input_tokens": 24_318,
                    "cache_write_tokens": 1_356,
                    "output_tokens": 626,
                },
            },
        ],
    )
    original = json.loads(json.dumps(checkpoint))

    resumed = _continuation_for_parent_resume(checkpoint)

    assert resumed.history_estimate == 26_679
    assert resumed.previous_response_id == continuation.previous_response_id
    assert resumed.cumulative_usage == continuation.cumulative_usage
    assert checkpoint == original


@pytest.mark.parametrize(
    ("transcript", "message"),
    [
        (
            [
                {
                    "type": "response_usage",
                    "response_id": "resp_other",
                    "usage": {
                        "input_tokens": 100,
                        "cached_input_tokens": 0,
                        "cache_write_tokens": 0,
                        "output_tokens": 10,
                    },
                }
            ],
            "missing or ambiguous",
        ),
        (
            [
                {
                    "type": "response_usage",
                    "response_id": "resp_terminal",
                    "usage": {
                        "input_tokens": 100,
                        "cached_input_tokens": 0,
                        "cache_write_tokens": 0,
                        "output_tokens": 10,
                    },
                },
                {
                    "type": "response_usage",
                    "response_id": "resp_terminal",
                    "usage": {
                        "input_tokens": 110,
                        "cached_input_tokens": 0,
                        "cache_write_tokens": 0,
                        "output_tokens": 10,
                    },
                },
            ],
            "missing or ambiguous",
        ),
        (
            [
                {
                    "type": "response_usage",
                    "response_id": "resp_terminal",
                    "usage": {
                        "input_tokens": 100,
                        "cached_input_tokens": 0,
                        "cache_write_tokens": 0,
                        "output_tokens": 10,
                    },
                },
                {
                    "type": "response_usage",
                    "response_id": "resp_later",
                    "usage": {
                        "input_tokens": 120,
                        "cached_input_tokens": 0,
                        "cache_write_tokens": 0,
                        "output_tokens": 10,
                    },
                },
            ],
            "does not match latest",
        ),
        (
            [
                {
                    "type": "response_usage",
                    "response_id": "resp_terminal",
                    "usage": {
                        "input_tokens": "100",
                        "cached_input_tokens": 0,
                        "cache_write_tokens": 0,
                        "output_tokens": 10,
                    },
                }
            ],
            "values are invalid",
        ),
    ],
)
def test_parent_resume_fails_closed_on_mismatched_or_tampered_usage(
    transcript: list[dict[str, object]], message: str
) -> None:
    continuation = EditorContinuation(
        previous_response_id="resp_terminal",
        root_response_id="resp_root",
        history_estimate=223_558,
        cumulative_usage=TokenUsage(100, 0, 0, 10),
        cumulative_cost_usd=Decimal("0.1"),
        cumulative_requests=2,
        cumulative_tool_rounds=1,
    )
    checkpoint = _parent_checkpoint_with_terminal_usage(continuation, transcript)

    with pytest.raises(SessionError, match=message):
        _continuation_for_parent_resume(checkpoint)


def test_standalone_checkpoint_evaluator_restores_without_paid_editor_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_id = "a" * 64
    checkpoint_path = tmp_path / "editor_checkpoints" / "pilot-bf16-r1-31415" / "round-0000.json"
    checkpoint = {
        "_record_path": str(checkpoint_path),
        "phase": "pilot",
        "condition": "bf16",
        "replicate": 1,
        "run_id": 31415,
        "session_id": "pilot-bf16-r1-31415",
        "trajectory_id": "bf16-r1-31415",
        "round_target": 0,
        "artifact": {"store_token": "b" * 64},
        "toolbox_state": {"store_token": "b" * 64},
        "evaluation_binding": {"record_path": f"checkpoint_evaluations/{checkpoint_id}.json"},
    }
    plan = SimpleNamespace(
        condition="bf16",
        replicate=1,
        run_id=31415,
        session_id="pilot-bf16-r1-31415",
        trajectory_id="bf16-r1-31415",
        required_measurement_rounds=(0, 10),
    )

    class FakeRun:
        root = tmp_path

        @staticmethod
        def session_plan(phase):
            assert phase == "pilot"
            return [plan]

    restored: list[object] = []
    store = object()
    toolbox = SimpleNamespace(
        store=store,
        probes=SimpleNamespace(backend=object()),
        restore_checkpoint_state=lambda state, **_kwargs: restored.append(("toolbox", state)),
    )
    monkeypatch.setattr(session_module, "_load_checkpoint_record", lambda run, path: checkpoint)
    monkeypatch.setattr(
        session_module,
        "_restore_checkpoint_artifact",
        lambda run, observed_store, artifact: restored.append(
            ("artifact", observed_store, artifact)
        ),
    )
    monkeypatch.setattr(
        checkpoint_evidence,
        "registered_checkpoint_generation_plans",
        lambda run: ("registered-plans",),
    )
    monkeypatch.setattr(
        checkpoint_evidence,
        "generate_checkpoint_bundle",
        lambda *args, **kwargs: "opaque-generations",
    )

    def publish(run, record, generations, *, actor):
        assert generations == "opaque-generations"
        assert actor == "evaluator"
        destination = tmp_path / "checkpoint_evaluations" / f"{checkpoint_id}.json"
        destination.parent.mkdir()
        destination.write_text('{"hidden_score": 1.0}\n', encoding="utf-8")
        return destination

    monkeypatch.setattr(checkpoint_evidence, "publish_checkpoint_evidence", publish)
    result = evaluate_published_checkpoint(
        FakeRun(),  # type: ignore[arg-type]
        EditorFactoryResult(toolbox=toolbox, quantization={}, baseline_metrics={}),
        phase="pilot",
        condition="bf16",
        replicate=1,
        checkpoint_record=checkpoint_path,
    )

    assert result == tmp_path / "checkpoint_evaluations" / f"{checkpoint_id}.json"
    assert [item[0] for item in restored] == ["artifact", "toolbox"]
    assert not hasattr(result, "hidden_score")


def test_standalone_checkpoint_evaluator_releases_on_existing_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_id = "c" * 64
    checkpoint_path = (
        tmp_path / "editor_checkpoints" / "pilot-bf16-r1-31415" / "round-0000.json"
    )
    evidence = tmp_path / "checkpoint_evaluations" / f"{checkpoint_id}.json"
    evidence.parent.mkdir()
    evidence.write_text('{"existing":true}\n', encoding="utf-8")
    checkpoint = {
        "_record_path": str(checkpoint_path),
        "phase": "pilot",
        "condition": "bf16",
        "replicate": 1,
        "run_id": 31415,
        "session_id": "pilot-bf16-r1-31415",
        "trajectory_id": "bf16-r1-31415",
        "round_target": 0,
        "artifact": {"store_token": "b" * 64},
        "toolbox_state": {"store_token": "b" * 64},
        "evaluation_binding": {"record_path": f"checkpoint_evaluations/{checkpoint_id}.json"},
    }
    plan = SimpleNamespace(
        condition="bf16",
        replicate=1,
        run_id=31415,
        session_id="pilot-bf16-r1-31415",
        trajectory_id="bf16-r1-31415",
        required_measurement_rounds=(0, 10),
    )

    class FakeRun:
        root = tmp_path

        @staticmethod
        def session_plan(phase):
            assert phase == "pilot"
            return [plan]

    events: list[str] = []
    toolbox = SimpleNamespace(
        probes=SimpleNamespace(close=lambda: events.append("close")),
    )
    monkeypatch.setattr(session_module, "_load_checkpoint_record", lambda run, path: checkpoint)
    monkeypatch.setattr(
        checkpoint_evidence,
        "validate_checkpoint_evidence",
        lambda run, path, *, actor: events.append(f"validate:{actor}"),
    )

    result = evaluate_published_checkpoint(
        FakeRun(),  # type: ignore[arg-type]
        EditorFactoryResult(
            toolbox=toolbox,
            quantization={},
            baseline_metrics={},
            cleanup=lambda: events.append("cleanup"),
        ),
        phase="pilot",
        condition="bf16",
        replicate=1,
        checkpoint_record=checkpoint_path,
    )

    assert result == evidence
    assert events == ["validate:evaluator", "close", "cleanup"]
    assert evidence.is_file()
