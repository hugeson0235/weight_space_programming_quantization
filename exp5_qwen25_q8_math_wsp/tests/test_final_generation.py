from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from wsp_quant.config import canonical_sha256
from wsp_quant.evaluation import EvaluationStateError, FinalEvaluator, fingerprint_data
from wsp_quant.experiment import StudyRun
from wsp_quant.final_generation import (
    FinalPredictionError,
    final_prediction_manifest_path,
    load_final_predictions,
    run_final_predictions,
)
from wsp_quant.ifeval_official import OfficialIFEvalJudgment
from wsp_quant.inference import (
    ChatMessage,
    GenerationResult,
    GenerationSettings,
    PreparedPrompt,
)

ROOT = Path(__file__).resolve().parents[1]


class _FakeFinalBackend:
    name = "fake-final-backend"

    def __init__(self, *, fail_after: int | None = None) -> None:
        self.fail_after = fail_after
        self.generate_calls = 0
        self.closed = False
        self.artifact_store = None

    @staticmethod
    def render_chat(conversation: tuple[ChatMessage, ...]) -> str:
        return "\n".join(f"{message.role}: {message.content}" for message in conversation)

    def prepare_chat(self, conversation: tuple[ChatMessage, ...]) -> PreparedPrompt:
        rendered = self.render_chat(conversation)
        return PreparedPrompt(rendered, tuple(rendered.encode("utf-8")))

    def tokenize_chat(self, conversation: tuple[ChatMessage, ...]) -> list[int]:
        return list(self.prepare_chat(conversation).token_ids)

    def generate(
        self,
        conversations: list[tuple[ChatMessage, ...]],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        raise AssertionError("final generation must consume the sealed prepared prompt")

    def generate_prepared(
        self,
        prompts: list[PreparedPrompt],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        assert settings.max_new_tokens in {768, 1280}
        if self.fail_after is not None and self.generate_calls >= self.fail_after:
            raise RuntimeError("simulated interruption")
        self.generate_calls += 1
        prompt = prompts[0]
        return [
            GenerationResult(
                text=f"ok-{self.generate_calls}",
                prompt_tokens=len(prompt.token_ids),
                generated_tokens=2,
                latency_seconds=0.25,
                finish_reason="stop",
                peak_memory_bytes=None,
            )
        ]

    def close(self) -> None:
        self.closed = True


class _InvalidTelemetryBackend(_FakeFinalBackend):
    def generate_prepared(
        self,
        prompts: list[PreparedPrompt],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        prompt = prompts[0]
        return [
            GenerationResult(
                text="raw-output",
                prompt_tokens=len(prompt.token_ids),
                generated_tokens=1,
                latency_seconds=0.0,
                finish_reason="stop",
                peak_memory_bytes=None,
            )
        ]


def _runtime_provenance(*, artifact_sha256: str, artifact_size: int) -> dict[str, object]:
    return {
        "backend_name": "fake-final-backend",
        "backend_version": "1",
        "backend_build_sha256": "a" * 64,
        "hardware": {"cuda_available": False, "device": "cpu"},
        "software": {"python": "test"},
        "execution": {
            "condition": "gptq_int4",
            "artifact_sha256": artifact_sha256,
            "artifact_size": artifact_size,
            "auxiliary_manifest_sha256": None,
            "backend_execution": {
                "versioned_backend_protocol": "wsp.sha256-path-backend/v1",
                "canonical_loader_protocol": "wsp.canonical-artifact-loader/v1",
                "loader_name": "canonical-safetensors",
                "loader_config": {"dtype": "auto", "device_map": "auto"},
                "loaded_snapshot_sha256": artifact_sha256,
                "loaded_snapshot_size": artifact_size,
                "effective_backend": {
                    "backend_class": "test._FakeFinalBackend",
                    "peak_memory_method": None,
                    "peak_memory_unavailable_reason": "test backend has no memory counter",
                },
            },
        },
    }


@pytest.fixture
def synthetic_final_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    run = StudyRun.create(
        tmp_path / "run",
        experiment_config=ROOT / "configs" / "experiment.yaml",
        model_config=ROOT / "configs" / "models.yaml",
    )
    artifact = run.root / "patches" / "gptq-int4-untouched.safetensors"
    artifact.parent.mkdir()
    artifact.write_bytes(b"frozen-artifact")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    state = dict(run.state)
    state["stage"] = "patches_frozen"
    state["frozen_patches"] = [
        {
            "format_id": "gptq_int4",
            "arm": "quant_untouched",
            "artifact_sha256": digest,
            "artifact_path": artifact.relative_to(run.root).as_posix(),
        }
    ]
    (run.root / run.STATE_FILE).write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    rows = [
        {"item_id": "i1", "prompt": "Follow instruction one."},
        {"item_id": "i2", "prompt": "Follow instruction two."},
    ]
    dataset_fingerprint = fingerprint_data(rows)
    monkeypatch.setattr(StudyRun, "assert_preregistration_integrity", lambda self: None)
    monkeypatch.setattr(StudyRun, "verify_event_chain", lambda self: None)
    monkeypatch.setattr(
        StudyRun,
        "final_dataset_records",
        lambda self, task: (rows, dataset_fingerprint),
    )

    def install_backend(backend: _FakeFinalBackend) -> None:
        backend.artifact_store = SimpleNamespace(
            current_path=artifact,
            current_version_token=digest,
        )

        def loader(run_arg, binding):
            assert run_arg is run
            assert binding.path == artifact
            assert binding.sha256 == digest
            return (
                backend,
                _runtime_provenance(
                    artifact_sha256=digest,
                    artifact_size=artifact.stat().st_size,
                ),
                None,
            )

        monkeypatch.setattr(
            "wsp_quant.final_generation._canonical_backend_loader",
            loader,
        )

        def verify_test_binding(candidate, binding):
            assert candidate is backend
            assert candidate.artifact_store.current_path == binding.path
            assert candidate.artifact_store.current_version_token == binding.sha256

        monkeypatch.setattr(
            "wsp_quant.final_generation._verify_canonical_backend_binding",
            verify_test_binding,
        )

    return run, artifact, digest, rows, install_backend


def test_final_prediction_journal_resumes_and_seals_owner_only(
    synthetic_final_run,
) -> None:
    run, _artifact, _digest, rows, install_backend = synthetic_final_run
    first_backend = _FakeFinalBackend(fail_after=1)
    install_backend(first_backend)

    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_final_predictions(
            run,
            format_id="gptq_int4",
            arm="quant_untouched",
            task="ifeval",
        )
    progress = run.root / "final_predictions/gptq_int4/quant_untouched/ifeval"
    assert len(list((progress / "items").glob("*.json"))) == 1
    assert first_backend.closed is True
    # Simulate a process kill after mkstemp but before the atomic hard-link
    # publication/cleanup boundary.  Unpublished scratch must not prevent an
    # exact-prefix resume.
    orphan = progress / "items/.000001.json.deadbeef"
    orphan.write_text('{"partial":', encoding="utf-8")
    orphan.chmod(0o600)

    resumed_backend = _FakeFinalBackend()
    install_backend(resumed_backend)

    manifest_path = run_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )
    assert resumed_backend.generate_calls == 1
    sealed = load_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )
    assert manifest_path == sealed.manifest_path
    assert [row["item_id"] for row in sealed.predictions] == [row["item_id"] for row in rows]
    assert sealed.predictions[0]["output"] == "ok-1"
    assert sealed.predictions[1]["output"] == "ok-1"
    assert sealed.provenance.prediction_artifact_sha256 == sealed.manifest_sha256
    assert sealed.provenance.prediction_artifact_path == (
        "final_predictions/gptq_int4/quant_untouched/ifeval/manifest.json"
    )
    assert sealed.provenance.measurement_scope == "quality_and_performance"
    for path in [manifest_path, progress / "header.json", *(progress / "items").glob("*.json")]:
        assert path.stat().st_mode & 0o077 == 0
        assert path.stat().st_mode & 0o222 == 0
    for directory in [
        run.root / "final_predictions",
        run.root / "final_predictions/gptq_int4",
        run.root / "final_predictions/gptq_int4/quant_untouched",
        progress,
        progress / "items",
    ]:
        assert directory.stat().st_mode & 0o077 == 0


def test_final_prediction_loader_rejects_mutation_and_open_permissions(
    synthetic_final_run,
) -> None:
    run, _artifact, _digest, _rows, install_backend = synthetic_final_run
    backend = _FakeFinalBackend()
    install_backend(backend)
    run_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )
    first = run.root / "final_predictions/gptq_int4/quant_untouched/ifeval/items/000000.json"
    first.chmod(0o644)
    with pytest.raises(FinalPredictionError, match="owner-only"):
        load_final_predictions(
            run,
            format_id="gptq_int4",
            arm="quant_untouched",
            task="ifeval",
        )
    first.chmod(0o600)
    record = json.loads(first.read_text(encoding="utf-8"))
    record["prediction"]["output"] = "tampered"
    first.write_text(json.dumps(record), encoding="utf-8")
    first.chmod(0o600)
    with pytest.raises(FinalPredictionError, match="record hash mismatch"):
        load_final_predictions(
            run,
            format_id="gptq_int4",
            arm="quant_untouched",
            task="ifeval",
        )


def test_final_prediction_loader_recomputes_prompt_aggregates(
    synthetic_final_run,
) -> None:
    run, _artifact, _digest, _rows, install_backend = synthetic_final_run
    install_backend(_FakeFinalBackend())
    manifest_path = run_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )
    header_path = manifest_path.parent / "header.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["prompts"][0]["token_sha256"] = "b" * 64
    header_path.chmod(0o600)
    header_path.write_text(json.dumps(header), encoding="utf-8")
    header_path.chmod(0o600)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["header_sha256"] = canonical_sha256(header)
    manifest_body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = canonical_sha256(manifest_body)
    manifest_path.chmod(0o600)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manifest_path.chmod(0o600)

    with pytest.raises(FinalPredictionError, match="prompt/tokenizer aggregate"):
        load_final_predictions(
            run,
            format_id="gptq_int4",
            arm="quant_untouched",
            task="ifeval",
        )


def test_final_prediction_loader_pins_canonical_producer(
    synthetic_final_run,
) -> None:
    run, _artifact, _digest, _rows, install_backend = synthetic_final_run
    install_backend(_FakeFinalBackend())
    manifest_path = run_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["producer"] = "caller.fabricated"
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = canonical_sha256(body)
    manifest_path.chmod(0o600)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    manifest_path.chmod(0o600)

    with pytest.raises(FinalPredictionError, match="identity mismatch"):
        load_final_predictions(
            run,
            format_id="gptq_int4",
            arm="quant_untouched",
            task="ifeval",
        )


def test_final_prediction_runner_rejects_changed_frozen_artifact(
    synthetic_final_run,
) -> None:
    run, artifact, _digest, _rows, install_backend = synthetic_final_run
    install_backend(_FakeFinalBackend())
    artifact.write_bytes(b"changed")
    with pytest.raises(FinalPredictionError, match="hash mismatch"):
        run_final_predictions(
            run,
            format_id="gptq_int4",
            arm="quant_untouched",
            task="ifeval",
        )


def test_final_prediction_paths_reject_dot_components_and_symlink_traversal(
    synthetic_final_run,
) -> None:
    run, artifact, _digest, _rows, install_backend = synthetic_final_run
    with pytest.raises(FinalPredictionError, match="unsafe"):
        final_prediction_manifest_path(
            run,
            format_id="..",
            arm="quant_untouched",
            task="ifeval",
        )

    linked = run.root / "linked-patches"
    linked.symlink_to(artifact.parent, target_is_directory=True)
    state = dict(run.state)
    state["frozen_patches"] = [
        {
            **state["frozen_patches"][0],
            "artifact_path": f"linked-patches/{artifact.name}",
        }
    ]
    (run.root / run.STATE_FILE).write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    install_backend(_FakeFinalBackend())
    with pytest.raises(FinalPredictionError, match="traverse a symlink"):
        run_final_predictions(
            run,
            format_id="gptq_int4",
            arm="quant_untouched",
            task="ifeval",
        )


def test_final_prediction_runner_fails_closed_on_invalid_telemetry(
    synthetic_final_run,
) -> None:
    run, _artifact, _digest, _rows, install_backend = synthetic_final_run
    backend = _InvalidTelemetryBackend()
    install_backend(backend)

    with pytest.raises(FinalPredictionError, match="invalid generation telemetry"):
        run_final_predictions(
            run,
            format_id="gptq_int4",
            arm="quant_untouched",
            task="ifeval",
        )

    progress = run.root / "final_predictions/gptq_int4/quant_untouched/ifeval"
    assert list((progress / "items").glob("*.json")) == []
    assert not (progress / "manifest.json").exists()
    assert backend.closed is True


def test_gsm8k_journal_binds_registered_eight_shot_protocol(
    synthetic_final_run,
) -> None:
    run, _artifact, _digest, _rows, install_backend = synthetic_final_run
    install_backend(_FakeFinalBackend())
    run_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="gsm8k",
    )
    sealed = load_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="gsm8k",
    )

    assert sealed.provenance.generation_provenance["prompt_protocol_id"] == (
        "lm-eval==0.4.9:gsm8k_cot:8shot"
    )
    assert len(sealed.predictions) == 2


def test_performance_scoring_requires_and_reopens_sealed_prediction_artifact(
    synthetic_final_run,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, _artifact, _digest, _rows, install_backend = synthetic_final_run
    install_backend(_FakeFinalBackend())
    run_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )
    sealed = load_final_predictions(
        run,
        format_id="gptq_int4",
        arm="quant_untouched",
        task="ifeval",
    )

    def fake_official(_records, outputs):
        return {
            item_id: OfficialIFEvalJudgment(
                item_id=item_id,
                prompt_strict=str(output["output"]).startswith("ok"),
                prompt_loose=True,
                instruction_strict=(True,),
                instruction_loose=(True,),
            )
            for item_id, output in outputs.items()
        }

    monkeypatch.setattr(
        "wsp_quant.ifeval_official.evaluate_official_ifeval",
        fake_official,
    )
    monkeypatch.setattr(
        FinalEvaluator,
        "_verify_run_event_binding",
        staticmethod(lambda _: None),
    )
    evaluator = FinalEvaluator(run)
    lock = evaluator.lock_registered_dataset("ifeval")

    with pytest.raises(EvaluationStateError, match="sealed final-prediction artifact"):
        evaluator.score_ifeval(
            lock.name,
            sealed.predictions,
            provenance=sealed.provenance,
        )
    assert evaluator.consumed_scores == ()

    result = evaluator.score_ifeval_artifact(
        lock.name,
        format_id="gptq_int4",
        arm="quant_untouched",
    )
    assert result.measurement_scope == "quality_and_performance"
    assert result.metrics["prompt_strict"] == 1.0
    assert result.generation_telemetry == {
        "n_outputs": 2,
        "prompt_tokens_total": sum(int(row["prompt_tokens"]) for row in sealed.predictions),
        "generated_tokens_total": 4,
        "generated_tokens_mean": 2,
        "latency_seconds_total": 0.5,
        "latency_seconds_mean": 0.25,
        "latency_seconds_median": 0.25,
        "latency_seconds_p95_nearest_rank": 0.25,
        "generated_tokens_per_second": 8.0,
        "finish_reason_counts": {"stop": 2},
        "peak_memory_bytes_max": None,
        "peak_memory_observed_outputs": 0,
        "peak_memory_unavailable_outputs": 2,
    }
    measurement = evaluator.final_generation_measurements()
    assert measurement["performance_record_count"] == 1
    assert measurement["quality_only_record_count"] == 0
    measurement_row = measurement["records"][0]
    assert measurement_row["speed_claim_eligible"] is True
    assert measurement_row["memory_claim_eligible"] is False
    assert measurement_row["prediction_artifact_path"] == (
        "final_predictions/gptq_int4/quant_untouched/ifeval/manifest.json"
    )
    assert measurement_row["prediction_artifact_sha256"] == sealed.manifest_sha256
    assert measurement_row["runtime_provenance"]["backend_build_sha256"] == "a" * 64
    consumed = evaluator.consumed_scores
    assert len(consumed) == 1
    assert consumed[0]["provenance"]["prediction_artifact_sha256"] == (sealed.manifest_sha256)
