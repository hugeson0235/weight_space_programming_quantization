import pytest
import torch

from wsp_quant.inference import ChatMessage, GenerationResult, PreparedPrompt
from wsp_quant.math_v2_data import (
    PREREGISTERED_SAMPLING,
    MathRecord,
    MathSamplingConfig,
    build_math_data_v2,
    unlock_formal_data_tree_for_evaluator,
)
from wsp_quant.math_v2_evaluation import (
    FormalEvaluationPermit,
    FormalPredictionJournal,
)
from wsp_quant.math_v2_generation import (
    LlamaCppMathGenerator,
    MathGenerationError,
    MathPracticeProbeRunner,
    _IndependentRowSampler,
    build_native_math_practice_probe,
    run_formal_generation,
)


class _FakeGenerator:
    name = "fixture-sampled-generator"
    default_batch_size = 4

    def __init__(self):
        self.calls = []
        self.closed = False

    def generate_sampled(self, conversations, seeds, *, settings, batch_size=None):
        self.calls.append((conversations, tuple(seeds), settings, batch_size))
        results = []
        for conversation in conversations:
            prompt = conversation[0].content
            answer = "3" if "algebra" in prompt.lower() else "2"
            results.append(
                GenerationResult(
                    text=f"Reasoning. \\boxed{{{answer}}}",
                    prompt_tokens=12,
                    generated_tokens=5,
                    latency_seconds=0.01,
                    finish_reason="stop",
                )
            )
        return results

    def runtime_execution_metadata(self):
        return {
            "backend": "fixture",
            "library_versions": {"fixture": "1.0"},
            "tokenizer_sha256": "a" * 64,
            "chat_template_sha256": "b" * 64,
            "rendered_sentinel_prompt_sha256": "c" * 64,
        }

    def close(self):
        self.closed = True


@pytest.fixture()
def practice_root(tmp_path):
    root = tmp_path / "data"
    build_math_data_v2(
        root,
        gsm8k_train_rows=[
            {"question": f"Train arithmetic problem {index}.", "answer": "#### 2"}
            for index in range(257)
        ],
        gsm8k_test_rows=[{"question": "Evaluation arithmetic.", "answer": "#### 2"}],
        math_train_rows_raw=[
            {"problem": "Train algebra problem.", "solution": "\\boxed{3}"}
        ],
        math500_test_rows=[
            {
                "problem": "Evaluation algebra.",
                "solution": "\\boxed{3}",
                "answer": "3",
                "unique_id": "fixture",
                "level": 1,
                "subject": "Algebra",
            }
        ],
        fixed_gsm8k_demos=[],
        require_pinned_counts=False,
    )
    try:
        yield root
    finally:
        unlock_formal_data_tree_for_evaluator(root)


def test_independent_row_sampler_preserves_seed_stream_across_batching():
    scores = torch.linspace(-2, 2, 30).repeat(2, 1)
    batched = _IndependentRowSampler(
        torch,
        seeds=[123, 456],
        input_width=1,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
    )
    single = _IndependentRowSampler(
        torch,
        seeds=[123],
        input_width=1,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.5,
    )
    batch_ids = torch.tensor([[0], [0]])
    single_ids = torch.tensor([[0]])
    for _ in range(6):
        batch_choice = batched(batch_ids, scores).argmax(dim=1)
        single_choice = single(single_ids, scores[:1]).argmax(dim=1)
        assert int(batch_choice[0]) == int(single_choice[0])
        batch_ids = torch.cat((batch_ids, batch_choice[:, None]), dim=1)
        single_ids = torch.cat((single_ids, single_choice[:, None]), dim=1)


def test_practice_runner_is_train_only_strict_and_pairs_seeds(practice_root, tmp_path):
    from wsp_quant.math_v2_data import MathPracticePool

    original = _FakeGenerator()
    current = _FakeGenerator()
    runner = MathPracticeProbeRunner(
        MathPracticePool(practice_root),
        {"original": original, "current": current},
        run_identity="fixture-run",
        run_seed=20261129,
        output_dir=tmp_path / "probes",
    )
    catalog = runner.editor_catalog(0, 2, task="gsm8k")
    result = runner.run_selected(
        [row["item_id"] for row in catalog],
        model="both",
        n=1,
        max_new_tokens=2048,
    )
    assert result["answered_problem_count"] == 2
    assert result["answered_generation_count"] == 4
    assert set(result["summary"]) == {"original", "current"}
    original_seeds = original.calls[0][1]
    current_seeds = current.calls[0][1]
    assert original_seeds == current_seeds
    assert original.calls[0][2] == PREREGISTERED_SAMPLING
    assert all(row["pool"] == "gsm8k_train" for row in result["per_example"])
    with pytest.raises(ValueError, match="exactly one"):
        runner.run_selected(
            [catalog[0]["item_id"]], model="current", n=2, max_new_tokens=2048
        )
    with pytest.raises(ValueError, match="exactly 2048"):
        runner.run_selected(
            [catalog[0]["item_id"]], model="current", n=1, max_new_tokens=1024
        )
    too_many = runner.editor_catalog(0, 257, task="gsm8k")
    with pytest.raises(ValueError, match="514 model answers"):
        runner.run_selected(
            [row["item_id"] for row in too_many],
            model="both",
            n=1,
            max_new_tokens=2048,
        )


def _permit():
    return FormalEvaluationPermit(
        run_identity="fixture-run",
        condition="gguf_q8_0",
        round=0,
        task="gsm8k",
        artifact_sha256="a" * 64,
        gate_state_sha256="b" * 64,
        data_manifest_sha256="c" * 64,
        nonce="fixture-nonce",
        permit_sha256="d" * 64,
    )


def test_formal_generation_batches_journals_and_resumes_without_regeneration(tmp_path):
    record = MathRecord(
        item_id="fixture-formal-item",
        task="gsm8k",
        split="formal",
        problem="Evaluation arithmetic.",
        answer="2",
        solution="#### 2",
    )
    journal = FormalPredictionJournal(
        tmp_path / "formal.jsonl",
        permit=_permit(),
        records=[record],
        run_seed=20261129,
    )
    first_generator = _FakeGenerator()
    result = run_formal_generation(first_generator, journal, [record])
    assert result["success"] is True
    assert result["appended"] == 2
    assert len(first_generator.calls) == 1
    assert first_generator.calls[0][3] == 4
    assert journal.generation_provenance_path.is_file()
    journal.seal()

    resumed = FormalPredictionJournal(
        journal.path,
        permit=_permit(),
        records=[record],
        run_seed=20261129,
    )
    second_generator = _FakeGenerator()
    resumed_result = run_formal_generation(second_generator, resumed, [record])
    assert resumed_result["resumed_existing"] == 2
    assert resumed_result["appended"] == 0
    assert second_generator.calls == []


class _FakeLlama:
    def __init__(self):
        self.kwargs = []

    def create_completion(self, **kwargs):
        self.kwargs.append(kwargs)
        return {
            "choices": [{"text": "\\boxed{2}", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        }


class _FakeLlamaBackend:
    name = "fixture-llama"
    _closed = False

    def __init__(self):
        self.llama = _FakeLlama()

    def prepare_chat(self, conversation):
        assert isinstance(conversation[0], ChatMessage)
        return PreparedPrompt("rendered", (1, 2))

    def close(self):
        self._closed = True


def test_llama_cpp_sample_path_forwards_exact_preregistered_parameters():
    backend = _FakeLlamaBackend()
    generator = LlamaCppMathGenerator(backend)  # type: ignore[arg-type]
    result = generator.generate_sampled(
        [(ChatMessage("user", "fixture"),)],
        [123456],
        settings=PREREGISTERED_SAMPLING,
    )
    assert result[0].text == "\\boxed{2}"
    kwargs = backend.llama.kwargs[0]
    assert kwargs["temperature"] == 0.6
    assert kwargs["top_p"] == 0.95
    assert kwargs["top_k"] == 20
    assert kwargs["presence_penalty"] == 0.0
    assert kwargs["min_p"] == 0.0
    assert kwargs["typical_p"] == 1.0
    assert kwargs["frequency_penalty"] == 0.0
    assert kwargs["repeat_penalty"] == 1.0
    assert kwargs["tfs_z"] == 1.0
    assert kwargs["mirostat_mode"] == 0
    assert kwargs["max_tokens"] == 2048
    assert kwargs["seed"] == 123456


def test_sampling_contract_rejects_non_preregistered_sample_counts():
    with pytest.raises(ValueError, match="exactly two"):
        MathSamplingConfig(gsm8k_samples_per_problem=1)


def test_native_practice_builder_rejects_removed_conditions_before_run_access(tmp_path):
    with pytest.raises(MathGenerationError, match="supports only GGUF Q8_0"):
        build_native_math_practice_probe(
            None,
            "gptq_int4",
            None,
            tmp_path,
            "fixture-run",
        )
