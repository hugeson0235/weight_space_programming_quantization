"""Sampled math generation for Transformers and llama.cpp backends.

Historical :class:`~wsp_quant.inference.GenerationSettings` deliberately
rejects sampling.  This module leaves that contract unchanged and adds the
preregistered Experiment-8-style sampler as a separate v2 path.  Transformers
uses a per-sequence RNG inside a logits processor, so batching does not collapse
the item/sample seeds into one global RNG stream.  llama.cpp is invoked one
sample at a time because its Python API exposes only one seed per completion;
the durable journal makes that path crash-resumable.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any, Protocol

from .config import canonical_json, file_sha256
from .inference import (
    ChatMessage,
    GenerationResult,
    LlamaCppBackend,
    TransformersBackend,
)
from .math_v2_data import (
    PREREGISTERED_SAMPLING,
    MathPracticePool,
    MathRecord,
    MathSamplingConfig,
    deterministic_sample_seed,
    optional_distribution_record_provenance,
    render_original_math_prompt,
)
from .math_v2_evaluation import (
    FormalPredictionJournal,
    FormalSample,
    math_output_telemetry,
    score_math_output,
)


class MathGenerationError(RuntimeError):
    """Raised when sampled generation violates the preregistered protocol."""


class SampledMathGenerator(Protocol):
    name: str

    def generate_sampled(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        seeds: Sequence[int],
        *,
        settings: MathSamplingConfig = PREREGISTERED_SAMPLING,
        batch_size: int | None = None,
    ) -> list[GenerationResult]: ...

    def runtime_execution_metadata(self) -> Mapping[str, object]: ...

    def close(self) -> None: ...


_SENTINEL_PROBLEM = "Compute 1 + 1."


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _runtime_distributions(names: Sequence[str]) -> Mapping[str, object]:
    return {name: optional_distribution_record_provenance(name) for name in names}


def backend_prompt_provenance(backend: Any) -> Mapping[str, object]:
    """Hash the effective tokenizer, chat template, and one synthetic sentinel.

    This is evaluated only after a canonical backend is loaded.  No dataset
    prompt is used, and no held-out content enters the provenance record.
    """

    conversation = (
        ChatMessage(role="user", content=render_original_math_prompt(_SENTINEL_PROBLEM)),
    )
    prepared = backend.prepare_chat(conversation)
    rendered = prepared.rendered
    token_ids = tuple(int(value) for value in prepared.token_ids)
    if isinstance(backend, TransformersBackend):
        tokenizer = backend.tokenizer
        raw_template = getattr(tokenizer, "chat_template", None)
        if not isinstance(raw_template, str) or not raw_template:
            raise MathGenerationError("Transformers tokenizer has no effective chat template")
        vocabulary = sorted((str(token), int(index)) for token, index in tokenizer.get_vocab().items())
        tokenizer_body = {
            "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
            "vocabulary_sha256": hashlib.sha256(
                canonical_json(vocabulary).encode("utf-8")
            ).hexdigest(),
            "vocabulary_size": len(vocabulary),
            "special_tokens_map": {
                str(key): str(value)
                for key, value in sorted(tokenizer.special_tokens_map.items())
            },
            "chat_template_sha256": _sha256_text(raw_template),
        }
        tokenizer_method = "full_transformers_vocabulary_plus_specials_and_template"
    elif isinstance(backend, LlamaCppBackend):
        raw_template = backend.llama.metadata.get("tokenizer.chat_template")
        if not isinstance(raw_template, str) or not raw_template:
            raise MathGenerationError("GGUF metadata has no effective chat template")
        tokenizer_metadata = {
            str(key): value if isinstance(value, (str, int, float, bool, type(None))) else str(value)
            for key, value in sorted(backend.llama.metadata.items())
            if str(key).startswith("tokenizer.")
        }
        tokenizer_body = {
            "gguf_artifact_sha256": file_sha256(backend.model_path),
            "tokenizer_metadata_sha256": hashlib.sha256(
                canonical_json(tokenizer_metadata).encode("utf-8")
            ).hexdigest(),
            "chat_template_sha256": _sha256_text(raw_template),
        }
        tokenizer_method = "gguf_artifact_plus_tokenizer_metadata_and_template"
    else:
        raise MathGenerationError(
            f"unsupported effective backend for prompt provenance: {type(backend).__name__}"
        )
    tokenizer_sha256 = hashlib.sha256(
        canonical_json(tokenizer_body).encode("utf-8")
    ).hexdigest()
    return {
        "tokenizer_sha256": tokenizer_sha256,
        "tokenizer_fingerprint_method": tokenizer_method,
        "tokenizer_components": tokenizer_body,
        "chat_template_sha256": _sha256_text(raw_template),
        "sentinel_problem_sha256": _sha256_text(_SENTINEL_PROBLEM),
        "sentinel_user_prompt_sha256": _sha256_text(conversation[0].content),
        "rendered_sentinel_prompt_sha256": _sha256_text(rendered),
        "rendered_sentinel_token_ids_sha256": hashlib.sha256(
            canonical_json(token_ids).encode("utf-8")
        ).hexdigest(),
        "rendered_sentinel_token_count": len(token_ids),
    }


class _IndependentRowSampler:
    """HF logits processor implementing independent seeded sampling per row.

    The processor applies generated-token presence penalty, temperature, top-k,
    and nucleus filtering itself, samples once with one ``torch.Generator`` per
    row, and returns one-hot logits.  ``model.generate(do_sample=False)`` then
    selects that exact token.  This avoids Transformers 4.51's single global
    multinomial RNG while retaining KV caching, EOS handling, and batched model
    forwards.
    """

    def __init__(
        self,
        torch_module: Any,
        *,
        seeds: Sequence[int],
        input_width: int,
        temperature: float,
        top_p: float,
        top_k: int,
        presence_penalty: float,
    ) -> None:
        self.torch = torch_module
        self.seeds = tuple(int(seed) for seed in seeds)
        self.input_width = input_width
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self._generators: list[Any] | None = None
        self._device: Any = None

    def _ensure_generators(self, device: Any) -> None:
        if self._generators is not None:
            if device != self._device:
                raise MathGenerationError("sampling logits moved device during generation")
            return
        self._device = device
        self._generators = []
        for seed in self.seeds:
            generator = self.torch.Generator(device=device)
            generator.manual_seed(seed)
            self._generators.append(generator)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        torch = self.torch
        if scores.shape[0] != len(self.seeds):
            raise MathGenerationError("sampled generation batch width changed")
        self._ensure_generators(scores.device)
        adjusted = scores.clone()
        generated = input_ids[:, self.input_width :]
        if self.presence_penalty:
            for row_index in range(adjusted.shape[0]):
                if generated.shape[1]:
                    observed = torch.unique(generated[row_index])
                    adjusted[row_index, observed] -= self.presence_penalty
        adjusted = adjusted / self.temperature

        # Top-k is applied before top-p, matching Transformers/vLLM ordering.
        if self.top_k < adjusted.shape[-1]:
            threshold = torch.topk(adjusted, self.top_k, dim=-1).values[:, -1, None]
            adjusted = adjusted.masked_fill(adjusted < threshold, -torch.inf)
        if self.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(adjusted, descending=True, dim=-1)
            sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
            cumulative = torch.cumsum(sorted_probabilities, dim=-1)
            remove = cumulative > self.top_p
            # Shift right so the first token crossing p remains eligible.
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, -torch.inf)
            adjusted = torch.full_like(adjusted, -torch.inf)
            adjusted.scatter_(1, sorted_indices, sorted_logits)

        chosen: list[Any] = []
        assert self._generators is not None
        for row_index, generator in enumerate(self._generators):
            probabilities = torch.softmax(adjusted[row_index].float(), dim=-1)
            if not bool(torch.isfinite(probabilities).all()) or float(probabilities.sum()) <= 0:
                raise MathGenerationError("invalid probability vector after math sampling filters")
            chosen.append(torch.multinomial(probabilities, 1, generator=generator))
        token_ids = torch.stack(chosen).reshape(-1)
        forced = torch.full_like(scores, -torch.inf)
        forced.scatter_(1, token_ids[:, None], 0.0)
        return forced


class TransformersMathGenerator:
    """Batched sampled generator over an already-loaded Transformers backend."""

    def __init__(
        self,
        backend: TransformersBackend,
        *,
        default_batch_size: int = 8,
        owns_backend: bool = False,
    ) -> None:
        if isinstance(default_batch_size, bool) or default_batch_size <= 0:
            raise ValueError("default_batch_size must be positive")
        self.backend = backend
        self.default_batch_size = int(default_batch_size)
        self.owns_backend = owns_backend
        self.name = f"math-v2:{backend.name}"

    def generate_sampled(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        seeds: Sequence[int],
        *,
        settings: MathSamplingConfig = PREREGISTERED_SAMPLING,
        batch_size: int | None = None,
    ) -> list[GenerationResult]:
        if len(conversations) != len(seeds):
            raise ValueError("one deterministic seed is required per conversation")
        if not conversations:
            return []
        size = self.default_batch_size if batch_size is None else batch_size
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError("batch_size must be a positive integer")
        results: list[GenerationResult] = []
        for offset in range(0, len(conversations), size):
            results.extend(
                self._generate_batch(
                    conversations[offset : offset + size],
                    seeds[offset : offset + size],
                    settings=settings,
                )
            )
        return results

    def _generate_batch(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        seeds: Sequence[int],
        *,
        settings: MathSamplingConfig,
    ) -> list[GenerationResult]:
        backend = self.backend
        backend._assert_open()
        torch = backend._torch
        rendered = [backend.render_chat(conversation) for conversation in conversations]
        tokenizer = backend.tokenizer
        old_padding_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            encoded = tokenizer(rendered, return_tensors="pt", padding=True)
        finally:
            tokenizer.padding_side = old_padding_side
        input_device = backend.model.get_input_embeddings().weight.device
        encoded = {key: value.to(input_device) for key, value in encoded.items()}
        input_width = int(encoded["input_ids"].shape[-1])
        prompt_lengths = [int(value) for value in encoded["attention_mask"].sum(dim=1).tolist()]
        sampler = _IndependentRowSampler(
            torch,
            seeds=seeds,
            input_width=input_width,
            temperature=settings.temperature,
            top_p=settings.top_p,
            top_k=settings.top_k,
            presence_penalty=settings.presence_penalty,
        )
        try:
            from transformers import LogitsProcessorList
        except ImportError as exc:  # pragma: no cover - backend already requires it.
            raise MathGenerationError("Transformers logits processors are unavailable") from exc

        devices = backend._cuda_device_indices()
        for device in devices:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = backend.model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=settings.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
                logits_processor=LogitsProcessorList([sampler]),
            )
        for device in devices:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak_total = (
            sum(int(torch.cuda.max_memory_allocated(device)) for device in devices)
            if devices
            else None
        )
        eos_id = tokenizer.eos_token_id
        per_result_latency = elapsed / len(conversations)
        results: list[GenerationResult] = []
        for row_index in range(len(conversations)):
            raw_new = output[row_index, input_width:].tolist()
            finish_reason = "length"
            actual_ids = raw_new
            if eos_id is not None and eos_id in raw_new:
                eos_position = raw_new.index(eos_id)
                actual_ids = raw_new[: eos_position + 1]
                finish_reason = "stop"
            elif len(raw_new) < settings.max_new_tokens:
                finish_reason = "stop"
            text = tokenizer.decode(actual_ids, skip_special_tokens=True)
            results.append(
                GenerationResult(
                    text=text,
                    prompt_tokens=prompt_lengths[row_index],
                    generated_tokens=len(actual_ids),
                    latency_seconds=per_result_latency,
                    finish_reason=finish_reason,
                    peak_memory_bytes=(
                        None if peak_total is None else peak_total // len(conversations)
                    ),
                )
            )
        return results

    def runtime_execution_metadata(self) -> Mapping[str, object]:
        return {
            **self.backend.runtime_execution_metadata(),
            "math_sampler": "independent_row_rng_logits_processor_v1",
            "default_batch_size": self.default_batch_size,
            "sampling": PREREGISTERED_SAMPLING.to_dict(),
            "prompt_tokenizer_provenance": backend_prompt_provenance(self.backend),
            "runtime_distributions": _runtime_distributions(
                (
                    "torch",
                    "transformers",
                    "accelerate",
                    "safetensors",
                    "autoawq",
                    "auto-gptq",
                    "optimum",
                )
            ),
        }

    def close(self) -> None:
        if self.owns_backend:
            self.backend.close()


class _LlamaGeneratedPresencePenalty:
    def __init__(self, *, prompt_tokens: int, penalty: float) -> None:
        self.prompt_tokens = prompt_tokens
        self.penalty = penalty

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        # llama.cpp supplies NumPy arrays.  Penalize only generated tokens, as
        # vLLM's output-token presence penalty does in the original setup.
        generated = input_ids[self.prompt_tokens :]
        if self.penalty and len(generated):
            scores[list(set(int(token) for token in generated))] -= self.penalty
        return scores


# llama-cpp-python 0.3.38 defaults ``min_p`` to 0.05, which is not part of
# the public Experiment-8 sampler.  Pin every additional llama.cpp sampling
# control to its neutral value instead of inheriting backend-version defaults.
LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS: Mapping[str, object] = {
    "min_p": 0.0,
    "typical_p": 1.0,
    "frequency_penalty": 0.0,
    "repeat_penalty": 1.0,
    "tfs_z": 1.0,
    "mirostat_mode": 0,
}


class LlamaCppMathGenerator:
    """Seeded sampled generator over an already-loaded native GGUF backend."""

    def __init__(self, backend: LlamaCppBackend, *, owns_backend: bool = False) -> None:
        self.backend = backend
        self.owns_backend = owns_backend
        self.name = f"math-v2:{backend.name}"

    def generate_sampled(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        seeds: Sequence[int],
        *,
        settings: MathSamplingConfig = PREREGISTERED_SAMPLING,
        batch_size: int | None = None,
    ) -> list[GenerationResult]:
        if len(conversations) != len(seeds):
            raise ValueError("one deterministic seed is required per conversation")
        if batch_size not in {None, 1}:
            raise ValueError("llama.cpp exposes one seeded completion per invocation")
        if self.backend._closed:
            raise RuntimeError("llama.cpp backend is closed")
        results: list[GenerationResult] = []
        try:
            from llama_cpp import LogitsProcessorList
        except ImportError as exc:  # pragma: no cover - backend already requires it.
            raise MathGenerationError("llama.cpp logits processors are unavailable") from exc
        for conversation, seed in zip(conversations, seeds, strict=True):
            prompt = self.backend.prepare_chat(conversation)
            processor = _LlamaGeneratedPresencePenalty(
                prompt_tokens=len(prompt.token_ids), penalty=settings.presence_penalty
            )
            started = time.perf_counter()
            response = self.backend.llama.create_completion(
                prompt=list(prompt.token_ids),
                max_tokens=settings.max_new_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
                top_k=settings.top_k,
                presence_penalty=0.0,
                **LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS,
                seed=int(seed),
                logits_processor=LogitsProcessorList([processor]),
            )
            elapsed = time.perf_counter() - started
            choice = response["choices"][0]
            usage = response.get("usage", {})
            results.append(
                GenerationResult(
                    text=str(choice.get("text", "") or ""),
                    prompt_tokens=int(usage.get("prompt_tokens", len(prompt.token_ids))),
                    generated_tokens=int(usage.get("completion_tokens", 0)),
                    latency_seconds=elapsed,
                    finish_reason=str(choice.get("finish_reason", "unknown")),
                    peak_memory_bytes=None,
                )
            )
        return results

    def runtime_execution_metadata(self) -> Mapping[str, object]:
        return {
            **self.backend.runtime_execution_metadata(),
            "math_sampler": "llama_cpp_seeded_completion_generated_presence_v1",
            "batch_size": 1,
            "sampling": PREREGISTERED_SAMPLING.to_dict(),
            "llama_cpp_neutral_sampler_controls": dict(
                LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS
            ),
            "prompt_tokenizer_provenance": backend_prompt_provenance(self.backend),
            "runtime_distributions": _runtime_distributions(
                ("llama-cpp-python", "numpy", "Jinja2")
            ),
        }

    def close(self) -> None:
        if self.owns_backend:
            self.backend.close()


class VersionAwareMathGenerator:
    """Sample through the exact native store version loaded for each call.

    The version-aware wrapper holds its lock across sampling and its post-call
    byte-identity gate, so an edit cannot race a probe.  This class intentionally
    reuses that wrapper's canonical loader rather than constructing a second,
    path-claimed inference backend.
    """

    def __init__(
        self,
        backend: Any,
        *,
        default_batch_size: int = 8,
        owns_backend: bool = True,
    ) -> None:
        from .versioned_probes import VersionAwareLocalBackend

        if not isinstance(backend, VersionAwareLocalBackend):
            raise TypeError("VersionAwareMathGenerator requires VersionAwareLocalBackend")
        if isinstance(default_batch_size, bool) or default_batch_size <= 0:
            raise ValueError("default_batch_size must be positive")
        self.backend = backend
        self.default_batch_size = int(default_batch_size)
        self.owns_backend = owns_backend
        self.name = f"math-v2:{backend.name}"
        self._runtime_metadata_cache: Mapping[str, object] | None = None

    def _delegate(self, effective: Any) -> SampledMathGenerator:
        if isinstance(effective, TransformersBackend):
            return TransformersMathGenerator(
                effective,
                default_batch_size=self.default_batch_size,
                owns_backend=False,
            )
        if isinstance(effective, LlamaCppBackend):
            return LlamaCppMathGenerator(effective, owns_backend=False)
        raise MathGenerationError(
            f"canonical loader returned unsupported backend {type(effective).__name__}"
        )

    def generate_sampled(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        seeds: Sequence[int],
        *,
        settings: MathSamplingConfig = PREREGISTERED_SAMPLING,
        batch_size: int | None = None,
    ) -> list[GenerationResult]:
        with self.backend._lock:
            effective, snapshot = self.backend._ensure_loaded()
            try:
                result = self._delegate(effective).generate_sampled(
                    conversations,
                    seeds,
                    settings=settings,
                    batch_size=batch_size,
                )
            except Exception:
                # Preserve the loaded backend for a deterministic retry when
                # bytes are unchanged; the wrapper will close it if the next
                # identity check fails.
                self.backend._post_call_gate(snapshot)
                raise
            self.backend._post_call_gate(snapshot)
            return result

    def runtime_execution_metadata(self) -> Mapping[str, object]:
        if self._runtime_metadata_cache is not None:
            return dict(self._runtime_metadata_cache)
        with self.backend._lock:
            effective, snapshot = self.backend._ensure_loaded()
            metadata = {
                **dict(self.backend.runtime_execution_metadata()),
                "sampled_math_backend": dict(
                    self._delegate(effective).runtime_execution_metadata()
                ),
            }
            self.backend._post_call_gate(snapshot)
            self._runtime_metadata_cache = metadata
            return dict(metadata)

    def close(self) -> None:
        if self.owns_backend:
            self.backend.close()


def _conversation(record: MathRecord) -> tuple[ChatMessage, ...]:
    return (ChatMessage(role="user", content=render_original_math_prompt(record.problem)),)


def run_formal_generation(
    generator: SampledMathGenerator,
    journal: FormalPredictionJournal,
    records: Sequence[MathRecord],
    *,
    batch_size: int | None = None,
) -> Mapping[str, object]:
    """Resume a formal journal and persist every returned item/sample.

    Held-out records must already have been opened through a formal gate.  This
    function never opens data itself and returns no prompts or gold answers.
    """

    indexed = {record.item_id: record for record in records}
    pending = list(journal.pending())
    default_size = getattr(generator, "default_batch_size", 1)
    size = default_size if batch_size is None else batch_size
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not pending and journal.generation_provenance_path.exists():
        try:
            provenance = json.loads(
                journal.generation_provenance_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise MathGenerationError("completed journal has invalid provenance") from exc
    else:
        provenance = journal.bind_generation_provenance(
            {
                "generator_class": (
                    f"{type(generator).__module__}.{type(generator).__qualname__}"
                ),
                "generator_name": generator.name,
                "execution": dict(generator.runtime_execution_metadata()),
                "sampling": journal.sampling.to_dict(),
                "batch_size": size,
            }
        )
    started = time.perf_counter()
    appended = 0
    for offset in range(0, len(pending), size):
        chunk = pending[offset : offset + size]
        chunk_records = [indexed[item_id] for item_id, _, _ in chunk]
        results = generator.generate_sampled(
            [_conversation(record) for record in chunk_records],
            [seed for _, _, seed in chunk],
            settings=journal.sampling,
            batch_size=(None if size == 1 else size),
        )
        if len(results) != len(chunk):
            raise MathGenerationError("sampled backend returned the wrong number of outputs")
        for (item_id, sample_index, seed), record, result in zip(
            chunk, chunk_records, results, strict=True
        ):
            sample = FormalSample(
                item_id=item_id,
                task=record.task,
                sample_index=sample_index,
                seed=seed,
                raw_output=result.text,
                score=score_math_output(record, result.text),
                telemetry=math_output_telemetry(
                    result.text,
                    generated_tokens=result.generated_tokens,
                    finish_reason=result.finish_reason,
                    max_new_tokens=journal.sampling.max_new_tokens,
                ),
                latency_seconds=result.latency_seconds,
                prompt_tokens=result.prompt_tokens,
            )
            appended += int(journal.append(sample))
    return {
        "success": journal.completed_count == journal.expected_count,
        "resumed_existing": journal.expected_count - len(pending),
        "appended": appended,
        "completed": journal.completed_count,
        "expected": journal.expected_count,
        "wall_seconds_this_call": time.perf_counter() - started,
        "generation_provenance_path": str(journal.generation_provenance_path),
        "generation_provenance_sha256": provenance["provenance_sha256"],
    }


def _write_probe_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


class MathPracticeProbeRunner:
    """Adaptive train-only probe runner with raw per-example evidence."""

    def __init__(
        self,
        practice_pool: MathPracticePool,
        generators: Mapping[str, SampledMathGenerator],
        *,
        run_identity: str,
        run_seed: int,
        output_dir: str | Path,
        max_answered_per_probe: int = 512,
    ) -> None:
        if not run_identity:
            raise ValueError("run_identity must be non-empty")
        normalized_generators = dict(generators)
        if "edited" in normalized_generators:
            if "current" in normalized_generators:
                raise ValueError("practice generators cannot define both edited and current")
            normalized_generators["current"] = normalized_generators.pop("edited")
        if set(normalized_generators) - {"original", "current"}:
            raise ValueError("practice generators may be named only original and/or current")
        if not generators:
            raise ValueError("at least one practice generator is required")
        if max_answered_per_probe != 512:
            raise ValueError("the preregistered probe cap is exactly 512 answered problems")
        self.generators = normalized_generators
        current_generator = self.generators.get("current")
        self.backend = getattr(current_generator, "backend", None)
        self.run_identity = run_identity
        self.run_seed = run_seed
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.max_answered_per_probe = max_answered_per_probe
        self.practice_pool = practice_pool
        self._automatic_probe_index = 0
        records = (*practice_pool.records("gsm8k_train"), *practice_pool.records("math_train"))
        self._records = {record.item_id: record for record in records}
        if len(self._records) != len(records):
            raise MathGenerationError("practice item IDs are not unique")

    @property
    def visible_count(self) -> int:
        return len(self._records)

    def editor_catalog(
        self,
        offset: int,
        count: int,
        *,
        task: str | None = None,
    ) -> tuple[dict[str, object], ...]:
        """Return answer-free GSM8K-train/MATH-train discovery rows."""

        return self.practice_pool.editor_catalog(offset, count, task=task)  # type: ignore[arg-type]

    def visible_practice(
        self,
        *,
        mode: str,
        offset: int,
        count: int,
        task: str,
        query: str | None,
        problem_ids: Sequence[str],
        include_solutions: bool,
    ) -> Mapping[str, object]:
        """Bounded editor-only view over immutable training records."""

        if mode not in {"list", "search", "get"} or task not in {
            "all",
            "gsm8k",
            "math",
        }:
            raise ValueError("invalid train-only practice query")
        if offset < 0 or not 1 <= count <= 32:
            raise ValueError("practice pagination is outside its bounded range")
        records = list(self._records.values())
        if task != "all":
            records = [record for record in records if record.task == task]
        if mode == "search":
            if query is None or not query.strip():
                raise ValueError("practice search requires a nonempty query")
            needle = query.casefold()
            records = [
                record
                for record in records
                if needle in record.problem.casefold()
                or needle in json.dumps(
                    dict(record.metadata), sort_keys=True, ensure_ascii=False
                ).casefold()
            ]
        if mode == "get":
            if not problem_ids:
                raise ValueError("practice get requires one or more IDs")
            try:
                records = [self._records[item_id] for item_id in problem_ids]
            except KeyError as exc:
                raise ValueError(f"unknown practice problem ID {exc.args[0]!r}") from exc
            if task != "all" and any(record.task != task for record in records):
                raise ValueError("requested practice ID does not match the task filter")
            selected = records[:count]
        else:
            selected = records[offset : offset + count]
        items: list[dict[str, object]] = []
        for record in selected:
            item = record.editor_view()
            item["pool"] = "gsm8k_train" if record.task == "gsm8k" else "math_train"
            if not include_solutions:
                item.pop("answer", None)
                item.pop("solution", None)
            items.append(item)
        return {
            "schema_version": 1,
            "capability": "math_train_only",
            "mode": mode,
            "task": task,
            "offset": 0 if mode == "get" else offset,
            "returned": len(items),
            "total_matches": len(records),
            "include_solutions": include_solutions,
            "items": items,
        }

    def run_selected(
        self,
        problem_ids: Sequence[str],
        *,
        model: str = "current",
        n: int = 1,
        probe_name: str | None = None,
        max_new_tokens: int = 2_048,
        batch_size: int | None = None,
    ) -> Mapping[str, object]:
        if model == "edited":
            # Compatibility with the existing EditorToolbox schema.  All new
            # evidence uses the scientifically accurate label ``current``.
            model = "current"
        if model not in {"original", "current", "both"}:
            raise ValueError("model must be current, original, or both")
        model_names = ("original", "current") if model == "both" else (model,)
        missing_generators = [name for name in model_names if name not in self.generators]
        if missing_generators:
            raise MathGenerationError(f"probe generator is unavailable: {missing_generators}")
        if probe_name is None:
            self._automatic_probe_index += 1
            probe_name = f"probe-attempt-{self._automatic_probe_index:04d}"
        if not probe_name or "/" in probe_name or probe_name in {".", ".."}:
            raise ValueError("probe_name must be a simple non-empty filename component")
        if isinstance(n, bool) or not isinstance(n, int) or n != 1:
            raise ValueError("practice probes require exactly one answer per selected problem")
        if not problem_ids or len(problem_ids) != len(set(problem_ids)):
            raise ValueError("select one or more unique practice problem IDs")
        if max_new_tokens != PREREGISTERED_SAMPLING.max_new_tokens:
            raise ValueError("practice max_new_tokens is preregistered as exactly 2048")
        answered_problem_count = len(problem_ids)
        answered_generation_count = answered_problem_count * len(model_names)
        if answered_generation_count > self.max_answered_per_probe:
            raise ValueError(
                f"probe requests {answered_generation_count} model answers; maximum is 512"
            )
        try:
            selected = [self._records[item_id] for item_id in problem_ids]
        except KeyError as exc:
            raise ValueError(f"unknown practice problem ID {exc.args[0]!r}") from exc
        settings = PREREGISTERED_SAMPLING
        schedule = [
            (record, sample_index)
            for record in selected
            for sample_index in range(n)
        ]
        seeds = [
            deterministic_sample_seed(
                run_seed=self.run_seed,
                run_identity=self.run_identity,
                task=record.task,
                item_id=record.item_id,
                sample_index=sample_index,
            )
            for record, sample_index in schedule
        ]
        rows: list[dict[str, object]] = []
        started = time.perf_counter()
        for model_name in model_names:
            outputs = self.generators[model_name].generate_sampled(
                [_conversation(record) for record, _ in schedule],
                seeds,
                settings=settings,
                batch_size=batch_size,
            )
            if len(outputs) != len(schedule):
                raise MathGenerationError("probe backend returned the wrong output count")
            for (record, sample_index), seed, result in zip(
                schedule, seeds, outputs, strict=True
            ):
                score = score_math_output(record, result.text)
                rows.append(
                    {
                        "item_id": record.item_id,
                        "task": record.task,
                        "pool": "gsm8k_train" if record.task == "gsm8k" else "math_train",
                        "model": model_name,
                        "sample_index": sample_index,
                        "seed": seed,
                        "raw_output": result.text,
                        "score": score.to_dict(),
                        "telemetry": math_output_telemetry(
                            result.text,
                            generated_tokens=result.generated_tokens,
                            finish_reason=result.finish_reason,
                            max_new_tokens=max_new_tokens,
                        ),
                        "latency_seconds": result.latency_seconds,
                        "prompt_tokens": result.prompt_tokens,
                    }
                )
        payload = {
            "schema_version": 2,
            "probe_name": probe_name,
            "run_identity": self.run_identity,
            "model_request": model,
            "problem_count": len(problem_ids),
            "samples_per_problem": n,
            "answered_problem_count": answered_problem_count,
            "answered_generation_count": answered_generation_count,
            "sampling": settings.to_dict(),
            "rows": rows,
            "wall_seconds": time.perf_counter() - started,
        }
        path = self.output_dir / f"{probe_name}.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != payload:
                raise MathGenerationError("probe_name already exists with different evidence")
        else:
            _write_probe_json(path, payload)

        by_model: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in rows:
            by_model[str(row["model"])].append(row)
        summary: dict[str, object] = {}
        for model_name, model_rows in by_model.items():
            passed = [bool(row["score"]["correct"]) for row in model_rows]  # type: ignore[index]
            summary[model_name] = {
                "accuracy": fmean(map(float, passed)),
                "correct": sum(passed),
                "total": len(passed),
                "truncated": sum(
                    bool(row["telemetry"]["truncated"]) for row in model_rows  # type: ignore[index]
                ),
                "repetitive": sum(
                    bool(row["telemetry"]["verbatim_loop_end"])  # type: ignore[index]
                    or bool(row["telemetry"]["repetitive_tail"])  # type: ignore[index]
                    for row in model_rows
                ),
                "extraction_failures": sum(
                    bool(row["score"]["extraction_failed"]) for row in model_rows  # type: ignore[index]
                ),
            }
        paired = None
        if model == "both":
            original = {
                (str(row["item_id"]), int(row["sample_index"])): bool(
                    row["score"]["correct"]  # type: ignore[index]
                )
                for row in by_model["original"]
            }
            current = {
                (str(row["item_id"]), int(row["sample_index"])): bool(
                    row["score"]["correct"]  # type: ignore[index]
                )
                for row in by_model["current"]
            }
            paired = {
                "positive_flips": sum(not original[key] and current[key] for key in original),
                "negative_flips": sum(original[key] and not current[key] for key in original),
                "mean_delta": fmean(
                    float(current[key]) - float(original[key]) for key in original
                ),
            }
        return {
            "success": True,
            "probe_name": probe_name,
            "problem_count": len(problem_ids),
            "answered_problem_count": answered_problem_count,
            "answered_generation_count": answered_generation_count,
            "raw_evidence_path": str(path),
            "summary": summary,
            "paired": paired,
            "per_example": [
                {
                    "item_id": row["item_id"],
                    "task": row["task"],
                    "pool": row["pool"],
                    "model": row["model"],
                    "sample_index": row["sample_index"],
                    "seed": row["seed"],
                    "score": row["score"],
                    "telemetry": row["telemetry"],
                    "response_excerpt": str(row["raw_output"])[:500],
                }
                for row in rows
            ],
        }

    def close(self) -> None:
        seen: set[int] = set()
        for generator in self.generators.values():
            if id(generator) in seen:
                continue
            seen.add(id(generator))
            generator.close()


@dataclasses.dataclass(frozen=True, slots=True)
class _PinnedArtifactStore:
    current_path: Path
    current_version_token: str


def _load_auxiliary_file_hashes(artifact_directory: Path) -> Mapping[str, str]:
    manifest_path = artifact_directory / "auxiliary-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MathGenerationError(
            f"safetensors artifact has no valid auxiliary manifest: {artifact_directory}"
        ) from exc
    files = manifest.get("files") if isinstance(manifest, Mapping) else None
    if not isinstance(files, Mapping) or not files:
        raise MathGenerationError("safetensors auxiliary manifest has no file hashes")
    normalized: dict[str, str] = {}
    for name, digest in files.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise MathGenerationError("safetensors auxiliary manifest is malformed")
        path = artifact_directory / name
        if path.is_symlink() or not path.is_file() or file_sha256(path) != digest:
            raise MathGenerationError(f"auxiliary file hash mismatch: {name}")
        normalized[name] = digest
    return normalized


def _resolve_math_data_root(run_root: Path) -> Path:
    candidates = (run_root / "data" / "math_v2", run_root / "data")
    found = [path for path in candidates if (path / "manifest.json").is_file()]
    if len(found) != 1:
        raise MathGenerationError(
            "expected exactly one prepared math-v2 data root at data/math_v2 or data"
        )
    return found[0]


def build_native_math_practice_probe(
    run: Any,
    condition: str,
    store: Any,
    artifact_directory: Path,
    run_identity: str,
) -> Any:
    """Concrete train-only practice builder for the sole GGUF Q8_0 store.

    Construction performs no model generation.  The ``current`` backend follows
    the native copy-on-write store, while ``original`` is independently bound to
    the immutable run-owned source artifact.
    """

    from .config import canonical_sha256
    from .versioned_probes import (
        CanonicalGGUFBackendLoader,
        VersionAwareLocalBackend,
    )
    from .wsp_math_production import MathPracticeProbeBundle

    if condition != "gguf_q8_0":
        raise MathGenerationError("the math-v2 practice builder supports only GGUF Q8_0")
    data_root = _resolve_math_data_root(Path(run.root).resolve())
    pool = MathPracticePool(data_root)
    artifact = run.config.artifact(condition)
    original_path = run.artifact_path(condition).resolve(strict=True)
    if original_path.parent != Path(artifact_directory).resolve(strict=True):
        raise MathGenerationError("practice builder received the wrong artifact directory")
    original_store = _PinnedArtifactStore(original_path, artifact.source_sha256)
    def make_loader() -> Any:
        return CanonicalGGUFBackendLoader(
            n_ctx=8192,
            n_gpu_layers=-1,
            n_threads=16,
            n_threads_batch=16,
        )

    current_backend = VersionAwareLocalBackend(store, make_loader())
    original_backend = VersionAwareLocalBackend(original_store, make_loader())
    current_generator = VersionAwareMathGenerator(current_backend, owns_backend=True)
    original_generator = VersionAwareMathGenerator(original_backend, owns_backend=True)
    try:
        runner = MathPracticeProbeRunner(
            pool,
            {"original": original_generator, "current": current_generator},
            run_identity=run_identity,
            run_seed=int(run.config.seed),
            output_dir=(
                Path(run.root).resolve()
                / "trajectories"
                / f"{condition}-r1"
                / "practice-probes"
            ),
        )
        manifest = pool._manifest
        files = manifest.get("files")
        if not isinstance(files, Mapping):
            raise MathGenerationError("practice data manifest has no file bindings")
        gsm = files.get("gsm8k_train")
        math_train = files.get("math_train")
        if not isinstance(gsm, Mapping) or not isinstance(math_train, Mapping):
            raise MathGenerationError("practice data manifest is incomplete")
        visible_manifest = {
            "gsm8k_train_count": int(gsm["count"]),
            "math_train_count": int(math_train["count"]),
            "gsm8k_train_sha256": str(gsm["sha256"]),
            "math_train_sha256": str(math_train["sha256"]),
            "practice_prompt_protocol_sha256": canonical_sha256(
                {
                    "instruction": render_original_math_prompt(_SENTINEL_PROBLEM),
                    "sampling": PREREGISTERED_SAMPLING.to_dict(),
                    "llama_cpp_neutral_sampler_controls": dict(
                        LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS
                    ),
                    "samples_per_selected_problem": 1,
                    "paired_original_current_seed": True,
                }
            ),
        }
        raw_settings = run.config.raw.get("practice_probe")
        if not isinstance(raw_settings, Mapping):
            raise MathGenerationError("practice-probe preregistration is unavailable")
        return MathPracticeProbeBundle(
            runner=runner,
            visible_manifest=visible_manifest,
            settings=dict(raw_settings),
        )
    except Exception:
        current_generator.close()
        original_generator.close()
        raise
