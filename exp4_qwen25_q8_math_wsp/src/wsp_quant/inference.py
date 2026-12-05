"""Local-only inference backends with comparable generation telemetry."""

from __future__ import annotations

import dataclasses
import gc
import importlib.util
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol


class BackendUnavailable(RuntimeError):
    """Raised when an optional local inference dependency is absent."""


@dataclasses.dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str


@dataclasses.dataclass(frozen=True, slots=True)
class GenerationSettings:
    max_new_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 20261126

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.temperature != 0.0:
            raise ValueError("Primary evaluation requires deterministic greedy decoding")


@dataclasses.dataclass(frozen=True, slots=True)
class GenerationResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    latency_seconds: float
    finish_reason: str
    peak_memory_bytes: int | None = None

    @property
    def tokens_per_second(self) -> float:
        if self.latency_seconds <= 0:
            return math.inf
        return self.generated_tokens / self.latency_seconds


@dataclasses.dataclass(frozen=True, slots=True)
class PreparedPrompt:
    """One rendered prompt and the exact token IDs submitted for generation."""

    rendered: str
    token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.rendered, str) or not self.rendered:
            raise ValueError("prepared prompt rendering must be non-empty")
        if not self.token_ids or any(
            isinstance(token, bool) or not isinstance(token, int) or token < 0
            for token in self.token_ids
        ):
            raise ValueError("prepared prompt token IDs must be non-negative integers")


class LocalBackend(Protocol):
    name: str

    def prepare_chat(self, conversation: Sequence[ChatMessage]) -> PreparedPrompt: ...

    def render_chat(self, conversation: Sequence[ChatMessage]) -> str: ...

    def generate(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        settings: GenerationSettings,
    ) -> list[GenerationResult]: ...

    def generate_prepared(
        self,
        prompts: Sequence[PreparedPrompt],
        settings: GenerationSettings,
    ) -> list[GenerationResult]: ...

    def tokenize_chat(self, conversation: Sequence[ChatMessage]) -> list[int]: ...

    def runtime_execution_metadata(self) -> Mapping[str, Any]: ...


class TransformersBackend:
    """Lazy Hugging Face backend for BF16, AWQ, and GPTQ controls."""

    def __init__(
        self,
        model_path_or_id: str,
        *,
        revision: str | None = None,
        dtype: str = "auto",
        device_map: str = "auto",
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        use_safetensors: bool | None = None,
    ) -> None:
        if importlib.util.find_spec("transformers") is None:
            raise BackendUnavailable("Install wsp-quant[models] for Transformers inference")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_value: Any = dtype
        if dtype == "bfloat16":
            dtype_value = torch.bfloat16
        elif dtype == "float16":
            dtype_value = torch.float16
        self._torch = torch
        self._closed = False
        self.model_path_or_id = model_path_or_id
        self.requested_dtype = dtype
        self.requested_device_map = device_map
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path_or_id,
            revision=revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        model_options: dict[str, Any] = {
            "revision": revision,
            "torch_dtype": dtype_value,
            "device_map": device_map,
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        if use_safetensors is not None:
            model_options["use_safetensors"] = use_safetensors
        self.model = AutoModelForCausalLM.from_pretrained(model_path_or_id, **model_options)
        self.model.eval()
        self.name = f"transformers:{model_path_or_id}"

    def _assert_open(self) -> None:
        if self._closed:
            raise RuntimeError("Transformers backend is closed")

    @staticmethod
    def _messages(conversation: Sequence[ChatMessage]) -> list[Mapping[str, str]]:
        return [dataclasses.asdict(message) for message in conversation]

    def render_chat(self, conversation: Sequence[ChatMessage]) -> str:
        self._assert_open()
        rendered = self.tokenizer.apply_chat_template(
            self._messages(conversation), tokenize=False, add_generation_prompt=True
        )
        if not isinstance(rendered, str):
            raise BackendUnavailable("Tokenizer returned a non-text chat rendering")
        return rendered

    def prepare_chat(self, conversation: Sequence[ChatMessage]) -> PreparedPrompt:
        self._assert_open()
        rendered = self.tokenizer.apply_chat_template(
            self._messages(conversation), tokenize=False, add_generation_prompt=True
        )
        if not isinstance(rendered, str):
            raise BackendUnavailable("Tokenizer returned a non-text chat rendering")
        encoded = self.tokenizer(rendered, add_special_tokens=False)
        raw_ids = encoded.get("input_ids")
        if not isinstance(raw_ids, list):
            raise BackendUnavailable("Tokenizer returned invalid prepared prompt IDs")
        return PreparedPrompt(rendered, tuple(int(item) for item in raw_ids))

    def tokenize_chat(self, conversation: Sequence[ChatMessage]) -> list[int]:
        self._assert_open()
        ids = self.tokenizer.apply_chat_template(
            self._messages(conversation), tokenize=True, add_generation_prompt=True
        )
        return [int(item) for item in ids]

    def generate(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        self._assert_open()
        torch = self._torch
        results: list[GenerationResult] = []
        for conversation in conversations:
            rendered = self.render_chat(conversation)
            encoded = self.tokenizer(rendered, return_tensors="pt")
            model_device = next(self.model.parameters()).device
            encoded = {key: value.to(model_device) for key, value in encoded.items()}
            prompt_tokens = int(encoded["input_ids"].shape[-1])
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                output = self.model.generate(
                    **encoded,
                    do_sample=False,
                    max_new_tokens=settings.max_new_tokens,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            new_ids = output[0, prompt_tokens:]
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            generated = int(new_ids.numel())
            hit_limit = generated >= settings.max_new_tokens
            peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
            results.append(
                GenerationResult(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    generated_tokens=generated,
                    latency_seconds=elapsed,
                    finish_reason="length" if hit_limit else "stop",
                    peak_memory_bytes=peak,
                )
            )
        return results

    def _cuda_device_indices(self) -> tuple[int, ...]:
        torch = self._torch
        if not torch.cuda.is_available():
            return ()
        indices: set[int] = set()
        for value in (*self.model.parameters(), *self.model.buffers()):
            device = value.device
            if device.type == "cuda":
                indices.add(torch.cuda.current_device() if device.index is None else device.index)
        return tuple(sorted(indices))

    def generate_prepared(
        self,
        prompts: Sequence[PreparedPrompt],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        self._assert_open()
        torch = self._torch
        results: list[GenerationResult] = []
        for prompt in prompts:
            devices = self._cuda_device_indices()
            for device in devices:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            input_device = self.model.get_input_embeddings().weight.device
            input_ids = torch.tensor(
                [prompt.token_ids],
                dtype=torch.long,
                device=input_device,
            )
            attention_mask = torch.ones_like(input_ids)
            prompt_tokens = len(prompt.token_ids)
            with torch.inference_mode():
                output = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    max_new_tokens=settings.max_new_tokens,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            new_ids = output[0, prompt_tokens:]
            text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            for device in devices:
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            generated = int(new_ids.numel())
            hit_limit = generated >= settings.max_new_tokens
            peak = (
                sum(int(torch.cuda.max_memory_allocated(device)) for device in devices)
                if devices
                else None
            )
            results.append(
                GenerationResult(
                    text=text,
                    prompt_tokens=prompt_tokens,
                    generated_tokens=generated,
                    latency_seconds=elapsed,
                    finish_reason="length" if hit_limit else "stop",
                    peak_memory_bytes=peak,
                )
            )
        return results

    def runtime_execution_metadata(self) -> Mapping[str, Any]:
        self._assert_open()
        device_map = getattr(self.model, "hf_device_map", None)
        normalized_device_map = (
            {str(key): str(value) for key, value in sorted(device_map.items())}
            if isinstance(device_map, Mapping)
            else None
        )
        devices = sorted({str(parameter.device) for parameter in self.model.parameters()})
        dtypes = sorted({str(parameter.dtype) for parameter in self.model.parameters()})
        cuda_devices = list(self._cuda_device_indices())
        return {
            "backend_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "model_class": f"{type(self.model).__module__}.{type(self.model).__qualname__}",
            "tokenizer_class": (
                f"{type(self.tokenizer).__module__}.{type(self.tokenizer).__qualname__}"
            ),
            "requested_dtype": self.requested_dtype,
            "requested_device_map": self.requested_device_map,
            "effective_device_map": normalized_device_map,
            "parameter_devices": devices,
            "parameter_dtypes": dtypes,
            "cuda_device_indices": cuda_devices,
            "peak_memory_method": (
                "sum_torch_cuda_max_memory_allocated_across_model_devices" if cuda_devices else None
            ),
            "peak_memory_unavailable_reason": (
                None if cuda_devices else "loaded model has no CUDA parameter devices"
            ),
        }

    def close(self) -> None:
        """Release model resources; safe to call more than once."""

        if self._closed:
            return
        self._closed = True
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class LlamaCppBackend:
    """Native GGUF backend using llama-cpp-python when installed."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        n_threads: int = 16,
        n_threads_batch: int = 16,
        chat_format: str | None = None,
    ) -> None:
        if importlib.util.find_spec("llama_cpp") is None:
            raise BackendUnavailable("Install llama-cpp-python built for the target CUDA runtime")
        if isinstance(n_threads, bool) or not isinstance(n_threads, int) or n_threads <= 0:
            raise ValueError("n_threads must be a positive integer")
        if (
            isinstance(n_threads_batch, bool)
            or not isinstance(n_threads_batch, int)
            or n_threads_batch <= 0
        ):
            raise ValueError("n_threads_batch must be a positive integer")
        from llama_cpp import Llama

        self.model_path = Path(model_path).resolve()
        self._closed = False
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.n_threads = n_threads
        self.n_threads_batch = n_threads_batch
        self.requested_chat_format = chat_format
        self.llama = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            n_threads_batch=n_threads_batch,
            chat_format=chat_format,
            verbose=False,
        )
        self.name = f"llama.cpp:{self.model_path.name}"

    @staticmethod
    def _messages(conversation: Sequence[ChatMessage]) -> list[Mapping[str, str]]:
        return [dataclasses.asdict(message) for message in conversation]

    def render_chat(self, conversation: Sequence[ChatMessage]) -> str:
        if self._closed:
            raise RuntimeError("llama.cpp backend is closed")
        template = self.llama.metadata.get("tokenizer.chat_template")
        if not template:
            raise BackendUnavailable("GGUF has no tokenizer.chat_template metadata")
        try:
            from jinja2 import Environment
        except ImportError as exc:
            raise BackendUnavailable(
                "Jinja2 is required to compare GGUF chat-template tokens"
            ) from exc
        rendered = (
            Environment()
            .from_string(template)
            .render(messages=self._messages(conversation), add_generation_prompt=True)
        )
        if not isinstance(rendered, str):  # pragma: no cover - Jinja contract
            raise BackendUnavailable("GGUF chat template returned a non-text rendering")
        return rendered

    def prepare_chat(self, conversation: Sequence[ChatMessage]) -> PreparedPrompt:
        if self._closed:
            raise RuntimeError("llama.cpp backend is closed")
        template = self.llama.metadata.get("tokenizer.chat_template")
        if not template:
            raise BackendUnavailable("GGUF has no tokenizer.chat_template metadata")
        try:
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter
        except ImportError as exc:
            raise BackendUnavailable(
                "llama-cpp-python lacks its pinned Jinja2 chat formatter"
            ) from exc
        eos_id = self.llama.token_eos()
        bos_id = self.llama.token_bos()
        eos_token = self.llama._model.token_get_text(eos_id) if eos_id != -1 else ""
        bos_token = self.llama._model.token_get_text(bos_id) if bos_id != -1 else ""
        formatted = Jinja2ChatFormatter(
            template=template,
            eos_token=eos_token,
            bos_token=bos_token,
            stop_token_ids=[eos_id] if eos_id != -1 else None,
        )(messages=self._messages(conversation))
        rendered = formatted.prompt
        if not isinstance(rendered, str):  # pragma: no cover - Jinja contract
            raise BackendUnavailable("GGUF chat template returned a non-text rendering")
        ids = self.llama.tokenize(rendered.encode("utf-8"), add_bos=False, special=True)
        return PreparedPrompt(rendered, tuple(ids))

    def tokenize_chat(self, conversation: Sequence[ChatMessage]) -> list[int]:
        if self._closed:
            raise RuntimeError("llama.cpp backend is closed")
        rendered = self.render_chat(conversation)
        return list(self.llama.tokenize(rendered.encode("utf-8"), add_bos=False, special=True))

    def generate(
        self,
        conversations: Sequence[Sequence[ChatMessage]],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        if self._closed:
            raise RuntimeError("llama.cpp backend is closed")
        results: list[GenerationResult] = []
        for conversation in conversations:
            prompt_tokens = len(self.tokenize_chat(conversation))
            start = time.perf_counter()
            response = self.llama.create_chat_completion(
                messages=self._messages(conversation),
                max_tokens=settings.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                seed=settings.seed,
            )
            elapsed = time.perf_counter() - start
            choice = response["choices"][0]
            text = str(choice["message"]["content"] or "")
            usage = response.get("usage", {})
            generated = int(usage.get("completion_tokens", 0))
            return_reason = str(choice.get("finish_reason", "unknown"))
            results.append(
                GenerationResult(
                    text=text,
                    prompt_tokens=int(usage.get("prompt_tokens", prompt_tokens)),
                    generated_tokens=generated,
                    latency_seconds=elapsed,
                    finish_reason=return_reason,
                )
            )
        return results

    def generate_prepared(
        self,
        prompts: Sequence[PreparedPrompt],
        settings: GenerationSettings,
    ) -> list[GenerationResult]:
        if self._closed:
            raise RuntimeError("llama.cpp backend is closed")
        results: list[GenerationResult] = []
        for prompt in prompts:
            prompt_tokens = len(prompt.token_ids)
            start = time.perf_counter()
            response = self.llama.create_completion(
                prompt=list(prompt.token_ids),
                max_tokens=settings.max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                seed=settings.seed,
            )
            elapsed = time.perf_counter() - start
            choice = response["choices"][0]
            text = str(choice.get("text", "") or "")
            usage = response.get("usage", {})
            generated = int(usage.get("completion_tokens", 0))
            return_reason = str(choice.get("finish_reason", "unknown"))
            results.append(
                GenerationResult(
                    text=text,
                    prompt_tokens=int(usage.get("prompt_tokens", prompt_tokens)),
                    generated_tokens=generated,
                    latency_seconds=elapsed,
                    finish_reason=return_reason,
                )
            )
        return results

    def runtime_execution_metadata(self) -> Mapping[str, Any]:
        if self._closed:
            raise RuntimeError("llama.cpp backend is closed")
        return {
            "backend_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "n_threads": self.n_threads,
            "n_threads_batch": self.n_threads_batch,
            "requested_chat_format": self.requested_chat_format,
            "effective_chat_format": self.llama.chat_format,
            "peak_memory_method": None,
            "peak_memory_unavailable_reason": (
                "llama-cpp-python does not expose trustworthy per-generation peak memory"
            ),
        }

    def close(self) -> None:
        """Release the native llama.cpp context; safe to call more than once."""

        if self._closed:
            return
        self._closed = True
        llama = getattr(self, "llama", None)
        if llama is not None:
            close = getattr(llama, "close", None)
            if callable(close):
                close()
            del self.llama


def assert_tokenizer_parity(
    reference: LocalBackend,
    candidate: LocalBackend,
    conversations: Sequence[Sequence[ChatMessage]],
) -> Mapping[str, Any]:
    """Hard gate for backend/chat-template confounding."""

    mismatches: list[Mapping[str, Any]] = []
    for index, conversation in enumerate(conversations):
        reference_ids = reference.tokenize_chat(conversation)
        candidate_ids = candidate.tokenize_chat(conversation)
        if reference_ids != candidate_ids:
            prefix = 0
            for left, right in zip(reference_ids, candidate_ids):
                if left != right:
                    break
                prefix += 1
            mismatches.append(
                {
                    "conversation": index,
                    "reference_length": len(reference_ids),
                    "candidate_length": len(candidate_ids),
                    "matching_prefix": prefix,
                }
            )
    if mismatches:
        raise RuntimeError(f"Tokenizer/chat-template parity failed: {mismatches}")
    return {"checked": len(conversations), "mismatches": 0}
