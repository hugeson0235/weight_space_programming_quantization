from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from wsp_quant import math_v2_formal as formal
from wsp_quant.math_v2_data import PREREGISTERED_SAMPLING
from wsp_quant.math_v2_generation import LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS
from wsp_quant.wsp_math_run import MathRunStage


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


class _Run:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir()
        self.stage = MathRunStage.TRAJECTORIES_FROZEN
        self._state: dict[str, Any] = {"heldout_opened": False}
        self.config = SimpleNamespace(
            study_id="preopen-fixture",
            seed=20261129,
            artifact=lambda condition: SimpleNamespace(
                source_sha256=_digest(f"source-{condition}"),
                artifact_id=condition,
            ),
        )
        self.transitions: list[tuple[MathRunStage, Mapping[str, Any]]] = []

    @property
    def state(self) -> Mapping[str, Any]:
        return dict(self._state)

    def transition(self, target: MathRunStage, evidence: Mapping[str, Any]) -> None:
        self.transitions.append((target, evidence))
        self.stage = target
        if target is MathRunStage.FORMAL_OPEN:
            self._state["heldout_opened"] = True
            self._state["formal_settings_sha256"] = evidence["formal_settings_sha256"]


class _Gate:
    heldout_opened = False

    def __init__(self) -> None:
        self.open_calls = 0

    def open_records(self, **kwargs: Any) -> Any:
        del kwargs
        self.open_calls += 1
        raise AssertionError("held-out records must remain closed during this test")


def _patch_lightweight_prerequisites(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Path:
    data_root = tmp_path / "data"
    data_root.mkdir()
    (data_root / "manifest.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(formal, "_resolve_math_data_root", lambda root: data_root)
    monkeypatch.setattr(formal, "load_manifest", lambda root: {"protocol": "fixture"})
    monkeypatch.setattr(formal, "assert_evaluator_versions", lambda: {"fixture": "1"})
    monkeypatch.setattr(formal, "_preflight_runtime", lambda condition: None)
    monkeypatch.setattr(
        formal,
        "_llama_cpp_runtime_provenance",
        lambda: {"gpu_offload_supported": True, "native_build": {"sha256": _digest("lib")}},
    )
    return data_root


def test_frozen_restore_failure_never_opens_formal_state_or_heldout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _Run(tmp_path / "run")
    gate = _Gate()
    _patch_lightweight_prerequisites(monkeypatch, tmp_path)
    monkeypatch.setattr(formal, "prepare_formal_evaluation_gate", lambda _run: gate)

    def fail_restore(_run: _Run, condition: str) -> Any:
        raise formal.MathFormalExecutionError(f"fixture restoration failed: {condition}")

    monkeypatch.setattr(formal, "_restore_frozen_store", fail_restore)

    with pytest.raises(formal.MathFormalExecutionError, match="restoration failed"):
        formal.run_preregistered_formal_evaluation(run)  # type: ignore[arg-type]

    assert run.stage is MathRunStage.TRAJECTORIES_FROZEN
    assert run.state["heldout_opened"] is False
    assert run.transitions == []
    assert gate.heldout_opened is False
    assert gate.open_calls == 0
    assert not (run.root / "formal_evaluation" / "preopen-validation.json").exists()


def test_preopen_validation_loads_three_bound_backends_without_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _Run(tmp_path / "run")
    gate = _Gate()
    _patch_lightweight_prerequisites(monkeypatch, tmp_path)
    bindings = (
        ("bf16", 0, _digest("bf16")),
        ("gguf_q8_0", 0, _digest("q8-r0")),
        ("gguf_q8_0", 10, _digest("q8-r10")),
    )
    monkeypatch.setattr(formal, "_formal_state_bindings", lambda _run: bindings)
    restored_store = object()
    monkeypatch.setattr(
        formal,
        "_restore_frozen_store",
        lambda _run, condition: restored_store,
    )
    q8_path = tmp_path / "gguf_q8_0.gguf"
    q8_path.write_bytes(b"fixture")
    monkeypatch.setattr(
        run,
        "artifact_path",
        lambda condition: q8_path,
        raising=False,
    )

    sentinel = {
        "sentinel_problem_sha256": _digest("problem"),
        "sentinel_user_prompt_sha256": _digest("user"),
        "rendered_sentinel_prompt_sha256": _digest("rendered"),
        "rendered_sentinel_token_ids_sha256": _digest("tokens"),
        "rendered_sentinel_token_count": 11,
    }
    generators: list[Any] = []

    class _Generator:
        def __init__(self, condition: str, round_number: int, digest: str) -> None:
            self.condition = condition
            self.round_number = round_number
            self.digest = digest
            self.closed = False
            self.metadata_calls = 0
            generators.append(self)

        def runtime_execution_metadata(self) -> Mapping[str, Any]:
            self.metadata_calls += 1
            sampled: dict[str, Any] = {
                "sampling": PREREGISTERED_SAMPLING.to_dict(),
                "prompt_tokenizer_provenance": sentinel,
            }
            if self.condition == "gguf_q8_0":
                sampled["llama_cpp_neutral_sampler_controls"] = dict(
                    LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS
                )
            return {
                "loaded_snapshot_sha256": self.digest,
                "sampled_math_backend": sampled,
            }

        def generate_sampled(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise AssertionError("pre-open validation must not run model inference")

        def close(self) -> None:
            self.closed = True

    def for_state(_run: _Run, condition: str, round_number: int) -> _Generator:
        digest = next(
            value
            for name, number, value in bindings
            if name == condition and number == round_number
        )
        return _Generator(condition, round_number, digest)

    def from_store(
        _run: _Run,
        condition: str,
        store: Any,
        artifact_directory: Path,
    ) -> _Generator:
        assert store is restored_store
        assert artifact_directory == tmp_path
        return for_state(_run, condition, 10)

    monkeypatch.setattr(formal, "_generator_for_state", for_state)
    monkeypatch.setattr(formal, "_generator_from_store", from_store)

    record = formal._validate_formal_preopen(run, gate)  # type: ignore[arg-type]

    assert record["model_forward_passes"] == 0
    assert record["heldout_content_accessed"] is False
    assert record["llama_cpp_neutral_sampler_controls"] == dict(LLAMA_CPP_NEUTRAL_SAMPLER_CONTROLS)
    assert [
        (state["condition"], state["round"], state["artifact_sha256"]) for state in record["states"]
    ] == list(bindings)
    assert len(generators) == 3
    assert all(generator.metadata_calls == 1 and generator.closed for generator in generators)
    assert run.stage is MathRunStage.TRAJECTORIES_FROZEN
    assert run.state["heldout_opened"] is False
    assert gate.open_calls == 0
