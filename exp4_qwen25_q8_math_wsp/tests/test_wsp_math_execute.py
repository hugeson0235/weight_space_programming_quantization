from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from wsp_quant.config import canonical_sha256
from wsp_quant.wsp_math_config import CONDITIONS
from wsp_quant.wsp_math_execute import (
    execute_full_math_study,
    require_validated_llama_runtime_binding,
)
from wsp_quant.wsp_math_run import MathRunStage
from wsp_quant.wsp_math_session import MathSessionResult


class _Run:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir()
        self.stage = MathRunStage.VALIDATED
        self._state: dict[str, Any] = {"heldout_opened": False}
        self.config = SimpleNamespace(
            study_id="qwen25-05b-q8-wsp-math-astra-20261129-v1",
            artifact=lambda condition: SimpleNamespace(
                source_sha256=(str(CONDITIONS.index(condition) + 1) * 64)
            ),
        )
        self.transitions: list[tuple[MathRunStage, Mapping[str, Any]]] = []

    @property
    def state(self) -> Mapping[str, Any]:
        return dict(self._state)

    def transition(self, target: MathRunStage, evidence: Mapping[str, Any]) -> None:
        assert self.stage is MathRunStage.VALIDATED
        assert target is MathRunStage.TRAJECTORIES_FROZEN
        assert tuple(item["condition"] for item in evidence["freeze_records"]) == CONDITIONS
        self.transitions.append((target, evidence))
        self.stage = target


def _freeze(run: _Run, condition: str) -> Mapping[str, Any]:
    return {
        "schema_version": 1,
        "study_id": run.config.study_id,
        "condition": condition,
        "run_id": f"{run.config.study_id}:{condition}:r1",
        "successful_probe_rounds": 10,
        "named_checkpoint": "frozen-round-0010",
        "artifact_sha256": str(CONDITIONS.index(condition) + 5) * 64,
        "source_sha256": run.config.artifact(condition).source_sha256,
        "heldout_opened": False,
        "api_cost_usd": "0",
    }


def _native_runtime(marker: str) -> Mapping[str, Any]:
    library = {
        "names": ["libllama.so"],
        "size": 100,
        "sha256": marker * 64,
    }
    return {
        "schema_version": 1,
        "gpu_offload_supported": True,
        "loaded_library": library,
        "native_build": {
            "schema_version": 1,
            "libraries": [library],
            "sha256": marker * 64,
        },
    }


def _write_local_smoke(run: _Run, runtime: Mapping[str, Any]) -> Path:
    body = {
        "schema_version": 2,
        "status": "pass",
        "source_sha256": run.config.artifact(CONDITIONS[0]).source_sha256,
        "requested_full_gpu_offload": True,
        "actual_cuda_offload": {"status": "pass"},
        "native_gpu_runtime": runtime,
        "native_gpu_runtime_sha256": canonical_sha256(runtime),
    }
    record = {**body, "record_sha256": canonical_sha256(body)}
    path = run.root / "preflight" / "local-inference-smoke" / "evidence.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    smoke_file_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    validation_body = {
        "schema_version": 1,
        "local_inference_smoke": {
            "path": "preflight/local-inference-smoke/evidence.json",
            "sha256": smoke_file_sha256,
        },
    }
    validation_record = {
        **validation_body,
        "record_sha256": canonical_sha256(validation_body),
    }
    validation_path = run.root / "preflight" / "validation.json"
    validation_path.write_text(json.dumps(validation_record), encoding="utf-8")
    run._state.update(
        {
            "validation_record": "preflight/validation.json",
            "validation_record_sha256": hashlib.sha256(
                validation_path.read_bytes()
            ).hexdigest(),
        }
    )
    return path


def test_execute_full_math_study_runs_exactly_one_q8_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wsp_quant import wsp_math_execute as target

    run = _Run(tmp_path / "run")
    smoke_path = run.root / "preflight" / "astra-access-smoke.json"
    calls: list[tuple[str, str, bool]] = []
    budget = object()
    runtime_checks: list[str] = []
    runtime_bindings: list[str] = []

    def probe_builder_sentinel(*args: Any) -> None:
        del args

    monkeypatch.setattr(target, "build_math_budget_manager", lambda config: budget)
    monkeypatch.setattr(
        target,
        "_preflight_runtime",
        lambda condition: runtime_checks.append(condition),
    )
    monkeypatch.setattr(
        target,
        "require_validated_llama_runtime_binding",
        lambda checked_run: runtime_bindings.append(checked_run.config.study_id),
    )
    monkeypatch.setattr(
        target,
        "build_astra_smoke_editor",
        lambda config, **kwargs: SimpleNamespace(kind="smoke"),
    )

    def smoke(_run: _Run, editor: Any) -> Path:
        assert editor.kind == "smoke"
        smoke_path.parent.mkdir(parents=True)
        smoke_path.write_text("{}\n", encoding="utf-8")
        return smoke_path

    monkeypatch.setattr(target, "run_astra_access_smoke", smoke)
    monkeypatch.setattr(target, "require_astra_access_smoke", lambda _run: {"status": "pass"})

    def factory(
        _run: _Run,
        *,
        condition: str,
        probe_builder: Any,
        resume: bool,
        ggml_bridge_path: str | Path | None,
    ) -> Any:
        del ggml_bridge_path
        assert probe_builder is probe_builder_sentinel
        calls.append(("factory", condition, resume))
        return SimpleNamespace(condition=condition)

    monkeypatch.setattr(target, "build_math_production_factory", factory)
    monkeypatch.setattr(
        target,
        "build_astra_editor",
        lambda config, **kwargs: SimpleNamespace(kind="trajectory"),
    )

    def session(
        _run: _Run,
        factory_result: Any,
        editor: Any,
        *,
        condition: str,
        resume: bool,
    ) -> MathSessionResult:
        assert editor.kind == "trajectory"
        assert factory_result.condition == condition
        calls.append(("session", condition, resume))
        record = _freeze(run, condition)
        path = run.root / "trajectories" / f"{condition}-r1" / "freeze.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(record), encoding="utf-8")
        return MathSessionResult(
            condition=condition,
            run_id=str(record["run_id"]),
            freeze_record=record,
            freeze_path=path,
            editor_result=None,
        )

    monkeypatch.setattr(target, "run_math_editor_session", session)
    formal_calls: list[Mapping[str, Any]] = []

    def formal_runner(
        _run: _Run, record: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        assert _run.stage is MathRunStage.TRAJECTORIES_FROZEN
        assert record["condition"] == "gguf_q8_0"
        formal_calls.append(record)
        return {"status": "evaluated"}

    paid, formal = execute_full_math_study(
        run,  # type: ignore[arg-type]
        credentials=object(),
        probe_builder=probe_builder_sentinel,
        formal_runner=formal_runner,  # type: ignore[arg-type]
    )

    assert calls == [
        (kind, condition, False)
        for condition in CONDITIONS
        for kind in ("factory", "session")
    ]
    assert paid.session is not None
    assert paid.session.condition == "gguf_q8_0"
    assert paid.freeze_record["condition"] == "gguf_q8_0"
    assert len(formal_calls) == 1
    assert runtime_checks == ["gguf_q8_0"]
    assert runtime_bindings == [run.config.study_id]
    assert formal == {"status": "evaluated"}
    assert run.stage is MathRunStage.TRAJECTORIES_FROZEN
    assert len(run.transitions) == 1


def test_validated_runtime_binding_accepts_only_the_identical_native_build(
    tmp_path: Path,
) -> None:
    run = _Run(tmp_path / "run")
    expected = _native_runtime("a")
    _write_local_smoke(run, expected)

    binding = require_validated_llama_runtime_binding(
        run,  # type: ignore[arg-type]
        runtime_probe=lambda: expected,
    )
    assert binding["native_gpu_runtime_sha256"] == canonical_sha256(expected)
    assert binding["native_build_sha256"] == "a" * 64

    with pytest.raises(
        RuntimeError,
        match="differs from the validated CUDA smoke",
    ):
        require_validated_llama_runtime_binding(
            run,  # type: ignore[arg-type]
            runtime_probe=lambda: _native_runtime("b"),
        )


def test_runtime_swap_stops_before_paid_astra_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from wsp_quant import wsp_math_execute as target

    run = _Run(tmp_path / "run")
    _write_local_smoke(run, _native_runtime("a"))
    paid_calls: list[str] = []
    monkeypatch.setattr(target, "_preflight_runtime", lambda _condition: None)
    monkeypatch.setattr(target, "_llama_cpp_runtime_provenance", lambda: _native_runtime("b"))
    monkeypatch.setattr(
        target,
        "build_astra_smoke_editor",
        lambda *args, **kwargs: paid_calls.append("paid") or object(),
    )

    with pytest.raises(
        RuntimeError,
        match="differs from the validated CUDA smoke",
    ):
        target.execute_paid_trajectory(
            run,  # type: ignore[arg-type]
            credentials=object(),
            probe_builder=lambda *args: None,
        )
    assert paid_calls == []


def test_validated_runtime_binding_rejects_smoke_file_replacement(
    tmp_path: Path,
) -> None:
    run = _Run(tmp_path / "run")
    expected = _native_runtime("a")
    smoke_path = _write_local_smoke(run, expected)
    smoke_path.write_bytes(smoke_path.read_bytes() + b"\n")

    with pytest.raises(
        RuntimeError,
        match="run-state validation does not bind the current local inference smoke",
    ):
        require_validated_llama_runtime_binding(
            run,  # type: ignore[arg-type]
            runtime_probe=lambda: expected,
        )


def test_validated_runtime_binding_rejects_validation_file_replacement(
    tmp_path: Path,
) -> None:
    run = _Run(tmp_path / "run")
    expected = _native_runtime("a")
    _write_local_smoke(run, expected)
    validation_path = run.root / "preflight" / "validation.json"
    validation_path.write_bytes(validation_path.read_bytes() + b"\n")

    with pytest.raises(
        RuntimeError,
        match="run-state validation does not bind the current local inference smoke",
    ):
        require_validated_llama_runtime_binding(
            run,  # type: ignore[arg-type]
            runtime_probe=lambda: expected,
        )


def test_validated_runtime_binding_rejects_invalid_validation_canonical_digest(
    tmp_path: Path,
) -> None:
    run = _Run(tmp_path / "run")
    expected = _native_runtime("a")
    _write_local_smoke(run, expected)
    validation_path = run.root / "preflight" / "validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    validation["schema_version"] = 999
    validation_path.write_text(json.dumps(validation), encoding="utf-8")
    # Even if the mutable test double's state is changed to match these bytes,
    # the record's own canonical seal must still reject the alteration.
    run._state["validation_record_sha256"] = hashlib.sha256(
        validation_path.read_bytes()
    ).hexdigest()

    with pytest.raises(
        RuntimeError,
        match="preflight validation record canonical digest is invalid",
    ):
        require_validated_llama_runtime_binding(
            run,  # type: ignore[arg-type]
            runtime_probe=lambda: expected,
        )
