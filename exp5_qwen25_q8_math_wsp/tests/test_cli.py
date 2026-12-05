import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import wsp_quant.cli as cli_module
import wsp_quant.session as session_module
from wsp_quant.cli import main
from wsp_quant.session import EditorFactoryResult


def test_plan_command(capsys) -> None:
    assert main(["plan"]) == 0
    output = capsys.readouterr().out
    assert '"planned_total_usd": 87.75' in output
    assert '"combined_phase_caps_usd": 98.25' in output
    assert '"planned_incremental_usd": 7.5' in output
    assert '"planned_incremental_usd": 60.0' in output
    assert '"planned_incremental_usd": 20.25' in output
    assert (
        '"round_semantics": "one round is one successful target-model probe pass; '
        'checkpoints are cumulative"' in output
    )
    assert '"tool_interaction_call_cap": 300' in output
    assert '"max_sequences_per_probe_pass": 512' in output
    assert '"0": 30' in output
    assert '"10": 30' in output
    assert '"25": 30' in output
    assert '"50": 9' in output


def test_api_smoke_requires_execute() -> None:
    assert main(["api-smoke"]) == 1


def test_run_editor_forwards_opt_in_probe_sequence_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_run = SimpleNamespace(root=tmp_path)
    produced = EditorFactoryResult(
        toolbox=SimpleNamespace(),
        quantization={},
        baseline_metrics={},
    )
    evidence = tmp_path / "editor-session.json"
    observed: dict[str, object] = {}

    monkeypatch.setattr(cli_module, "StudyRun", lambda _path: fake_run)
    monkeypatch.setattr(cli_module, "_load_factory", lambda _specification: lambda **_kw: produced)

    def run_editor(*_args, **kwargs):
        observed.update(kwargs)
        evidence.write_text('{"checkpoint":null,"checkpoints":[]}\n', encoding="utf-8")
        return (
            SimpleNamespace(
                response_id="resp_test",
                usage=SimpleNamespace(as_dict=lambda: {}),
                cost_usd="0",
            ),
            evidence,
        )

    monkeypatch.setattr(cli_module, "run_editor_session", run_editor)
    assert (
        main(
            [
                "run-editor",
                str(tmp_path),
                "pilot",
                "gptq_int8",
                "1",
                "--target-rounds",
                "10",
                "--probe-sequence-cap",
                "128",
                "--execute",
            ]
        )
        == 0
    )
    assert observed["probe_sequence_cap"] == 128
    assert observed["target_rounds"] == 10
    assert json.loads(capsys.readouterr().out)["response_id"] == "resp_test"


def test_prepare_data_requires_execute(tmp_path: Path) -> None:
    assert main(["prepare-data", str(tmp_path / "data")]) == 1


def test_local_evidence_runners_require_execute(tmp_path: Path) -> None:
    missing_run = tmp_path / "run"
    assert main(["auxiliary-manifest", str(missing_run), "bf16"]) == 1
    assert main(["native-gates", str(missing_run)]) == 1
    assert main(["visible-baselines", str(missing_run)]) == 1
    assert (
        main(
            [
                "final-generate",
                str(missing_run),
                "gptq_int4",
                "quant_untouched",
                "gsm8k",
            ]
        )
        == 1
    )
    assert (
        main(
            [
                "final-score",
                str(missing_run),
                "gptq_int4",
                "quant_untouched",
                "gsm8k",
            ]
        )
        == 1
    )


def test_init_and_status(tmp_path: Path, capsys) -> None:
    run = tmp_path / "run"
    assert main(["init", str(run)]) == 0
    capsys.readouterr()
    assert main(["status", str(run)]) == 0
    assert '"stage": "preregistered"' in capsys.readouterr().out


def test_checkpoint_report_is_read_only_and_aggregate_only(tmp_path: Path, capsys) -> None:
    run = tmp_path / "run"
    assert main(["init", str(run)]) == 0
    capsys.readouterr()
    assert main(["checkpoint-report", str(run), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["checkpoint_rows"] == []
    assert payload["native_editability_gates"] == []
    assert payload["completeness"] == {
        "complete": False,
        "expected_total": 99,
        "observed_total": 0,
        "missing_total": 99,
        "unexpected_total": 0,
        "unresolved_expected": 9,
        "expected_by_horizon": {"0": 30, "10": 30, "25": 30, "50": 9},
        "observed_by_horizon": {"0": 0, "10": 0, "25": 0, "50": 0},
        "missing_by_horizon": {"0": 30, "10": 30, "25": 30, "50": 9},
        "unexpected_by_horizon": {"0": 0, "10": 0, "25": 0, "50": 0},
    }


def test_evaluate_checkpoint_uses_isolated_factory_and_cleans_after_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events: list[str] = []
    evidence = tmp_path / "checkpoint_evaluations" / "evidence.json"
    expected_factory = "wsp_quant.production:production_checkpoint_evaluation_toolbox_factory"
    fake_run = SimpleNamespace(root=tmp_path)
    produced = EditorFactoryResult(
        toolbox=SimpleNamespace(
            probes=SimpleNamespace(close=lambda: events.append("close")),
        ),
        quantization={},
        baseline_metrics={},
        cleanup=lambda: events.append(
            "cleanup-after-evidence" if evidence.is_file() else "cleanup-before-evidence"
        ),
    )

    monkeypatch.setattr(cli_module, "StudyRun", lambda _path: fake_run)

    def load_factory(specification: str):
        assert specification == expected_factory
        return lambda **_kwargs: produced

    monkeypatch.setattr(cli_module, "_load_factory", load_factory)

    def evaluate(*_args, **_kwargs):
        evidence.parent.mkdir()
        evidence.write_text('{"write_once":true}\n', encoding="utf-8")
        return evidence

    monkeypatch.setattr(session_module, "_evaluate_published_checkpoint", evaluate)

    assert (
        main(
            [
                "evaluate-checkpoint",
                str(tmp_path),
                "pilot",
                "gguf_q8_0",
                "1",
                "editor_checkpoints/session/round-0010.json",
            ]
        )
        == 0
    )
    assert events == ["close", "cleanup-after-evidence"]
    assert evidence.is_file()
    payload = json.loads(capsys.readouterr().out)
    assert payload["paid_api_calls"] == 0
