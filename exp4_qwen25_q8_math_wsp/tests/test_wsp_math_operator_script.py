from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from wsp_quant.wsp_math_run import MathRunStage

ROOT = Path(__file__).resolve().parents[1]


def _load_operator_module():
    path = ROOT / "scripts" / "run_wsp_math_astra_v1.py"
    spec = importlib.util.spec_from_file_location("wsp_math_operator_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_command_is_post_evaluation_and_emits_only_sanitized_metadata(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    module = _load_operator_module()
    run_root = tmp_path / "run"
    run_root.mkdir()
    run = SimpleNamespace(root=run_root, stage=MathRunStage.EVALUATED)
    config = SimpleNamespace(study_id="fixture-study")
    calls: list[str] = []

    class _RunOpener:
        @staticmethod
        def open(value):
            assert value is config
            return run

    def write_report(value):
        assert value is run
        calls.append("report")
        directory = run_root / "reports"
        directory.mkdir()
        json_path = directory / "wsp-math-q8-final.json"
        markdown_path = directory / "wsp-math-q8-final.md"
        json_path.write_text('{"safe":true}\n', encoding="utf-8")
        markdown_path.write_text("# safe\n", encoding="utf-8")
        run.stage = MathRunStage.REPORTED
        return json_path, markdown_path

    def forbidden(*args, **kwargs):
        raise AssertionError("report command entered a credential, editor, or evaluator path")

    monkeypatch.setattr(module, "load_math_study_config", lambda path: config)
    monkeypatch.setattr(module, "MathStudyRun", _RunOpener)
    monkeypatch.setattr(module, "write_wsp_math_report", write_report)
    monkeypatch.setattr(module, "load_openai_credentials", forbidden)
    monkeypatch.setattr(module, "execute_paid_trajectory", forbidden)
    monkeypatch.setattr(module, "run_preregistered_formal_evaluation", forbidden)

    assert module.main(["report", "--config", str(tmp_path / "config.yaml")]) == 0
    assert calls == ["report"]
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0] == {"event": "report_start_or_resume", "stage": "evaluated"}
    assert set(rows[1]) == {
        "event",
        "report_json",
        "report_json_sha256",
        "report_markdown",
        "report_markdown_sha256",
        "stage",
    }
    assert rows[1]["event"] == "report_complete"
    assert rows[1]["report_json"] == "reports/wsp-math-q8-final.json"
    assert rows[1]["report_markdown"] == "reports/wsp-math-q8-final.md"
    assert rows[1]["stage"] == "reported"
    rendered = json.dumps(rows, sort_keys=True).lower()
    assert "credential" not in rendered
    assert "api_key" not in rendered
    assert "raw_output" not in rendered

