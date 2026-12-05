from __future__ import annotations

import importlib.util
import json
import stat
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = ROOT / "scripts/run_exp8_p10c_qwen25_q8.py"
    spec = importlib.util.spec_from_file_location("exp8_repro_operator_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Snapshot:
    spent_usd = Decimal("15.5")
    reserved_usd = Decimal("0")
    committed_usd = Decimal("15.5")
    experiment_spent_usd = Decimal("0.25")
    experiment_reserved_usd = Decimal("0")
    experiment_committed_usd = Decimal("0.25")
    active_reservations = 0


class _Budget:
    app_stop_usd = Decimal("135")
    experiment_cap_usd = Decimal("30")

    def snapshot(self):
        return _Snapshot()


def _set_run_root(module, tmp_path: Path) -> Path:
    run_root = tmp_path / "run"
    (run_root / "private").mkdir(parents=True)
    module.RUN_ROOT = run_root
    module._budget_manager = lambda: _Budget()
    return run_root


def test_operator_is_pinned_to_fresh_v6_identity_and_course_credential() -> None:
    module = _load_module()
    expected = "exp8-p10c-qwen25-q8-reproduction-20261130-v6"
    assert module.EXPERIMENT_ID == expected
    assert module.RUN_ROOT.name == expected
    assert module.EDITOR_CREDENTIAL_SOURCE == "course"
    module._assert_pins()
    source_info = module.SOURCE_ARTIFACT.lstat()
    assert stat.S_IMODE(source_info.st_mode) == 0o400
    assert source_info.st_nlink == 1
    assert module._sha256(module.SOURCE_ARTIFACT) == module.SOURCE_SHA256
    bridge_info = module.BRIDGE_PATH.lstat()
    assert stat.S_IMODE(bridge_info.st_mode) == 0o400
    assert bridge_info.st_nlink == 1
    assert bridge_info.st_size == module.BRIDGE_SIZE
    assert module._sha256(module.BRIDGE_PATH) == module.BRIDGE_SHA256


def test_status_is_read_only_and_sanitized(tmp_path, monkeypatch, capsys) -> None:
    module = _load_module()
    run_root = _set_run_root(module, tmp_path)
    state = {
        "stage": "preflighted",
        "successful_passes": 0,
        "failed_forward_requests": 0,
        "python_executions": 0,
        "turn": 0,
        "source_sha256": module.SOURCE_SHA256,
        "final_checkpoint": None,
    }
    fake_run = SimpleNamespace(state=state)
    monkeypatch.setattr(module.Experiment8Run, "open", lambda config, budget: fake_run)
    monkeypatch.setattr(
        module,
        "load_openai_credentials",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("credential branch entered")),
    )
    assert module.main(["status"]) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["event"] == "status"
    assert value["stage"] == "preflighted"
    assert value["run_exists"] is True
    rendered = json.dumps(value).lower()
    assert "api_key" not in rendered
    assert "prompt" not in rendered
    assert "output" not in rendered
    assert not (run_root / "private/operator-cli.lock").exists()


def test_only_trajectory_loads_pinned_credentials_and_emits_hashes(
    tmp_path, monkeypatch, capsys
) -> None:
    module = _load_module()
    run_root = _set_run_root(module, tmp_path)
    final_sha = "1" * 64
    state = {
        "stage": "preflighted",
        "successful_passes": 0,
        "source_sha256": module.SOURCE_SHA256,
    }
    seen = []

    class _Run:
        @property
        def state(self):
            return state

        def execute_trajectory(self, credentials):
            seen.append(("execute", credentials))
            state.update(
                {
                    "stage": "frozen",
                    "successful_passes": 10,
                    "final_checkpoint": {"final_sha256": final_sha},
                }
            )
            return {"final_sha256": final_sha}

    fake_credentials = object()

    def load(path):
        seen.append(("load", path))
        return fake_credentials

    monkeypatch.setattr(module.Experiment8Run, "open", lambda config, budget: _Run())
    monkeypatch.setattr(module, "load_openai_credentials", load)
    assert module.main(["trajectory"]) == 0
    assert seen == [("load", module.DEFAULT_ENV_PATH), ("execute", fake_credentials)]
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["event"] for row in rows] == [
        "trajectory_start_or_resume",
        "trajectory_frozen",
    ]
    assert rows[-1]["final_sha256"] == final_sha
    assert rows[-1]["successful_passes"] == 10
    rendered = json.dumps(rows).lower()
    assert "credential" not in rendered
    assert "answer" not in rendered
    assert "prompt" not in rendered
    assert (run_root / "private/operator-cli.lock").stat().st_mode & 0o777 == 0o600


def test_formal_uses_integrated_lineage_gate_without_credentials(
    tmp_path, monkeypatch, capsys
) -> None:
    module = _load_module()
    run_root = _set_run_root(module, tmp_path)
    source = run_root / "model" / module.SOURCE_FILENAME
    edited = run_root / "frozen" / module.SOURCE_FILENAME
    source.parent.mkdir()
    edited.parent.mkdir()
    source.write_bytes(b"source")
    edited.write_bytes(b"edited")
    source.chmod(0o400)
    edited.chmod(0o400)
    final_sha = module._sha256(edited)
    output_root = run_root / "private" / module.FORMAL_OUTPUT_ROOT_NAME
    state = {
        "stage": "frozen",
        "successful_passes": 10,
        "final_checkpoint": {"final_sha256": final_sha},
    }
    captured = []

    class _Run:
        def __init__(self):
            self.state = state
            self.paths = SimpleNamespace(source=source, frozen=edited.parent)
            self.config = SimpleNamespace(run_seed=20261130)

        def run_formal_suite(self):
            captured.append("integrated_lineage_gate")
            output_root.mkdir(parents=True)
            (output_root / "suite_summary.json").write_text("{}\n", encoding="utf-8")
            return {
                "status": "complete_with_explicit_missing_results",
                "available_benchmarks_complete": 6,
                "completed_samples_per_arm": 10144,
            }

    fake_run = _Run()
    monkeypatch.setattr(module.Experiment8Run, "open", lambda config, budget: fake_run)
    monkeypatch.setattr(
        module,
        "load_openai_credentials",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("credentials loaded")),
    )

    assert module.main(["formal"]) == 0
    assert captured == ["integrated_lineage_gate"]
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[-1]["event"] == "formal_complete"
    assert rows[-1]["samples_per_arm"] == 10144
