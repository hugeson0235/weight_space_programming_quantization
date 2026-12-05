from pathlib import Path

import pytest

from wsp_quant.config import ConfigError, load_model_config, load_study_config

ROOT = Path(__file__).resolve().parents[1]


def test_repository_configs_validate() -> None:
    study = load_study_config(ROOT / "configs" / "experiment.yaml")
    models = load_model_config(ROOT / "configs" / "models.yaml")

    assert study.editor.model == "gpt-6.2-sol"
    assert study.editor.protocol_version == "wsp-sol-v3"
    assert study.editor.tool_interaction_call_cap == 300
    assert study.editor.total_sequence_multiplier == 512
    assert study.budget.planned_total_usd == 87.75
    assert study.budget.absolute_limit_usd == 150.0
    assert study.phase_planned_cost_usd("pilot") == 7.5
    assert study.phase_planned_cost_usd("screen") == 60.0
    assert study.phase_planned_cost_usd("confirm") == 20.25
    assert study.checkpoint_measurements.horizons == (0, 10, 25, 50)
    assert study.checkpoint_measurements.measure_every_trajectory_on_crossing
    assert len(study.fingerprint) == 64
    assert len(models) == 11


def test_long_context_configuration_is_rejected(tmp_path: Path) -> None:
    original = (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    changed = original.replace(
        "max_request_input_tokens: 250000", "max_request_input_tokens: 250001"
    )
    path = tmp_path / "bad.yaml"
    path.write_text(changed, encoding="utf-8")

    with pytest.raises(ConfigError, match="250k"):
        load_study_config(path)


def test_all_ten_conditions_are_required_at_round_ten(tmp_path: Path) -> None:
    original = (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    changed = original.replace(
        "bf16, gguf_q2_k, gguf_q3_k_m, gguf_q4_k_m, gguf_q5_k_m, gguf_q6_k, ",
        "bf16, gguf_q2_k, gguf_q3_k_m, gguf_q4_k_m, gguf_q6_k, ",
        1,
    )
    path = tmp_path / "bad.yaml"
    path.write_text(changed, encoding="utf-8")

    with pytest.raises(ConfigError, match="all ten conditions"):
        load_study_config(path)


def test_screen_must_continue_the_pilot(tmp_path: Path) -> None:
    original = (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    changed = original.replace("    continues_from: pilot\n", "", 1)
    path = tmp_path / "bad.yaml"
    path.write_text(changed, encoding="utf-8")

    with pytest.raises(ConfigError, match="fresh trajectories"):
        load_study_config(path)


def test_checkpoint_measurement_contract_is_required(tmp_path: Path) -> None:
    original = (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    changed = original.replace("  horizons: [0, 10, 25, 50]", "  horizons: [0, 25, 50]")
    path = tmp_path / "bad.yaml"
    path.write_text(changed, encoding="utf-8")

    with pytest.raises(ConfigError, match="exactly 0, 10, 25, and 50"):
        load_study_config(path)


def test_nested_cost_total_cannot_drift(tmp_path: Path) -> None:
    original = (ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8")
    changed = original.replace("  planned_total: 87.75", "  planned_total: 88.00")
    path = tmp_path / "bad.yaml"
    path.write_text(changed, encoding="utf-8")

    with pytest.raises(ConfigError, match="nested incremental"):
        load_study_config(path)
