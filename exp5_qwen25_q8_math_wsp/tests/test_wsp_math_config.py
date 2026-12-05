from pathlib import Path

import pytest
import yaml

from wsp_quant.wsp_math_config import CONDITIONS, MathConfigError, load_math_study_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "wsp_math_astra.yaml"


def test_frozen_math_config_loads() -> None:
    config = load_math_study_config(CONFIG)
    assert config.editor.model == "gpt-6.2-astra"
    assert config.editor.reasoning_effort == "max"
    assert config.rounds == 10
    assert CONDITIONS == ("gguf_q8_0",)
    assert tuple(item.name for item in config.artifacts) == CONDITIONS
    assert config.study_id == "qwen25-05b-q8-wsp-math-astra-20261129-v1"
    assert config.budget.expected_usd_low == 3
    assert config.budget.expected_usd_high == 5
    assert config.budget.conservative_usd == 6.5
    assert config.evaluation.gsm8k_samples == 2
    assert config.evaluation.math500_samples == 4
    assert len(config.fingerprint) == 64


def _mutated(tmp_path: Path, mutate) -> Path:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    mutate(raw)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "mutate",
    [
        lambda raw: raw["editor"].update(model="gpt-6.2-sol"),
        lambda raw: raw["trajectories"].update(rounds=9),
        lambda raw: raw["trajectories"]["conditions"].pop(),
        lambda raw: raw["evaluation"].update(horizons=[0, 5, 10]),
        lambda raw: raw["data"]["visible_only"].update(ifeval={}),
        lambda raw: raw["budget"].update(subexperiment_cap_usd=31),
    ],
)
def test_frozen_invariants_reject_mutation(tmp_path: Path, mutate) -> None:
    with pytest.raises(MathConfigError):
        load_math_study_config(_mutated(tmp_path, mutate))


def test_request_guard_is_stricly_below_provider_limit() -> None:
    config = load_math_study_config(CONFIG)
    assert config.editor.max_request_input_tokens < config.editor.provider_limit_input_tokens
