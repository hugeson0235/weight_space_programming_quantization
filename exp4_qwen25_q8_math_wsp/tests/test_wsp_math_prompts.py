from pathlib import Path

from wsp_quant.wsp_math_config import load_math_study_config
from wsp_quant.wsp_math_prompts import STABLE_INSTRUCTIONS, stable_prompt_sha256, trajectory_prompt

ROOT = Path(__file__).resolve().parents[1]


def test_stable_prefix_excludes_hidden_and_prior_feedback() -> None:
    lowered = STABLE_INSTRUCTIONS.lower()
    assert "ifeval" not in lowered
    assert "math-500" in lowered and "sealed" in lowered
    assert "prior experiment results" in lowered
    assert "no bf16" in lowered
    assert len(stable_prompt_sha256()) == 64


def test_trajectory_prompt_has_only_visible_manifest() -> None:
    config = load_math_study_config(ROOT / "configs" / "wsp_math_astra.yaml")
    condition = "gguf_q8_0"
    rendered = trajectory_prompt(
        config,
        condition=condition,
        run_id=f"{config.study_id}:{condition}:r1",
        quantization={"format": "GGUF_Q8_0"},
        visible_manifest={
            "gsm8k_train_count": 7473,
            "math_train_count": 7275,
            "gsm8k_train_sha256": "a" * 64,
            "math_train_sha256": "b" * 64,
            "practice_prompt_protocol_sha256": "c" * 64,
        },
    )
    assert "gguf_q8_0" in rendered
    assert "MATH-500" not in rendered
    assert "score" not in rendered.lower()
