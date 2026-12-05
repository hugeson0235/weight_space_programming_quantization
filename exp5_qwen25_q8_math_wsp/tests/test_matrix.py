from pathlib import Path

from wsp_quant.inference import ChatMessage, GenerationResult
from wsp_quant.matrix import run_local_matrix
from wsp_quant.probes import ProbeCase


class Backend:
    name = "fake"

    def generate(self, conversations, settings):
        return [GenerationResult("42", 2, 1, 0.25, "stop") for _ in conversations]


def test_matrix_materializes_one_condition(tmp_path: Path) -> None:
    case = ProbeCase(
        "x",
        "gsm8k",
        (ChatMessage("user", "answer"),),
        lambda output: output == "42",
    )
    summaries = run_local_matrix({"bf16": Backend}, [case], tmp_path)
    assert summaries[0].task_accuracy["gsm8k"] == 1.0
    assert (tmp_path / "bf16.jsonl").is_file()
    assert (tmp_path / "matrix-summary.json").is_file()
