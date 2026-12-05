from wsp_quant.inference import ChatMessage, GenerationResult
from wsp_quant.probes import (
    BalancedProbeRunner,
    ProbeCase,
    extract_gsm8k_number,
    gsm8k_score_function,
)


class Backend:
    name = "fake"

    def generate(self, conversations, settings):
        return [GenerationResult("The answer is 42", 3, 5, 0.1, "stop") for _ in conversations]


def test_gsm8k_flexible_number_extraction() -> None:
    assert extract_gsm8k_number("work... #### 1,024") == 1024
    assert gsm8k_score_function("#### 42")("answer: 42")


def test_balanced_probe_aggregates_tasks() -> None:
    messages = (ChatMessage("user", "x"),)
    gsm = [ProbeCase("g", "gsm8k", messages, lambda value: "42" in value, "42")]
    instruction = [ProbeCase("i", "ifeval", messages, lambda value: value.startswith("The"))]
    probe = BalancedProbeRunner(Backend(), gsm, instruction)
    result = probe.run_visible(0, 2)
    assert result["macro_accuracy"] == 1.0
    assert result["totals"] == {"gsm8k": 1, "ifeval": 1}


def test_balanced_probe_uses_task_limits_and_closes_backend() -> None:
    class TrackingBackend(Backend):
        def __init__(self) -> None:
            self.limits = []
            self.closed = False

        def generate(self, conversations, settings):
            self.limits.append(settings.max_new_tokens)
            return super().generate(conversations, settings)

        def close(self) -> None:
            self.closed = True

    backend = TrackingBackend()
    messages = (ChatMessage("user", "x"),)
    probe = BalancedProbeRunner(
        backend,
        [ProbeCase("g", "gsm8k", messages, lambda value: "42" in value)],
        [ProbeCase("i", "ifeval", messages, lambda value: value.startswith("The"))],
        task_max_new_tokens={"gsm8k": 768, "ifeval": 1280},
    )

    probe.run_visible(0, 2)
    probe.close()

    assert backend.limits == [768, 1280]
    assert backend.closed is True
