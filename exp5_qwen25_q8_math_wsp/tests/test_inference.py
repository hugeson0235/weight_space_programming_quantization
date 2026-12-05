from wsp_quant.inference import (
    ChatMessage,
    GenerationResult,
    assert_tokenizer_parity,
)


class FakeBackend:
    name = "fake"

    def __init__(self, suffix: list[int] | None = None) -> None:
        self.suffix = suffix or []

    def tokenize_chat(self, conversation):
        return [len(item.content) for item in conversation] + self.suffix


def test_generation_throughput() -> None:
    result = GenerationResult("x", 2, 10, 2.0, "stop")
    assert result.tokens_per_second == 5.0


def test_tokenizer_parity_gate() -> None:
    conversations = [[ChatMessage("user", "hello")]]
    assert assert_tokenizer_parity(FakeBackend(), FakeBackend(), conversations)["checked"] == 1
