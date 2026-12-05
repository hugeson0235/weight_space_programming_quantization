from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from wsp_quant.config import file_sha256
from wsp_quant.exp8_repro import forward
from wsp_quant.inference import GenerationResult


class FakeSession:
    def __init__(
        self,
        path: Path,
        calls: list[tuple[Path, forward.GenerationJob, int]],
        *,
        prompt_tokens: int = 100,
        fail: bool = False,
    ) -> None:
        self.path = path
        self.calls = calls
        self.prompt_tokens = prompt_tokens
        self.fail = fail
        self.closed = False

    def prompt_token_count(self, user_prompt: str) -> int:
        del user_prompt
        return self.prompt_tokens

    def generate(
        self, job: forward.GenerationJob, *, effective_max_tokens: int
    ) -> GenerationResult:
        self.calls.append((self.path, job, effective_max_tokens))
        if self.fail:
            raise RuntimeError("synthetic inference failure")
        return GenerationResult(
            text="reasoning... \\boxed{2}",
            prompt_tokens=self.prompt_tokens,
            generated_tokens=7,
            latency_seconds=0.01,
            finish_reason="stop",
            peak_memory_bytes=None,
        )

    def close(self) -> None:
        self.closed = True


class FakeFactory:
    def __init__(self, *, prompt_tokens: int = 100, fail: bool = False) -> None:
        self.prompt_tokens = prompt_tokens
        self.fail = fail
        self.calls: list[tuple[Path, forward.GenerationJob, int]] = []
        self.sessions: list[FakeSession] = []

    def __call__(self, path: Path) -> FakeSession:
        session = FakeSession(
            path,
            self.calls,
            prompt_tokens=self.prompt_tokens,
            fail=self.fail,
        )
        self.sessions.append(session)
        return session


def _install_tiny_native_llama(monkeypatch: pytest.MonkeyPatch) -> type:
    class TinyNativeLlama:
        init_calls = 0
        eval_calls = 0
        close_calls = 0

        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            type(self).init_calls += 1
            self.scores = np.empty((0, 4), dtype=np.float32)

        def tokenize(self, value: bytes, *, add_bos: bool, special: bool) -> list[int]:
            del value, add_bos, special
            return [0, 1, 2]

        def reset(self) -> None:
            pass

        def eval(self, ids: list[int]) -> None:
            assert ids == [0, 1, 2]
            type(self).eval_calls += 1
            self.scores = np.asarray(
                [[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                dtype=np.float32,
            )

        def close(self) -> None:
            type(self).close_calls += 1

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=TinyNativeLlama))
    return TinyNativeLlama


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def forward_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    source = tmp_path / "source.gguf"
    edited = tmp_path / "edited.gguf"
    source.write_bytes(b"immutable source bytes")
    edited.write_bytes(b"edited artifact bytes")
    monkeypatch.setattr(forward, "SOURCE_SHA256", file_sha256(source))
    monkeypatch.setattr(
        forward,
        "score_math_answer",
        lambda raw_output, gold: {
            "correct": raw_output.endswith("\\boxed{2}") and gold == "2",
            "prediction": "2",
            "extraction_failed": False,
        },
    )
    practice = tmp_path / "practice"
    practice.mkdir()
    _write_jsonl(
        practice / "gsm8k_train.jsonl",
        [
            {
                "id": "gsm8k_train_0",
                "source": "gsm8k",
                "problem": "What is one plus one?",
                "answer": "2",
                "solution": "One plus one is two.",
            }
        ],
    )
    _write_jsonl(
        practice / "math_train.jsonl",
        [
            {
                "id": "math_train_algebra_0",
                "source": "math",
                "problem": "Compute $1+1$.",
                "answer": "2",
                "solution": "$1+1=2$.",
            }
        ],
    )
    _write_jsonl(
        practice / "aime.jsonl",
        [
            {
                "id": "aime_2000-1",
                "source": "aime",
                "problem": "Compute $1+1$.",
                "answer": "2",
            }
        ],
    )
    monkeypatch.setattr(
        forward,
        "PRACTICE_BINDINGS",
        {
            filename: (1, file_sha256(practice / filename))
            for filename in (
                "gsm8k_train.jsonl",
                "math_train.jsonl",
                "aime.jsonl",
            )
        },
    )
    work = tmp_path / "work"
    work.mkdir()
    return {
        "source": source,
        "edited": edited,
        "practice": practice,
        "work": work,
        "state": tmp_path / "state",
    }


def _make_tool(
    environment: dict[str, Any],
    factory: FakeFactory,
    checkpoints: list[str] | None = None,
    *,
    checkpoint: Any | None = None,
) -> forward.Experiment8ForwardTool:
    recorded = checkpoints if checkpoints is not None else []

    def default_checkpoint(name: str) -> dict[str, object]:
        recorded.append(name)
        return {"name": name, "sha256": file_sha256(environment["edited"])}

    return forward.Experiment8ForwardTool(
        state_root=environment["state"],
        work_root=environment["work"],
        practice_root=environment["practice"],
        source_path=environment["source"],
        edited_path=lambda: environment["edited"],
        edited_version=lambda: file_sha256(environment["edited"]),
        checkpoint=checkpoint or default_checkpoint,
        run_identity="fixed-test-trajectory",
        session_factory=factory,
    )


def _generation_request(model: str = "original") -> dict[str, object]:
    return {
        "type": "generate",
        "model": model,
        "problems": ["gsm8k_train_0"],
        "n": 1,
        "max_tokens": 32_768,
    }


def _teacher_forced_request() -> dict[str, object]:
    return {
        "type": "teacher_forced",
        "model": "original",
        "texts": ["one plus one"],
        "return": {"token_logprobs": True},
    }


def _set_large_test_filesystem(monkeypatch: pytest.MonkeyPatch) -> None:
    fragment_size = 4096
    monkeypatch.setattr(
        forward.os,
        "statvfs",
        lambda path: types.SimpleNamespace(
            f_bavail=(16 * 1024**3) // fragment_size,
            f_frsize=fragment_size,
            f_bsize=fragment_size,
        ),
    )


def test_first_success_is_pass_one_and_exactly_ten_are_allowed(
    forward_environment: dict[str, Any],
) -> None:
    checkpoints: list[str] = []
    tool = _make_tool(forward_environment, FakeFactory(), checkpoints)

    first = tool.dispatch(_generation_request())
    assert first["ok"] is True
    assert first["pass"] == 1
    assert tool.successful_passes == 1
    assert checkpoints == ["pass-01"]

    for expected_pass in range(2, 11):
        result = tool.dispatch(_generation_request())
        assert result["pass"] == expected_pass
    assert tool.successful_passes == 10
    assert checkpoints == [f"pass-{index:02d}" for index in range(1, 11)]
    with pytest.raises(forward.ForwardValidationError, match="ten successful"):
        tool.dispatch(_generation_request())
    assert len(list((forward_environment["state"] / "requests").glob("*.claimed.json"))) == 10


def test_validation_and_execution_failures_are_unmetered_and_leave_no_feedback(
    forward_environment: dict[str, Any],
) -> None:
    checkpoints: list[str] = []
    factory = FakeFactory(fail=True)
    tool = _make_tool(forward_environment, factory, checkpoints)

    invalid = tool.dispatch({**_generation_request(), "problems": ["heldout_or_unknown"]})
    assert invalid["ok"] is False
    assert "unknown practice id" in str(invalid["error"])
    failed_inference = tool.dispatch(_generation_request())
    assert failed_inference["ok"] is False
    assert "synthetic inference failure" in str(failed_inference["error"])
    assert tool.successful_passes == 0
    assert tool.failed_requests == 2
    assert checkpoints == []
    assert not list(forward_environment["work"].glob("gen_*.jsonl"))
    assert all(session.closed for session in factory.sessions)

    factory.fail = False
    success = tool.dispatch(_generation_request())
    assert success["pass"] == 1
    assert tool.successful_passes == 1


def test_generation_publication_capacity_failure_is_unmetered_and_unpublished(
    forward_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = FakeFactory()
    fragment_size = 4096
    monkeypatch.setattr(
        forward.os,
        "statvfs",
        lambda path: types.SimpleNamespace(
            f_bavail=forward.GENERATION_DISK_RETAINED_FREE_BYTES // fragment_size,
            f_frsize=fragment_size,
            f_bsize=fragment_size,
        ),
    )
    checkpoints: list[str] = []
    tool = _make_tool(forward_environment, factory, checkpoints)

    result = tool.dispatch(_generation_request())

    assert result["ok"] is False
    assert "generation output lacks required filesystem capacity" in str(result["error"])
    assert len(factory.calls) == 1
    assert tool.successful_passes == 0
    assert tool.failed_requests == 1
    assert checkpoints == []
    assert not list(forward_environment["work"].glob("gen_*.jsonl"))


@pytest.mark.parametrize("request_kind", ["generate", "teacher_forced"])
@pytest.mark.parametrize("commit_stage", ["private_result", "done"])
def test_publication_is_removed_immediately_when_durable_commit_fails(
    forward_environment: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    request_kind: str,
    commit_stage: str,
) -> None:
    _set_large_test_filesystem(monkeypatch)
    if request_kind == "teacher_forced":
        _install_tiny_native_llama(monkeypatch)
        request = _teacher_forced_request()
        visible_path = forward_environment["work"] / "fwd_1"
    else:
        request = _generation_request()
        visible_path = forward_environment["work"] / "gen_1.jsonl"
    tool = _make_tool(forward_environment, FakeFactory())
    original_atomic_json = forward._atomic_json
    private_path = forward_environment["state"] / "private_results" / "fwd_1.json"
    done_path = forward_environment["state"] / "requests" / "fwd_1.done.json"
    observed = {"failed": False, "visible_before_failure": False}

    def injected_atomic_json(path: Path, value: object, *, mode: int = 0o600) -> None:
        is_private_target = commit_stage == "private_result" and path == private_path
        is_success_done_target = (
            commit_stage == "done"
            and path == done_path
            and isinstance(value, dict)
            and value.get("ok") is True
        )
        if not observed["failed"] and (is_private_target or is_success_done_target):
            observed["failed"] = True
            observed["visible_before_failure"] = visible_path.exists()
            # Model the hardest atomic-write failure: rename completed, then
            # the durability/fsync step reported failure.
            original_atomic_json(path, value, mode=mode)
            raise OSError(f"injected {commit_stage} durability failure")
        original_atomic_json(path, value, mode=mode)

    monkeypatch.setattr(forward, "_atomic_json", injected_atomic_json)
    result = tool.dispatch(request)

    assert observed == {"failed": True, "visible_before_failure": True}
    assert result["ok"] is False
    assert "ForwardCommitError" in str(result["error"])
    assert tool.successful_passes == 0
    assert tool.failed_requests == 1
    assert not visible_path.exists()
    assert not private_path.exists()
    done = json.loads(done_path.read_text(encoding="utf-8"))
    assert done["ok"] is False
    assert "pass" not in done

    replay_calls = {"count": 0}

    def forbidden_native(*args: Any, **kwargs: Any) -> dict[str, object]:
        del args, kwargs
        replay_calls["count"] += 1
        raise AssertionError("failed commit must not replay inference")

    monkeypatch.setattr(forward, "_native_teacher_forced", forbidden_native)
    reopened_factory = FakeFactory()
    reopened = _make_tool(forward_environment, reopened_factory)
    assert reopened.successful_passes == 0
    assert reopened.failed_requests == 1
    assert replay_calls["count"] == 0
    assert reopened_factory.calls == []
    assert not visible_path.exists()


def test_paired_generation_reuses_seeds_and_applies_mechanical_context_cap(
    forward_environment: dict[str, Any],
) -> None:
    factory = FakeFactory(prompt_tokens=321)
    tool = _make_tool(forward_environment, factory)

    result = tool.dispatch(_generation_request("both"))

    assert result["pass"] == 1
    assert "private_result_sha256" not in result
    assert len(factory.calls) == 2
    original_call, edited_call = factory.calls
    assert original_call[0] == forward_environment["source"]
    assert edited_call[0] == forward_environment["edited"]
    assert original_call[1].seed == edited_call[1].seed
    assert original_call[1].item_key == edited_call[1].item_key
    assert original_call[2] == edited_call[2] == 32_768 - 321
    assert "artifact_versions" not in result
    assert "repetition" not in result["original"]
    assert "repetition" not in result["edited"]
    private = json.loads(
        (
            forward_environment["state"] / "private_results" / "fwd_1.json"
        ).read_text(encoding="utf-8")
    )
    private_path = forward_environment["state"] / "private_results" / "fwd_1.json"
    done = json.loads(
        (
            forward_environment["state"] / "requests" / "fwd_1.done.json"
        ).read_text(encoding="utf-8")
    )
    assert done["private_result_sha256"] == file_sha256(private_path)
    assert private["artifact_versions"]["original"] == forward.SOURCE_SHA256
    assert private["artifact_versions"]["edited"] == file_sha256(
        forward_environment["edited"]
    )
    assert private["actual_generations_per_model"] == 1
    assert (forward_environment["work"] / "gen_1_original.jsonl").is_file()
    assert (forward_environment["work"] / "gen_1_edited.jsonl").is_file()
    visible = json.loads(
        (forward_environment["work"] / "gen_1_original.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert set(visible) == {"id", "source", "samples"}
    assert set(visible["samples"][0]) == {"text", "answer", "correct", "tokens", "cut"}
    assert "telemetry" not in visible["samples"][0]


def test_context_overflow_and_paired_size_cap_fail_before_a_pass(
    forward_environment: dict[str, Any],
) -> None:
    factory = FakeFactory(prompt_tokens=32_768)
    tool = _make_tool(forward_environment, factory)

    context_failure = tool.dispatch(_generation_request())
    assert context_failure["ok"] is False
    assert "fills the context" in str(context_failure["error"])
    assert tool.successful_passes == 0

    prompts = [f"prompt {index}" for index in range(257)]
    size_failure = tool.dispatch(
        {"type": "generate", "model": "both", "prompts": prompts, "n": 1}
    )
    assert size_failure["ok"] is False
    assert "256-per-model cap" in str(size_failure["error"])
    assert tool.successful_passes == 0
    # The size check happens before either native model is opened.
    assert len(factory.sessions) == 1


def test_restart_marks_orphan_claim_failed_and_removes_partial_output(
    forward_environment: dict[str, Any],
) -> None:
    requests = forward_environment["state"] / "requests"
    requests.mkdir(parents=True)
    (requests / "fwd_1.claimed.json").write_text("{}\n", encoding="utf-8")
    partial = forward_environment["work"] / "gen_1_original.jsonl"
    partial.write_text("secret partial feedback\n", encoding="utf-8")

    tool = _make_tool(forward_environment, FakeFactory())

    assert tool.successful_passes == 0
    assert tool.failed_requests == 1
    assert not partial.exists()
    done = json.loads((requests / "fwd_1.done.json").read_text(encoding="utf-8"))
    assert done["ok"] is False
    assert "no pass consumed" in done["error"]
    result = tool.dispatch(_generation_request())
    assert result["pass"] == 1
    assert (requests / "fwd_2.done.json").is_file()


def test_restart_recovers_checkpoint_after_done_was_committed(
    forward_environment: dict[str, Any],
) -> None:
    def crashing_checkpoint(name: str) -> dict[str, object]:
        assert name == "pass-01"
        raise RuntimeError("checkpoint process crashed")

    first_tool = _make_tool(
        forward_environment,
        FakeFactory(),
        checkpoint=crashing_checkpoint,
    )
    with pytest.raises(RuntimeError, match="checkpoint process crashed"):
        first_tool.dispatch(_generation_request())
    done = json.loads(
        (
            forward_environment["state"] / "requests" / "fwd_1.done.json"
        ).read_text(encoding="utf-8")
    )
    assert done["ok"] is True
    assert done["pass"] == 1

    recovered: list[str] = []
    second_tool = _make_tool(forward_environment, FakeFactory(), recovered)
    assert second_tool.successful_passes == 1
    assert recovered == ["pass-01"]
    marker = json.loads(
        (
            forward_environment["state"] / "requests" / "fwd_1.checkpoint.json"
        ).read_text(encoding="utf-8")
    )
    assert marker["pass"] == 1


def test_teacher_forced_crash_before_done_is_cleaned_on_reopen_without_replay(
    forward_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_large_test_filesystem(monkeypatch)
    _install_tiny_native_llama(monkeypatch)
    tool = _make_tool(forward_environment, FakeFactory())
    original_atomic_json = forward._atomic_json
    done_path = forward_environment["state"] / "requests" / "fwd_1.done.json"
    crashed = {"value": False}

    def crashing_atomic_json(path: Path, value: object, *, mode: int = 0o600) -> None:
        if (
            not crashed["value"]
            and path == done_path
            and isinstance(value, dict)
            and value.get("ok") is True
        ):
            crashed["value"] = True
            raise KeyboardInterrupt("simulated process death before done commit")
        original_atomic_json(path, value, mode=mode)

    monkeypatch.setattr(forward, "_atomic_json", crashing_atomic_json)
    with pytest.raises(KeyboardInterrupt, match="simulated process death"):
        tool.dispatch(_teacher_forced_request())
    assert (forward_environment["work"] / "fwd_1").is_dir()
    assert not done_path.exists()

    replay_calls = {"count": 0}

    def forbidden_native(*args: Any, **kwargs: Any) -> dict[str, object]:
        del args, kwargs
        replay_calls["count"] += 1
        raise AssertionError("reopen must not replay interrupted inference")

    monkeypatch.setattr(forward, "_native_teacher_forced", forbidden_native)
    reopened = _make_tool(forward_environment, FakeFactory())
    assert reopened.successful_passes == 0
    assert reopened.failed_requests == 1
    assert replay_calls["count"] == 0
    assert not (forward_environment["work"] / "fwd_1").exists()
    assert not (
        forward_environment["state"] / "private_results" / "fwd_1.json"
    ).exists()
    done = json.loads(done_path.read_text(encoding="utf-8"))
    assert done["ok"] is False


def test_teacher_forced_done_commit_recovers_checkpoint_without_replay(
    forward_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_large_test_filesystem(monkeypatch)
    _install_tiny_native_llama(monkeypatch)

    def crashing_checkpoint(name: str) -> dict[str, object]:
        assert name == "pass-01"
        raise RuntimeError("checkpoint process crashed")

    first = _make_tool(
        forward_environment,
        FakeFactory(),
        checkpoint=crashing_checkpoint,
    )
    with pytest.raises(RuntimeError, match="checkpoint process crashed"):
        first.dispatch(_teacher_forced_request())
    output = forward_environment["work"] / "fwd_1"
    hashes_before = {
        path.name: forward._sparse_file_sha256(path) for path in output.iterdir()
    }

    def forbidden_native(*args: Any, **kwargs: Any) -> dict[str, object]:
        del args, kwargs
        raise AssertionError("committed teacher-forced pass must not replay")

    monkeypatch.setattr(forward, "_native_teacher_forced", forbidden_native)
    recovered: list[str] = []
    reopened = _make_tool(forward_environment, FakeFactory(), recovered)
    assert reopened.successful_passes == 1
    assert recovered == ["pass-01"]
    assert hashes_before == {
        path.name: forward._sparse_file_sha256(path) for path in output.iterdir()
    }


@pytest.mark.parametrize(
    ("tamper", "message"),
    [("sparse_hash", "sparse hash changed"), ("file_set", "file set changed")],
)
def test_teacher_forced_committed_tamper_fails_closed_without_replay(
    forward_environment: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
    message: str,
) -> None:
    _set_large_test_filesystem(monkeypatch)
    _install_tiny_native_llama(monkeypatch)
    tool = _make_tool(forward_environment, FakeFactory())
    result = tool.dispatch(_teacher_forced_request())
    assert result["pass"] == 1
    output = forward_environment["work"] / "fwd_1"
    if tamper == "sparse_hash":
        input_ids = output / "input_ids.npy"
        with input_ids.open("r+b") as handle:
            handle.seek(128)
            original = handle.read(1)
            handle.seek(128)
            handle.write(bytes([original[0] ^ 1]))
            handle.flush()
            forward.os.fsync(handle.fileno())
    else:
        (output / "unexpected.bin").write_bytes(b"tamper")

    replay_calls = {"count": 0}

    def forbidden_native(*args: Any, **kwargs: Any) -> dict[str, object]:
        del args, kwargs
        replay_calls["count"] += 1
        raise AssertionError("tampered committed output must not replay")

    monkeypatch.setattr(forward, "_native_teacher_forced", forbidden_native)
    with pytest.raises(forward.ForwardToolError, match=message):
        _make_tool(forward_environment, FakeFactory())
    assert replay_calls["count"] == 0


def test_teacher_forced_rejects_thinking_mode_without_loading_model(
    forward_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> dict[str, object]:
        del args, kwargs
        raise AssertionError("native model should not be called")

    monkeypatch.setattr(forward, "_native_teacher_forced", forbidden)
    tool = _make_tool(forward_environment, FakeFactory())
    result = tool.dispatch(
        {
            "type": "teacher_forced",
            "model": "original",
            "texts": ["one plus one"],
            "enable_thinking": True,
            "return": {"token_logprobs": True},
        }
    )
    assert result["ok"] is False
    assert "no Qwen3.5 thinking-template" in str(result["error"])
    assert tool.successful_passes == 0


def test_teacher_forced_failure_cleans_private_and_visible_partial_outputs(
    forward_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_native(
        model_path: Path,
        *,
        output_dir: Path,
        texts: Any,
        chats: Any,
        token_logprobs: bool,
        topk: int,
    ) -> dict[str, object]:
        del model_path, texts, chats, token_logprobs, topk
        output_dir.mkdir(parents=True)
        (output_dir / "partial.npy").write_bytes(b"partial")
        raise RuntimeError("native failure")

    monkeypatch.setattr(forward, "_native_teacher_forced", failing_native)
    tool = _make_tool(forward_environment, FakeFactory())
    result = tool.dispatch(
        {
            "type": "teacher_forced",
            "model": "original",
            "texts": ["one plus one"],
            "return": {"token_logprobs": True},
        }
    )
    assert result["ok"] is False
    assert tool.successful_passes == 0
    assert not (forward_environment["work"] / "fwd_1").exists()
    assert not (forward_environment["state"] / "staging" / "fwd_1").exists()


def test_teacher_forced_disk_admission_rejects_before_output_or_inference(
    forward_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_llama = _install_tiny_native_llama(monkeypatch)
    fragment_size = 4096
    one_pass_bound = forward._teacher_forced_max_physical_retained_bytes(fragment_size)
    # This could retain one maximum-size pass, but not all ten legal passes.
    available_bytes = forward.TF_DISK_RETAINED_FREE_BYTES + one_pass_bound
    monkeypatch.setattr(
        forward.os,
        "statvfs",
        lambda path: types.SimpleNamespace(
            f_bavail=available_bytes // fragment_size,
            f_frsize=fragment_size,
            f_bsize=fragment_size,
        ),
    )
    tool = _make_tool(forward_environment, FakeFactory())

    result = tool.dispatch(
        {
            "type": "teacher_forced",
            "model": "original",
            "texts": ["one plus one"],
            "return": {"token_logprobs": True},
        }
    )

    assert result["ok"] is False
    assert "lacks required filesystem capacity" in str(result["error"])
    assert tool.successful_passes == 0
    assert tool.failed_requests == 1
    assert tiny_llama.init_calls == 0
    assert tiny_llama.eval_calls == 0
    assert tiny_llama.close_calls == 0
    assert not (forward_environment["work"] / "fwd_1").exists()
    assert not (forward_environment["state"] / "staging" / "fwd_1").exists()


def test_teacher_forced_disk_admission_covers_ten_maximal_teacher_forced_passes(
    forward_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_llama = _install_tiny_native_llama(monkeypatch)
    fragment_size = 4096
    per_pass_bound = forward._teacher_forced_max_physical_retained_bytes(fragment_size)
    available = {"bytes": 0}
    monkeypatch.setattr(
        forward.os,
        "statvfs",
        lambda path: types.SimpleNamespace(
            f_bavail=available["bytes"] // fragment_size,
            f_frsize=fragment_size,
            f_bsize=fragment_size,
        ),
    )
    tool = _make_tool(forward_environment, FakeFactory())

    request = {
        "type": "teacher_forced",
        "model": "original",
        "texts": ["one plus one"],
        "return": {"token_logprobs": True},
    }
    for expected_pass in range(1, 11):
        remaining_passes = 11 - expected_pass
        available["bytes"] = (
            forward.TF_DISK_RETAINED_FREE_BYTES
            + remaining_passes * per_pass_bound
        )
        result = tool.dispatch(request)
        assert result["ok"] is True
        assert result["pass"] == expected_pass
        assert "private_result_sha256" not in result

    assert tool.successful_passes == 10
    assert tiny_llama.init_calls == 10
    assert tiny_llama.eval_calls == 10
    assert tiny_llama.close_calls == 10
    output = forward_environment["work"] / "fwd_1"
    assert (output / "input_ids.npy").is_file()
    assert (output / "token_logprobs.npy").is_file()
    assert (output / "meta.json").is_file()
    private_path = forward_environment["state"] / "private_results" / "fwd_10.json"
    done = json.loads(
        (
            forward_environment["state"] / "requests" / "fwd_10.done.json"
        ).read_text(encoding="utf-8")
    )
    assert done["private_result_sha256"] == file_sha256(private_path)


def test_teacher_forced_six_gib_cap_includes_npy_headers_without_materializing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = 699
    width = 30_318
    topk = 37
    logical_npy_bytes = forward._teacher_forced_logical_npy_bytes(
        rows=rows,
        width=width,
        token_logprobs=True,
        topk=topk,
    )
    assert logical_npy_bytes == forward.MAX_TF_OUTPUT_BYTES + 500
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"fake")

    class LengthOnlyLlama:
        eval_calls = 0

        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.tokenize_calls = 0

        def tokenize(self, value: bytes, *, add_bos: bool, special: bool) -> list[int]:
            del value, add_bos, special
            self.tokenize_calls += 1
            return [0] * (width if self.tokenize_calls == 1 else 1)

        def reset(self) -> None:
            pass

        def eval(self, ids: list[int]) -> None:
            del ids
            type(self).eval_calls += 1
            raise AssertionError("logical cap must reject before inference")

        def close(self) -> None:
            pass

    monkeypatch.setitem(
        sys.modules,
        "llama_cpp",
        types.SimpleNamespace(Llama=LengthOnlyLlama),
    )
    output = tmp_path / "near_cap"
    with pytest.raises(forward.ForwardValidationError, match="exceed 6 GiB"):
        forward._native_teacher_forced(
            model,
            output_dir=output,
            texts=["long", *["short"] * (rows - 1)],
            chats=None,
            token_logprobs=True,
            topk=topk,
        )
    assert LengthOnlyLlama.eval_calls == 0
    assert not output.exists()


def test_teacher_forced_six_gib_cap_includes_meta_json_and_cleans_output(
    forward_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_large_test_filesystem(monkeypatch)
    _install_tiny_native_llama(monkeypatch)
    npy_bytes = forward._teacher_forced_logical_npy_bytes(
        rows=1,
        width=3,
        token_logprobs=True,
        topk=0,
    )
    monkeypatch.setattr(forward, "MAX_TF_OUTPUT_BYTES", npy_bytes + 1)
    tool = _make_tool(forward_environment, FakeFactory())

    result = tool.dispatch(_teacher_forced_request())

    assert result["ok"] is False
    assert "output tree would exceed" in str(result["error"])
    assert tool.successful_passes == 0
    assert not (forward_environment["work"] / "fwd_1").exists()
    assert not (forward_environment["state"] / "staging" / "fwd_1").exists()


def test_teacher_forced_sparse_zero_padding_preserves_shapes_values_and_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"fake")
    long_ids = [index % 4 for index in range(forward.MODEL_CONTEXT_TOKENS)]

    class UnevenLlama:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.scores = np.empty((0, 4), dtype=np.float32)

        def tokenize(self, value: bytes, *, add_bos: bool, special: bool) -> list[int]:
            del add_bos, special
            return [0, 1, 2] if value == b"short" else list(long_ids)

        def reset(self) -> None:
            pass

        def eval(self, ids: list[int]) -> None:
            base = np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
            self.scores = np.tile(base, (len(ids), 1))

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=UnevenLlama))
    output = tmp_path / "tf_sparse"

    result = forward._native_teacher_forced(
        model,
        output_dir=output,
        texts=["short", "long"],
        chats=None,
        token_logprobs=True,
        topk=2,
    )

    assert result["lengths"] == [3, forward.MODEL_CONTEXT_TOKENS]
    logical_bytes = sum(path.stat().st_size for path in output.glob("*.npy"))
    assert logical_bytes == forward._teacher_forced_logical_npy_bytes(
        rows=2,
        width=forward.MODEL_CONTEXT_TOKENS,
        token_logprobs=True,
        topk=2,
    )
    sparse_hashes = {
        path: forward._sparse_file_sha256(path) for path in output.glob("*.npy")
    }
    physical_bytes = forward._physical_retained_bytes(output)
    assert physical_bytes < logical_bytes
    fragment_size = output.stat().st_blksize
    assert physical_bytes <= forward._teacher_forced_max_physical_retained_bytes(
        fragment_size
    )
    for path, sparse_hash in sparse_hashes.items():
        assert sparse_hash == file_sha256(path)

    input_ids = np.load(output / "input_ids.npy", mmap_mode="r")
    logprobs = np.load(output / "token_logprobs.npy", mmap_mode="r")
    topk_ids = np.load(output / "topk_ids.npy", mmap_mode="r")
    topk_logprobs = np.load(output / "topk_logprobs.npy", mmap_mode="r")
    assert input_ids.shape == (2, forward.MODEL_CONTEXT_TOKENS)
    np.testing.assert_array_equal(input_ids[0, :3], [0, 1, 2])
    np.testing.assert_array_equal(input_ids[1], long_ids)
    assert np.all(input_ids[0, 3:] == 0)
    assert np.all(logprobs[0, 2:] == 0.0)
    np.testing.assert_array_equal(topk_ids[0, :3], [[3, 2], [3, 2], [3, 2]])
    assert np.all(topk_ids[0, 3:] == 0)
    assert np.all(topk_logprobs[0, 3:] == 0.0)

    meta = json.loads((output / "meta.json").read_text(encoding="utf-8"))
    assert meta["right_padding_input_id"] == 0
    assert meta["right_padding_float"] == 0.0
    assert meta["sparse_right_padding"] is True


def test_native_teacher_forced_selects_diagonal_next_token_logprobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"fake")

    class FakeLlama:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.scores = np.empty((0, 4), dtype=np.float32)

        def tokenize(self, value: bytes, *, add_bos: bool, special: bool) -> list[int]:
            del value, add_bos, special
            return [0, 1, 2]

        def reset(self) -> None:
            pass

        def eval(self, ids: list[int]) -> None:
            assert ids == [0, 1, 2]
            self.scores = np.asarray(
                [[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                dtype=np.float32,
            )

        def close(self) -> None:
            pass

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    output = tmp_path / "tf"
    result = forward._native_teacher_forced(
        model,
        output_dir=output,
        texts=["ignored by fake tokenizer"],
        chats=None,
        token_logprobs=True,
        topk=2,
    )

    values = np.load(output / "token_logprobs.npy")
    first_normalizer = math.log(sum(math.exp(value) for value in (0.0, 1.0, 2.0, 3.0)))
    second_normalizer = math.log(sum(math.exp(value) for value in (3.0, 2.0, 1.0, 0.0)))
    np.testing.assert_allclose(
        values,
        np.asarray([[1.0 - first_normalizer, 1.0 - second_normalizer]], dtype=np.float32),
        rtol=1e-6,
    )
    assert result["lengths"] == [3]
    assert result["files"]["token_logprobs"] == [1, 2]
    assert json.loads((output / "meta.json").read_text(encoding="utf-8"))["native_q8"] is True
