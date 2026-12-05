import hashlib
import json
from pathlib import Path

import pytest

from wsp_quant.config import canonical_sha256, file_sha256
from wsp_quant.exp8_repro.formal import FORMAL_BENCHMARK_ORDER
from wsp_quant.exp8_repro.formal_runner import (
    AVAILABLE_BENCHMARKS,
    ArtifactBinding,
    CrashSafeSampleJournal,
    FormalRunnerError,
    FormalSuiteRunner,
    FrozenArtifactSet,
    paired_comparison,
    run_arm_records,
    scored_rows,
    summarize_arm,
)
from wsp_quant.inference import GenerationResult


class _FakeSession:
    calls_by_path: dict[str, int] = {}
    fail_path: str | None = None
    fail_after: int | None = None
    prompt_tokens = 10
    finish_reason = "stop"
    seen: list[tuple[str, str, int, int]] = []

    def __init__(self, path: Path) -> None:
        self.path = path
        self.closed = False

    def prompt_token_count(self, user_prompt: str) -> int:
        assert user_prompt
        return self.prompt_tokens

    def generate(self, job, *, effective_max_tokens: int) -> GenerationResult:
        key = str(self.path)
        count = self.calls_by_path.get(key, 0)
        if key == self.fail_path and self.fail_after is not None and count >= self.fail_after:
            type(self).fail_path = None
            raise RuntimeError("simulated process loss")
        self.calls_by_path[key] = count + 1
        self.seen.append((key, job.item_key, job.seed, effective_max_tokens))
        answer = "1" if self.path.name.startswith("edited") else "0"
        return GenerationResult(
            text=f"work \\boxed{{{answer}}}",
            prompt_tokens=self.prompt_tokens,
            generated_tokens=5,
            latency_seconds=0.01,
            finish_reason=self.finish_reason,
            peak_memory_bytes=None,
        )

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_fake_session():
    _FakeSession.calls_by_path = {}
    _FakeSession.fail_path = None
    _FakeSession.fail_after = None
    _FakeSession.prompt_tokens = 10
    _FakeSession.finish_reason = "stop"
    _FakeSession.seen = []


def _artifact(tmp_path: Path, arm: str) -> ArtifactBinding:
    path = tmp_path / f"{arm}.gguf"
    path.write_bytes((arm + " native q8 bytes").encode())
    path.chmod(0o400)
    return ArtifactBinding(arm, path, file_sha256(path))


def _math_records():
    return (
        {"id": "m0", "kind": "math", "problem": "zero plus one?", "answer": "1"},
        {"id": "m1", "kind": "math", "problem": "one times one?", "answer": "1"},
    )


def _run(
    tmp_path: Path,
    arm: ArtifactBinding,
    *,
    records=None,
    benchmark="math500",
):
    records = records or _math_records()
    return run_arm_records(
        records=records,
        benchmark=benchmark,
        arm=arm,
        data_root=tmp_path,
        journal_root=tmp_path / "journals" / arm.arm / benchmark,
        dataset_sha256="d" * 64,
        run_seed=17,
        session_factory=_FakeSession,
        allow_non_native_test_session=True,
    )


def test_atomic_journal_resumes_only_missing_samples_and_seals(tmp_path):
    source = _artifact(tmp_path, "source")
    _FakeSession.fail_path = str(source.path)
    _FakeSession.fail_after = 1
    with pytest.raises(RuntimeError, match="simulated process loss"):
        _run(tmp_path, source)

    journal = _run(tmp_path, source)
    assert journal.expected_count == 8
    assert journal.completed_count == 8
    assert _FakeSession.calls_by_path[str(source.path)] == 8
    assert journal.seal()["sample_count"] == 8
    assert all((path.stat().st_mode & 0o077) == 0 for path in journal.records_root.iterdir())

    # A completed resume performs no inference.
    resumed = _run(tmp_path, source)
    assert resumed.rows() == journal.rows()
    assert _FakeSession.calls_by_path[str(source.path)] == 8


def test_math_summary_pairing_flips_ci_significance_and_dynamic_context_cap(tmp_path):
    source = _artifact(tmp_path, "source")
    edited = _artifact(tmp_path, "edited")
    _FakeSession.prompt_tokens = 32_760
    source_journal = _run(tmp_path, source)
    edited_journal = _run(tmp_path, edited)
    source_rows = scored_rows(source_journal, _math_records(), data_root=tmp_path)
    edited_rows = scored_rows(edited_journal, _math_records(), data_root=tmp_path)
    assert {row["effective_max_tokens"] for row in source_rows} == {8}
    assert all(call[-1] == 8 for call in _FakeSession.seen)

    before = summarize_arm(source_rows, benchmark="math500", arm="source")
    after = summarize_arm(edited_rows, benchmark="math500", arm="edited")
    paired = paired_comparison(
        source_rows,
        edited_rows,
        benchmark="math500",
        n_resamples=200,
        seed=3,
    )
    assert before["score"] == 0.0
    assert after["score"] == 1.0
    assert after["per_item_scores"] == [
        {"item_id": "m0", "sample_scores": [1.0] * 4, "mean_score": 1.0},
        {"item_id": "m1", "sample_scores": [1.0] * 4, "mean_score": 1.0},
    ]
    assert paired["absolute_delta"] == 1.0
    assert paired["sample_positive_flips"] == 8
    assert paired["sample_negative_flips"] == 0
    assert paired["item_improved"] == 2
    assert paired["item_cluster_bootstrap_ci"]["lower"] == 1.0
    assert "p_value_two_sided" in paired["paired_item_sign_flip"]

    changed = [dict(row) for row in edited_rows]
    changed[0]["prompt_tokens"] += 1
    with pytest.raises(FormalRunnerError, match="pairing diverged"):
        paired_comparison(source_rows, changed, benchmark="math500", n_resamples=5)


def test_conflicting_or_tampered_atomic_record_fails_closed(tmp_path):
    source = _artifact(tmp_path, "source")
    journal = _run(tmp_path, source)
    row = dict(journal.rows()[0])
    row["raw_output"] = "different"
    body = {key: value for key, value in row.items() if key != "record_sha256"}
    row["record_sha256"] = canonical_sha256(body)
    with pytest.raises(FormalRunnerError, match="conflicting"):
        journal.append(row)

    first = next(journal.records_root.iterdir())
    first.chmod(0o600)
    first.write_text("{}\n")
    coordinates = tuple(journal._coordinates.values())
    with pytest.raises(FormalRunnerError, match="record hash mismatch"):
        CrashSafeSampleJournal(
            journal.root,
            benchmark="math500",
            arm="source",
            artifact_sha256=source.sha256,
            dataset_sha256="d" * 64,
            run_seed=17,
            coordinates=coordinates,
            session_implementation=(f"{_FakeSession.__module__}.{_FakeSession.__qualname__}"),
        )


def test_unknown_finish_reason_is_neither_scored_nor_journaled(tmp_path):
    source = _artifact(tmp_path, "source")
    _FakeSession.finish_reason = "abort"
    with pytest.raises(FormalRunnerError, match="without stop or length"):
        _run(tmp_path, source)

    records_root = tmp_path / "journals" / "source" / "math500" / "records"
    assert list(records_root.iterdir()) == []

    # A clean retry can fill the same preregistered coordinate journal.
    _FakeSession.finish_reason = "length"
    journal = _run(tmp_path, source)
    assert journal.completed_count == journal.expected_count
    assert {row["finish_reason"] for row in journal.rows()} == {"length"}


def _minimal_formal_manifest(path: Path) -> None:
    benchmarks = {}
    for index, name in enumerate(FORMAL_BENCHMARK_ORDER):
        if name == "gpqa":
            benchmarks[name] = {"status": "gated_missing", "substitution": None}
        else:
            benchmarks[name] = {
                "status": "ready",
                "sha256": f"{index + 1:064x}",
                "historical_id_order_sha256": f"{index + 11:064x}",
            }
    value = {
        "schema_version": 1,
        "protocol": "fixture",
        "benchmark_order": list(FORMAL_BENCHMARK_ORDER),
        "benchmarks": benchmarks,
    }
    (path / "manifest.json").write_text(json.dumps(value), encoding="utf-8")


def test_suite_manifest_preregisters_seed_substitution_and_missing_results(tmp_path):
    source = _artifact(tmp_path, "source")
    edited = _artifact(tmp_path, "edited")
    frozen = FrozenArtifactSet(
        source.sha256,
        edited.sha256,
        "pass-10-final",
        successful_passes=10,
        frozen=True,
        edits_locked=True,
    )
    data_root = tmp_path / "formal-data"
    data_root.mkdir()
    _minimal_formal_manifest(data_root)
    runner = FormalSuiteRunner(
        data_root=data_root,
        output_root=tmp_path / "formal-output",
        source=source,
        edited=edited,
        frozen=frozen,
        run_seed=17,
        session_factory=_FakeSession,
        allow_non_native_test_session=True,
    )
    manifest = runner._suite_manifest({"protocol": "fixture"})
    assert manifest["seed_protocol"]["preregistered_before_first_formal_generation"] is True
    assert manifest["seed_protocol"]["exact_random_stream_reproduction"] is False
    assert manifest["mmlupro1k"]["status"] == "missing_private_weightenv_wrapper"
    assert manifest["mmlupro1k"]["substitution"] is None
    assert manifest["mmlupro1k"]["private_weightenv_wrapper_byte_identity_resolved"] is False
    assert manifest["gpqa"]["status"] == "gated_missing"
    assert manifest["gpqa"]["substitution"] is None
    assert manifest["protocol_commitment_sha256"] == (
        manifest["protocol_commitment"]["commitment_sha256"]
    )


def test_ifeval_official_sidecar_and_aggregate_are_resumable(tmp_path):
    source = _artifact(tmp_path, "source")
    records = (
        {
            "item_id": "ifeval_1",
            "key": 1,
            "prompt": "Say one.",
            "instruction_id_list": ["x"],
            "kwargs": [{}],
        },
        {
            "item_id": "ifeval_2",
            "key": 2,
            "prompt": "Say two.",
            "instruction_id_list": ["x", "y"],
            "kwargs": [{}, {}],
        },
    )
    journal = _run(tmp_path, source, records=records, benchmark="ifeval")
    calls = []

    def fake_checker(data_root, supplied_records, outputs):
        calls.append((Path(data_root), len(supplied_records), tuple(sorted(outputs))))
        return {
            row["item_id"]: {
                "item_id": row["item_id"],
                "prompt_strict": row["item_id"] == "ifeval_1",
                "prompt_loose": True,
                "instruction_strict": [row["item_id"] == "ifeval_1"]
                * len(row["instruction_id_list"]),
                "instruction_loose": [True] * len(row["instruction_id_list"]),
            }
            for row in supplied_records
        }

    rows = scored_rows(
        journal,
        records,
        data_root=tmp_path,
        ifeval_scorer=fake_checker,
    )
    assert len(calls) == 2
    summary = summarize_arm(rows, benchmark="ifeval", arm="source")
    assert summary["score"] == 0.5
    assert summary["ifeval_official"]["prompt_loose"] == 1.0
    assert summary["ifeval_official"]["instruction_strict"] == pytest.approx(1 / 3)

    # Resume recomputes official judgments and requires exact agreement with
    # the sealed sidecar; it never trusts an unverified cached aggregate.
    assert (
        scored_rows(
            journal,
            records,
            data_root=tmp_path,
            ifeval_scorer=fake_checker,
        )
        == rows
    )
    assert len(calls) == 4


def test_freeze_binding_native_gate_and_missing_results_are_explicit(tmp_path):
    source = _artifact(tmp_path, "source")
    edited = _artifact(tmp_path, "edited")
    frozen = FrozenArtifactSet(
        source.sha256,
        edited.sha256,
        "pass-10-final",
        successful_passes=10,
        frozen=True,
        edits_locked=True,
    )
    frozen.verify_bindings(source, edited)
    assert "gpqa" not in AVAILABLE_BENCHMARKS
    assert "mmlupro1k" not in AVAILABLE_BENCHMARKS
    link = tmp_path / "source-link.gguf"
    link.symlink_to(source.path)
    with pytest.raises(ValueError, match="symlink"):
        ArtifactBinding("source", link, source.sha256)
    with pytest.raises(ValueError, match="exactly ten"):
        FrozenArtifactSet(
            source.sha256,
            edited.sha256,
            "wrong",
            successful_passes=9,
            frozen=True,
            edits_locked=True,
        )
    with pytest.raises(FormalRunnerError, match="native llama.cpp"):
        run_arm_records(
            records=_math_records(),
            benchmark="math500",
            arm=source,
            data_root=tmp_path,
            journal_root=tmp_path / "forbidden",
            dataset_sha256=hashlib.sha256(b"data").hexdigest(),
            run_seed=1,
            session_factory=_FakeSession,
        )
