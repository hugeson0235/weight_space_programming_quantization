"""End-to-end Exp8-style session test: scripted conversation, the real sandbox, a fake evaluator."""

import json
import platform
import shutil
from pathlib import Path

import numpy as np
import pytest

from wsp_lab.quantwsp.contracts import EditorReply, EvalResult, EvalSpec
from wsp_lab.quantwsp.quantize import quantize
from wsp_lab.quantwsp.sandbox import sandbox_python
from wsp_lab.quantwsp.session import SessionConfig, prepare_session, run_session

ROOT = Path(__file__).resolve().parents[1]
SHAPES = {"W1": (600, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 6), "b3": (6,)}
EXPLAIN = ("The last result showed the starting point. I conclude the output bias is too low. I will raise it now "
           "because that is the cheapest test. A higher score would confirm this; no change would refute it. ")

needs_sandbox = pytest.mark.skipif(
    not Path(sandbox_python()).exists()
    or not ((platform.system() == "Darwin" and shutil.which("sandbox-exec")) or shutil.which("bwrap")),
    reason="sandbox backend or WSP_SANDBOX_PYTHON missing",
)


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []
        self.previous_response_id = None
        self.restarts = 0

    def send(self, message):
        self.sent.append(message)
        return EditorReply(self.replies.pop(0), 1000, 0, 100, 50, 0.0, "fake", None)

    def restart(self):
        self.restarts += 1
        self.previous_response_id = None


def fake_eval(params, spec):  # score = b3[0] real value
    v = float(params["b3"][0])
    return EvalResult(spec.game, spec.episodes, v, 0.0, v, 1.0, 0.0, (1.0, 0, 0, 0, 0, 0), (v,) * spec.episodes,
                      (1,) * spec.episodes)


def _setup(run_dir, replies, target_fraction, passes=3, handoff=100):
    from wsp_lab.quantwsp.sandbox import make_sandbox

    shutil.rmtree(run_dir, ignore_errors=True)
    rng = np.random.default_rng(0)
    fp = {n: rng.normal(size=s).astype(np.float32) for n, s in SHAPES.items()}
    fp["b3"][0] = 1.0  # fp score 1.0
    qp = quantize(fp, 8)
    spec = EvalSpec("seaquest", 2, 0, 0.1, 10, 1)
    cfg = SessionConfig("seaquest", "test_run", passes, 10, 60, 60, handoff, 2, target_fraction, spec, spec, 0.1, 10, 1,
                        run_dir / "spend.jsonl", 100.0, {"input": 10, "cached_input": 1, "output": 50})
    prepare_session(run_dir, fp=fp, quantized=qp, paper_message="THE GAME: x HOW TO WRITE THE WEIGHTS", cfg=cfg,
                    evaluate=fake_eval)
    return Scripted(replies), make_sandbox(ROOT), cfg, qp


@needs_sandbox
def test_exp8_session_rules(monkeypatch):
    run_dir = ROOT / "runs" / "_test_session8"
    secret_file = ROOT / "runs" / "_test_secret_probe.txt"  # stands in for fp32 weights / .env in the project root
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret_file.write_text("secret")
    monkeypatch.setattr("wsp_lab.quantwsp.session.play_pass",
                        lambda nets, req, game, k, work, *a: f"play pass {k}: edited b3[0]={nets['edited']['b3'][0]:.3f} "
                                                             f"original {nets['original']['b3'][0]:.3f}")
    replies = [
        "```python\nprint(1)\n```",  # no explanation -> refused, not run
        EXPLAIN + "```python\nq = load('b3'); q[0] = 0; save_edit('b3', q); print('ok', load('b3')[0], load_original('b3')[0])\n```",
        EXPLAIN + "```python\ntry:\n    open(%r,'rb').read(); print('LEAK')\nexcept Exception as e:\n    print('blocked', type(e).__name__)\n```" % str(secret_file),
        EXPLAIN + "```python\nsave_edit('W2', load_original('W2') * -1)\n```",  # whole-tensor multiple
        EXPLAIN + "```python\nimport numpy as np\nnp.save('original/b3.npy', np.zeros(6, dtype=np.int32)); print('tampered')\n```",
        EXPLAIN + '```forward\n{"mode": "play", "which": "both", "episodes": 2}\n```',
        EXPLAIN + "```python\nq = load('b3'); q[0] = 127; save_edit('b3', q)\n```",
        EXPLAIN + '```forward\n{"mode": "read", "which": "both", "inputs": [{"cells": {"player": [[9, 4]]}}]}\n```',
        "Final: I restored the output bias.",
    ]
    conv, sandbox, cfg, qp = _setup(run_dir, replies, target_fraction=0.9)
    try:
        final = run_session(run_dir, conv, sandbox, cfg, fake_eval, log=lambda s: None)
        s = conv.sent
        assert "explain the step first" in s[1]
        assert "ok 0 " in s[2]
        assert "blocked PermissionError" in s[3] and "LEAK" not in s[3]
        assert "refused" in s[4]
        assert "Forward pass 1 of 3" in s[6] and "original 0.787" not in s[6]
        assert f"original {qp.scale['b3'] * qp.q['b3'][0]:.3f}" in s[6]  # tampering with original/ had no effect
        assert "Forward pass 2 of 3" in s[8] and "plays well enough" in s[8]  # target reached -> asked for final
        assert final["outcome"] == "target_reached" and final["passes_used"] == 2
        assert final["recovery_of_fp"] >= 0.9
        hidden = [json.loads(l) for l in (run_dir / "hidden_evals.jsonl").read_text().splitlines()]
        assert [h["pass"] for h in hidden if "set" in h] == [1, 2]
        paired = [h["paired_vs_original"] for h in hidden if "paired_vs_original" in h]
        assert paired[0] < 0 < paired[-1]  # pass 1 edit lowered b3[0]; pass 2 raised it
        cps = sorted(p.name for p in (run_dir / "checkpoints").glob("pass_*.json"))
        assert cps == ["pass_00.json", "pass_02.json"]
        assert (run_dir / "work" / "pass_2" / "read.json").exists()
        assert "## turn 2" in (run_dir / "explanations.md").read_text()
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
        secret_file.unlink(missing_ok=True)


@needs_sandbox
def test_handoff_and_budget_stop():
    run_dir = ROOT / "runs" / "_test_session8b"
    replies = [EXPLAIN + "```python\nopen('notes.md','w').write('my notes'); print('x')\n```"] * 3
    conv, sandbox, cfg, _ = _setup(run_dir, replies, target_fraction=2.0, handoff=2)
    try:
        cfg2 = cfg.__class__(**{**cfg.__dict__, "max_turns": 3})
        final = run_session(run_dir, conv, sandbox, cfg2, fake_eval, log=lambda s: None)
        assert conv.restarts == 1
        assert "THIS IS A CONTINUATION" in conv.sent[2] and "my notes" in conv.sent[2]
        assert final["outcome"] == "max_turns"
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
