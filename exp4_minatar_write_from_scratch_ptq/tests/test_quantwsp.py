import numpy as np
import pytest

from wsp_lab.quantwsp.contracts import TENSOR_NAMES
from wsp_lab.quantwsp.edit_lang import apply_edits, split_statements
from wsp_lab.quantwsp.observation import build_observation, source_channel_lists
from wsp_lab.quantwsp.quantize import dequantize, on_grid, quantize

SHAPES = {"W1": (600, 32), "b1": (32,), "W2": (32, 32), "b2": (32,), "W3": (32, 6), "b3": (6,)}


def _params(seed=0):
    rng = np.random.default_rng(seed)
    return {n: rng.normal(size=s).astype(np.float32) for n, s in SHAPES.items()}


def _reply(body: str) -> str:
    return "design text\n```edits\n" + body + "\n```\n"


def test_quantize_roundtrip_error_bounded_by_half_step():
    p = _params()
    qp = quantize(p, 8)
    d = dequantize(qp)
    for n in TENSOR_NAMES:
        assert np.abs(d[n] - p[n]).max() <= qp.scale[n] / 2 + 1e-6
    assert on_grid(qp)


def test_zero_tensor_gets_unit_scale():
    p = _params()
    p["b1"][:] = 0
    assert quantize(p, 4).scale["b1"] == 1.0


def test_apply_edits_forms():
    qp = quantize(_params(), 8)
    body = """W1[12, 0] = 25
W1[0:6, 3] = [1, 0, -1, 0, 2, 0]   # list
b1[0:4] = -10
W2[0:2, 0:3] = [[1, -1, 5],
   [0, 2, 0]]
W3[:, 2] *= 0
W1[3:600:60, 0] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1]"""
    new, rep = apply_edits(qp, _reply(body))
    assert rep.statements == 6 and rep.applied == 6 and not rep.errors
    assert new.q["W1"][12, 0] == 25
    assert list(new.q["W1"][0:6, 3]) == [1, 0, -1, 0, 2, 0]
    assert (new.q["b1"][:4] == -10).all()
    assert new.q["W2"][1, 1] == 2
    assert (new.q["W3"][:, 2] == 0).all()
    assert list(new.q["W1"][3:600:60, 0]) == [0] * 8 + [1, 1]
    assert new.scale == qp.scale


def test_clip_round_and_errors_are_reported():
    qp = quantize(_params(), 4)  # qmax 7
    new, rep = apply_edits(qp, _reply("b1[0] = 100\nb1[1] = 2.4\nW9[0] = 1\nb1[0:3] = [1, 2]"))
    assert new.q["b1"][0] == 7 and new.q["b1"][1] == 2
    assert rep.clipped == 1 and rep.rounded == 1 and len(rep.errors) == 2
    assert on_grid(new)


def test_only_last_block_is_read_and_missing_block():
    qp = quantize(_params(), 8)
    new, rep = apply_edits(qp, "```edits\nb1[0] = 1\n```\n```edits\nb1[0] = 2\n```")
    assert new.q["b1"][0] == 2
    same, rep2 = apply_edits(qp, "no block")
    assert same is qp and rep2.errors


def test_split_statements_joins_lists():
    assert split_statements("W2[0:2, 0] = [\n 1,\n 2]\nb1[0]=1") == ["W2[0:2, 0] = [ 1, 2]", "b1[0]=1"]


def test_observation_index_layout():
    state = np.zeros((10, 10, 4), dtype=bool)
    state[9, 4, 0] = True  # paddle at row 9 col 4
    state[3, 0, 1] = True  # ball
    sources = source_channel_lists("breakout", {"paddle": 0, "ball": 1, "trail": 2, "brick": 3})
    x = build_observation(state, sources)
    assert x.shape == (600,)
    assert x[(9 * 10 + 4) * 6 + 0] == 1  # player channel
    assert x[(3 * 10 + 0) * 6 + 3] == 1  # projectile channel
    assert x.sum() == 2


def test_unknown_channel_raises():
    with pytest.raises(KeyError):
        source_channel_lists("breakout", {"paddle": 0})


def test_loop_with_fake_editor_resumes_and_never_leaks_fp(tmp_path):
    from wsp_lab.quantwsp.contracts import EditorReply, EvalResult, EvalSpec
    from wsp_lab.quantwsp.recovery_loop import LoopConfig, prepare, run

    fp = _params(3)
    secret = float(fp["W1"][0, 0])
    qp = quantize(fp, 8)
    calls = []

    class Fake:
        def reply(self, prompt):
            calls.append(prompt)
            return EditorReply("```edits\nb3[0] += 1\n```", 100, 0, 10, 5, 0.1, "fake", None)

    def fake_eval(params, spec):  # score = b3[0]; each edit raises it
        return EvalResult(spec.game, spec.episodes, float(params["b3"][0]), 0.1, 0, 10, 0)

    spec = EvalSpec("breakout", 2, 0, 0.1, 10, 1)
    cfg = LoopConfig("breakout", 3, 0.9, spec, spec, tmp_path / "spend.jsonl", 100.0,
                     {"input": 10, "cached_input": 1, "output": 50})
    message = "x THE GAME: rules EVERY WEIGHT STARTS AT 0; you set the weights you need. HOW TO WRITE THE WEIGHTS y"
    prepare(tmp_path / "run", fp, qp, cfg, fake_eval)
    out = run(tmp_path / "run", message, Fake(), cfg, fake_eval, log=lambda s: None)
    assert out["rounds_run"] == 3 and out["outcome"] == "rounds_exhausted"
    assert out["best_round"] == 2
    assert "STARTS AT 0" not in calls[0]
    assert "attempt 3 of 3" in calls[2] and "b3[0] += 1" in calls[2]
    assert all(f"{secret:.6f}" not in c for c in calls)
    assert out["spent_usd_total"] > 0


def test_fixed_rounds_ignore_success_and_write_checkpoints(tmp_path):
    import json

    from wsp_lab.quantwsp.contracts import EditorReply, EvalResult, EvalSpec
    from wsp_lab.quantwsp.recovery_loop import LoopConfig, prepare, run

    fp = _params(4)
    qp = quantize(fp, 8)

    class Fake:
        def reply(self, prompt):
            return EditorReply("```edits\nb3[0] += 50\n```", 1, 0, 1, 0, 0.0, "fake", None)

    def fake_eval(params, spec):
        return EvalResult(spec.game, spec.episodes, float(params["b3"][0]), 0.1, 0, 10, 0)

    spec = EvalSpec("breakout", 2, 0, 0.1, 10, 1)
    cfg = LoopConfig("breakout", 4, 0.0, spec, spec, tmp_path / "s.jsonl", 100.0,
                     {"input": 10, "cached_input": 1, "output": 50}, stop_on_success=False, checkpoint_every=2)
    prepare(tmp_path / "run", fp, qp, cfg, fake_eval)
    out = run(tmp_path / "run", "THE GAME: x HOW TO WRITE THE WEIGHTS", Fake(), cfg, fake_eval, log=lambda s: None)
    assert out["rounds_run"] == 4  # target 0 is met at once, but all rounds still run
    cps = sorted((tmp_path / "run" / "checkpoints").glob("after_*.json"))
    assert [c.name for c in cps] == ["after_02.json", "after_04.json"]
    assert json.loads(cps[0].read_text())["best_round"] == 1
