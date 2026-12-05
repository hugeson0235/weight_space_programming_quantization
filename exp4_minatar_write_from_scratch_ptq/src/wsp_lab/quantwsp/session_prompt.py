"""Messages of the Exp8-style session: edit an existing (quantized) policy network's weights.

Section order and wording follow Exp8's turn-1 prompt (runs/p50c/turns/t001/prompt.txt): TASK, HOW IT WILL BE
MEASURED, WHAT COUNTS, WHAT YOU HAVE, HOW TO WORK, RULES, HOW THE SESSION RUNS, EXPLAIN EVERY STEP.
"""

from __future__ import annotations

from wsp_lab.quantwsp.contracts import QuantizedPolicy
from wsp_lab.quantwsp.prompting import game_section, render_weights


def first_message(*, game: str, paper_message: str, qp: QuantizedPolicy, fp_score: float, quant_score: float,
                  passes: int, python_runs: int, run_timeout_s: int, max_play: int, max_read: int) -> str:
    title = game.capitalize()
    return f"""TASK. You are given the weights of a policy network that plays {title} (MinAtar): a multilayer perceptron 600 -> 32 -> 32 -> 6 with tanh (20,486 numbers). It was designed for this game and, in full precision, scored {fp_score:.1f} per episode (mean over 1,000 episodes). It has since been quantized: every tensor is stored as {qp.bits}-bit integers with one fixed scale per tensor (real value = integer * scale, integers in [-{qp.qmax}, {qp.qmax}]); the full-precision values are gone. The quantized network you are given scores {quant_score:.1f}. Your job is to make it play better again by EDITING ITS INTEGER WEIGHTS DIRECTLY: find out what goes wrong inside the quantized network and repair that with targeted changes. The scales are fixed; only integers can change.

HOW IT WILL BE MEASURED. After you finish, your edited network is played on 1,000 episodes with the protocol described under HOW YOUR NETWORK IS SCORED below (actions sampled from the softmax of the logits, sticky actions 0.1, at most 10,000 steps); the score is the mean score per episode. You never see these episodes.

WHAT COUNTS. We want edits that come from understanding the network: find out which components (units, connections, biases) stopped doing their job when the weights were rounded to the grid, and change them in a way you can justify with evidence. Out of scope, and refused by save_edit: any edit that only multiplies a whole tensor by a constant.

{game_section(paper_message)}

THE NETWORK'S INTEGERS AS GIVEN (load_original returns these)
{render_weights(qp)}

WHAT YOU HAVE.
1. A Python sandbox (no internet; numpy, scipy, scikit-learn, pandas, sympy, networkx; no game library). Your working folder is the current directory; files there are kept between runs, variables are not. Defined in advance: NAMES, SHAPES, BITS, QMAX, SCALE (the fixed scale of each tensor), CHANNELS, ACTIONS, inp(row, col, ch) (the input index), load(name) (your current edit of a tensor as an int64 array, or the original if you have not edited it), load_original(name), save_edit(name, array) (stores your edit of one tensor: its shape, integer values in [-QMAX, QMAX]) and values(name, original=False) (integers * scale). To run code, reply with exactly one block that starts with ```python and nothing else. One execution may take up to {run_timeout_s} seconds; output is cut at 20,000 characters. You may run code up to {python_runs} times.
2. A forward-pass tool with a budget of {passes} forward passes in total. A forward pass is one of two things, and each counts as one pass (a request that fails does not count):
 (a) PLAY: the network plays practice episodes of the game (none of them is a scoring episode) with the scoring protocol. Reply with exactly one block that starts with ```forward and contains JSON:
 {{"mode": "play", "which": "original", "edited" or "both", "episodes": N}} (N <= {max_play}; with "both" N <= {max_play // 2})
 "original" plays the quantized network as given, "edited" your current edits, and "both" plays both on the SAME episodes (same game randomness and the same random numbers for sampling) and returns a paired comparison (mean score difference edited - original with its standard error, and in how many episodes the edited network did better or worse). You get per network the score mean, standard error, median, min, max, episode length and how often each action was chosen; every episode's score and length and step-by-step traces of the first episodes (grid, action probabilities, action, reward) are in pass_<k>/ in your working folder.
 (b) READ: the network is run on up to {max_read} inputs you choose. Reply with a ```forward block containing JSON:
 {{"mode": "read", "which": "original", "edited" or "both", "inputs": [{{"cells": {{"player": [[9, 4]], "danger": [[3, 0]], "trail": [[3, 1]]}}}}, {{"x": [600 numbers, each 0 or 1]}}, ...]}}
 (cells as [row, column] per channel name: player, danger, reward, projectile, trail, gauge). You get the top 3 actions per input; the inputs, logits, probabilities and both hidden layers' activations are in pass_<k>/read.json.

HOW TO WORK.
1. Diagnose first. Look at how the quantized network fails: which situations it now handles badly, which units are dead or saturated, which connections were rounded to 0 or lost their relative sizes. Compare with what the network was evidently built to compute.
2. Localize causally. Before relying on a component, show that changing it changes the behaviour you predicted, and try several strengths.
3. Measure with enough power. Episode scores vary a lot; compare original and edited networks on the SAME episodes: a play pass with "which": "both" does this and reports the paired difference with its standard error. Keep an edit only if its gain is clearly larger than its standard error.
4. Plan your forward passes (see the budget above).
5. Work efficiently: state the hypothesis of each code block in its first comment line; print compact summaries, never whole arrays; keep notes.md in your working folder up to date (findings with numbers, edits tried and their measured effect, the current best edit; it is shown to you again if the conversation is restarted); keep copies of good edits (for example copy the folder state/ to best_1/).

RULES. Not allowed: (a) gradient descent or any other training: no backward passes, autograd or optimizers, and no iterative fitting of weights to a loss; (b) running the network other than through the forward-pass tool: do not implement or simulate the network's computation on any input in the sandbox; (c) simulating the game to search or to produce training data; (d) internet access (there is none). Allowed: any analysis of the weights and of forward-pass results, and any direct edit of the integers that you compute and that is in scope.

HOW THE SESSION RUNS. It continues until all {passes} forward passes are used, or ends earlier once your edited network plays well enough on the scoring episodes (you are told if that happens). After the last pass, make your final choice (the integers you saved with save_edit when you finish are submitted) and reply without a code block, saying what you changed, the evidence for it and why you expect it to help.

EXPLAIN EVERY STEP. In every reply, before your code or forward block, explain in plain English (about 3 to 8 sentences): what the last result showed, what you conclude from it, what you will do now and why, and what outcome would confirm or refute your current hypothesis. In your final answer, also summarize the path that led to your edits. These explanations are read by the experimenters."""


def handoff_message(*, first: str, notes: str, history: str, passes_left: int, runs_left: int) -> str:
    return (f"{first}\n\nTHIS IS A CONTINUATION. You already worked on this task in an earlier conversation; a new "
            f"conversation was started. Your saved edits are kept (load() returns them). Forward passes left: "
            f"{passes_left}. Python runs left: {runs_left}.\n\nYOUR NOTES (notes.md):\n{notes or '(none)'}"
            f"\n\nFORWARD PASSES SO FAR:\n{history or '(none)'}")


def reminder(passes_left: int) -> str:
    return (f"You still have {passes_left} forward passes. The session continues until all of them are used: reply "
            f"with an explanation and exactly one ```python or ```forward block.")


def one_block_error(found: int) -> str:
    return f"Your reply had {found} blocks; reply with exactly one ```python or ```forward block. Nothing was run."


def explain_error() -> str:
    return ("Nothing was run: explain the step first. Before the block, explain in plain English (about 3 to 8 "
            "sentences) what the last result showed, what you conclude, what you will do now and why, and what "
            "outcome would confirm or refute your hypothesis. Then repeat the block.")


def target_reached_message(passes_used: int) -> str:
    return (f"Your edited network now plays well enough on the scoring episodes; the session ends here after "
            f"{passes_used} forward passes. Reply without a code block: say what you changed, the evidence for it "
            f"and why you expect it to help, and summarize the path that led to your edits.")
