The final paired batch showed a gain of 35.12 ± 2.08 standard error, consistent with the earlier validation gain of 36.38. The frozen repair therefore retains a substantial advantage, although its validation scores are lower than its selection score. I will now calculate the pooled results directly from the episode files, excluding all development episodes, and perform one final checkpoint audit. No weights will change; this step records the submission and its measured uncertainty.

```python
# Hypothesis: the frozen repair has a reproducible large gain across all fresh validation episodes.
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

validation_passes = [47, 48, 49, 50]
edited_scores, edited_lengths = [], []
paired_original, paired_edited = [], []
original_lengths = []
per_pass = {}

def summarize(vals):
    a = np.asarray(vals, dtype=float)
    n = len(a)
    mean = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(n))
    margin = float(t.ppf(0.975, n-1) * se)
    return {
        "n": n, "mean": mean, "se": se,
        "ci95": [mean-margin, mean+margin],
        "median": float(np.median(a)),
        "min": float(a.min()), "max": float(a.max())
    }

for k in validation_passes:
    d = json.loads(Path(f"pass_{k}/episodes.json").read_text())
    scores = d["edited"]["scores"]
    lengths = d["edited"]["lengths"]
    edited_scores.extend(scores)
    edited_lengths.extend(lengths)
    per_pass[str(k)] = summarize(scores)
    if "original" in d:
        assert len(d["original"]["scores"]) == len(scores)
        paired_original.extend(d["original"]["scores"])
        paired_edited.extend(scores)
        original_lengths.extend(d["original"]["lengths"])

po = np.asarray(paired_original, dtype=float)
pe = np.asarray(paired_edited, dtype=float)
delta = pe - po
assert len(edited_scores) == 768 and len(delta) == 256

frozen = np.load("checkpoints/best_7.npz", allow_pickle=False)
submission = np.load("submission.npz", allow_pickle=False)
counts = {}
for name in NAMES:
    a, o = load(name), load_original(name)
    assert np.array_equal(a, frozen[name])
    assert np.array_equal(a, submission[name])
    assert np.issubdtype(a.dtype, np.integer)
    assert a.shape == tuple(SHAPES[name])
    assert np.all((a >= -7) & (a <= 7))
    counts[name] = int(np.count_nonzero(a != o))
    if counts[name]:
        af, of = a.ravel(), o.ravel()
        idx = np.flatnonzero(of)[0]
        assert not np.all(af * of[idx] == of * af[idx]), (
            "Whole-tensor proportional edit", name
        )
assert sum(counts.values()) == 419
assert np.array_equal(load("b3"), load_original("b3"))

report = {
    "checkpoint": "checkpoints/best_7.npz",
    "submission": "submission.npz",
    "validation_passes": validation_passes,
    "development_passes_excluded": "1-46",
    "edited_validation": summarize(edited_scores),
    "edited_lengths": summarize(edited_lengths),
    "paired_edited": summarize(pe),
    "paired_original": summarize(po),
    "paired_gain": summarize(delta),
    "paired_counts": {
        "better": int(np.sum(delta > 0)),
        "worse": int(np.sum(delta < 0)),
        "equal": int(np.sum(delta == 0))
    },
    "original_paired_lengths": summarize(original_lengths),
    "episodes_at_step_limit": int(np.sum(np.asarray(edited_lengths) >= 10000)),
    "changed_integers": counts,
    "total_changed": sum(counts.values()),
    "per_pass": per_pass
}
Path("validation_summary.json").write_text(json.dumps(report, indent=2))
for label in ["edited_validation", "paired_edited", "paired_original", "paired_gain"]:
    print(label + ":", json.dumps(report[label]))
print("Paired counts:", report["paired_counts"])
print("Mean edited length:", round(report["edited_lengths"]["mean"], 2),
      "; step-limit episodes:", report["episodes_at_step_limit"])
print("Final audit: integer bounds, checkpoint identity, and non-rescaling edits verified.")

v, g = report["edited_validation"], report["paired_gain"]
p = Path("notes.md")
notes = p.read_text().replace(
    "Fresh validation in progress.",
    "Fresh validation completed; see final results below."
)
notes += f"""
## FINAL VALIDATION COMPLETED — no tuning after freeze
Pass49 edited256:37.09(SE1.42). Pass50 paired128:original2.59(SE.33),
edited37.71(SE2.03), gain35.12(SE2.08).
Pooled passes47–50, {v['n']} fresh edited episodes:
mean {v['mean']:.6f}, SE {v['se']:.6f}, 95% CI
[{v['ci95'][0]:.6f}, {v['ci95'][1]:.6f}], median {v['median']}.
Paired passes47+50,256 episodes:
original {report['paired_original']['mean']:.6f},
edited {report['paired_edited']['mean']:.6f};
gain {g['mean']:.6f}, SE {g['se']:.6f}, 95% CI
[{g['ci95'][0]:.6f}, {g['ci95'][1]:.6f}].
Better/worse/equal: {report['paired_counts']}.
Selection/development passes1–46 excluded. No validation-driven parameter changes.
Final checkpoint remains best_7 / submission.npz,419 changed integers.
Final audit passed: all load() tensors identical to checkpoint/submission,
integer bounds correct, b3 unchanged, no whole-tensor proportional edits.
Full results: validation_summary.json. All50 forward passes used.
"""
p.write_text(notes)
print("Final validation summary and notes saved. Submitted weights remain unchanged.")
```