The original policy averages 0.26 points over 128 episodes, with 78% of actions going down. I’ll reconnect each danger-detector group to its corresponding action-penalty unit and raise those units’ biases to compensate for summing eight mostly negative tanh outputs. This is a localized repair: treasure processing and output weights remain untouched. The predicted effect is selective suppression of unsafe up, down, or waiting actions, rather than a general change in action preferences.

```python
# Hypothesis: three biased OR-like gates can restore the disconnected up/down/stay danger penalties.
import numpy as np, json
from pathlib import Path

data = json.loads(Path("pass_1/read.json").read_text())
print("Read-file structure:", type(data).__name__)
if isinstance(data, dict):
    print("Top-level keys:", list(data.keys()))
elif isinstance(data, list):
    print("First-record keys:", list(data[0].keys()))

w2 = load_original("W2").copy()
b2 = load_original("b2").copy()
for a,b,j in [(0,8,0),(8,16,1),(16,24,2)]:
    w2[a:b,j] = 1
b2[:3] = 7
save_edit("W2", w2)
save_edit("b2", b2)

Path("safety7").mkdir(exist_ok=True)
for n in NAMES:
    np.save(Path("safety7")/(n+".npy"), load(n))
with Path("notes.md").open("a") as f:
    f.write(
        "\n## Passes 1–2\n"
        "- READ: danger above/below/on player row has identical action probabilities to empty board (down .787, up .213).\n"
        "- Treasure at x4 forces down regardless of relative row; at x3 almost no useful preference.\n"
        "- Original PLAY 128: mean .26, SE .05, length 67, down 78.0%, up 18.7%, wait 3.3%.\n"
        "\n## Candidate safety7\n"
        "- Add W2[0:8,0], W2[8:16,1], W2[16:24,2] = 1; b2[0:3] = 7.\n"
        "- Intended OR thresholds: eight inactive detectors give negative gate; one active detector should trigger its action penalty.\n"
        "- Not yet evaluated. Saved in safety7/.\n"
    )
print("Changed entries:", {n:int(np.count_nonzero(load(n)!=load_original(n))) for n in NAMES})
```
