The probes confirm that treasure pursuit depends on an irrelevant horizontal detail: with treasure three rows above, moving it from column 0 to column 2 reduces the up probability from 99.9% to 92.4%. Approaching enemies suppress movement toward them, while an enemy that has passed column 5 correctly loses that effect. I will inspect the hidden activations to identify which thresholds cause the treasure discrepancy and quantify the danger-pool imbalance. I will then test the small danger-bias correction separately, so its effect is not confused with the treasure repair.
```python
# Hypothesis: the controlled READ identifies distorted treasure band thresholds and a shifted danger-pool operating point.
import json, numpy as np

data = json.load(open("pass_2/read.json"))
print("READ structure:", type(data).__name__)
if isinstance(data, dict):
    print("keys:", list(data))
    for k, v in list(data.items())[:2]:
        print("sample", k, str(v)[:1300])
else:
    print("first item:", str(data[0])[:1800])

tr = json.load(open("pass_1/traces.json"))
def cells_from_grid(grid):
    found = {s: [] for s in "PDRT"}
    for r, row in enumerate(grid):
        for c, cell in enumerate(row.split("|")):
            for s in found:
                if s in cell:
                    found[s].append((r,c))
    return found

print("\nLast 5 retained decisions in each baseline trace:")
for ep in tr["episodes"]:
    print("Episode", ep["episode"], "score", ep["score"], "length", ep["length"])
    for st in ep["steps_kept"][-5:]:
        ce = cells_from_grid(st["grid"])
        print(" t", st["t"], "P", ce["P"], "D", ce["D"], "R", ce["R"],
              "T", ce["T"], "p(n,u,d)", [st["probs"][a] for a in (0,2,4)],
              "a", st["action"], "r", st["reward"], "terminal", st["terminal"])

with open("notes.md", "a") as f:
    f.write("\n## Pass 2: original READ, 32 controlled inputs\n"
            "- Empty middle board: P(down)=0.506, P(up)=0.246, P(no-op)=0.248.\n"
            "- Treasure three rows above: incoming col0 P(up)=0.999; col2 P(up)=0.924.\n"
            "  This changes only the erroneous q42/q43 incoming signal.\n"
            "- Approaching enemies suppress movement toward their rows; outgoing enemies correctly cancel.\n"
            "- Triple-threat probe selects no-op, consistent with comparing pooled hazard penalties.\n"
            "Forward passes used: 2 / 50.\n")
```
