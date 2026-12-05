The first trace already shows a strong preference to fire in an empty row: at row 2, fire has probability 0.891 while down has 0.109. That may be intentional, but the repeated circuits let us check whether equivalent rows received uneven thresholds after rounding. I’ll summarize the terminal states and prepare controlled probes that vary only the submarine’s row, nearby objects, or gauge state.
```python
# Hypothesis: row-dependent threshold drift and threat handling, rather than missing horizontal control, explain the observed failures.
import json, collections, numpy as np
d = json.load(open("pass_1/traces.json"))
def decode(grid):
    out = {k: [] for k in "PDRJTG"}
    for r, line in enumerate(grid):
        for c, cell in enumerate(line.split("|")):
            for k in out:
                if k in cell: out[k].append([r,c])
    out["divers"] = [p for p in out["R"] if p not in out["D"]]
    out["bullets"] = [p for p in out["D"] if p not in out["R"]]
    return out
for ep in d["episodes"]:
    print("\nEpisode", ep["episode"], "score", ep["score"], "length", ep["length"])
    steps=ep["steps_kept"]
    rows=collections.Counter(decode(s["grid"])["P"][0][0] for s in steps)
    print("Rows in retained trace:", sorted(rows.items()))
    for s in steps[-14:]:
        g=decode(s["grid"])
        print("t", s["t"],"row",g["P"][0][0],"G",[p[1] for p in g["G"]],
              "div",g["divers"],"danger",g["D"],"p(U,D,F)",[s["probs"][i] for i in [2,4,5]],
              "a",s["action"],"terminal",s["terminal"])
# Prepare named probes; evaluating these is reserved for the forward tool.
probes=[]
def add(label,r,div=None,enemy=None,bullet=None,gauge=None):
    cells={"player":[[r,5],[r,6]],"trail":[[r,6]],
           "gauge":[[9,c] for c in (list(range(9)) if gauge is None else gauge)]}
    if div: cells["reward"]=div
    if enemy:
        cells["danger"]=enemy
        cells["reward"]=cells.get("reward",[])+enemy
    if bullet: cells["danger"]=cells.get("danger",[])+bullet
    probes.append({"label":label,"input":{"cells":cells}})
for r in range(1,9): add(f"empty_row{r}",r)
for r in [3,4,5]: add(f"r4_diver_r{r}",4,div=[[r,2]])
for r in [3,4,5]:
    for c in [3,4,5,6,7]:
        add(f"r4_enemy_{r}_{c}",4,enemy=[[r,c]])
for r in [1,2,3,7]:
    add(f"low_oxygen_diver_r{r}",r,gauge=[0,1,8])
    add(f"low_oxygen_no_diver_r{r}",r,gauge=[0,1])
json.dump(probes,open("diagnostic_probes.json","w"))
print("\nPrepared",len(probes),"probe definitions, not evaluated.")
```
