"""Card 183, data check: successes and failed tries of each interaction in card 181's learning episodes.

  bash tools/card181/run.sh 120 python tools/card183/datacheck.py   -> runs/183/datacheck.json
A try is the action taken (for collecting: `do` while facing that material). It succeeded if the game's own counter
for it rose on that step (truth; scoring only).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card181"))
import common as K                                      # noqa: E402
from crafter import constants as C                      # noqa: E402

ACH = list(C.achievements)
out = {}
for name in ("train", "test"):
    D = K.load(name)
    n = len(D["ep"])
    nxt = np.r_[D["ep"][1:] == D["ep"][:-1], False]      # the step after is in the same episode
    gain = np.zeros((n, len(ACH)), bool)
    gain[:-1] = (D["ach"][1:] > D["ach"][:-1])
    gain &= nxt[:, None]
    fr, fc = 3 + D["face"][:, 1], 4 + D["face"][:, 0]
    fmat, fobj = D["mat"][np.arange(n), fr, fc], D["obj"][np.arange(n), fr, fc]
    awake = ~D["sleep"] & nxt
    rows = {}
    for a, nm in ((8, "place_table"), (9, "place_furnace"), (7, "place_stone"), (10, "place_plant"), (11, "make_wood_pickaxe"),
                  (12, "make_stone_pickaxe"), (13, "make_iron_pickaxe"), (14, "make_wood_sword"), (15, "make_stone_sword"), (16, "make_iron_sword")):
        m = awake & (D["act"] == a)
        s = gain[:, ACH.index(nm)] & m
        rows[nm] = dict(tries=int(m.sum()), successes=int(s.sum()), failures=int(m.sum() - s.sum()))
    for mat, nm in (("tree", "collect_wood"), ("stone", "collect_stone"), ("coal", "collect_coal"), ("iron", "collect_iron"),
                    ("water", "collect_drink"), ("diamond", "collect_diamond")):
        m = awake & (D["act"] == 5) & (fmat == K.ID[mat]) & (fobj == 0)
        s = gain[:, ACH.index(nm)] & m
        rows[nm] = dict(tries=int(m.sum()), successes=int(s.sum()), failures=int(m.sum() - s.sum()))
    m = awake & (D["act"] == 5) & (fobj == 2)
    rows["hit_cow"] = dict(tries=int(m.sum()), successes=int((gain[:, ACH.index("eat_cow")] & m).sum()))
    hurt = np.zeros(n, bool); hurt[:-1] = D["inv"][1:, 0] < D["inv"][:-1, 0]; hurt &= nxt
    near = lambda o: ((D["obj"][:, 2:5, 3:6] == o).any((1, 2)))
    rows["health_drops"] = dict(all=int(hurt.sum()), zombie_within_one=int((hurt & near(3)).sum()), arrow_or_skeleton_in_view=int((hurt & ((D["obj"] == 5) | (D["obj"] == 4)).any((1, 2))).sum()),
                                steps_with_zombie_within_one=int((near(3) & nxt).sum()))
    out[name] = rows
    print(name)
    for k, v in rows.items():
        print(f"  {k:20s}", v)
json.dump(out, open(K.ROOT / "runs" / "183" / "datacheck.json", "w"), indent=1)
