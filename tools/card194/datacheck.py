"""Card 194, data check. (1) In cr5's episodes of family 21 (6c) that lose health to an empty vital: what the agent was doing
at the first loss. (2) The 30-step risk of each count of food, drink and energy in each seed (card 188's scorer).
  bash tools/card181/run.sh 120 python tools/card194/datacheck.py   -> runs/194/datacheck.json
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card181"))
import common as K                                      # noqa: E402
import agent as A                                       # noqa: E402

VIT = {1: "food", 2: "drink", 3: "energy"}
out = {}
for s in range(3):
    f = glob.glob(str(K.ROOT / "runs" / "194" / f"*_f21_dc_s{s}.json"))[0]
    rows = json.load(open(f))["rows"]
    bad = [x for x in rows if x["deprivation_losses"]]
    cat = dict(asleep=0, other_slot_restored_and_less_urgent=0, other_slot_restored_and_more_urgent=0, own_slot_restored=0, nothing_restored=0)
    which = {}
    for x in bad:
        t, m, empty, q, sl = x["dlog"][0]
        e = [k for k, v in VIT.items() if v in empty]
        for v in empty:
            which[v] = which.get(v, 0) + 1
        if sl:
            cat["asleep"] += 1
        elif m is None:
            cat["nothing_restored"] += 1
        elif m in e:
            cat["own_slot_restored"] += 1
        else:
            qq = {int(k): v for k, v in q.items()}
            cat["other_slot_restored_and_less_urgent" if max(qq.get(k, 0) for k in e) > qq.get(m, 0) else "other_slot_restored_and_more_urgent"] += 1
    out[f"s{s}"] = dict(episodes=len(rows), lose_health_to_an_empty_vital=len(bad), first_loss=cat, empty_vital_at_first_loss=which)
    print(s, out[f"s{s}"])

import crafter                                          # noqa: E402
from crafter import constants as C                      # noqa: E402
for s in range(3):
    q = torch.load(K.ROOT / "runs" / "188" / f"qbody_s{s}.pt", weights_only=False)
    env = crafter.Env(seed=1)
    env.reset()
    per = A.Percept(s, False, list(C.items))
    p, tab = env._player, {}
    for sl, v in VIT.items():
        r = []
        for l in range(10):
            p.inventory[v] = l
            z = per(env, env.render())[1][sl]
            r.append(round(float(q["risk"][30][sl][int(np.linalg.norm(q["protos"][sl] - z, axis=1).argmin())]), 3))
        p.inventory[v] = 9
        tab[v] = r
        print(s, v, r)
    out[f"s{s}"]["risk30_by_count"] = tab
json.dump(out, open(K.ROOT / "runs" / "194" / "datacheck.json", "w"), indent=1)
