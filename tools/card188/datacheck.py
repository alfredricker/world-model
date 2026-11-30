"""Card 188, data check 1: in recorded play, how often health falls with no dangerous creature near (truth, counting
only), and what food, drink and energy read at those steps.

  bash tools/card181/run.sh 200 python tools/card188/datacheck.py [--names train,poke,revisit]  -> runs/188/datacheck.json
"""
import json
import sys

import numpy as np

import common as K

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
NAMES = arg("--names", "train,poke,revisit").split(",")
out = {}
tot = None
for nm in NAMES:
    D = dict(np.load(K.RUNS / f"{nm}.npz" if (K.RUNS / f"{nm}.npz").exists() else K.ROOT / "runs" / "188" / f"{nm}.npz"))
    inv, ep, obj, mat = D["inv"].astype(int), D["ep"], D["obj"], D["mat"]
    same = np.r_[ep[1:] == ep[:-1], False]
    drop = np.r_[inv[:-1, 0] - inv[1:, 0], 0] * same                 # health lost by the step taken in frame t
    near = (np.isin(obj[:, 1:6, 2:7], (3, 4, 5))).any((1, 2))         # zombie, skeleton or arrow within 2 cells
    lava = (mat[:, 2:5, 3:6] == K.ID["lava"]).any((1, 2))
    un = (drop > 0) & ~near & ~lava
    r = dict(steps=int(len(ep)), episodes=int(len(np.unique(ep))), pain_steps=int((drop > 0).sum()), unexplained=int(un.sum()),
             asleep_share=float(D["sleep"].mean()),
             steps_at_zero=dict(food=int((inv[:, 1] == 0).sum()), drink=int((inv[:, 2] == 0).sum()), energy=int((inv[:, 3] == 0).sum())),
             unexplained_with_zero=dict(food=int((un & (inv[:, 1] == 0)).sum()), drink=int((un & (inv[:, 2] == 0)).sum()), energy=int((un & (inv[:, 3] == 0)).sum()),
                                        none=int((un & (inv[:, 1:4] > 0).all(1)).sum())),
             steps_by_level={v: [int((inv[:, 1 + i] == l).sum()) for l in range(10)] for i, v in enumerate(("food", "drink", "energy"))})
    out[nm] = r
    print(nm, r, flush=True)
json.dump(out, open(K.ROOT / "runs" / "188" / f"datacheck{'' if len(NAMES) == 3 else '_' + '-'.join(NAMES)}.json", "w"), indent=1)
