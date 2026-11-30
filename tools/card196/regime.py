"""Card 196, data check 4: a regime of the world found from the frame token alone (no daylight read), and whether
creature pain is more frequent in it.

The frame token of awake steps outside any stretch is split in two by the cut between the two clusters of its first
principal component (no labels). Scored against the simulator's daylight (truth, for scoring only).

  bash tools/card181/run.sh 300 python tools/card196/regime.py  -> runs/196/regime.json
"""
import json

import numpy as np

import common as K
import mem as M
import seg

CUT = json.load(open(K.ROOT / "runs" / "196" / "datacheck1.json"))["cut"]


def load(nm):
    D = dict(np.load(K.RUNS / f"{nm}.npz"))
    G = np.concatenate([seg.frame_token(D["obs"][i:i + 20000]) for i in range(0, len(D["ep"]), 20000)])
    _, _, inside = seg.ends(seg.step_change(G, D["ep"], D["pos"]) > CUT, D["ep"], D["pos"])
    inv, ep = D["inv"].astype(int), D["ep"]
    same = np.r_[ep[1:] == ep[:-1], False]
    pain = (np.r_[inv[:-1, 0] - inv[1:, 0], 0] > 0) & same
    mob = np.isin(D["obj"][:, 1:6, 2:7], (3, 4, 5)).any((1, 2))
    return dict(G=G, ok=~inside & same, light=D["light"], creature_pain=pain & mob)


L = [load(n) for n in ("train", "poke", "revisit", "neglect")]
T = [load(n) for n in ("test", "neglect_test")]
G = np.concatenate([d["G"][d["ok"]] for d in L])
mu, sd = G.mean(0), G.std(0) + 1e-9
U, S, Vt = np.linalg.svd((G - mu) / sd, full_matrices=False)
v = Vt[0]
proj = lambda d: ((d["G"] - mu) / sd) @ v
x = np.concatenate([proj(d)[d["ok"]] for d in L])
cut = M.two_means(x)
dark_side = np.sign(np.corrcoef(x, np.concatenate([d["light"][d["ok"]] for d in L]))[0, 1])     # which side is "regime B" is named from data below
res = dict(cut=float(cut))
for nm, ds in (("learning", L), ("test", T)):
    reg = np.concatenate([(proj(d) > cut)[d["ok"]] for d in ds])
    light = np.concatenate([d["light"][d["ok"]] for d in ds])
    cp = np.concatenate([d["creature_pain"][d["ok"]] for d in ds])
    rate = {int(r): float(cp[reg == r].mean()) for r in (0, 1)}
    hi = max(rate, key=rate.get)                        # the regime with more creature pain, found without labels
    res[nm] = dict(share_in_high_pain_regime=float((reg == hi).mean()), creature_pain_per_step=rate,
                   rate_ratio=float(rate[hi] / max(rate[1 - hi], 1e-9)),
                   regime_vs_dark=dict(dark_in_regime=float((reg == hi)[light < 0.5].mean()), day_in_regime=float((reg == hi)[light > 0.8].mean()),
                                       light_mean_in=float(light[reg == hi].mean()), light_mean_out=float(light[reg != hi].mean())))
    print(nm, res[nm], flush=True)
json.dump(res, open(K.ROOT / "runs" / "196" / "regime.json", "w"), indent=1)
