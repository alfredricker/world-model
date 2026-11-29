"""Card 177, after the verdict, part 2: the shut end of the drawer's value. No training. Truth scores.

  drawer2.py -> runs/177/drawer2.json
On the training frames, for card 168's value and the factor value of two fits (the drawer's carried target):
  shut   the 22% rule against two cuts found without truth (Otsu on the value; 2-means), and the best cut found with truth
  spread the value at a truly shut drawer (under 0.5 cm), split by the drawer's lock and by the cube being inside, against
         its spread at 8-16 cm; and how far the lock alone moves the value at a shut drawer, in units of the whole range
"""
import json, os, resource
import numpy as np
import torch
from sklearn.cluster import KMeans
import common as C141
import model as M
import fslots as FS
from premise2 import best_cut

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
rd = lambda x, k=2: round(float(x), k)


def check(meta, tgt, t):
    ci = meta["cont_si"]
    m, s = tgt["val_m"][:, ci], tgt["val_y"][:, ci]
    y = t["drawer"] < 0.03
    sgn = 1.0 if meta["s_closed"] > meta["s_open"] else -1.0                 # make "shut" the high side
    x = sgn * s
    span = max(abs(meta["s_open"] - meta["s_closed"]), 1e-3)
    out = dict(rule_22pct=C141.bal((np.abs(s - meta["s_closed"]) < 0.22 * span)[m], y[m]))
    ot = C141.otsu(x[m])
    km = KMeans(2, n_init=10, random_state=0).fit(x[m][:, None])
    k2 = float(km.cluster_centers_.mean())
    out["otsu"] = C141.bal(x[m] > ot, y[m]); out["two_means"] = C141.bal(x[m] > k2, y[m])
    out["best_cut_with_truth"] = C141.bal(x[m] > best_cut(x[m], y[m]), y[m])
    rng = np.quantile(x[m], 0.95) - np.quantile(x[m], 0.05)
    z = (x - np.quantile(x[m], 0.05)) / rng                                   # 0 = open end, 1 = shut end
    out["s_closed_on_that_scale"] = rd(sgn * (meta["s_closed"] - sgn * np.quantile(x[m], 0.05)) / rng) if False else rd((sgn * meta["s_closed"] - np.quantile(x[m], 0.05)) / rng)
    out["s_open_on_that_scale"] = rd((sgn * meta["s_open"] - np.quantile(x[m], 0.05)) / rng)
    sh = m & (t["drawer"] < 0.005)
    ins = t["where"] != "table"
    lk = t["locks"][:, 0] == 1
    g = lambda k: dict(n=int(k.sum()), mean=rd(z[k].mean()), sd=rd(z[k].std())) if k.sum() > 5 else None
    out["value_0_open_to_1_shut"] = dict(shut_all=g(sh), shut_lock_state_1=g(sh & lk), shut_lock_state_0=g(sh & ~lk), shut_cube_inside=g(sh & ins), shut_cube_on_table=g(sh & ~ins),
                                         shut_lock1_cube_on_table=g(sh & lk & ~ins), shut_lock0_cube_on_table=g(sh & ~lk & ~ins),
                                         open_8_to_16cm=g(m & (t["drawer"] >= 0.08)), open_8_to_16cm_lock_state_1=g(m & (t["drawer"] >= 0.08) & lk), open_8_to_16cm_lock_state_0=g(m & (t["drawer"] >= 0.08) & ~lk),
                                         between_1_and_4cm=g(m & (t["drawer"] >= 0.01) & (t["drawer"] < 0.04)))
    out["frames_pct"] = dict(shut_under_half_cm=rd(100 * (t["drawer"] < 0.005).mean(), 1), under_3cm=rd(100 * y.mean(), 1), shut_and_lock_state_1=rd(100 * lk[t["drawer"] < 0.005].mean(), 1))
    return out


def main():
    tL = C141.truth(C141.LEARN)
    ZL, tcL, epL = M.load_split(C141.LEARN)
    res = {}
    meta, tgt = M.discover_slots(ZL, tcL, epL)
    res["card168"] = check(meta, tgt, tL)
    for fit in ("k12_s5h", "k12_s2h"):
        FS.FIT = fit
        meta, tgt = FS.factor_slots(ZL, tcL, epL)
        res[fit] = check(meta, tgt, tL)
    for k, v in res.items():
        print(k, json.dumps(v), flush=True)
    json.dump(res, open(M.ROOT / "runs/177/drawer2.json", "w"), indent=1)
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
