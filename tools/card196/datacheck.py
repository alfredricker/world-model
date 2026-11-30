"""Card 196, data check 1: do boundaries in the frame token bracket every sleep, with no "asleep" flag?

  bash tools/card181/run.sh 300 python tools/card196/datacheck.py  -> runs/196/datacheck1.json

The cut is found on the learning splits (train, poke, revisit, neglect) and applied unchanged to the test splits.
Truth (the recorder's asleep flag) is read for scoring only: a true sleep runs from the step whose action puts the
agent to sleep to the first step it is awake again (card 191's data check).
"""
import json

import numpy as np

import common as K
import seg

LEARN, TEST = ("train", "poke", "revisit", "neglect"), ("test", "poke_test", "revisit_test", "neglect_test")


def load(nm):
    D = dict(np.load(K.RUNS / f"{nm}.npz"))
    G = np.concatenate([seg.frame_token(D["obs"][i:i + 20000]) for i in range(0, len(D["ep"]), 20000)])
    return dict(ep=D["ep"], sleep=D["sleep"].astype(bool), light=D["light"], act=D["act"].astype(int), pos=D["pos"], G=G)


def true_sleeps(D):
    ep, sl = D["ep"], D["sleep"]
    n = len(ep)
    same = np.r_[ep[1:] == ep[:-1], False]
    out = {}
    for t in np.flatnonzero(~sl & np.r_[sl[1:], False] & same):
        e = t + 1
        while e < n and ep[e] == ep[t] and sl[e]:
            e += 1
        out[int(t)] = int(e) if (e < n and ep[e] == ep[t]) else n
    return out


Ds = {nm: load(nm) for nm in LEARN + TEST}
d_learn = np.concatenate([seg.step_change(Ds[nm]["G"], Ds[nm]["ep"], Ds[nm]["pos"]) for nm in LEARN])
ep_learn = np.concatenate([Ds[nm]["ep"] + 10 ** 6 * i for i, nm in enumerate(LEARN)])
cut = seg.cut_of(d_learn, ep_learn)
res = dict(cut=cut, splits={})
for nm, D in Ds.items():
    d = seg.step_change(D["G"], D["ep"], D["pos"])
    B = d > cut
    e, opened, inside = seg.ends(B, D["ep"], D["pos"])
    tr = true_sleeps(D)
    n = len(D["ep"])
    op = np.flatnonzero(opened)
    exact = [t for t in op if t in tr and e[t] == tr[t]]
    off1 = [t for t in op if t in tr and abs(e[t] - tr[t]) <= 1]
    found = [t for t in tr if opened[t] and e[t] == tr[t]]
    wrong = [t for t in op if t not in tr]
    r = dict(steps=n, true_sleeps=len(tr), opened=int(len(op)), precision=len(exact) / max(len(op), 1), recall=len(found) / max(len(tr), 1),
             within_one=len(off1) / max(len(op), 1), boundaries=int(B.sum()), boundary_share=float(B.mean()),
             opened_not_a_sleep=dict(n=len(wrong), actions={str(a): int(c) for a, c in zip(*np.unique(D["act"][wrong], return_counts=True))} if wrong else {},
                                     light_mean=float(D["light"][wrong].mean()) if wrong else None),
             sleeps_missed=[(t, tr[t], int(e[t]) if opened[t] else None) for t in tr if not (opened[t] and e[t] == tr[t])][:10],
             change_at_onset=np.percentile(d[np.array(list(tr)) + 1], [0, 1, 50]).round(4).tolist() if tr else None,
             change_at_wake=np.percentile(d[[v for v in tr.values() if v < n]], [0, 1, 50]).round(4).tolist() if tr else None,
             change_awake_99_99_9=np.percentile(d[~D["sleep"] & np.r_[False, ~D["sleep"][:-1]] & (d > 0)], [99, 99.9, 100]).round(4).tolist(),
             change_asleep_99_100=np.percentile(d[D["sleep"] & np.r_[False, D["sleep"][:-1]]], [99, 100]).round(4).tolist())
    res["splits"][nm] = r
    print(nm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
print("cut", round(cut, 4))
json.dump(res, open(K.ROOT / "runs" / "196" / "datacheck1.json", "w"), indent=1)
