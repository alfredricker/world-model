"""Card 181, measurement B: belief bounds on the true visible state. At each return of a world cell to view, three
answers to "which class is at this cell now": nothing remembered (the commonest class), last seen, and carried forward
(the likeliest class given the class last seen and the time out of view, fitted on the learning episodes).

  bash tools/card181/run.sh 300 python tools/card181/bounds.py   -> runs/181/bounds.json, runs/181/returns_{train,test}.npz
"""
import json
import resource
import time

import numpy as np

import common as K

t0 = time.time()
CUT = 0.7                                             # the gate's floor: a night cell with more noise than this is not seen


def rets(name):
    D = K.load(name)
    R = K.returns(D, (K.noise_share(D["light"]) < CUT) & ~D["sleep"][:, None, None])
    np.savez_compressed(K.RUNS / f"returns_{name}.npz", **R)
    return R


tr, te = rets("train"), rets("test")
btr, bte = K.bin_of(tr["gap"]), K.bin_of(te["gap"])
NB, NC = len(K.BINS), 20
T = np.zeros((NB, NC, NC))
np.add.at(T, (btr, tr["last"], tr["now"]), 1)
P = T / np.maximum(T.sum(2, keepdims=True), 1)        # P(now | last, gap bin)
common = int(np.bincount(tr["now"], minlength=NC).argmax())
carried = np.where(T.sum(2) > 0, P.argmax(2), np.arange(NC)[None, :])
pred = dict(nothing=np.full(len(te["t"]), common), last=te["last"], carried=carried[bte, te["last"]])
prob_same = P[bte, te["last"], te["last"]]            # the carried-forward arm's chance that the class last seen is still there
same = te["now"] == te["last"]
res = dict(cut=CUT, commonest=K.NAMES[common], returns=dict(train=int(len(tr["t"])), test=int(len(te["t"]))), cells={})
print(f"returns: learning {len(tr['t'])}, test {len(te['t'])}; commonest class {K.NAMES[common]}")
print(f"{'last seen':9s} {'gap':7s} {'n':>6s} {'nothing':>8s} {'last':>6s} {'carried':>8s}   carried answers")
for name in ["grass", "path", "water", "sand"] + K.STATIC + ["furnace"] + K.MOBS + ["static kinds", "mobs"]:
    ids = [K.ID[x] for x in (K.STATIC if name == "static kinds" else K.MOBS if name == "mobs" else [name])]
    for i in range(NB):
        m = np.isin(te["last"], ids) & (bte == i)
        if m.sum() == 0:
            continue
        acc = {k: float((v[m] == te["now"][m]).mean()) for k, v in pred.items()}
        res["cells"][f"{name}|{K.BIN_NAMES[i]}"] = dict(n=int(m.sum()), **acc)
        ans = K.NAMES[int(carried[i, ids[0]])] if len(ids) == 1 else ""
        print(f"{name:9s} {K.BIN_NAMES[i]:7s} {int(m.sum()):6d} {acc['nothing']:8.3f} {acc['last']:6.3f} {acc['carried']:8.3f}   {ans}")
# calibration of "still the class last seen" (expected calibration error, 10 bins), all returns of 20 steps or more
m = bte >= 3
edges = np.linspace(0, 1, 11)
ece = sum(abs(prob_same[m][(prob_same[m] >= lo) & (prob_same[m] < hi + (hi == 1))].mean() - same[m][(prob_same[m] >= lo) & (prob_same[m] < hi + (hi == 1))].mean())
          * ((prob_same[m] >= lo) & (prob_same[m] < hi + (hi == 1))).mean()
          for lo, hi in zip(edges[:-1], edges[1:]) if ((prob_same[m] >= lo) & (prob_same[m] < hi + (hi == 1))).any())
res["carried_forward_ece_20_plus"] = float(ece)
res["last_seen_ece_20_plus"] = float(1 - same[m].mean())
print(f"calibration of 'still there' on returns of 20 steps or more: carried forward ECE {ece:.4f}; last seen (always sure) {1 - same[m].mean():.4f}")
# what replaces a table that is gone
m = (te["last"] == K.ID["table"]) & ~same
res["table_gone_becomes"] = {K.NAMES[c]: int(n) for c, n in zip(*np.unique(te["now"][m], return_counts=True))}
print("a table that is gone has become:", res["table_gone_becomes"])
res["seconds"] = time.time() - t0
res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f"{res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB")
json.dump(res, open(K.RUNS / "bounds.json", "w"), indent=1)
