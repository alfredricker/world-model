"""Card 177, data check, part 2: why the pair cells read low straight from the state. No training.
For each fixture variable, pairs of test frames that are the same (< 1 cm, same lock) against different by the cell's amount:
AUROC (no cut), and the balanced accuracy at the label-free cut and at the best cut found with truth on training pairs,
split by whether the hand is at that part in either frame (the frame before a touch of the part has the hand on it).
  premise2.py -> runs/177/premise2.json"""
import json, os, resource
import numpy as np
import torch
import common as C141
import factors as FA
import premise as P

ROOT, OUT = FA.ROOT, FA.ROOT / "runs/177"
FV = ["drawer", "window", "lock0", "lock1"]


def best_cut(d, y):
    qs = np.quantile(d, np.linspace(0.01, 0.99, 197))
    return float(max(qs, key=lambda c: C141.bal(d > c, y) or 0))


def main():
    tL, tT = C141.truth(C141.LEARN), C141.truth(C141.TEST)
    tcL, _ = P.touches(C141.LEARN); tcT, _ = P.touches(C141.TEST)
    aL, bL = C141.pairs(tL, seed=0); aT, bT = C141.pairs(tT, seed=0)
    ck168 = torch.load(ROOT / "runs/168/scene_wnet_0.pt", map_location="cpu", weights_only=False)
    m8, vm = ck168["meta"], ck168["var_map"]
    grp = lambda tc: m8["group"][np.linalg.norm(tc[:, None, :3] - m8["cen"][None], axis=-1).argmin(1)]
    gL, gT = grp(tcL), grp(tcT)

    def ydiff(t, a, b, v):
        if v.startswith("lock"):
            j = int(v[-1]); y = t["locks"][a, j] != t["locks"][b, j]
            return y, np.ones(len(a), bool)
        d = np.abs(t[v][a] - t[v][b])
        return d >= 0.04, (d < 0.01) | (d >= 0.04)                       # the cells outside 1-4 cm

    prem = json.load(open(OUT / "premise.json"))
    res = {}
    for seed in range(6):
        name = f"k12_s{seed}h"
        ck = torch.load(P.find(name), map_location="cuda", weights_only=False)
        net = FA.Factors(K=ck["K"]).to("cuda"); net.load_state_dict(ck["state_dict"]); net.eval()
        SL, ST = P.encode(net, C141.LEARN), P.encode(net, C141.TEST)
        coords, cuts = prem[name]["coordinates"], prem[name]["cuts"]
        r = {}
        for v in FV:
            c, u = coords[v], m8["slots"][vm[v]]
            dL, dT = np.abs(SL[aL][:, c] - SL[bL][:, c]).sum(-1), np.abs(ST[aT][:, c] - ST[bT][:, c]).sum(-1)
            yL, kL = ydiff(tL, aL, bL, v); yT, kT = ydiff(tT, aT, bT, v)
            bc = best_cut(dL[kL], yL[kL])
            hand = (gT[aT] == u) | (gT[bT] == u)
            r[v] = dict(auroc=P.auroc(dT[kT], yT[kT]), bal_otsu=C141.bal(dT[kT] > cuts[v], yT[kT]), bal_best_cut=C141.bal(dT[kT] > bc, yT[kT]),
                        hand_at_part_pct=round(100 * float(hand[kT].mean()), 1),
                        hand_away=dict(auroc=P.auroc(dT[kT & ~hand], yT[kT & ~hand]), bal_best_cut=C141.bal(dT[kT & ~hand] > bc, yT[kT & ~hand])),
                        hand_at=dict(auroc=P.auroc(dT[kT & hand], yT[kT & hand]), bal_best_cut=C141.bal(dT[kT & hand] > bc, yT[kT & hand])))
        res[name] = r
        print(name, {v: (x["auroc"], x["bal_otsu"], x["bal_best_cut"], "away", x["hand_away"]["bal_best_cut"], "at", x["hand_at"]["bal_best_cut"], x["hand_at_part_pct"]) for v, x in r.items()}, flush=True)
    json.dump(res, open(OUT / "premise2.json", "w"), indent=1)
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
