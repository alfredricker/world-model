"""Card 177, data check: what the label-free 12-coordinate state (cards 174, 176) already says about card 168's touch frames.
No training. Truth is used for scoring and for naming a variable's coordinates (bookkeeping), nowhere else.

  premise.py            -> runs/177/premise.json

Per fit (k12_s0h .. k12_s5h): the state of every frame of runs/132 (the frame before each touch), then
  pairs      card 141's pair cells on the 300 test episodes; "differs" = L1 distance in a variable's coordinates above a
             cut set without truth (Otsu on the log distance over pairs of the 400 training episodes)
  touch      which label-free factor a touch at each of card 168's contact groups moves most (training episodes)
  moved      does "the factor moved across the touch" agree with the variable having changed (test episodes)
  pull       does the lock factor's cluster before a pull say whether the slide moves (test episodes)
"""
import json, os, resource
import numpy as np
import torch
from sklearn.cluster import KMeans
import common as C141
import factors as FA

ROOT = FA.ROOT
OUT = ROOT / "runs/177"
DEV = "cuda"
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
V = ["cube", "drawer", "window", "lock0", "lock1"]


def find(name):
    for d in ("runs/176", "runs/174"):
        if (ROOT / d / f"{name}.pt").exists():
            return ROOT / d / f"{name}.pt"
    raise FileNotFoundError(name)


def encode(net, sets):
    out = []
    for n in sets:
        z = np.load(ROOT / f"runs/132/z_{n}.npy", mmap_mode="r")
        with torch.no_grad():
            for i in range(0, len(z), 256):
                out.append(net(torch.from_numpy(np.asarray(z[i:i + 256])).to(DEV).float()).cpu().numpy())
    return np.concatenate(out, 0)


def touches(sets):
    tc, ep = [], []
    for si, n in enumerate(sets):
        e = np.load(ROOT / f"runs/132/ev_{n}.npz")
        tc.append(e["touch"].astype(np.float32)); ep.append(si * 1000 + e["episode"].astype(np.int64))
    return np.concatenate(tc), np.concatenate(ep)


def auroc(score, y):
    y = np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    r = np.argsort(np.argsort(score)) + 1.0
    return round(float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())), 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tL, tT = C141.truth(C141.LEARN), C141.truth(C141.TEST)
    tcL, epL = touches(C141.LEARN); tcT, epT = touches(C141.TEST)
    aL, bL = C141.pairs(tL, seed=0); aT, bT = C141.pairs(tT, seed=0)
    ck168 = torch.load(ROOT / "runs/168/scene_wnet_0.pt", map_location="cpu", weights_only=False)
    m8, vm = ck168["meta"], ck168["var_map"]
    grp = lambda tc: m8["group"][np.linalg.norm(tc[:, None, :3] - m8["cen"][None], axis=-1).argmin(1)]
    gL, gT = grp(tcL), grp(tcT)
    slot_name = {m8["slots"][si]: v for v, si in vm.items()}
    slot_name[m8["slots"][m8["mov_si"]]] = "cube"
    sameL, sameT = epL[:-1] == epL[1:], epT[:-1] == epT[1:]
    chg = lambda t: np.stack([np.linalg.norm(t["cube"][1:] - t["cube"][:-1], axis=1) > 0.01, np.abs(t["drawer"][1:] - t["drawer"][:-1]) > 0.01,
                              np.abs(t["window"][1:] - t["window"][:-1]) > 0.01, t["locks"][1:, 0] != t["locks"][:-1, 0], t["locks"][1:, 1] != t["locks"][:-1, 1]], 1)
    cT = chg(tT)
    dispT = np.linalg.norm(tcT[:-1, 3:6] - tcT[:-1, :3], axis=1)
    res = {}
    for seed in range(6):
        name = f"k12_s{seed}h"
        ck = torch.load(find(name), map_location=DEV, weights_only=False)
        net = FA.Factors(K=ck["K"]).to(DEV); net.load_state_dict(ck["state_dict"]); net.eval()
        SL, ST = encode(net, C141.LEARN), encode(net, C141.TEST)
        sc = json.load(open(ROOT / f"runs/176/score_fresh_{name}.json"))
        groups, owner, coords = sc["factors"], sc["owner"], sc["coordinates"]
        held = json.load(open(ROOT / f"runs/176/score_val_{name}.json"))["held_out"]["loss"]
        d = lambda S, a, b, c: np.abs(S[a][:, c] - S[b][:, c]).sum(-1)
        # 1. pair cells; cut without truth
        differs, cuts = {}, {}
        for v in V:
            c = coords[v]
            if not c:
                differs[v] = None; continue
            cuts[v] = float(np.exp(C141.otsu(np.log(d(SL, aL, bL, c) + 1e-3))))
            differs[v] = d(ST, aT, bT, c) > cuts[v]
        pairs = C141.score_pairs(tT, aT, bT, differs)
        cells = {k: x["bal"] for k, x in pairs.items()}
        fix = [k for k in cells if "1-4" not in k and not k.startswith("cube")]
        # 2. which factor a touch at each contact group moves most (training episodes, no truth)
        dF = np.stack([np.abs(SL[1:][:, g] - SL[:-1][:, g]).sum(-1) for g in groups], 1)             # [touch, factor]
        touch = {}
        for u in m8["slots"]:
            m = sameL & (gL[:-1] == u)
            rel = dF[m].mean(0) / (dF[sameL].mean(0) + 1e-9)
            o = np.argsort(rel)[::-1]
            touch[slot_name[u]] = dict(n=int(m.sum()), top_factor_owner=owner[o[0]], ratio_to_second=round(float(rel[o[0]] / rel[o[1]]), 2))
        # 3. the factor moved across the touch, against the variable having changed (test episodes)
        moved = {}
        for i, v in enumerate(V):
            if coords[v]:
                mv = np.abs(ST[1:][:, coords[v]] - ST[:-1][:, coords[v]]).sum(-1)
                moved[v] = dict(bal=C141.bal(mv[sameT] > cuts[v], cT[sameT, i]), auroc=auroc(mv[sameT], cT[sameT, i]))
        # 4. a pull, read from the lock factor's cluster (clusters and their meaning from training episodes, no truth)
        pull = {}
        for sv, lv, i in (("drawer", "lock0", 1), ("window", "lock1", 2)):
            if not (coords[sv] and coords[lv]):
                continue
            u = m8["slots"][vm[sv]]
            km = KMeans(2, n_init=10, random_state=0).fit(SL[:, coords[lv]])
            pL = sameL & (gL[:-1] == u) & (np.linalg.norm(tcL[:-1, 3:6] - tcL[:-1, :3], axis=1) > 0.10)
            mvL = np.abs(SL[1:][:, coords[sv]] - SL[:-1][:, coords[sv]]).sum(-1) > cuts[sv]
            kl = km.predict(SL[:-1][:, coords[lv]])
            en = int(mvL[pL & (kl == 1)].mean() > mvL[pL & (kl == 0)].mean())                       # the cluster under which pulls move the factor
            flip = cT[:, 3] | cT[:, 4]
            pT = sameT & (gT[:-1] == u) & (dispT > 0.10) & ~flip
            pred = km.predict(ST[:-1][:, coords[lv]]) == en
            pull[sv] = dict(n=int(pT.sum()), bal=C141.bal(pred[pT], cT[pT, i]),
                            bal_true_lock=C141.bal(tT["locks"][:-1][pT, i - 1] == 1, cT[pT, i]))
        res[name] = dict(held_out=held, n_factors=len(groups), owner=owner, coordinates=coords, cuts={k: round(x, 3) for k, x in cuts.items()},
                         pairs=cells, mean_fixture_cells_non14=round(float(np.mean([cells[k] for k in fix])), 2), touch=touch, moved=moved, pull=pull)
        print(name, "held-out", held, "| pairs", cells, "| fixtures non-1-4 mean", res[name]["mean_fixture_cells_non14"], flush=True)
        print("   touch", {k: (x["top_factor_owner"], x["ratio_to_second"]) for k, x in touch.items()}, "| moved", {k: x["bal"] for k, x in moved.items()}, "| pull", pull, flush=True)
    json.dump(res, open(OUT / "premise.json", "w"), indent=1)
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
