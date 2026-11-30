"""Card 195: a forecast of hazard from the encoder's tokens.

  GPU_FRAC=0.3 MEMMAX=8G bash tools/card181/run.sh 500 python tools/card195/forecast.py --seed 0
      -> runs/195/forecast_s<seed>.pt (the networks the agent reads), forecast_s<seed>.json (the data check)

Target, with no label: the share of the next 60 recorded steps in which the agent's own spoiler query flags a token in view.
Inputs compared: tok = the mean of the view's 62 tokens; toklag = that mean now and 12 steps ago; pix = mean and spread of the
frame's world pixels per colour, now and their change over 12 steps (comparison only); light = the true daylight now and 12
steps ago (the bound; scoring only). "High" is the split between the two modes of the forecast's values on the fitting set.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card181"))
import common as K                                      # noqa: E402
import mem as M                                         # noqa: E402

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, H, LAG = int(arg("--seed", 0)), 60, 12
OUT = K.ROOT / "runs" / "195"


def auroc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def prep(name):
    D = K.load(name)
    sys_argv = list(sys.argv)
    Zw, _ = M.encode(D, SEED, "_b")
    sys.argv = sys_argv
    n = len(D["ep"])
    sp = torch.load(K.ROOT / "runs" / "183" / f"statements_z_s{SEED}.pt", weights_only=False)["spoiler"]
    flag = ((Zw @ sp["w"] + sp["b"]) >= 0).any(1)
    ep = D["ep"]
    start = np.r_[True, ep[1:] != ep[:-1]]
    t = np.arange(n) - np.maximum.accumulate(np.where(start, np.arange(n), 0))
    last = np.r_[np.flatnonzero(start)[1:] - 1, n - 1][np.cumsum(start) - 1]      # last index of each step's episode
    cs = np.r_[0, np.cumsum(flag)]
    j = np.minimum(np.arange(n) + H, last)
    y = (cs[j + 1] - cs[np.arange(n) + 1]) / np.maximum(j - np.arange(n), 1)
    ok = (j - np.arange(n)) >= H // 2
    lagi = np.arange(n) - np.minimum(t, LAG)
    m = Zw.mean(1)
    w, _ = K.tiles(D["obs"])
    px = w.reshape(n, -1, 3).astype(np.float32) / 255
    pix = np.concatenate([px.mean(1), px.std(1)], 1)
    X = dict(tok=m, toklag=np.concatenate([m, m[lagi]], 1), pix=np.concatenate([pix, pix - pix[lagi]], 1),
             light=np.stack([D["light"], D["light"][lagi]], 1).astype(np.float32))
    zom = (D["obj"] == 3).reshape(n, -1).any(1)
    return dict(X=X, y=y.astype(np.float32), ok=ok, light=D["light"], t=t, ep=ep, flag=flag, zom=zom, sleep=D["sleep"], lagi=lagi)


def fit(X, y, steps=1500):
    torch.manual_seed(SEED)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    x, yy = torch.tensor((X - mu) / sd), torch.tensor(y)[:, None]
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.Adam(net.parameters(), 2e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(SEED)
    for _ in range(steps):
        i = torch.randint(0, len(x), (2048,), generator=g)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[i]), yy[i])
        opt.zero_grad(); loss.backward(); opt.step()
    L = [(net[k].weight.detach().numpy().T.copy(), net[k].bias.detach().numpy().copy()) for k in (0, 2, 4)]
    return dict(mu=mu.astype(np.float32), sd=sd.astype(np.float32), L=L)


def run(F, X):
    x = (X - F["mu"]) / F["sd"]
    for i, (W, b) in enumerate(F["L"]):
        x = x @ W + b
        if i < 2:
            x = np.maximum(x, 0)
    return 1 / (1 + np.exp(-x[:, 0]))


def two_means(v):
    a, b = np.quantile(v, 0.1), np.quantile(v, 0.9)
    for _ in range(50):
        lo = np.abs(v - a) <= np.abs(v - b)
        a, b = v[lo].mean(), v[~lo].mean()
    return float((a + b) / 2), float(a), float(b)


if __name__ == "__main__":
    t0 = time.time()
    torch.set_num_threads(4)
    tr, te = prep("train"), prep("test")
    res, save = dict(seed=SEED, horizon=H, lag=LAG, n_train=int(tr["ok"].sum()), n_test=int(te["ok"].sum())), {}
    bands = ((0.95, 1.01), (0.85, 0.95), (0.7, 0.85), (0.5, 0.7), (0.25, 0.5), (0.0, 0.25))
    fall = lambda P: np.r_[P["light"][1:] < P["light"][:-1], False]
    res["target_by_light"] = {f"{lo}-{hi} {nm}": dict(frames=int(k.sum()), target=float(tr["y"][k].mean()), flagged_now=float(tr["flag"][k].mean()), zombie_now=float(tr["zom"][k].mean()))
                              for lo, hi in bands for nm, mk in (("falling", fall(tr)), ("rising", ~fall(tr)))
                              for k in [(tr["light"] >= lo) & (tr["light"] < hi) & mk & tr["ok"]] if k.sum() > 50}
    for kind in ("tok", "toklag", "pix", "light"):
        F = fit(tr["X"][kind][tr["ok"]], tr["y"][tr["ok"]])
        gtr, gte = run(F, tr["X"][kind]), run(F, te["X"][kind])
        th, a, b = two_means(gtr[tr["ok"]])
        F["theta"] = th
        yb = te["y"][te["ok"]] >= 0.5
        r = dict(auroc=auroc(gte[te["ok"]], yb), auroc_awake=auroc(gte[te["ok"] & ~te["sleep"]], te["y"][te["ok"] & ~te["sleep"]] >= 0.5), theta=th, modes=[a, b],
                 corr=float(np.corrcoef(gte[te["ok"]], te["y"][te["ok"]])[0, 1]), base_rate=float(yb.mean()))
        # each held-out dusk: the step daylight falls through 0.85; the first step from 60 before it at which the forecast reads high
        fl = fall(te)
        dusk = np.flatnonzero((te["light"][:-1] >= 0.85) & (te["light"][1:] < 0.85) & fl[:-1] & (te["ep"][:-1] == te["ep"][1:])) + 1
        delay, miss, early = [], 0, 0
        for d in dusk:
            lo = d - 60
            while lo < d and te["ep"][lo] != te["ep"][d]:
                lo += 1
            hi = min(d + 150, len(gte))
            seg = np.flatnonzero((gte[lo:hi] >= th) & (te["ep"][lo:hi] == te["ep"][d]) & ~te["sleep"][lo:hi])
            if len(seg):
                delay.append(int(lo + seg[0] - d))
                early += lo + seg[0] - d <= -60 + 1
            else:
                miss += 1
        r.update(dusks=int(len(dusk)), missed=miss, high_already_60_before=int(early), delay_median=float(np.median(delay)) if delay else None,
                 delay_quartiles=[float(np.quantile(delay, q)) for q in (0.25, 0.75)] if delay else None)
        r["g_by_light"] = {f"{lo}-{hi} {nm}": float(gte[k].mean()) for lo, hi in bands for nm, mk in (("falling", fl), ("rising", ~fl))
                           for k in [(te["light"] >= lo) & (te["light"] < hi) & mk & ~te["sleep"]] if k.sum() > 30}
        r["high_share_by_light"] = {f"{lo}-{hi} {nm}": float((gte[k] >= th).mean()) for lo, hi in bands for nm, mk in (("falling", fl), ("rising", ~fl))
                                    for k in [(te["light"] >= lo) & (te["light"] < hi) & mk & ~te["sleep"]] if k.sum() > 30}
        res[kind] = r
        save[kind] = F
        print(kind, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("g_by_light", "high_share_by_light")}, flush=True)
        print("   high share by light", {k: round(v, 2) for k, v in r["high_share_by_light"].items()}, flush=True)
    res["seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(save, OUT / f"forecast_s{SEED}.pt")
    json.dump(res, open(OUT / f"forecast_s{SEED}.json", "w"), indent=1)
    print("target by light", {k: round(v["target"], 2) for k, v in res["target_by_light"].items()})
    print(f"{res['seconds']:.0f} s")
