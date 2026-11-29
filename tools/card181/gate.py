"""Card 181, gate: (1) returns per gap bin per episode; (2) a probe trained with labels on raw tile pixels, by day and by
night, and the share of noise at which it stops reading; (3) the pose places every view cell on the right world tile.

  bash tools/card181/run.sh 180 python tools/card181/gate.py [--episodes 10]   -> runs/181/gate.json
"""
import json
import resource
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as K

t0 = time.time()
arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
NEP = int(arg("--episodes", 10))
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.5)
torch.manual_seed(0)


def first(D, n):
    keep = D["ep"] < np.unique(D["ep"])[n - 1] + 1
    return {k: v[keep] for k, v in D.items()}


def flat(D):
    """Every view cell but the agent's own: pixels, class, light, noise share, asleep."""
    w, _ = K.tiles(D["obs"])
    n = len(w)
    m = np.ones((7, 9), bool); m[3, 4] = False
    X = w[:, m].reshape(-1, 147)
    y = D["cls"][:, m].reshape(-1)
    light = np.repeat(D["light"], 62)
    ns = K.noise_share(D["light"])[:, m].reshape(-1)
    sl = np.repeat(D["sleep"], 62)
    ok = y > 0
    return X[ok], y[ok].astype(np.int64), light[ok], ns[ok], sl[ok]


def bal(pred, y, min_n=30):
    rec = {}
    for c in np.unique(y):
        m = y == c
        if m.sum() >= min_n:
            rec[K.NAMES[c]] = float((pred[m] == c).mean())
    return (float(np.mean(list(rec.values()))) if rec else float("nan")), rec


def fit_probe(X, y, epochs=12, width=256):
    net = nn.Sequential(nn.Linear(X.shape[1], width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 20)).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt, yt = torch.tensor(X, dtype=torch.float32, device=dev) / 255, torch.tensor(y, device=dev)
    cw = torch.zeros(20, device=dev)
    cnt = torch.bincount(yt, minlength=20).float()
    cw[cnt > 0] = (cnt[cnt > 0].sum() / cnt[cnt > 0]) ** 0.5
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), 4096):
            j = perm[i:i + 4096]
            loss = F.cross_entropy(net(Xt[j]), yt[j], weight=cw)
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def predict(net, X):
    with torch.no_grad():
        return torch.cat([net(torch.tensor(X[i:i + 65536], dtype=torch.float32, device=dev) / 255).argmax(1)
                          for i in range(0, len(X), 65536)]).cpu().numpy()


res = {}
tr, te = first(K.load("train"), NEP), first(K.load("test"), NEP)

# (1) returns per gap bin per episode
ns = K.noise_share(tr["light"])
R = K.returns(tr, (ns < 0.5) & ~tr["sleep"][:, None, None], min_gap=20)
b = K.bin_of(R["gap"])
per = {K.BIN_NAMES[i]: [int(((b == i) & (R["ep"] == e)).sum()) for e in np.unique(tr["ep"])] for i in (3, 4, 5)}
res["returns_per_episode_min"] = {k: min(v) for k, v in per.items()}
res["returns_per_episode_median"] = {k: float(np.median(v)) for k, v in per.items()}
res["episode_lengths"] = [int((tr["ep"] == e).sum()) for e in np.unique(tr["ep"])]
print("1. returns per episode, min / median by gap:", res["returns_per_episode_min"], res["returns_per_episode_median"],
      "| lengths", res["episode_lengths"])

# (2) the probe with labels on raw tile pixels
Xa, ya, la, na, sa = flat(tr)
Xb, yb, lb, nb, sb = flat(te)
net = fit_probe(Xa, ya)
pb = predict(net, Xb)
awake = ~sb
day, night = awake & (lb >= 0.8), awake & (lb < 0.3)
res["probe"] = {}
for name, m in (("day", day), ("dusk and dawn (light 0.3 to 0.8)", awake & (lb >= 0.3) & (lb < 0.8)), ("night, all cells", night),
                ("asleep", sb)):
    ba, rec = bal(pb[m], yb[m])
    res["probe"][name] = dict(balanced=ba, per_class=rec, cells=int(m.sum()))
    print(f"2. probe with labels, {name}: balanced accuracy {ba:.3f} over {len(rec)} classes, {int(m.sum())} cells; worst:",
          sorted(rec.items(), key=lambda x: x[1])[:4])
edges = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.01]
res["probe_by_noise"] = []
print("   night cells by the share of noise in the cell: balanced accuracy, plain accuracy, cells")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = night & (nb >= lo) & (nb < hi)
    if m.sum() < 200:
        continue
    ba, rec = bal(pb[m], yb[m])
    res["probe_by_noise"].append(dict(lo=lo, hi=hi, balanced=ba, accuracy=float((pb[m] == yb[m]).mean()), cells=int(m.sum())))
    print(f"   {lo:.2f}-{hi:.2f}: {ba:.3f} {float((pb[m] == yb[m]).mean()):.3f} {int(m.sum())}")
static = [K.ID[x] for x in ["water", "grass", "stone", "path", "sand", "tree", "coal", "iron", "table", "furnace", "lava", "diamond"]]
for name, m in (("day", day), ("night, noise share under 0.2", night & (nb < 0.2))):
    mm = m & np.isin(yb, static)
    ba, rec = bal(pb[mm], yb[mm])
    res["probe"][name + ", static classes"] = dict(balanced=ba, per_class=rec)
    print(f"   static classes only, {name}: {ba:.3f}", {k: round(v, 3) for k, v in rec.items()})

# (3) the pose: cells matched by the pose between consecutive frames show the same pixels; matched without it, they do not
w, _ = K.tiles(tr["obs"])
ok = (tr["ep"][1:] == tr["ep"][:-1]) & (tr["light"][:-1] >= 0.5) & (tr["light"][1:] >= 0.5) & ~tr["sleep"][:-1] & ~tr["sleep"][1:]
moved = np.abs(tr["pos"][1:].astype(int) - tr["pos"][:-1]).sum(1) == 1
idx = np.flatnonzero(ok & moved)
good = bad = tot = 0
for t in idx:
    dx, dy = (tr["pos"][t + 1].astype(int) - tr["pos"][t])
    for r in range(7):
        for c in range(9):
            r2, c2 = r - dy, c - dx                         # the same world tile in the next frame
            if not (0 <= r2 < 7 and 0 <= c2 < 9) or (r, c) == (3, 4) or (r2, c2) == (3, 4):
                continue
            if tr["obj"][t, r, c] or tr["obj"][t + 1, r2, c2] or tr["mat"][t, r, c] != tr["mat"][t + 1, r2, c2]:
                continue                                    # compare only tiles the truth says did not change
            a = w[t, r, c].astype(np.float32)
            tot += 1
            good += np.abs(a - w[t + 1, r2, c2]).mean() < 6
            bad += np.abs(a - w[t + 1, r, c]).mean() < 6
res["pose"] = dict(moved_steps=int(len(idx)), cells=int(tot), same_pixels_by_pose=float(good / tot), same_pixels_without_pose=float(bad / tot))
# truth labels one step early or late, read by the probe: lag 0 must be the best
lag = {}
same_ep = lambda d: (te["ep"][max(d, 0):len(te["ep"]) + min(d, 0)] == te["ep"][max(-d, 0):len(te["ep"]) - max(d, 0)])
m62 = np.ones((7, 9), bool); m62[3, 4] = False
wt, _ = K.tiles(te["obs"])
for d in (-1, 0, 1):
    n = len(te["ep"])
    i = np.arange(max(-d, 0), n - max(d, 0))
    sel = i[(te["ep"][i] == te["ep"][i + d]) & (te["light"][i] >= 0.8) & ~te["sleep"][i]
            & (np.abs(te["pos"][i].astype(int) - te["pos"][i + d]).sum(1) == (1 if d else 0))]
    sel = sel[:3000]
    p = predict(net, wt[sel][:, m62].reshape(-1, 147))
    lag[str(d)] = float((p == te["cls"][sel + d][:, m62].reshape(-1)).mean())
res["pose"]["probe_accuracy_with_truth_from_step"] = lag
print("3. pose:", json.dumps(res["pose"]))
res["seconds"] = time.time() - t0
res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
print(f"{res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB, peak GPU {res['peak_gpu_gb']:.2f} GB")
json.dump(res, open(K.RUNS / "gate.json", "w"), indent=1)
