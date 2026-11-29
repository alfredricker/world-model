"""Card 182, shared: tile tokens from card 181's encoder, and one pass of the token memory over recorded play.

The memory holds, per world cell, the last trusted token and its time. A token is trusted when the same cell gave
nearly the same token on the step before (two looks that agree); nothing else gates a write: no light level, no
"occluded" flag, no class. Truth appears only in fields named *_cls, kept for scoring.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card181"))
import common as K                                      # noqa: E402

RUNS = K.ROOT / "runs" / "182"
dev = "cuda"
M62 = np.ones((7, 9), bool); M62[3, 4] = False
RC = np.argwhere(M62)
DIM = 64


def encode(D, seed, tag=""):
    """(n, 62, 64) float32 tokens of the world tiles and (n, 18, 64) of the inventory slots, from card 181's encoder."""
    sys.argv = [sys.argv[0]]
    import percept as P
    enc = P.Enc().to(dev)
    enc.load_state_dict(torch.load(K.RUNS / f"enc{tag}_s{seed}.pt"))
    Z = P.embed(enc, P.tokens(D)).cpu().numpy()
    return Z[:, :62], Z[:, 62:]


def episodes(D):
    s = np.r_[0, np.flatnonzero(np.diff(D["ep"]) != 0) + 1, len(D["ep"])]
    return list(zip(s[:-1], s[1:]))


def world_tiles(D):
    """(n, 62, 147) uint8 pixels of the world tiles."""
    w, _ = K.tiles(D["obs"])
    return w[:, M62].reshape(len(w), 62, 147)


def step_distance(D, Z, pixels=False):
    """Distance between a cell's token and the same world cell's token one step earlier: (n, 62), nan where there is none.
    pixels=True: Z holds tile pixels and the distance is the mean absolute difference in grey levels."""
    n = len(Z)
    out = np.full((n, 62), np.nan, np.float32)
    idx = -np.ones((7, 9), int); idx[M62] = np.arange(62)
    d = D["pos"][1:].astype(int) - D["pos"][:-1]
    same = D["ep"][1:] == D["ep"][:-1]
    for dx in range(-1, 2):
        for dy in range(-1, 2):
            sel = np.flatnonzero(same & (d[:, 0] == dx) & (d[:, 1] == dy)) + 1
            if not len(sel):
                continue
            r2, c2 = RC[:, 0] + dy, RC[:, 1] + dx      # where this cell was in the frame before
            ok = (r2 >= 0) & (r2 < 7) & (c2 >= 0) & (c2 < 9)
            j = np.where(ok, idx[np.clip(r2, 0, 6), np.clip(c2, 0, 8)], -1)
            ok &= j >= 0
            for i in range(0, len(sel), 4096):
                q = sel[i:i + 4096]
                if pixels:
                    dist = np.abs(Z[q][:, ok].astype(np.int16) - Z[q - 1][:, j[ok]]).mean(-1)
                else:
                    dist = np.linalg.norm(Z[q][:, ok] - Z[q - 1][:, j[ok]], axis=-1)
                tmp = out[q]; tmp[:, ok] = dist; out[q] = tmp
    return out


def two_means(x):
    """The cut between the two clusters of a 1-D sample (no labels)."""
    lo, hi = np.percentile(x, 5), np.percentile(x, 99.5)
    for _ in range(50):
        cut = (lo + hi) / 2
        lo, hi = x[x <= cut].mean(), x[x > cut].mean()
    return float((lo + hi) / 2)


def calm_cut(D, Z, tau):
    """How much a cell's picture boils from one step to the next (mean grey-level change), for cells whose token did
    not change; and the cut between its two clusters. No labels: at night the renderer's noise makes edge cells boil."""
    px = step_distance(D, world_tiles(D), pixels=True)
    td = step_distance(D, Z)
    m = ~np.isnan(px) & (td < tau)
    return px, two_means(px[m])


def agreement_by_boil(D, Z, px, tau, calm_level=1.0, max_dt=100):
    """For every look at a cell that has a calm token (written while the picture changed by under calm_level grey
    levels) at most max_dt steps old: how much the picture boils now, and whether the token now agrees with the calm one."""
    out_px, out_ok = [], []
    for a, b in episodes(D):
        tl = np.full((64, 64), -10 ** 6, np.int64)
        zl = np.zeros((64, 64, DIM), np.float32)
        for t in range(a, b):
            x = D["pos"][t, 0] - 4 + RC[:, 1]
            y = D["pos"][t, 1] - 3 + RC[:, 0]
            inb = (x >= 0) & (x < 64) & (y >= 0) & (y < 64) & ~np.isnan(px[t])
            xs, ys, z, pv = x[inb], y[inb], Z[t][inb], px[t][inb]
            m = (t - tl[xs, ys] <= max_dt) & (t - tl[xs, ys] >= 1)
            if m.any():
                out_px.append(pv[m]); out_ok.append(np.linalg.norm(z[m] - zl[xs[m], ys[m]], axis=-1) < tau)
            w = pv < calm_level
            zl[xs[w], ys[w]] = z[w]; tl[xs[w], ys[w]] = t
    return np.concatenate(out_px), np.concatenate(out_ok)


def kmeans(X, k, it=25, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    X = torch.as_tensor(X, device=dev)
    C = X[torch.randperm(len(X), device=dev, generator=g)[:k]].clone()
    for _ in range(it):
        a = torch.cdist(X, C).argmin(1)
        C = torch.zeros_like(C).index_add_(0, a, X) / torch.bincount(a, minlength=k).clamp(min=1)[:, None]
    return C


def assign(Z, C):
    Zt = torch.as_tensor(Z.reshape(-1, DIM), device=dev)
    return torch.cat([torch.cdist(Zt[i:i + 200000], C).argmin(1) for i in range(0, len(Zt), 200000)]).cpu().numpy().reshape(Z.shape[:-1])


def reading_table(D, Z, px, C, calm_level, max_dt=100):
    """What a boiling look tells about the cell, learned with no labels: for each cluster of tokens seen while the
    picture boils, how the calm token of the same cell (at most max_dt steps earlier) is distributed over clusters.
    -> counts (K, K): [cluster of the boiling look, cluster of the calm token]."""
    k = len(C)
    kz = assign(Z, C)
    T = np.zeros((k, k))
    for a, b in episodes(D):
        tl = np.full((64, 64), -10 ** 6, np.int64)
        kl = np.zeros((64, 64), np.int64)
        for t in range(a, b):
            x = D["pos"][t, 0] - 4 + RC[:, 1]
            y = D["pos"][t, 1] - 3 + RC[:, 0]
            inb = (x >= 0) & (x < 64) & (y >= 0) & (y < 64) & ~np.isnan(px[t])
            xs, ys, kk, pv = x[inb], y[inb], kz[t][inb], px[t][inb]
            m = (pv >= calm_level) & (t - tl[xs, ys] <= max_dt)
            np.add.at(T, (kk[m], kl[xs[m], ys[m]]), 1)
            w = pv < calm_level
            kl[xs[w], ys[w]] = kk[w]; tl[xs[w], ys[w]] = t
    return T, kz


def run2(D, Z, tau, calm, ret=None, see=None):
    """The memory of card 182 as run: per world cell, the last calm token and the last token of any clarity, each
    written when two looks in a row agree. A query reads the calm token, or the other where no calm look exists.
    pairs: re-observations among calm tokens (what the persistence head learns from)."""
    P = {k: [] for k in "zl zn dt last_cls now_cls t".split()}
    Q = {k: [] for k in "zl dt has i mem_cls".split()}
    cls62 = D["cls"][:, M62]
    rmap = None
    if ret is not None:
        rmap = -np.ones((len(Z), 7, 9), np.int64)
        rmap[ret["t"], ret["r"], ret["c"]] = np.arange(len(ret["t"]))
        rmap = rmap[:, M62]
    NEG = -10 ** 6
    cells = []
    for a, b in episodes(D):
        tl = np.full((2, 64, 64), NEG, np.int64)        # [calm, any]
        zl = np.zeros((2, 64, 64, DIM), np.float32)
        cl = np.zeros((2, 64, 64), np.int8)
        tp = np.full((64, 64), NEG, np.int64)
        zp = np.zeros((64, 64, DIM), np.float32)
        for t in range(a, b):
            x = D["pos"][t, 0] - 4 + RC[:, 1]
            y = D["pos"][t, 1] - 3 + RC[:, 0]
            inb = (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
            xs, ys, z, c = x[inb], y[inb], Z[t][inb], cls62[t][inb]
            if rmap is not None:
                q = rmap[t][inb]
                m = q >= 0
                if m.any():
                    s = np.where(tl[0, xs[m], ys[m]] > NEG // 2, 0, 1)
                    Q["zl"].append(zl[s, xs[m], ys[m]]); Q["dt"].append(t - tl[s, xs[m], ys[m]])
                    Q["has"].append(np.where(tl[s, xs[m], ys[m]] > NEG // 2, 1 + s, 0)); Q["i"].append(q[m])
                    Q["mem_cls"].append(cl[s, xs[m], ys[m]])
            if see is not None and not see[t]:          # asleep: nothing is looked at
                continue
            ok = (tp[xs, ys] == t - 1) & (np.linalg.norm(z - zp[xs, ys], axis=-1) < tau)
            okc = ok & calm[t][inb]
            new = okc & (tl[0, xs, ys] > NEG // 2) & (t - tl[0, xs, ys] >= 2)
            if new.any():
                P["zl"].append(zl[0, xs[new], ys[new]]); P["zn"].append(z[new]); P["dt"].append(t - tl[0, xs[new], ys[new]])
                P["last_cls"].append(cl[0, xs[new], ys[new]]); P["now_cls"].append(c[new]); P["t"].append(np.full(new.sum(), t))
            zl[0, xs[okc], ys[okc]] = z[okc]; tl[0, xs[okc], ys[okc]] = t; cl[0, xs[okc], ys[okc]] = c[okc]
            zl[1, xs[ok], ys[ok]] = z[ok]; tl[1, xs[ok], ys[ok]] = t; cl[1, xs[ok], ys[ok]] = c[ok]
            zp[xs, ys] = z; tp[xs, ys] = t
        cells.append(int((tl[1] > NEG // 2).sum()))
    cat = lambda d: {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in d.items()}
    P, Q = cat(P), cat(Q)
    Q["cells_per_episode"] = np.array(cells)
    return P, Q


def run3(D, Z, tau, calm, ret=None, see=None, keep=False, avg=False, dump=None):
    """Card 182.1: the same two-slot memory as run2, but pairs and queries carry both slots. The slot a query reports
    ("last seen") is the calm one where it exists, else the other.
    pairs: every calm, agreeing look at a cell whose reported slot is two or more steps old.
    keep=True: a look that agrees with the slot's token (distance under tau) renews its time and leaves the token.
    avg=True: a look that agrees with the slot's token is averaged into it (the mean of the looks so far, renormalised)."""
    P = {k: [] for k in "zc dtc hc za dta zn rep_cls now_cls t".split()}
    Q = {k: [] for k in "zc dtc hc za dta ha i calm_cls any_cls".split()}
    cls62 = D["cls"][:, M62]
    rmap = None
    if ret is not None:
        rmap = -np.ones((len(Z), 7, 9), np.int64)
        rmap[ret["t"], ret["r"], ret["c"]] = np.arange(len(ret["t"]))
        rmap = rmap[:, M62]
    NEG = -10 ** 6
    cells = []
    for a, b in episodes(D):
        tl = np.full((2, 64, 64), NEG, np.int64)        # [calm, any]
        zl = np.zeros((2, 64, 64, DIM), np.float32)
        cl = np.zeros((2, 64, 64), np.int8)
        tp = np.full((64, 64), NEG, np.int64)
        zp = np.zeros((64, 64, DIM), np.float32)
        acc = np.zeros((2, 64, 64, DIM), np.float32)    # avg: the sum of the looks behind each token
        for t in range(a, b):
            x = D["pos"][t, 0] - 4 + RC[:, 1]
            y = D["pos"][t, 1] - 3 + RC[:, 0]
            inb = (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
            xs, ys, z, c = x[inb], y[inb], Z[t][inb], cls62[t][inb]
            if rmap is not None:
                q = rmap[t][inb]
                m = q >= 0
                if m.any():
                    u, v = xs[m], ys[m]
                    Q["zc"].append(zl[0, u, v]); Q["dtc"].append(t - tl[0, u, v]); Q["hc"].append(tl[0, u, v] > NEG // 2)
                    Q["za"].append(zl[1, u, v]); Q["dta"].append(t - tl[1, u, v]); Q["ha"].append(tl[1, u, v] > NEG // 2)
                    Q["i"].append(q[m]); Q["calm_cls"].append(cl[0, u, v]); Q["any_cls"].append(cl[1, u, v])
            if see is not None and not see[t]:          # asleep: nothing is looked at
                continue
            ok = (tp[xs, ys] == t - 1) & (np.linalg.norm(z - zp[xs, ys], axis=-1) < tau)
            okc = ok & calm[t][inb]
            hc, ha = tl[0, xs, ys] > NEG // 2, tl[1, xs, ys] > NEG // 2
            age = np.where(hc, t - tl[0, xs, ys], t - tl[1, xs, ys])
            new = okc & ha & (age >= 2)
            if new.any():
                u, v = xs[new], ys[new]
                P["zc"].append(zl[0, u, v]); P["dtc"].append(t - tl[0, u, v]); P["hc"].append(hc[new])
                P["za"].append(zl[1, u, v]); P["dta"].append(t - tl[1, u, v]); P["zn"].append(z[new])
                P["rep_cls"].append(np.where(hc[new], cl[0, u, v], cl[1, u, v])); P["now_cls"].append(c[new]); P["t"].append(np.full(new.sum(), t))
            for sl, w in ((0, okc), (1, ok)):
                wz = w
                if keep:                                # the token is replaced only when the look disagrees with it
                    wz = w & ~((tl[sl, xs, ys] > NEG // 2) & (np.linalg.norm(z - zl[sl, xs, ys], axis=-1) < tau))
                if avg:
                    agree = w & (tl[sl, xs, ys] > NEG // 2) & (np.linalg.norm(z - zl[sl, xs, ys], axis=-1) < tau)
                    fresh = w & ~agree
                    acc[sl, xs[fresh], ys[fresh]] = z[fresh]
                    acc[sl, xs[agree], ys[agree]] += z[agree]
                    mean = acc[sl, xs[w], ys[w]]
                    zl[sl, xs[w], ys[w]] = mean / np.linalg.norm(mean, axis=-1, keepdims=True); cl[sl, xs[w], ys[w]] = c[w]
                else:
                    zl[sl, xs[wz], ys[wz]] = z[wz]; cl[sl, xs[wz], ys[wz]] = c[wz]
                tl[sl, xs[w], ys[w]] = t
            zp[xs, ys] = z; tp[xs, ys] = t
        cells.append(int((tl[1] > NEG // 2).sum()))
        if dump is not None:                            # what the memory holds at the end of the episode (card 183)
            h, hc = tl[1] > NEG // 2, tl[0] > NEG // 2
            dump.append((np.where(hc[..., None], zl[0], zl[1])[h], np.where(hc, cl[0], cl[1])[h]))
    cat = lambda d: {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in d.items()}
    P, Q = cat(P), cat(Q)
    Q["cells_per_episode"] = np.array(cells)
    return P, Q


def run(D, Z, tau, ret=None, trust="agree", calm=None, Zw=None):
    """One pass. Returns (pairs, queries).
    pairs: every time a trusted token is written to a cell whose last trusted token is two or more steps old.
    queries: the memory's state just before each of the test bed's returns (ret: dict from card 181's returns())."""
    P = {k: [] for k in "zl zn dt last_cls now_cls t".split()}
    Q = {k: [] for k in "zl dt has i".split()}
    cls62 = D["cls"][:, M62]
    rmap = None
    if ret is not None:
        rmap = -np.ones((len(Z), 7, 9), np.int64)
        rmap[ret["t"], ret["r"], ret["c"]] = np.arange(len(ret["t"]))
        rmap = rmap[:, M62]
    for a, b in episodes(D):
        tl = np.full((64, 64), -10 ** 6, np.int64)      # time of the last trusted token
        zl = np.zeros((64, 64, DIM), np.float32)
        cl = np.zeros((64, 64), np.int8)
        tp = np.full((64, 64), -10 ** 6, np.int64)      # time of the last look, trusted or not
        zp = np.zeros((64, 64, DIM), np.float32)
        for t in range(a, b):
            x = D["pos"][t, 0] - 4 + RC[:, 1]
            y = D["pos"][t, 1] - 3 + RC[:, 0]
            inb = (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
            xs, ys, z, c = x[inb], y[inb], Z[t][inb], cls62[t][inb]
            if rmap is not None:
                q = rmap[t][inb]
                m = q >= 0
                if m.any():
                    Q["zl"].append(zl[xs[m], ys[m]]); Q["dt"].append(t - tl[xs[m], ys[m]])
                    Q["has"].append(tl[xs[m], ys[m]] > -10 ** 5); Q["i"].append(q[m])
            if trust == "agree":
                ok = (tp[xs, ys] == t - 1) & (np.linalg.norm(z - zp[xs, ys], axis=-1) < tau)
            else:                                       # trust every look
                ok = np.ones(len(xs), bool)
            if calm is not None:                        # and the cell's picture must not be boiling
                ok &= calm[t][inb]
            new = ok & (tl[xs, ys] > -10 ** 5) & (t - tl[xs, ys] >= 2)
            if new.any():
                P["zl"].append(zl[xs[new], ys[new]]); P["zn"].append((z if Zw is None else Zw[t][inb])[new]); P["dt"].append(t - tl[xs[new], ys[new]])
                P["last_cls"].append(cl[xs[new], ys[new]]); P["now_cls"].append(c[new]); P["t"].append(np.full(new.sum(), t))
            zw = z if Zw is None else Zw[t][inb]         # the token written may be the look's calm equivalent
            zl[xs[ok], ys[ok]] = zw[ok]; tl[xs[ok], ys[ok]] = t; cl[xs[ok], ys[ok]] = c[ok]
            zp[xs, ys] = z; tp[xs, ys] = t
    cat = lambda d: {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in d.items()}
    return cat(P), cat(Q)
