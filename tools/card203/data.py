"""Card 203, shared data: card 201's cached token streams and bank, plus the truth the scorer needs (never an input).

Truth per step (numpy, for scoring and for goals given as examples): how many steps until the episode's early end,
the inventory stage, steps until each bar-1 goal is next true, whether a table or stone is remembered out of view,
whether the agent stands in a closed pocket ("sealed": at most 4 cells can be walked to, as tools/card181/record.py).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card201"))
import prep as P  # noqa: E402
from prep import K, OFF, W  # noqa: E402

dev = "cuda"
SLOT = {k: i for i, k in enumerate(K.ITEMS)}             # Crafter draws item i in body tile i (engine.ItemView)
C62 = np.flatnonzero(np.arange(63) != 31)                # view cell -> index in the 7 x 9 grid
WALK = [K.ID["grass"], K.ID["sand"], K.ID["path"]]
GOALS = ("wood_pickaxe", "stone_pickaxe", "table")


def sealed(mat):
    """mat: (7, 9) materials around the agent -> True when at most 4 cells can be walked to from the agent's cell."""
    s = (3, 4); seen = {s}; q = [s]
    while q:
        r, c = q.pop()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < 7 and 0 <= n[1] < 9 and n not in seen and mat[n] in WALK:
                seen.add(n); q.append(n)
                if len(seen) > 4:
                    return False
    return True


def next_true(flag, ep):
    """Steps from t to the next step >= t of the same episode at which flag holds; nan if none."""
    n = len(flag)
    out = np.full(n, np.nan)
    nxt = -1
    for t in range(n - 1, -1, -1):
        if t == n - 1 or ep[t + 1] != ep[t]:
            nxt = -1
        if flag[t]:
            nxt = t
        if nxt >= 0:
            out[t] = nxt - t
    return out


def truth(D):
    ep, inv, n = D["ep"], D["inv"].astype(np.int16), len(D["ep"])
    last = np.flatnonzero(np.r_[ep[1:] != ep[:-1], True])
    lastidx = last[np.searchsorted(last, np.arange(n))]
    died = D["ev_death"][lastidx]
    T = dict(lastidx=lastidx, died=died, ttd=np.where(died, lastidx - np.arange(n), np.inf))
    held = inv[:, 4:] > 0
    T["stage"] = (held * (1 << np.arange(held.shape[1]))).sum(1)
    ch = np.r_[True, (T["stage"][1:] != T["stage"][:-1]) | (ep[1:] != ep[:-1])]
    T["since_stage"] = np.arange(n) - np.maximum.accumulate(np.where(ch, np.arange(n), 0))
    tv = (D["cls"] == K.ID["table"]).any((1, 2))
    T["table_in_view"] = tv
    for g, f in (("wood_pickaxe", inv[:, SLOT["wood_pickaxe"]] > 0), ("stone_pickaxe", inv[:, SLOT["stone_pickaxe"]] > 0), ("table", tv)):
        y = next_true(f, ep)
        y[f] = np.nan                                    # asked only while the goal does not hold
        T[f"to_{g}"] = y
    dark = np.flatnonzero(D["light"] < 0.5)
    sl = np.zeros(n, bool)
    sl[dark] = [sealed(D["mat"][t]) for t in dark]
    T["sealed"] = sl                                     # computed where light < 0.5 only
    return T


def remembered(D, cls_id, chunk=8192):
    """Per step: a token of the class lies in the bank's latest looks, seen before this frame, and none is in view."""
    n = len(D["ep"])
    cls = torch.as_tensor(D["cls"].reshape(n, -1)[:, C62].astype(np.int64), device=dev)              # (n, 62)
    out = np.zeros(n, bool)
    for i in range(0, n, chunk):
        t = torch.arange(i, min(i + chunk, n), device=dev)
        e = D["win"][t, 0].long()
        ok = (e >= 0) & (e // 62 != t[:, None])
        c = cls[(e.clamp(min=0) // 62), e.clamp(min=0) % 62]
        out[i:i + chunk] = ((c == cls_id) & ok).any(1).cpu().numpy()
    return out & ~(D["cls"] == cls_id).any((1, 2))


def boot_ci(fn, ep, n_boot=1000, seed=0):
    """95% interval of fn(step mask or index array) over episodes resampled with replacement."""
    rng = np.random.default_rng(seed)
    eps = np.unique(ep)
    idx = {e: np.flatnonzero(ep == e) for e in eps}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(eps, len(eps))
        v = fn(np.concatenate([idx[e] for e in pick]))
        if v == v:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def stage_corr(score, T, D, goal, sel, min_steps=300, min_eps=10):
    """Mean over inventory stages of the rank correlation between a score and the recorded steps to the goal."""
    y = T[f"to_{goal}"]
    ok = sel & ~np.isnan(y)
    out = {}
    for s in np.unique(T["stage"][ok]):
        m = ok & (T["stage"] == s)
        if m.sum() >= min_steps and len(np.unique(D["ep"][m])) >= min_eps:
            out[int(s)] = (spearman(score[m], y[m]), int(m.sum()))
    return out
