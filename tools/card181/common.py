"""Card 181, shared: the recorded play, tiles, what the renderer hides at night, and returns of a world cell to view."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "181"
NAMES = ["none", "water", "grass", "stone", "path", "sand", "tree", "lava", "coal", "iron", "diamond", "table", "furnace",
         "player", "cow", "zombie", "skeleton", "arrow", "plant", "fence"]
ID = {n: i for i, n in enumerate(NAMES)}
STATIC = ["tree", "stone", "coal", "iron", "table"]
MOBS = ["cow", "zombie", "skeleton"]
BINS = [(1, 2), (3, 5), (6, 19), (20, 50), (51, 150), (151, 10 ** 6)]
BIN_NAMES = ["1-2", "3-5", "6-19", "20-50", "51-150", ">150"]
ITEMS = ['health', 'food', 'drink', 'energy', 'sapling', 'wood', 'stone', 'coal', 'iron', 'diamond', 'wood_pickaxe',
         'stone_pickaxe', 'iron_pickaxe', 'wood_sword', 'stone_sword', 'iron_sword']


def load(name):
    D = dict(np.load(RUNS / f"{name}.npz"))
    D["cls"] = np.where(D["obj"] > 0, 12 + D["obj"], D["mat"]).astype(np.int8)      # one class per view cell
    return D


def vignette():
    """The renderer's night mask at each view cell's centre (7 x 9): 0 at the centre of the view, near 1 in the corners."""
    xs = (np.arange(9) + 0.5) / 9 * 2 - 1
    ys = (np.arange(7) + 0.5) / 7 * 2 - 1
    return 1 - np.exp(-0.5 * (xs[None, :] ** 2 + ys[:, None] ** 2) / 0.25)


def noise_share(light):
    """Share of a cell's night image that is random noise, per step and view cell (truth; scoring only)."""
    amount = np.clip(2 * (0.5 - light), 0, 1)
    return (1 - light)[:, None, None] * amount[:, None, None] * vignette()[None]


def tiles(obs):
    """(n, 64, 64, 3) frames -> (n, 7, 9, 7, 7, 3) world tiles and (n, 2, 9, 7, 7, 3) inventory tiles."""
    n = len(obs)
    g = obs[:, :63, :63].reshape(n, 9, 7, 9, 7, 3).transpose(0, 1, 3, 2, 4, 5)
    return g[:, :7], g[:, 7:]


def returns(D, readable, min_gap=1):
    """Each time a world cell comes back into view after being out of it for `gap` steps.
    readable: (n, 7, 9) bool, the cells of each frame counted as seen. The agent's own cell is never counted.
    -> dict of arrays: step index t, view cell r, c, gap, class when last seen, class now, episode."""
    out = {k: [] for k in "t r c gap last now ep".split()}
    rr, cc = np.meshgrid(np.arange(7), np.arange(9), indexing="ij")
    ep = D["ep"]
    starts = np.r_[0, np.flatnonzero(np.diff(ep) != 0) + 1, len(ep)]
    for a, b in zip(starts[:-1], starts[1:]):
        last_t = np.full((64, 64), -1, np.int32)
        last_c = np.zeros((64, 64), np.int8)
        for t in range(a, b):
            x = D["pos"][t, 0] - 4 + cc
            y = D["pos"][t, 1] - 3 + rr
            ok = readable[t] & (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
            ok[3, 4] = False
            xs, ys, cl = x[ok], y[ok], D["cls"][t][ok]
            lt = last_t[xs, ys]
            gap = (t - a) - lt - 1
            m = (lt >= 0) & (gap >= min_gap)
            if m.any():
                out["t"].append(np.full(m.sum(), t)); out["r"].append(rr[ok][m]); out["c"].append(cc[ok][m])
                out["gap"].append(gap[m]); out["last"].append(last_c[xs, ys][m]); out["now"].append(cl[m])
                out["ep"].append(np.full(m.sum(), ep[t]))
            last_t[xs, ys] = t - a
            last_c[xs, ys] = cl
    return {k: np.concatenate(v) for k, v in out.items()}


def bin_of(gap):
    b = np.full(len(gap), -1)
    for i, (lo, hi) in enumerate(BINS):
        b[(gap >= lo) & (gap <= hi)] = i
    return b
