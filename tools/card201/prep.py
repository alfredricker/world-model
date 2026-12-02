"""Card 201, shared data: token streams from card 181's frozen encoder, the episodic memory bank's index, truth events.

Recordings are joined into two sets: `learn` (train, poke, revisit, neglect) and `eval` (test, neglect_test, and
revisit_test, which only the memory measures use: it holds most of the creature sightings, as in card 185).

Token stream (per encoder seed): the 62 world tokens and 18 body tokens of every step, 64 numbers each (float16).

Memory bank (the same for every encoder seed; it holds positions and times, the tokens are looked up). A world token is
placed by the agent's pose. For every world position the bank keeps two entries: the latest look, and the last look of
the visit before (a visit is an unbroken run of steps with the position in view). `win[t]` is the bank as it stands
after frame t, cut to the 25 x 25 positions around the agent; each entry is the flat index step * 62 + view cell of the
look, or -1. The 25 x 25 cut is a cache for speed (Crafter's pose is a whole number of cells); the model reads entries
only through position differences and ages.

  bash tools/card181/run.sh 600 python tools/card201/prep.py [--seed 0]     -> runs/201/cache/
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card181"))
import common as K  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "runs" / "201" / "cache"
SETS = dict(learn=("train", "poke", "revisit", "neglect"), eval=("test", "neglect_test", "revisit_test"))
M62 = np.ones((7, 9), bool); M62[3, 4] = False
RC = np.argwhere(M62)                                   # the 62 view cells that are not the agent's own: (row, col)
OFF = np.stack([RC[:, 1] - 4, RC[:, 0] - 3], 1)         # view cell -> offset (dx, dy) from the agent
W = 12                                                  # the cut of the bank kept per step: 2W+1 positions a side
EVENTS = ("gain", "sleep", "vital0", "hdrop", "death")  # the card's five event classes


def truth(D, T):
    """Per-step truth for scoring. An event at step t is a change between frames t-1 and t (frame t shows it)."""
    ep, inv = D["ep"], D["inv"].astype(np.int16)
    n = len(ep)
    same = np.r_[False, ep[1:] == ep[:-1]]
    d = np.diff(inv, axis=0, prepend=inv[:1]); d[~same] = 0
    last = np.r_[ep[1:] != ep[:-1], True]
    first = ~same
    start = np.maximum.accumulate(np.where(first, np.arange(n), 0))
    tin = np.arange(n) - start
    ev = dict(gain=(d[:, 4:] > 0).any(1),
              sleep=np.r_[False, D["sleep"][1:] != D["sleep"][:-1]] & same,
              vital0=((d[:, 1:4] < 0) & (inv[:, 1:4] == 0)).any(1),
              hdrop=d[:, 0] < 0,
              death=last & (tin < T - 1))               # the last recorded step of an episode that ended early
    listed = np.zeros(n, bool)
    for k in EVENTS:
        listed |= ev[k]
    ev["other_body"] = (d != 0).any(1) & ~listed        # vital ticks, eating, drinking, health regained, items used up
    return ev, tin, last


def bank(pos, ep):
    """win: (n, 2, 2W+1, 2W+1) int32, indexed [step, entry, x - pos_x + W, y - pos_y + W]."""
    n = len(ep)
    win = np.full((n, 2, 2 * W + 1, 2 * W + 1), -1, np.int32)
    P = 64 + 2 * W + 16
    cells = np.arange(62)
    last0 = last1 = inview = None
    for t in range(n):
        if t == 0 or ep[t] != ep[t - 1]:
            last0, last1 = np.full((P, P), -1, np.int32), np.full((P, P), -1, np.int32)
            inview = np.zeros((P, P), bool)
            px = py = None
        x, y = pos[t, 0] + OFF[:, 0] + W + 8, pos[t, 1] + OFF[:, 1] + W + 8
        new = ~inview[x, y]
        last1[x[new], y[new]] = last0[x[new], y[new]]
        last0[x, y] = t * 62 + cells
        if px is not None:
            inview[px, py] = False
        inview[x, y] = True
        px, py = x, y
        ax, ay = pos[t, 0] + 8, pos[t, 1] + 8
        win[t, 0] = last0[ax:ax + 2 * W + 1, ay:ay + 2 * W + 1]
        win[t, 1] = last1[ax:ax + 2 * W + 1, ay:ay + 2 * W + 1]
    return win


def build(name):
    parts, off, src, tmax = [], 0, [], []
    for i, nm in enumerate(SETS[name]):
        p = K.load(nm)
        T = int(np.bincount(p["ep"]).max())
        ev, tin, last = truth(p, T)
        p["ep"] = p["ep"].astype(np.int64) + off
        off = int(p["ep"].max()) + 1
        p.update({f"ev_{k}": v for k, v in ev.items()})
        p["tin"], p["last"], p["src"] = tin, last, np.full(len(tin), i, np.int8)
        parts.append(p)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def encode(D, seed):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    net = nn.Sequential(nn.Linear(147, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 64)).cuda()
    sd = torch.load(K.RUNS / f"enc_b_s{seed}.pt")
    net.load_state_dict({k.replace("net.", ""): v for k, v in sd.items()})
    w, h = K.tiles(D["obs"])
    n = len(w)
    tok = np.concatenate([w[:, M62].reshape(n, 62, 147), h.reshape(n, 18, 147)], 1)
    out = np.zeros((n, 80, 64), np.float16)
    with torch.no_grad():
        for i in range(0, n, 4096):
            x = torch.tensor(tok[i:i + 4096]).cuda().float() / 255
            out[i:i + 4096] = F.normalize(net(x), dim=-1).half().cpu().numpy()
    return out


def load(name, seed, device="cuda"):
    """The cached set as a dict: numpy truth arrays, plus torch tensors zw (n*62, 64), zb (n, 18, 64), win on `device`."""
    import torch
    D = dict(np.load(CACHE / f"meta_{name}.npz"))
    z = np.load(CACHE / f"z_{name}_s{seed}.npy", mmap_mode="r")
    zt = torch.tensor(np.ascontiguousarray(z), device=device)
    D["zw"], D["zb"] = zt[:, :62].reshape(-1, 64).contiguous(), zt[:, 62:].contiguous()
    D["win"] = torch.tensor(np.load(CACHE / f"win_{name}.npy"), device=device).reshape(len(z), 2, -1)
    return D


if __name__ == "__main__":
    arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
    seed = int(arg("--seed", 0))
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        t0 = time.time()
        need_meta = not (CACHE / f"meta_{name}.npz").exists()
        need_z = not (CACHE / f"z_{name}_s{seed}.npy").exists()
        if not (need_meta or need_z):
            continue
        D = build(name)
        if need_meta:
            np.save(CACHE / f"win_{name}.npy", bank(D["pos"].astype(int), D["ep"]))
            keep = {k: v for k, v in D.items() if k != "obs"}
            keep["bright"] = D["obs"][:, :49, :63].reshape(len(D["ep"]), -1).mean(1).astype(np.float32)   # the frame's own mean pixel
            np.savez(CACHE / f"meta_{name}.npz", **keep)
        if need_z:
            np.save(CACHE / f"z_{name}_s{seed}.npy", encode(D, seed))
        print(f"{name}: {len(D['ep'])} steps, {int(D['ep'].max()) + 1} episodes, seed {seed}, {time.time() - t0:.0f} s", flush=True)
