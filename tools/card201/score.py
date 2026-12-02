"""Card 201, scoring shared by the data check, the baselines and the model: boundaries against truth events, returns of
a world position to view, creature sightings seen again, and the plain change of tokens between two frames."""
import numpy as np
import torch

from prep import EVENTS, OFF, W

GROUPS3 = dict(gain=("gain",), sleep=("sleep",), health_death=("hdrop", "death"))    # the gate's three groups


def near(x, ep, k=1):
    """x dilated by +-k steps inside an episode."""
    out = x.copy()
    for s in range(1, k + 1):
        same = ep[s:] == ep[:-s]
        out[s:] |= x[:-s] & same
        out[:-s] |= x[s:] & same
    return out


def boundary_scores(opened, D, first=None):
    """opened: (n,) bool, the steps a detector calls a boundary. Truth events within one step count as found.
    Precision is shared by the classes (a detection has no class): the share of detections within one step of any
    listed event. `strict` counts every other detection as false; `lenient` leaves out detections within one step of an
    unlisted change of a body token (a vital's tick, eating, drinking, health regained, an item used up)."""
    ep = D["ep"]
    opened = opened.copy()
    if first is not None:
        opened[first] = False                           # an episode's first step is not a detection
    ev = {k: D[f"ev_{k}"] for k in EVENTS}
    anyev = np.zeros(len(ep), bool)
    for v in ev.values():
        anyev |= v
    near_open, near_ev, near_other = near(opened, ep), near(anyev, ep), near(D["ev_other_body"], ep)
    out = dict(rate=float(opened.mean()), detections=int(opened.sum()))
    for mode, det in (("strict", opened), ("lenient", opened & ~(near_other & ~near_ev))):
        prec = float((det & near_ev).sum() / max(det.sum(), 1))
        rec = {k: float((v & near_open).sum() / max(v.sum(), 1)) for k, v in ev.items()}
        f1 = lambda r: 2 * prec * r / max(prec + r, 1e-9)
        g3 = {}
        for g, ks in GROUPS3.items():
            m = np.zeros(len(ep), bool)
            for k in ks:
                m |= ev[k]
            g3[g] = f1(float((m & near_open).sum() / max(m.sum(), 1)))
        out[mode] = dict(precision=prec, recall=rec, f1={k: f1(r) for k, r in rec.items()},
                         macro_f1=float(np.mean([f1(r) for r in rec.values()])), f1_groups3=g3,
                         macro_f1_groups3=float(np.mean(list(g3.values()))),
                         pooled_f1=f1(float((anyev & near_open).sum() / max(anyev.sum(), 1))))
    out["recall_other_body"] = float((D["ev_other_body"] & near_open).sum() / max(D["ev_other_body"].sum(), 1))
    return out


def auroc(score, y):
    score, y = np.asarray(score, np.float64), np.asarray(y, bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    s = score[order]
    rank = np.empty(len(s))
    i = 0
    while i < len(s):                                   # mean ranks for ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        rank[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((rank[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def auroc_fast(score, y):
    """AUROC on the GPU for long arrays (ties broken arbitrarily)."""
    y = y.bool()
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    rank = torch.empty_like(score, dtype=torch.float64)
    rank[torch.argsort(score)] = torch.arange(1, len(score) + 1, device=score.device, dtype=torch.float64)
    return float((rank[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def prev_entry(D, t, j):
    """For frame t and view cell j: the bank's latest look at that world position as it stood after frame t-1
    (flat index or -1). t must not be an episode's first step."""
    pos = D["pos"].astype(np.int64)
    dx = pos[t, 0] - pos[t - 1, 0] + OFF[j, 0] + W
    dy = pos[t, 1] - pos[t - 1, 1] + OFF[j, 1] + W
    ok = (dx >= 0) & (dx <= 2 * W) & (dy >= 0) & (dy <= 2 * W)
    lin = torch.as_tensor(np.clip(dx, 0, 2 * W) * (2 * W + 1) + np.clip(dy, 0, 2 * W), device=D["win"].device)
    e = D["win"][torch.as_tensor(t - 1, device=lin.device), 0, lin].cpu().numpy().astype(np.int64)
    return np.where(ok, e, -1)


def returns(D, min_gap=50):
    """Every time a world position comes back into view after `min_gap` or more steps out of it (by geometry alone).
    -> dict: step t, view cell j, gap, the flat index of the last look, truth class now and at the last look,
    whether a dark frame (the simulator's light under 0.3, scoring only) lay between."""
    n = len(D["ep"])
    tt, jj = np.meshgrid(np.arange(n), np.arange(62), indexing="ij")
    tt, jj = tt.ravel(), jj.ravel()
    keep = D["tin"][tt] > 0
    tt, jj = tt[keep], jj[keep]
    e = np.concatenate([prev_entry(D, tt[i:i + 2 ** 20], jj[i:i + 2 ** 20]) for i in range(0, len(tt), 2 ** 20)])
    gap = tt - e // 62 - 1
    m = (e >= 0) & (gap >= min_gap)
    tt, jj, e, gap = tt[m], jj[m], e[m], gap[m]
    cls = D["cls"].reshape(n, -1)
    c62 = np.flatnonzero(np.ones((7, 9), bool).ravel() & (np.arange(63) != 31))           # view cell -> index in the 7 x 9 grid
    dark = np.r_[0, np.cumsum(D["light"] < 0.3)]
    return dict(t=tt, j=jj, gap=gap, e=e, now=cls[tt, c62[jj]], last=cls[e // 62, c62[e % 62]],
                dark=(dark[tt + 1] - dark[e // 62]) > 0)


def sightings(D, mobs, max_dt=30, share=0.6, r=4):
    """Creature sightings seen again. A sighting: a creature (truth, scoring only) at view cell j of frame t0 whose world
    position is out of view at t0+1. It is seen again at the first step t1, 2 to max_dt later, at which at least
    `share` of the (2r+1)^2 positions around it are in view and fewer were at t1-1. Truth: a creature of the same class
    in view at t1 within r (Chebyshev) of the position.
    -> dict: t0, j, t1, dt, the offset of the position from the agent at t1-1, truth, class."""
    n = len(D["ep"])
    pos, ep = D["pos"].astype(np.int64), D["ep"]
    cls = D["cls"]
    out = {k: [] for k in "t0 j t1 dt qx qy y cls".split()}
    vx, vy = np.meshgrid(np.arange(-4, 5), np.arange(-3, 4), indexing="ij")              # view offsets, own cell included
    area = (2 * r + 1) ** 2
    for c in mobs:
        t0s, rr, cc = np.nonzero(cls == c)
        for t0, r0, c0 in zip(t0s, rr, cc):
            if t0 + 2 >= n or ep[t0 + 2] != ep[t0]:
                continue
            px, py = pos[t0, 0] + c0 - 4, pos[t0, 1] + r0 - 3
            if abs(px - pos[t0 + 1, 0]) <= 4 and abs(py - pos[t0 + 1, 1]) <= 3:
                continue                                # still in view at the next step: not the last look
            prev = 0.0
            for t1 in range(t0 + 1, min(t0 + max_dt, n - 1) + 1):
                if ep[t1] != ep[t0]:
                    break
                ox, oy = pos[t1, 0] - px, pos[t1, 1] - py                               # the agent seen from the position
                seen = max(0, min(r, ox + 4) - max(-r, ox - 4) + 1) * max(0, min(r, oy + 3) - max(-r, oy - 3) + 1) / area
                if seen >= share and prev < share and t1 >= t0 + 2:
                    wx, wy = vx + pos[t1, 0] - px, vy + pos[t1, 1] - py                  # view cells seen from the position
                    inr = (np.abs(wx) <= r) & (np.abs(wy) <= r)
                    y = bool((cls[t1].T[inr] == c).any())
                    for k, v in zip(out, (t0, r0 * 9 + c0, t1, t1 - t0, px - pos[t1 - 1, 0], py - pos[t1 - 1, 1], y, c)):
                        out[k].append(v)
                    break
                prev = seen
    return {k: np.asarray(v) for k, v in out.items()}


def change_signal(D):
    """The plain change of tokens between frames t-1 and t: (body, world), each (n,) on the CPU. Body: the summed
    distance of each body token from itself a step before. World: the summed distance of each world token from the token
    at the same world position a step before, over positions in view in both frames."""
    n = len(D["ep"])
    dev = D["zb"].device
    body = torch.zeros(n, device=dev)
    body[1:] = (D["zb"][1:].float() - D["zb"][:-1].float()).norm(dim=-1).sum(1)
    world = torch.zeros(n, device=dev)
    pos = torch.as_tensor(D["pos"].astype(np.int64), device=dev)
    off = torch.as_tensor(OFF, device=dev)
    for i in range(1, n, 8192):
        t = torch.arange(i, min(i + 8192, n), device=dev)
        d = pos[t] - pos[t - 1]
        lx, ly = d[:, :1] + off[None, :, 0] + W, d[:, 1:] + off[None, :, 1] + W
        inr = (lx >= 0) & (lx <= 2 * W) & (ly >= 0) & (ly <= 2 * W)                    # false across an episode's start
        e = torch.gather(D["win"][t - 1, 0], 1, (lx.clamp(0, 2 * W) * (2 * W + 1) + ly.clamp(0, 2 * W))).long()   # (b, 62)
        ok = inr & (e >= 0) & (e // 62 == (t - 1)[:, None])
        zp = D["zw"][e.clamp(min=0)].float()
        zn = D["zw"].view(n, 62, 64)[t].float()
        world[t] = ((zn - zp).norm(dim=-1) * ok).sum(1)
    first = torch.as_tensor(D["tin"] == 0, device=dev)
    body[first] = 0; world[first] = 0
    return body.cpu().numpy(), world.cpu().numpy()
