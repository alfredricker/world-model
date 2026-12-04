"""Card 208, data check (section 4): are the changes there, can a change be read from tokens, is the pose's change in
every cache?

  MEMMAX=24G bash tools/card181/run.sh 500 python tools/card208/check208.py     -> runs/208/datacheck_s0.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card202"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card203"))
import data as X  # noqa: E402
import prep2  # noqa: E402
from data import K, OFF, P, W  # noqa: E402

TH, THB = 0.995, 1e-2
D4 = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
KIND = {5: "do", 6: "sleep", **{a: "place" for a in range(7, 11)}, **{a: "make" for a in range(11, 17)}}
SIDE = 2 * W + 1
CELL = -np.ones((9, 7), int)
for c, (dx, dy) in enumerate(OFF):
    CELL[dx + 4, dy + 3] = c


def one(nm, D):
    n = len(D["ep"])
    a, ep, pos, face, inv = D["act"].astype(int), D["ep"], D["pos"].astype(int), D["face"].astype(int), D["inv"].astype(int)
    cls, mat = D["cls"].astype(int), D["mat"].astype(int)
    nxt = np.r_[ep[1:] == ep[:-1], False]
    sh = np.r_[pos[1:] - pos[:-1], [[0, 0]]]
    dark = D["light"] < 0.5
    t = np.flatnonzero(nxt)
    res = {}
    for lab, m in (("day", ~dark), ("dark", dark)):
        r = {}
        mv = nxt & m & (a >= 1) & (a <= 4)
        blocked = mv & (sh == 0).all(1)
        ahead = cls[np.arange(n), 3 + D4[np.clip(a, 0, 4), 1], 4 + D4[np.clip(a, 0, 4), 0]]
        by = np.bincount(ahead[blocked], minlength=30)
        r["moves"] = dict(free=int((mv & ~blocked).sum()), blocked=int(blocked.sum()),
                          blocked_by={(K.NAMES[k] if k < len(K.NAMES) else f"creature{k - 12}"): int(v) for k, v in enumerate(by) if v})
        # interactions: the faced position's material, an item count, or food/drink rising
        fm0 = mat[np.arange(n), 3 + face[:, 1], 4 + face[:, 0]]
        fm1 = np.r_[fm0[1:], 0]                       # valid where the agent did not move and did not turn
        di = np.r_[inv[1:] - inv[:-1], np.zeros((1, inv.shape[1]), int)]
        eff = (fm1 != fm0) | (di[:, 4:] != 0).any(1) | (di[:, 1:3] > 0).any(1)
        for kind in ("do", "place", "make", "sleep"):
            mk = nxt & m & np.isin(a, [k for k, v in KIND.items() if v == kind])
            r[kind] = dict(steps=int(mk.sum()), changed=int((mk & eff).sum()))
        r["own_changes"] = dict(vital_falls=int((nxt & m & (di[:, :4] < 0).any(1)).sum()))
        res[lab] = r
    res["steps"] = n
    return res


def read_changes(D, zw, zbs_raw):
    """On steps where the agent does not move: does a token change exactly where the simulator says its position or
    slot changed? World: every view cell. Body: every item slot. By day and in the dark (dark at either step)."""
    n = len(D["ep"])
    ep, pos, inv, cls = D["ep"], D["pos"].astype(int), D["inv"].astype(int), D["cls"].reshape(n, -1)[:, X.C62].astype(int)
    still = np.r_[(ep[1:] == ep[:-1]) & (pos[1:] == pos[:-1]).all(1), False]
    dark = D["light"] < 0.5
    darkpair = dark | np.r_[dark[1:], False]
    out = {}
    for lab, m in (("day", still & ~darkpair), ("dark", still & darkpair), ("dark_awake", still & darkpair & ~D["sleep"] & ~np.r_[D["sleep"][1:], False])):
        t = np.flatnonzero(m)
        if len(t) > 60000:
            t = np.random.default_rng(0).choice(t, 60000, replace=False)
        cos, db = [], []
        for i in range(0, len(t), 4096):
            tt = torch.as_tensor(t[i:i + 4096], device="cuda")
            cos.append((zw.view(n, 62, 64)[tt].float() * zw.view(n, 62, 64)[tt + 1].float()).sum(-1).cpu().numpy())
            db.append((zbs_raw[tt].float() - zbs_raw[tt + 1].float()).abs().amax(-1).cpu().numpy()[:, :16])
        cos, db = np.concatenate(cos), np.concatenate(db)
        chg = cls[t] != cls[t + 1]
        bch = inv[t] != inv[t + 1]
        out[lab] = dict(steps=int(len(t)),
                        world_unchanged_matches=float((cos[~chg] > TH).mean()), world_unchanged_cos_p05=float(np.percentile(cos[~chg], 5)),
                        world_changed_differs=float((cos[chg] <= TH).mean()) if chg.any() else None, world_changed=int(chg.sum()),
                        body_unchanged_matches=float((db[~bch] < THB).mean()), body_changed_differs=float((db[bch] >= THB).mean()) if bch.any() else None,
                        body_changed=int(bch.sum()))
    # the same world position seen from another view cell (the agent moved): does its token match?
    mvd = np.r_[(ep[1:] == ep[:-1]) & (np.abs(pos[1:] - pos[:-1]).sum(1) == 1), False]
    for lab, m in (("day", mvd & ~darkpair), ("dark", mvd & darkpair)):
        t = np.flatnonzero(m)[:40000]
        s = pos[t + 1] - pos[t]
        cs, ok = [], []
        for c, (dx, dy) in enumerate(OFF):                 # view cell c at t+1 is world offset OFF[c] + s at t
            x, y = dx + s[:, 0] + 4, dy + s[:, 1] + 3
            inside = (x >= 0) & (x < 9) & (y >= 0) & (y < 7)
            c0 = CELL[np.clip(x, 0, 8), np.clip(y, 0, 6)]
            good = inside & (c0 >= 0)
            tt = torch.as_tensor(t[good], device="cuda")
            za = zw.view(n, 62, 64)[tt, torch.as_tensor(c0[good], device="cuda")].float()
            zb = zw.view(n, 62, 64)[tt + 1, c].float()
            same = cls[t[good], c0[good]] == cls[t[good] + 1, c]
            cs.append((za * zb).sum(-1).cpu().numpy()[same])
        cs = np.concatenate(cs)
        out[f"moved_{lab}"] = dict(pairs=int(len(cs)), unchanged_matches=float((cs > TH).mean()), cos_p05=float(np.percentile(cs, 5)))
    return out


def shift_from_bank(win, t):
    """The agent's shift between steps t and t+1, from how the bank's older entries move. win: (n, 2, 625) cpu."""
    A = win[t, 0].view(-1, SIDE, SIDE).cuda().long()
    Bn = win[t + 1, 0].view(-1, SIDE, SIDE).cuda().long()
    old = (Bn >= 0) & (Bn < ((t + 1) * 62).cuda()[:, None, None])
    best = torch.zeros(len(t), dtype=torch.long, device="cuda")
    bad_best = torch.full((len(t),), 10 ** 9, device="cuda")
    for k, (sx, sy) in enumerate(D4):
        Ash = torch.roll(A, shifts=(-int(sx), -int(sy)), dims=(1, 2))        # Ash[i, j] = A[i + sx, j + sy]
        valid = torch.ones(SIDE, SIDE, dtype=torch.bool, device="cuda")
        if sx: valid[(SIDE - 1) if sx > 0 else 0, :] = False
        if sy: valid[:, (SIDE - 1) if sy > 0 else 0] = False
        bad = (old & valid & (Bn != Ash)).sum((1, 2))
        take = bad < bad_best
        best[take] = k; bad_best[take] = bad[take]
    return torch.as_tensor(D4, device="cuda")[best], bad_best


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.42)
    out = {}
    L = prep2.load("learn2", 0)
    L["cls"] = np.where(L["obj"] > 0, 12 + L["obj"], L["mat"]).astype(np.int8) if "cls" not in L else L["cls"]
    out["train"] = one("learn2", L)
    n = len(L["ep"])
    # item i is drawn in body tile i: a slot's token changes when, and only when, its count does
    out["read_train"] = read_changes(L, L["zw"], L["zb"])
    ep = L["ep"]
    t = torch.as_tensor(np.flatnonzero(np.r_[ep[1:] == ep[:-1], False]))
    sh_true = torch.as_tensor(np.r_[L["pos"][1:].astype(int) - L["pos"][:-1].astype(int), [[0, 0]]])[t]
    agree, amb = 0, 0
    for i in range(0, len(t), 4000):
        s, bad = shift_from_bank(L["win"], t[i:i + 4000])
        agree += int((s.cpu() == sh_true[i:i + 4000]).all(1).sum()); amb += int((bad > 0).sum())
    out["shift_from_bank"] = dict(steps=int(len(t)), equals_stored=agree / len(t), with_mismatch=amb)
    del L
    torch.cuda.empty_cache()
    E = P.load("eval", 0)
    out["held_out"] = one("eval", E)
    out["read_held_out"] = read_changes(E, E["zw"], E["zb"])
    json.dump(out, open(P.ROOT / "runs" / "208" / "datacheck_s0.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
