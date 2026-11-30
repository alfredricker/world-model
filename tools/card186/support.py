"""Card 186: what each statement's recorded tries say, for revising it after a live failure.
Per statement with a body effect:
  body   per body slot, the tokens seen at its recorded successes, and how many recorded failed tries that met every
         stated condition had the slot outside them (card 184.1);
  world  per region (front, near1, near2), each token cluster present at 0.9 or more of its recorded successes, with
         the same count of unexplained failed tries that lacked it. The class is kept for scoring only.

  bash tools/card181/run.sh 300 python tools/card186/support.py --seed 0 [--tokens truth] [--damage-world]
      -> runs/186/support_<tokens>[_dw]_s<seed>.pt
"""
import sys

import numpy as np
import torch

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, TOK = int(arg("--seed", 0)), arg("--tokens", "z")
DW = "--damage-world" in sys.argv                       # R1: the two pickaxe statements without their world conditions
QUIET = "--quiet" in sys.argv

import mem as M                                         # noqa: E402
from mem import K                                       # noqa: E402
import agent as A                                       # noqa: E402
from crafter import constants as C                      # noqa: E402

ITEMS = list(C.items)
DAMAGED = ("make_wood_pickaxe", "make_stone_pickaxe")
parts, off = [], 0
for nm in ("train", "poke"):
    p = K.load(nm)
    p["ep"] = p["ep"].astype(np.int64) + off
    off = int(p["ep"].max()) + 1
    parts.append(p)
D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
n = len(D["ep"])
cls62 = D["cls"][:, M.M62]
if TOK == "truth":
    Zw = np.eye(20, dtype=np.float32)[cls62]
    Zb = np.zeros((n, 18, 10), np.float32)
    Zb[np.arange(n)[:, None], np.arange(16)[None], np.clip(D["inv"], 0, 9)] = 1
else:
    Zw, Zb = M.encode(D, SEED, "_b")
stm = torch.load(K.ROOT / "runs" / "183" / f"statements_{TOK}_s{SEED}.pt", weights_only=False)
tau = 0.6 if TOK == "truth" else float(stm["tau"])
if DW:
    for S in stm["statements"]:
        if S["name"] in DAMAGED:
            S["conds"] = [c for c in S["conds"] if c["kind"] != "world"]
ok = np.r_[D["ep"][1:] == D["ep"][:-1], False] & ~D["sleep"]
front = A.IDX62[3 + D["face"][:, 1], 4 + D["face"][:, 0]]
REG = dict(near1=np.array(A.NEAR1), near2=np.array(A.NEAR2), view=np.arange(62))
inset = lambda T, S: (np.linalg.norm(T[:, None] - S[None], axis=-1) < 0.02).any(1)
rng = np.random.default_rng(186 + SEED)


def region(tries, where):
    """Tokens (m, k, d) and classes (m, k) of a region at each try."""
    if where == "front":
        return Zw[tries, front[tries]][:, None], cls62[tries, front[tries]][:, None]
    return Zw[tries][:, REG[where]], cls62[tries][:, REG[where]]


out, report = [], {}
for S in stm["statements"]:
    if not S["body"]:
        out.append(None)
        continue
    tries = np.flatnonzero(ok & (D["act"] == S["action"]))
    succ = np.zeros(len(tries), bool)
    for slot, bef, aft in S["body"]:
        b, a = Zb[tries, slot], Zb[tries + 1, slot]
        for i in range(len(bef)):
            succ |= (np.linalg.norm(b - bef[i], axis=1) < 0.02) & (np.linalg.norm(a - aft[i], axis=1) < 0.02)
    hold = np.ones(len(tries), bool)
    for c in S["conds"]:
        if c["kind"] == "body":
            hold &= Zb[tries, c["where"]] @ c["w"] + c["b"] >= c["thr"]
        elif c["where"] == "front":
            hold &= Zw[tries, front[tries]] @ c["w"] + c["b"] >= c["thr"]
        else:
            hold &= ((Zw[tries][:, REG[c["where"]]] @ c["w"]).max(1) + c["b"]) >= c["thr"]
    ff = hold & ~succ
    support, lack, absent = [], [], []                   # absent: per unexplained failed try, which suspects it lacked
    for k in range(18):
        U = np.unique(np.round(Zb[tries[succ], k], 3), axis=0)
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9) if TOK != "truth" else U
        support.append(U)
        absent.append(~inset(Zb[tries[ff], k], U) if (ff.any() and len(U)) else np.zeros(int(ff.sum()), bool))
        lack.append(int(absent[-1].sum()))
    world = []
    for where in ("front", "near1", "near2"):
        Zs, Cs = region(tries[succ], where)
        Zf, _ = region(tries[ff], where)
        flat = Zs.reshape(-1, Zs.shape[-1])
        pool = flat[rng.choice(len(flat), min(len(flat), 4000), replace=False)]
        lab = np.full(len(pool), -1)
        for _ in range(40):                              # greedy clusters of radius tau
            free = np.flatnonzero(lab < 0)
            if not len(free):
                break
            proto = pool[free[0]]
            lab[free[np.linalg.norm(pool[free] - proto, axis=-1) < tau]] = 1
            near = np.linalg.norm(Zs - proto, axis=-1) < tau
            cover = float(near.any(1).mean())
            if cover >= 0.9:
                absent.append(~(np.linalg.norm(Zf - proto, axis=-1) < tau).any(1) if len(Zf) else np.zeros(0, bool))
                cl = np.bincount(Cs[near].astype(int), minlength=20)
                world.append(dict(where=where, proto=proto.copy(), cover=cover, cls=K.NAMES[int(cl.argmax())], purity=float(cl.max() / cl.sum()),
                                  lack=int((~(np.linalg.norm(Zf - proto, axis=-1) < tau).any(1)).sum()) if len(Zf) else 0))
    out.append(dict(support=support, lack=lack, world=world, absent=np.stack(absent, 1), unexplained=int(ff.sum()), successes=int(succ.sum())))
    if S["name"]:
        report[S["name"]] = dict(successes=int(succ.sum()), unexplained=int(ff.sum()),
                                 body=[(ITEMS[k] if k < 16 else str(k), lack[k]) for k in sorted(range(18), key=lambda k: -lack[k])[:3] if lack[k]],
                                 world=[(w["where"], w["cls"], round(w["cover"], 2), round(w["purity"], 2), w["lack"]) for w in world])
        if not QUIET and S["name"] in ("make_wood_pickaxe", "make_stone_pickaxe", "collect_wood", "collect_stone", "place_furnace", "place_table", "make_wood_sword", "make_stone_sword"):
            print(f"{S['name']:19s} {int(succ.sum()):5d} successes, {int(ff.sum()):4d} failed tries unexplained; body {report[S['name']]['body']}; world (region, class, cover, purity, lack) {report[S['name']]['world']}")
torch.save(out, K.ROOT / "runs" / "186" / f"support_{TOK}{'_dw' if DW else ''}_s{SEED}.pt")
import json
json.dump(report, open(K.ROOT / "runs" / "186" / f"support_{TOK}{'_dw' if DW else ''}_s{SEED}.json", "w"), indent=1)
