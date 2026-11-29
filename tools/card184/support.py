"""Card 184.1: what each statement's own recorded tries say, for revising it after a live failure.
For every statement of card 183 with a body effect: per body slot, the tokens the slot showed at the statement's
recorded successes (its support), and how many recorded failed tries that met every stated condition had the slot
outside that support (failures the statement does not explain).

  bash tools/card181/run.sh 300 python tools/card184/support.py --seed 0 [--tokens truth]  -> runs/184/support_<tokens>_s<seed>.pt
"""
import sys

import numpy as np
import torch

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, TOK = int(arg("--seed", 0)), arg("--tokens", "z")
DAMAGE = "--damage" in sys.argv     # the gate: the stone-pickaxe statement without its body conditions

import mem as M                                         # noqa: E402
from mem import K                                       # noqa: E402
import agent as A                                       # noqa: E402
from crafter import constants as C                      # noqa: E402

ITEMS = list(C.items)
parts, off = [], 0
for nm in ("train", "poke"):
    p = K.load(nm)
    p["ep"] = p["ep"].astype(np.int64) + off
    off = int(p["ep"].max()) + 1
    parts.append(p)
D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
n = len(D["ep"])
if TOK == "truth":
    Zw = np.eye(20, dtype=np.float32)[D["cls"][:, M.M62]]
    Zb = np.zeros((n, 18, 10), np.float32)
    Zb[np.arange(n)[:, None], np.arange(16)[None], np.clip(D["inv"], 0, 9)] = 1
else:
    Zw, Zb = M.encode(D, SEED, "_b")
stm = torch.load(K.ROOT / "runs" / "183" / f"statements_{TOK}_s{SEED}.pt", weights_only=False)
if DAMAGE:
    for S in stm["statements"]:
        if S["name"] == "make_stone_pickaxe":
            S["conds"] = [c for c in S["conds"] if c["kind"] != "body"]
ok = np.r_[D["ep"][1:] == D["ep"][:-1], False] & ~D["sleep"]
front = A.IDX62[3 + D["face"][:, 1], 4 + D["face"][:, 0]]
REG = dict(near1=A.NEAR1, near2=A.NEAR2, view=list(range(62)))
inset = lambda T, S: (np.linalg.norm(T[:, None] - S[None], axis=-1) < 0.02).any(1)
out = []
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
    support, lack = [], []
    for k in range(18):
        U = np.unique(np.round(Zb[tries[succ], k], 3), axis=0)
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9) if TOK != "truth" else U
        support.append(U)
        lack.append(int((~inset(Zb[tries[ff], k], U)).sum()) if ff.any() else 0)
    out.append(dict(support=support, lack=lack, unexplained=int(ff.sum()), successes=int(succ.sum())))
    if S["name"] and (S["name"].startswith("make") or S["name"] in ("collect_stone", "place_table")):
        top = sorted(range(18), key=lambda k: -lack[k])[:4]
        print(f"{S['name']:20s} successes {int(succ.sum()):5d}; failed tries its conditions do not explain {int(ff.sum()):4d};"
              f" of those, slot outside the successes' tokens: {[(ITEMS[k] if k < 16 else k, lack[k]) for k in top if lack[k]]}")
torch.save(out, K.ROOT / "runs" / "184" / f"support_{TOK}{'_damaged' if DAMAGE else ''}_s{SEED}.pt")
