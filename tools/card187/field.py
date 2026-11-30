"""Card 187: how much a flagged token at each distance hurts, from recorded play (the pain signal is declared, card 183).
For every waking step: the Chebyshev distance of the nearest view token the spoiler query flags, and whether health
falls on that step. The hazard of standing d cells from a flagged token is the hurt rate at d over the rate at 1,
after the rate with no flagged token in view is taken off.

  bash tools/card181/run.sh 300 python tools/card187/field.py --seed 0 [--tokens truth]  -> runs/187/field_<tokens>_s<seed>.json
"""
import json
import sys

import numpy as np
import torch

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, TOK = int(arg("--seed", 0)), arg("--tokens", "z")

import mem as M                                         # noqa: E402
from mem import K                                       # noqa: E402

parts, off = [], 0
for nm in ("train", "poke", "revisit"):
    p = K.load(nm)
    p["ep"] = p["ep"].astype(np.int64) + off
    off = int(p["ep"].max()) + 1
    parts.append(p)
D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
cls62 = D["cls"][:, M.M62]
Zw = np.eye(20, dtype=np.float32)[cls62] if TOK == "truth" else M.encode(D, SEED, "_b")[0]
sp = torch.load(K.ROOT / "runs" / "183" / f"statements_{TOK}_s{SEED}.pt", weights_only=False)["spoiler"]
flag = Zw @ sp["w"] + sp["b"] >= 0                      # (n, 62)
cheb = np.maximum(np.abs(M.RC[:, 0] - 3), np.abs(M.RC[:, 1] - 4))
near = np.where(flag, cheb[None], 9).min(1)             # distance of the nearest flagged token, 9 if none
same = np.r_[D["ep"][1:] == D["ep"][:-1], False]
hurt = np.r_[D["inv"][1:, 0] < D["inv"][:-1, 0], False] & same
ok = same & ~D["sleep"]
rate = {int(d): [int((ok & (near == d)).sum()), float(hurt[ok & (near == d)].mean())] for d in (1, 2, 3, 4, 9)}
base = rate[9][1]
tab = [max(0.0, (rate[d][1] - base) / (rate[1][1] - base)) for d in (1, 2, 3, 4)]
kinds = {K.NAMES[c]: int(((near == 1) & ok & hurt)[:, None].repeat(62, 1)[(cheb[None] == 1) & flag & (cls62 == c)].sum()) for c in (15, 16, 17)}
res = dict(seed=SEED, tokens=TOK, region=sp["region"], steps=int(ok.sum()), hurt_steps=int(hurt[ok].sum()), rate_by_distance=rate, hazard_by_distance=tab,
           hurt_with_flag_within_1=float((near[ok & hurt] <= 1).mean()), hurt_with_flag_within_2=float((near[ok & hurt] <= 2).mean()), flagged_class_adjacent_when_hurt=kinds)
print(res)
json.dump(res, open(K.ROOT / "runs" / "187" / f"field_{TOK}_s{SEED}.json", "w"), indent=1)
