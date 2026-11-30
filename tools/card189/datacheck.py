"""Card 189, data check: which learned statements clear a spoiler. A statement clears one when the tokens its front
condition accepts are mostly tokens the spoiler query flags, and the token it leaves in front is not flagged. No class
is read to choose it; classes are read only to report what was chosen.

  bash tools/card181/run.sh 300 python tools/card189/datacheck.py  -> runs/189/datacheck.json
"""
import json

import numpy as np
import torch

import mem as M
from mem import K
import agent as A

parts, off = [], 0
for nm in ("train", "poke", "revisit"):
    p = K.load(nm)
    p["ep"] = p["ep"].astype(np.int64) + off
    off = int(p["ep"].max()) + 1
    parts.append(p)
D = {k: np.concatenate([p[k][::3] for p in parts]) for k in parts[0]}      # every third step: enough tokens, and within the memory cap
del parts
cls62 = D["cls"][:, M.M62]
out = {}
for seed in (0, 1, 2):
    Zw = M.encode(D, seed, "_b")[0]
    stm = torch.load(K.ROOT / "runs" / "183" / f"statements_z_s{seed}.pt", weights_only=False)
    sp = stm["spoiler"]
    flag = (Zw @ sp["w"] + sp["b"] >= 0).ravel()
    Zf, cf = Zw.reshape(-1, Zw.shape[-1]), cls62.ravel()
    rows = []
    for i, S in enumerate(stm["statements"]):
        fc = [c for c in S["conds"] if c["kind"] == "world" and c["where"] == "front"]
        if not fc or S["front_after"] is None:
            continue
        m = A.Agent.hb(fc[0], Zf)
        share = float(flag[m].mean()) if m.any() else 0.0
        qa = float(S["front_after"] @ sp["w"] + sp["b"])
        top = sorted(((int((cf[m] == c).sum()), K.NAMES[c]) for c in np.unique(cf[m])), reverse=True)[:3]
        rows.append(dict(i=i, name=S["name"], action=int(S["action"]), reliability=S["reliability"], n=int(S["n"]), tokens=int(m.sum()), share_flagged=share,
                         q_front_after=qa, clears=bool(share >= 0.5 and qa < 0), classes=top, body_conds=[int(c["where"]) for c in S["conds"] if c["kind"] == "body"],
                         other_world=[c["where"] for c in S["conds"] if c["kind"] == "world" and c["where"] != "front"]))
        print(seed, rows[-1], flush=True)
    out[f"s{seed}"] = rows
    del Zw, Zf
for k, rows in out.items():                             # the clearing statement: of those the filter passes, the most reliable
    c = [r for r in rows if r["clears"]]
    out[k] = dict(rows=rows, clear=max(c, key=lambda r: r["reliability"])["i"] if c else None)
    print(k, "clearing statement:", out[k]["clear"], [r["i"] for r in c])
json.dump(out, open(K.ROOT / "runs" / "189" / "datacheck.json", "w"), indent=1)
