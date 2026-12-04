"""Card 202.2, data check (section 4). The evaluator's labels count cases only.

  bash tools/card181/run.sh 500 python tools/card202_1/datacheck2.py      -> runs/202.2/datacheck_s0.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.argv += ["--arm", "td", "--out", "202.2"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import close as C  # noqa: E402
from close import K, KINDS4, P, PL, X, dev, prep2  # noqa: E402

SETS = ["learn2", "dag1", "dag2", "dag3", "dag4", "dag5"]

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.85)
    C.OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    L = prep2.load(SETS, 0)
    stats = PL.prepare(L, None)
    C.attach(L)
    n = L["n"]
    M = np.load(prep2.CACHE / "meta_learn2.npz")
    nl = len(M["ep"])
    cls_l = torch.as_tensor(M["cls"].reshape(nl, -1)[:, X.C62].astype(np.int64), device=dev)          # (nl, 62) truth, recordings
    light = torch.as_tensor(L["light"], device=dev)
    zw = L["zw"].view(n, 62, 64)
    g = torch.Generator(device=dev).manual_seed(0)
    # 1. can "holds" be read from tokens? best cosine to stored tokens of the same kind and of any other kind
    E = P.load("eval", 0)
    PL.prepare(E, stats)
    C.attach(E)
    rt, rc = torch.randint(0, nl, (200000,), device=dev, generator=g), torch.randint(0, 62, (200000,), device=dev, generator=g)
    ref, refc = zw[rt, rc].float(), cls_l[rt, rc]
    ei = torch.as_tensor(np.flatnonzero(E["src"] < 2), device=dev)
    qt, qc = ei[torch.randint(0, len(ei), (20000,), device=dev, generator=g)], torch.randint(0, 62, (20000,), device=dev, generator=g)
    q, qcls, qday = E["zw"][qt * 62 + qc].float(), E["clsflat"][qt, qc], torch.as_tensor(E["light"], device=dev)[qt] >= 0.5
    same, other = [], []
    for i in range(0, len(q), 2000):
        sim = q[i:i + 2000] @ ref.T
        eq = refc[None] == qcls[i:i + 2000, None]
        same.append(sim.masked_fill(~eq, -2).amax(1)); other.append(sim.masked_fill(eq, -2).amax(1))
    same, other = torch.cat(same), torch.cat(other)
    sep = {}
    for nm, m in (("day", qday), ("dark", ~qday)):
        sep[nm] = {f"th_{th}": dict(same_above=float((same[m] > th).float().mean()), other_above=float((other[m] > th).float().mean())) for th in (0.9, 0.95, 0.99, 0.995)}
        sep[nm]["tokens"] = int(m.sum())
        sep[nm]["same_p0.5"] = float(torch.quantile(same[m], 0.005)); sep[nm]["other_p99.5"] = float(torch.quantile(other[m], 0.995))
    res["holds_world"] = sep
    body = {}
    for s_ in L["used_idx"].tolist():
        x = L["zbs"][torch.randint(0, n, (20000,), device=dev, generator=g), s_].float()
        u = torch.unique((x * 50).round(), dim=0) / 50
        dd = (u[:, None] - u[None]).abs().amax(-1)
        dd.fill_diagonal_(1e9)
        body[int(s_)] = dict(distinct=int(len(u)), nearest_pair=float(dd.min()) if len(u) > 1 else None)
    res["holds_body"] = body
    # 2. how often does a goal hold under the sampling?
    hold = {0: [], 1: [], 2: []}; src = []
    for _ in range(60):
        t = torch.randint(0, n, (4096,), device=dev, generator=g)
        typ, slot, cell, tok = C.td_goals(L, t, g)
        has = t < L["lastidx_t"][t]
        h = C.goal_holds(L, (t + 1).clamp(max=n - 1), typ, slot, cell, tok) & has
        for k in (0, 1):
            hold[k].append(h[typ == k].float().mean().item())
        nb = torch.isin(cell, torch.as_tensor(C.NB4, device=dev)) & (typ == 1)
        hold[2].append(h[nb].float().mean().item())
    res["target_is_1_share"] = dict(body=float(np.mean(hold[0])), world=float(np.mean(hold[1])), world_beside_agent=float(np.mean(hold[2])))
    nb = [(3 + dy, 4 + dx) for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    arr = {}
    for kind in KINDS4:
        b = np.zeros(nl, bool)
        for r, c in nb:
            b |= M["cls"][:, r, c] == K.ID[kind]
        arr[kind] = int((b[1:] & ~b[:-1] & (M["ep"][1:] == M["ep"][:-1])).sum())
    res["arrivals_beside_in_recordings"] = arr
    # 3. are both kinds of move in the data? own play has no stored truth: its tokens are named by the nearest kind mean
    proto = torch.stack([torch.nn.functional.normalize(ref[refc == k].mean(0), dim=0) if (refc == k).any() else torch.zeros(64, device=dev) for k in range(20)])
    acc = float(((q @ proto.T).argmax(1) == qcls)[qday].float().mean())
    clsflat = torch.empty(n, 62, dtype=torch.long, device=dev)
    clsflat[:nl] = cls_l
    for i in range(nl, n, 8192):
        clsflat[i:i + 8192] = (zw[i:i + 8192].float() @ proto.T).argmax(-1)
    L["clsflat"] = clsflat
    act = L["act"]
    day = (light >= 0.5) & ~torch.as_tensor(L["sleep"], device=dev)
    mv = {}
    for nm, lo, hi in (("recordings", 0, nl), ("own_play", nl, n)):
        tot = low = 0; per = {}
        for kind in KINDS4:
            a = b = 0
            for i in range(lo, hi, 8192):
                t = torch.arange(i, min(i + 8192, hi), device=dev)
                d, lowers, _, _, _ = C.targets(L, t, kind)
                m = (d >= 2) & (d <= 12) & day[t] & (act[t] >= 1) & (act[t] <= 4)
                a += int(m.sum()); b += int(lowers[m].gather(1, (act[t][m] - 1)[:, None]).sum())
            per[kind] = dict(moves=a, bring_nearer=b / max(a, 1))
            tot += a; low += b
        mv[nm] = dict(moves=tot, bring_nearer=low / max(tot, 1), do_not=tot - low, by_kind=per)
    res["moves_near_a_token"] = mv
    res["kind_mean_names_token_daylight"] = acc
    json.dump(res, open(C.OUT / "datacheck_s0.json", "w"), indent=1)
    print(json.dumps(res))
