"""Card 193, data check.
  bash tools/card181/run.sh 400 python tools/card193/datacheck.py [--part 1|2]   -> runs/193/datacheck.json, datacheck_b.json

Part 1. Which learned statements close a cell and which open it again, with no label. A token "cannot be walked on" when
recorded moves toward a cell showing it almost never move the agent. A closing statement leaves such a token in front; its
opener is a statement whose front condition accepts that token and which leaves a token that can be walked on.
Part 2. In 50 fresh worlds, from the start cell: steps to the nearest place where a room can be closed (two cells in a line,
every other neighbour unwalkable), by what it needs.
"""
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card181"))
import common as K                                      # noqa: E402
import agent as A                                       # noqa: E402

PART = next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == "--part"), "12")
OUT = K.ROOT / "runs" / "193"
hb = A.Agent.hb


def walk_share(Zw, D, f, tau):
    """Of the recorded moves toward a cell whose token is within tau of f: how many, and the share that moved the agent."""
    n = len(D["act"])
    mv = {1: (-1, 0), 2: (1, 0), 3: (0, -1), 4: (0, 1)}
    nxt = np.r_[D["ep"][1:] == D["ep"][:-1], False] & ~D["sleep"]
    tot, moved = 0, 0
    for a, (dx, dy) in mv.items():
        idx = np.flatnonzero((D["act"] == a) & nxt)
        z = Zw[idx, A.IDX62[3 + dy, 4 + dx]]
        m = np.linalg.norm(z - f, axis=-1) < tau
        tot += int(m.sum())
        moved += int((D["pos"][idx[m] + 1] != D["pos"][idx[m]]).any(1).sum())
    return tot, (moved / tot if tot else None)


def pairs(stm, share):
    S = stm["statements"]
    out, sh = [], {}
    for i, X in enumerate(S):
        if X["front_after"] is not None:
            sh[i] = share(X["front_after"])
    for i, X in enumerate(S):
        if i not in sh or sh[i][1] is None or sh[i][0] < 30 or sh[i][1] > 0.05:
            continue                                    # i closes: its front_after cannot be walked on
        for j, Y in enumerate(S):
            fc = next((c for c in Y["conds"] if c["kind"] == "world" and c["where"] == "front"), None)
            if j in sh and fc is not None and sh[j][1] is not None and sh[j][1] >= 0.5 and bool(hb(fc, X["front_after"])):
                gives = any(sl == c["where"] for sl, _, _ in Y["body"] for c in X["conds"] if c["kind"] == "body")
                out.append(dict(closes=i, closes_name=X["name"], opens=j, opens_name=Y["name"], opener_gives_what_closing_uses=bool(gives),
                                reliability=[X["reliability"], Y["reliability"]]))
    tab = {str(i): dict(name=S[i]["name"], action=int(S[i]["action"]), moves_toward=sh[i][0], share_moved=sh[i][1]) for i in sh}
    return out, tab


res = {}
if "1" in PART:
    import mem as M                                     # noqa: E402
    D = K.load("train")
    D = {k: v[:30000] for k, v in D.items()}
    for s in range(3):
        Zw, _ = M.encode(D, s, "_b")
        stm = torch.load(K.ROOT / "runs" / "183" / f"statements_z_s{s}.pt", weights_only=False)
        tau = float(stm.get("tau", 0.6))
        pr, tab = pairs(stm, lambda f: walk_share(Zw, D, f, tau))
        best = [p for p in pr if p["opener_gives_what_closing_uses"]] or pr
        res[f"s{s}"] = dict(front_after=tab, pairs=pr, pair=dict(sbar=best[0]["closes"], sbrk=best[0]["opens"]) if best else None)
        print(s, json.dumps(tab), "\n  pairs", pr, flush=True)
        del Zw
    from crafter import constants as C
    stm = torch.load(K.ROOT / "runs" / "183" / "statements_truth_s0.pt", weights_only=False)
    wk = [C.materials.index(m) + 0 for m in C.walkable] if hasattr(C, "materials") else None
    import crafter
    env = crafter.Env(seed=1)
    env.reset()
    ids = [env._world._mat_ids[m] for m in C.walkable]
    pr, tab = pairs(stm, lambda f: (1000, float(int(np.argmax(f)) in ids)))
    best = [p for p in pr if p["opener_gives_what_closing_uses"]] or pr
    res["truth"] = dict(front_after=tab, pairs=pr, pair=dict(sbar=best[0]["closes"], sbrk=best[0]["opens"]) if best else None)
    print("truth", pr)
    json.dump(res, open(OUT / "datacheck.json", "w"), indent=1)

if "2" in PART:
    import crafter
    from crafter import constants as C
    rows = []
    for ep in range(50):
        env = crafter.Env(seed=193000 + ep)
        env.reset()
        w, p = env._world, env._player
        walk = [w._mat_ids[m] for m in C.walkable]
        Fm = np.isin(w._mat_map, walk)
        st = w._mat_map == w._mat_ids["stone"]
        s = (int(p.pos[0]), int(p.pos[1]))
        inb = lambda c: 0 <= c[0] < 64 and 0 <= c[1] < 64

        def kind(o, d):
            b, a = (o[0] + d[0], o[1] + d[1]), (o[0] + 2 * d[0], o[1] + 2 * d[1])
            if not inb(a):
                return None
            px, py = d[1], d[0]
            for c in ((a[0] + d[0], a[1] + d[1]), (a[0] + px, a[1] + py), (a[0] - px, a[1] - py), (b[0] + px, b[1] + py), (b[0] - px, b[1] - py)):
                if inb(c) and Fm[c]:
                    return None
            if not all(Fm[c] or st[c] for c in (a, b)):
                return None
            return int(st[a]) + int(st[b])              # cells to open: 0 = a pocket that is there already (needs one stone held)
        seen, q, first = {s}, deque([(s, 0)]), {}
        while q:
            c, dist = q.popleft()
            for d in A.D4:
                k = kind(c, d)
                if k is not None and k not in first:
                    first[k] = dist
            if dist >= 60:
                continue
            for dx, dy in A.D4:
                n = (c[0] + dx, c[1] + dy)
                if inb(n) and n not in seen and Fm[n]:
                    seen.add(n)
                    q.append((n, dist + 1))
        rows.append(dict(ep=ep, pocket=first.get(0), dig_one=first.get(1), dig_two=first.get(2), any=min(first.values()) if first else None))
    anyd = [r["any"] for r in rows if r["any"] is not None]
    summ = dict(worlds=len(rows), with_a_site_within_60=len(anyd), median_steps=float(np.median(anyd)), within_10=int(sum(d <= 10 for d in anyd)), within_20=int(sum(d <= 20 for d in anyd)),
                within_30=int(sum(d <= 30 for d in anyd)), pocket_within_20=int(sum(r["pocket"] is not None and r["pocket"] <= 20 for r in rows)),
                dig_within_20=int(sum(min([v for v in (r["dig_one"], r["dig_two"]) if v is not None], default=99) <= 20 for r in rows)))
    print(summ)
    json.dump(dict(summary=summ, rows=rows), open(OUT / "datacheck_b.json", "w"), indent=1)
