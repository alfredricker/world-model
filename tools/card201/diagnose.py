"""Card 201: what a trained model's gates open on. For each kind of step (asleep, a move, a `do`, a body token changed,
a listed event, a creature in view, nothing of these), the share of steps on which any gate opens, and per slot.

  bash tools/card181/run.sh 200 python tools/card201/diagnose.py --arm B --lam 0.1 --seed 0 [--val] [--tag x]
      reads runs/201/<name>.pt -> runs/201/diag_<name>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gated as G  # noqa: E402
from gated import K, P, S  # noqa: E402

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.5)
    name = "eval" if not G.VAL else "learn"
    L = P.load("learn", G.SEED)
    stats = G.prepare(L)
    if G.VAL:
        D, sel = L, (L["ep"] % 7) == 3
    else:
        del L
        D = P.load("eval", G.SEED)
        G.prepare(D, stats)
        sel = D["src"] < 2
    net = G.Net().to("cuda")
    net.load_state_dict(torch.load(G.OUT / f"{G.NAME}.pt"))
    net.eval()
    _, Gt = G.run_all(net, D)
    op = (Gt > 0).cpu().numpy()[sel]
    sub = {k: v[sel] for k, v in D.items() if isinstance(v, np.ndarray) and len(v) == len(D["ep"])}
    act = D["act"].cpu().numpy()[sel]
    pact = D["pact"].cpu().numpy()[sel]
    listed = np.zeros(len(act), bool)
    for e in P.EVENTS:
        listed |= sub[f"ev_{e}"]
    body = listed | sub["ev_other_body"]
    moved = np.r_[False, (sub["pos"][1:] != sub["pos"][:-1]).any(1) & (sub["ep"][1:] == sub["ep"][:-1])]
    face = D["face"].cpu().numpy()[sel]
    turned = np.r_[False, (face[1:] != face[:-1]).any(1) & (sub["ep"][1:] == sub["ep"][:-1])] & ~moved
    mob = np.isin(sub["cls"], [K.ID[m] for m in K.MOBS + ["arrow"]]).any((1, 2))
    mob_change = np.r_[False, mob[1:] != mob[:-1]]
    kinds = dict(all=np.ones(len(act), bool), asleep=sub["sleep"], awake=~sub["sleep"], listed_event=listed, other_body_change=sub["ev_other_body"],
                 no_body_change=~S.near(body, sub["ep"]), moved=moved, turned_only=turned, still_awake=~moved & ~turned & ~sub["sleep"],
                 after_do=pact == 5, creature_in_view=mob, creature_enters_or_leaves=mob_change,
                 quiet=~S.near(body, sub["ep"]) & ~moved & ~turned & ~mob & ~sub["sleep"])
    first = sub["tin"] == 0
    res = {}
    for k, m in kinds.items():
        m = m & ~first
        res[k] = dict(steps=int(m.sum()), any_gate=float(op[m].any(1).mean()), slots=[round(float(x), 3) for x in op[m].mean(0)])
        print(f"{k:28s} {int(m.sum()):6d} steps  any gate {res[k]['any_gate']:.3f}  slots {res[k]['slots']}")
    # the length of runs of steps with a gate open, and of runs with none
    a = op.any(1) & ~first
    edges = np.flatnonzero(np.diff(np.r_[False, a, False].astype(int)))
    runs = edges[1::2] - edges[::2]
    res["open_run_length"] = dict(mean=float(runs.mean()) if len(runs) else 0.0, median=float(np.median(runs)) if len(runs) else 0.0, runs=int(len(runs)))
    print("runs of open steps:", res["open_run_length"])
    json.dump(res, open(G.OUT / f"diag_{G.NAME}.json", "w"), indent=1)
