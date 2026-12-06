"""Card 209.3, data check (no fit): where a non-move action's imagined state is rated above every move's, which part of the
imagined state does it? On held-out recordings (awake, daylight; tree and water goals), every action's imagined state is
scored three ways: as it is; with its body tokens and facing replaced by those imagined for doing nothing; with its map
replaced by the one imagined for doing nothing. Also: which body slots differ from doing nothing's, by action.

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 400 python tools/card209_3/swap.py --seed 0 --ck cl_td_before_r_s0 --cdir 209.2
      [--model <run/fit>]     -> runs/209.3/swap_<ck>.json
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "209.3"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, dev, arg = C.S, C.PL, C.P, C.dev, C.arg
N = ["noop", "left", "right", "up", "down", "do", "sleep", "place_stone", "place_table", "place_furnace", "place_plant", "make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe", "make_wood_sword", "make_stone_sword", "make_iron_sword"]
NM = [0] + list(range(5, 17))
torch.cuda.set_per_process_memory_fraction(0.44)
C.OUT.mkdir(parents=True, exist_ok=True)
M, mck = C.load_model()
CKN = arg("--ck", f"cl_td_before_r_s{C.SEED}")
net, ck = C.load_close(CKN, ROOT / "runs" / arg("--cdir", "209.2"))
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
idx = torch.nonzero(torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"] & ~E["sleepb"])[:, 0]
idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:12000].to(dev)]
rows = {k: [] for k in ("dmin", "anyv", "asis", "body0", "map0", "gap_asis", "gap_body0")}
slots = torch.zeros(17, 18, device=dev); mapd = torch.zeros(17, device=dev); n = 0
with torch.no_grad():
    for kind in ("tree", "water"):
        for i in range(0, len(idx), 384):
            t = idx[i:i + 384]
            dmin, lowers, z, niv, anyv = C.truth(E, t, kind)
            m = (dmin >= 2) & (dmin <= 24)
            if not m.any(): continue
            t2, z = t[m], z[m]
            St = M.encode(E, t2)
            sts = [C.imagine(M, St, torch.full_like(t2, a)) for a in range(17)]
            sc = lambda L: torch.stack([torch.sigmoid(C.beside_score(net, st, z)) for st in L], 1)
            a0 = sc(sts)
            b0 = sc([st if 1 <= a <= 4 else dict(st, body=sts[0]["body"], face=sts[0]["face"]) for a, st in enumerate(sts)])
            m0 = sc([st if 1 <= a <= 4 else dict(st, code=sts[0]["code"], known=sts[0]["known"]) for a, st in enumerate(sts)])
            top = lambda s_: ((s_[:, NM].amax(1) > s_[:, 1:5].amax(1)))
            rows["dmin"].append(dmin[m]); rows["anyv"].append(anyv[m]); rows["asis"].append(top(a0)); rows["body0"].append(top(b0)); rows["map0"].append(top(m0))
            rows["gap_asis"].append(a0[:, NM[1:]].amax(1) - a0[:, 0]); rows["gap_body0"].append(b0[:, NM[1:]].amax(1) - b0[:, 0])
            if kind == "tree":
                for a in range(17):
                    slots[a] += ((sts[a]["body"] - sts[0]["body"]).abs().amax(-1) > 1e-6).float().sum(0)
                    mapd[a] += ((sts[a]["code"] != sts[0]["code"]) & sts[a]["known"] & sts[0]["known"]).any(1).float().sum()
                n += len(t2)
R = {k: torch.cat(v).float().cpu().numpy() for k, v in rows.items()}
out = dict(ck=CKN, model=C.MODEL, read=C.READ, steps=int(len(R["dmin"])), buckets={}, by_action={})
iv = R["anyv"] > 0
for name, mk in [("in view 4-6", iv & (R["dmin"] >= 4) & (R["dmin"] <= 6)), ("bank 4-6", ~iv & (R["dmin"] >= 4) & (R["dmin"] <= 6)), ("bank 7-9", ~iv & (R["dmin"] >= 7) & (R["dmin"] <= 9)),
                 ("bank 10-12", ~iv & (R["dmin"] >= 10) & (R["dmin"] <= 12)), ("bank 13-24", ~iv & (R["dmin"] >= 13))]:
    out["buckets"][name] = dict(n=int(mk.sum()), nonmove_top_as_is=float(R["asis"][mk].mean()), with_noops_body=float(R["body0"][mk].mean()), with_noops_map=float(R["map0"][mk].mean()),
                                best_nonmove_minus_noop_median=float(np.median(R["gap_asis"][mk])), same_with_noops_body=float(np.median(R["gap_body0"][mk])))
    print(name, json.dumps(out["buckets"][name]))
for a in range(17):
    s_ = (slots[a] / n).cpu().numpy()
    out["by_action"][N[a]] = dict(map_differs=float(mapd[a] / n), slots={int(k): round(float(s_[k]), 3) for k in np.argsort(-s_)[:4] if s_[k] > 0.01})
    print(N[a], json.dumps(out["by_action"][N[a]]))
json.dump(out, open(C.OUT / f"swap_{CKN}.json", "w"), indent=1)
