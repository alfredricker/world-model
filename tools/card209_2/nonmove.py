"""Card 209.2, after the gate (a diagnosis, no fit): on held-out recordings (awake, daylight), how often does the closeness rate a non-move action's
imagined state above every move's, by the path to the nearest remembered token of the kind; and which action.

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 400 python tools/card209_2/nonmove.py --seed 0 --ck cl_td_before_r_s0 --cdir 209.2
      [--model <run/fit>] [--mapread view]
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "209.2"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, dev, K, arg = C.S, C.PL, C.P, C.dev, C.K, C.arg
N = ["noop","left","right","up","down","do","sleep","place_stone","place_table","place_furnace","place_plant","make_wood_pickaxe","make_stone_pickaxe","make_iron_pickaxe","make_wood_sword","make_stone_sword","make_iron_sword"]
torch.cuda.set_per_process_memory_fraction(0.44)
M, mck = C.load_model()
net, ck = C.load_close(arg("--ck", f"cl_td_before_r_s{C.SEED}"), ROOT / "runs" / arg("--cdir", "209.2"))
print("closeness", arg("--ck", ""), "read", C.READ, "model", C.MODEL)
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
idx = torch.nonzero(torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"] & ~E["sleepb"])[:, 0]
idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:12000].to(dev)]
rows = {k: [] for k in ("dmin", "anyv", "best", "bestmove_ok", "margin", "noop_gap", "top_move", "spread")}
with torch.no_grad():
    for kind in ("tree", "water"):
        for i in range(0, len(idx), 384):
            t = idx[i:i + 384]
            dmin, lowers, z, niv, anyv = C.truth(E, t, kind)
            m = (dmin >= 2) & (dmin <= 24)
            if not m.any(): continue
            t2, lowers, z = t[m], lowers[m], z[m]
            St = M.encode(E, t2)
            sc = torch.stack([torch.sigmoid(C.beside_score(net, C.imagine(M, St, torch.full_like(t2, a)), z)) for a in range(17)], 1)
            mv = sc[:, 1:5]; nm = torch.cat([sc[:, :1], sc[:, 5:]], 1)
            rows["dmin"].append(dmin[m]); rows["anyv"].append(anyv[m]); rows["best"].append(sc.argmax(1))
            rows["bestmove_ok"].append(lowers.gather(1, mv.argmax(1)[:, None])[:, 0]); rows["margin"].append(mv.amax(1) - nm.amax(1))
            rows["noop_gap"].append(mv.amax(1) - sc[:, 0]); rows["top_move"].append(mv.amax(1)); rows["spread"].append(mv.amax(1) - mv.amin(1))
R = {k: torch.cat(v).float().cpu().numpy() for k, v in rows.items()}
best = R["best"].astype(int); nonmove = (best == 0) | (best >= 5)
def line(name, m):
    if m.sum() < 30: print(" ", name, "n", int(m.sum())); return
    c = np.bincount(best[m & nonmove], minlength=17); top = {N[a]: round(float(c[a] / m.sum()), 3) for a in np.argsort(-c)[:4] if c[a]}
    print(" ", name, "n", int(m.sum()), "| a non-move rated highest", round(float(nonmove[m].mean()), 3), top, "| best move lowers the path", round(float(R["bestmove_ok"][m].mean()), 3),
          "| best move minus best non-move: median", round(float(np.median(R["margin"][m])), 4), "| best move minus noop: median", round(float(np.median(R["noop_gap"][m])), 4),
          "| top move's closeness", round(float(R["top_move"][m].mean()), 3), "| spread of the four moves", round(float(R["spread"][m].mean()), 3))
iv = R["anyv"] > 0
print("kind in view"); [line(f"path {a}-{b}", iv & (R["dmin"] >= a) & (R["dmin"] <= b)) for a, b in ((2, 3), (4, 6), (7, 12))]
print("kind out of view (bank only)"); [line(f"path {a}-{b}", ~iv & (R["dmin"] >= a) & (R["dmin"] <= b)) for a, b in ((4, 6), (7, 9), (10, 12), (13, 24))]
