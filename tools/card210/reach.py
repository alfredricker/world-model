"""Card 210, a check of the closeness's network (no fit): how far across the map can it read a remembered token?
On held-out recordings (awake, daylight, the kind out of view), the share of steps on which the preferred move brings the
nearest remembered token nearer, by that token's offset along its farther axis (the convolutions reach 9 cells from the
agent; the map reaches 12). Run for a fit by propagation and for the label-told fit (card 209's `sup`).

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 300 python tools/card210/reach.py --seed 0 --ck cl_td_before_r_s0 --cdir 209.2
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "210"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev, arg = C.S, C.PL, C.P, C.K, C.dev, C.arg
torch.cuda.set_per_process_memory_fraction(0.44)
M, mck = C.load_model()
CKN = arg("--ck", "cl_td_before_r_s0")
net, ck = C.load_close(CKN, ROOT / "runs" / arg("--cdir", "209.2"))
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
idx = torch.nonzero(torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"] & ~E["sleepb"])[:, 0]
idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:16000].to(dev)]
rows = {k: [] for k in ("cheb", "dmin", "hit", "chance")}
gen = torch.Generator(device=dev).manual_seed(0)
with torch.no_grad():
    for kind in C.KINDS4:
        for i in range(0, len(idx), 512):
            t = idx[i:i + 512]
            dmin, lowers, z, niv, anyv = C.truth(E, t, kind)
            e = E["win"][t.to(E["win"].device), 0].to(dev).long()
            ec = e.clamp(min=0)
            isk = (e >= 0) & (E["clsflat"][ec // 62, ec % 62] == K.ID[kind])
            dk = torch.where(isk, (C.DX.abs() + C.DY.abs()).float()[None], torch.full((len(t), C.SIDE ** 2), 1e9, device=dev))
            a_ = dk.argmin(1)
            cheb = torch.maximum(C.DX[a_].abs(), C.DY[a_].abs())
            m = (dmin >= 4) & (dmin <= 24) & ~anyv
            if not m.any(): continue
            t2, z2 = t[m], z[m]
            St = M.encode(E, t2)
            sc = torch.stack([torch.sigmoid(C.beside_score(net, C.imagine(M, St, torch.full_like(t2, a)), z2)) for a in range(1, 5)], 1)
            pref = (sc + 1e-6 * torch.rand(sc.shape, device=dev, generator=gen)).argmax(1)
            rows["cheb"].append(cheb[m]); rows["dmin"].append(dmin[m]); rows["hit"].append(lowers[m].gather(1, pref[:, None])[:, 0]); rows["chance"].append(lowers[m].float().mean(1))
R = {k: torch.cat(v).float().cpu().numpy() for k, v in rows.items()}
out = dict(ck=CKN, read=C.READ, by_farther_axis={}, by_path={})
for c in range(4, 13):
    mk = R["cheb"] == c
    if mk.sum() >= 50: out["by_farther_axis"][str(c)] = [round(float(R["hit"][mk].mean()), 3), int(mk.sum()), round(float(R["chance"][mk].mean()), 3)]
for lo, hi in ((4, 6), (7, 9), (10, 12), (13, 24)):
    for nm, mk in (("within 9", R["cheb"] <= 9), ("beyond 9", R["cheb"] > 9)):
        mm = mk & (R["dmin"] >= lo) & (R["dmin"] <= hi)
        if mm.sum() >= 50: out["by_path"][f"path {lo}-{hi}, farther axis {nm}"] = [round(float(R["hit"][mm].mean()), 3), int(mm.sum())]
print(json.dumps(out))
json.dump(out, open(C.OUT / f"reach_{CKN}.json", "w"), indent=1)
