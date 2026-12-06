"""Card 209.3, after the gate (a diagnosis, no fit): what do the recordings themselves hold about a token that is remembered
and out of view? On held-out recordings (awake, daylight; tree and water), by the path to the nearest remembered token of
the kind: how soon a token of the kind is next beside the agent (the realised closeness, 0.9 ** (steps - 1), 0 if never in
the episode), and how often the recorded move lowers the path to the remembered token.

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 300 python tools/card209_3/datarate.py --seed 0   -> runs/209.3/datarate_s0.json
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "209.3"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev = C.S, C.PL, C.P, C.K, C.dev
M, mck = C.load_model()
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
n = E["n"]; ep = np.asarray(E["ep"]); act = E["act"].cpu().numpy()
idx = torch.nonzero(torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"] & ~E["sleepb"] & E["nxt"])[:, 0]
out = {}
for kind in ("tree", "water"):
    bes = (E["clsflat"][:, C.NB4] == K.ID[kind]).any(1).cpu().numpy()
    nxt = np.full(n, 10 ** 9)                                    # steps until a token of the kind is next beside the agent, within the episode
    for t in range(n - 2, -1, -1):
        if ep[t + 1] == ep[t]:
            nxt[t] = 1 if bes[t + 1] else min(nxt[t + 1] + 1, 10 ** 9)
    rows = {k: [] for k in ("dmin", "anyv", "t", "low")}
    for i in range(0, len(idx), 4096):
        t = idx[i:i + 4096]
        dmin, lowers, z, niv, anyv = C.truth(E, t, kind)
        m = (dmin >= 2) & (dmin <= 24)
        a = E["act"][t]
        low = torch.where((a >= 1) & (a <= 4), lowers.gather(1, (a - 1).clamp(0, 3)[:, None])[:, 0].float(), torch.full_like(dmin, float("nan")))
        rows["dmin"].append(dmin[m]); rows["anyv"].append(anyv[m].float()); rows["t"].append(t[m].float()); rows["low"].append(low[m])
    R = {k: torch.cat(v).cpu().numpy() for k, v in rows.items()}
    k_ = nxt[R["t"].astype(int)]
    real = np.where(k_ < 10 ** 8, 0.9 ** (np.minimum(k_, 10 ** 4) - 1.0), 0.0)
    out[kind] = {}
    for name, mk in [("in view 2-3", (R["anyv"] > 0) & (R["dmin"] <= 3)), ("in view 4-6", (R["anyv"] > 0) & (R["dmin"] >= 4) & (R["dmin"] <= 6)),
                     ("bank 4-6", (R["anyv"] == 0) & (R["dmin"] >= 4) & (R["dmin"] <= 6)), ("bank 7-9", (R["anyv"] == 0) & (R["dmin"] >= 7) & (R["dmin"] <= 9)),
                     ("bank 10-12", (R["anyv"] == 0) & (R["dmin"] >= 10) & (R["dmin"] <= 12)), ("bank 13-24", (R["anyv"] == 0) & (R["dmin"] >= 13))]:
        if mk.sum() < 30: continue
        mv = mk & ~np.isnan(R["low"])
        d = R["dmin"][mk]
        out[kind][name] = dict(steps=int(mk.sum()), realised_closeness=float(real[mk].mean()), by_the_shortest_path=float((0.9 ** (d - 2)).mean()),
                               beside_within_path_plus_2=float((k_[mk] <= d - 1 + 2).mean()), never_in_episode=float((k_[mk] > 10 ** 8).mean()),
                               recorded_move_lowers_the_path=float(R["low"][mv].mean()), moves=int(mv.sum()))
        print(kind, name, json.dumps(out[kind][name]))
json.dump(out, open(C.OUT / f"datarate_s{C.SEED}.json", "w"), indent=1)
