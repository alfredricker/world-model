"""Card 195, data check 2: at which level the forecast reads "high" early enough. For each candidate level, on held-out play:
how often it reads high at full light (false alarms), as light falls, and how many steps after daylight falls through 0.85.
  GPU_FRAC=0.3 MEMMAX=8G bash tools/card181/run.sh 300 python tools/card195/levels.py --seed 0   -> runs/195/levels_s<seed>.json
"""
import json
import sys

import numpy as np
import torch

import forecast as Fc

K, SEED = Fc.K, Fc.SEED
tr, te = Fc.prep("train"), Fc.prep("test")
nets = torch.load(Fc.OUT / f"forecast_s{SEED}.pt", weights_only=False)
out = {}
fl = np.r_[te["light"][1:] < te["light"][:-1], False]
dusk = np.flatnonzero((te["light"][:-1] >= 0.85) & (te["light"][1:] < 0.85) & fl[:-1] & (te["ep"][:-1] == te["ep"][1:])) + 1


def smooth(g, P, k):
    if k == 1:
        return g
    o = g.copy()
    for d in range(1, k):
        sh = np.r_[g[:d], g[:-d]]
        same = np.r_[np.zeros(d, bool), P["ep"][d:] == P["ep"][:-d]]
        o += np.where(same, sh, g)
    return o / k


for kind in ("toklag", "tok", "pix", "light"):
    F = nets[kind]
    for k in (1, 8):
        gtr, gte = smooth(Fc.run(F, tr["X"][kind]), tr, k), smooth(Fc.run(F, te["X"][kind]), te, k)
        quiet = tr["ok"] & (tr["y"] < 0.25) & ~tr["sleep"]
        cands = dict(two_modes=F["theta"], quiet_p90=float(np.quantile(gtr[quiet], 0.90)), quiet_p95=float(np.quantile(gtr[quiet], 0.95)), quiet_p99=float(np.quantile(gtr[quiet], 0.99)))
        for nm, th in cands.items():
            aw = ~te["sleep"]
            sh = lambda lo, hi, m: float((gte[(te["light"] >= lo) & (te["light"] < hi) & m & aw] >= th).mean())
            delay = []
            for d in dusk:
                lo = d - 60
                while te["ep"][lo] != te["ep"][d]:
                    lo += 1
                hi = min(d + 150, len(gte))
                seg = np.flatnonzero((gte[lo:hi] >= th) & (te["ep"][lo:hi] == te["ep"][d]) & aw[lo:hi])
                delay.append(int(lo + seg[0] - d) if len(seg) else 150)
            r = dict(level=th, full_light=sh(0.95, 1.01, np.ones(len(fl), bool)), falling_85_95=sh(0.85, 0.95, fl), falling_70_85=sh(0.7, 0.85, fl), falling_50_70=sh(0.5, 0.7, fl),
                     falling_25_50=sh(0.25, 0.5, fl), dark=sh(0.0, 0.25, np.ones(len(fl), bool)), rising_70_85=sh(0.7, 0.85, ~fl), rising_85_95=sh(0.85, 0.95, ~fl),
                     delay_quartiles=[float(np.quantile(delay, q)) for q in (0.25, 0.5, 0.75)], by_10_after=float(np.mean(np.array(delay) <= 10)), by_35_after=float(np.mean(np.array(delay) <= 35)))
            out[f"{kind}_k{k}_{nm}"] = r
            print(f"{kind:7s} k{k} {nm:10s}", {a: round(b, 2) if isinstance(b, float) else b for a, b in r.items()}, flush=True)
json.dump(out, open(Fc.OUT / f"levels_s{SEED}.json", "w"), indent=1)
