"""Card 181, data check: what is in view by day and by night, how often a cell returns to view, and how long each
kind stays where it was last seen.

  bash tools/card181/run.sh 120 python tools/card181/datacheck.py [--episodes 50]   -> runs/181/datacheck.json
"""
import json
import sys

import numpy as np

import common as K

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
NEP = int(arg("--episodes", 50))
D = K.load("train")
keep = D["ep"] < np.unique(D["ep"])[NEP - 1] + 1
D = {k: v[keep] for k, v in D.items()}
n = len(D["ep"])
ns = K.noise_share(D["light"])
readable = (ns < 0.5) & ~D["sleep"][:, None, None]
day, night = D["light"] >= 0.8, D["light"] < 0.3
res = dict(episodes=NEP, steps=n, day_share=float(day.mean()), night_share=float(night.mean()), asleep_share=float(D["sleep"].mean()))
res["in_view"] = {}
print(f"{NEP} episodes, {n} steps; day (light >= 0.8) {day.mean():.2f}, night (light < 0.3) {night.mean():.2f}, asleep {D['sleep'].mean():.2f}")
print(f"{'class':10s} {'day cells':>10s} {'night cells':>12s} {'night, readable':>16s} {'frames day':>11s} {'frames night':>13s}")
for c in range(1, 20):
    m = D["cls"] == c
    if not m.any():
        continue
    r = dict(day=int(m[day].sum()), night=int(m[night].sum()), night_readable=int((m & readable)[night].sum()),
             frames_day=int(m[day].any((1, 2)).sum()), frames_night=int(m[night & ~D["sleep"]].any((1, 2)).sum()))
    res["in_view"][K.NAMES[c]] = r
    print(f"{K.NAMES[c]:10s} {r['day']:10d} {r['night']:12d} {r['night_readable']:16d} {r['frames_day']:11d} {r['frames_night']:13d}")

R = K.returns(D, readable)
b = K.bin_of(R["gap"])
neps = len(np.unique(D["ep"]))
print(f"\nreturns (a cell out of view, then seen again): {len(R['t'])}; per episode by gap:",
      {K.BIN_NAMES[i]: round(float((b == i).sum() / neps), 1) for i in range(len(K.BINS))})
res["returns_per_episode"] = {K.BIN_NAMES[i]: float((b == i).sum() / neps) for i in range(len(K.BINS))}
print("\nShare of returns that find the class last seen there (count), by the class last seen and the gap in steps")
print(f"{'last seen':10s} " + " ".join(f"{x:>14s}" for x in K.BIN_NAMES))
res["persist"] = {}
for name in ["grass", "sand", "path", "water"] + K.STATIC + ["furnace", "plant"] + K.MOBS:
    m = R["last"] == K.ID[name]
    row, rec = [], {}
    for i in range(len(K.BINS)):
        mm = m & (b == i)
        v = float((R["now"][mm] == K.ID[name]).mean()) if mm.any() else float("nan")
        rec[K.BIN_NAMES[i]] = [v, int(mm.sum())]
        row.append(f"{v:6.3f} ({int(mm.sum()):5d})")
    res["persist"][name] = rec
    print(f"{name:10s} " + " ".join(f"{x:>14s}" for x in row))
per_ep = {}
for kind, names in (("static", K.STATIC), ("mob", K.MOBS)):
    m = np.isin(R["last"], [K.ID[x] for x in names])
    per_ep[kind] = {K.BIN_NAMES[i]: float((m & (b == i)).sum() / neps) for i in range(3, 6)}
print("\nreturns per episode whose last-seen class is a static kind / a mob:", json.dumps(per_ep))
res["returns_per_episode_by_kind"] = per_ep
json.dump(res, open(K.RUNS / "datacheck.json", "w"), indent=1)
