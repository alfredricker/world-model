"""Card 211, data check: the recorded sleeps, by whether the sleeper could be reached, and whether it was hit.

A sleep is a run of steps with the simulator's "asleep" on, inside one episode. It is hit if health falls by 2 or more in
one step during it (a creature; an empty vital takes 1). Reachable (scoring only, from the simulator's labels): the cells
a creature can walk (grass, sand, path) that connect to the sleeper's cell reach the edge of the 9 x 7 view.

  MEMMAX=20G bash tools/card181/run.sh 200 python tools/card211/sleepcheck.py --seed 0
"""
import importlib.util, json, sys
from collections import deque
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "211"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
K = C.K
torch.cuda.set_per_process_memory_fraction(0.44)
WALK = {K.ID[n] for n in ("grass", "sand", "path")}


def reach(c):
    """c: (7, 9) labels, the agent at [3, 4] -> (cells a creature could come from, whether they touch the view's edge)."""
    seen, q, edge = {(3, 4)}, deque([(3, 4)]), False
    while q:
        i, j = q.popleft()
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if not (0 <= a < 7 and 0 <= b < 9): edge = True; continue
            if (a, b) not in seen and int(c[a, b]) in WALK: seen.add((a, b)); q.append((a, b))
    return len(seen) - 1, edge


out = {}
for name, D in (("learning", C.prep2.load(["learn2"], C.SEED)), ("held-out", C.P.load("eval", C.SEED))):
    T = lambda k: np.asarray(torch.as_tensor(D[k]).cpu())
    sl, ep, cls, light, hp, src = T("sleep").astype(bool), T("ep"), T("cls"), T("light"), T("inv")[:, 0].astype(int), T("src")
    start = np.nonzero(sl & ~np.r_[False, sl[:-1] & (ep[1:] == ep[:-1])])[0]
    rows = []
    for s in start:
        e = s
        while e + 1 < len(sl) and sl[e + 1] and ep[e + 1] == ep[s]: e += 1
        e2 = min(e + 1, len(sl) - 1) if ep[min(e + 1, len(sl) - 1)] == ep[s] else e
        d = np.diff(hp[s - 1:e2 + 1]) if s > 0 else np.diff(hp[s:e2 + 1])
        n, edge = reach(cls[s])
        solid = sum(int(cls[s][a, b]) not in WALK for a, b in ((2, 4), (4, 4), (3, 3), (3, 5)))
        rows.append(dict(len=int(e - s + 1), hit=bool((d <= -2).any()), dark=bool((light[s:e + 1] < 0.5).any()), cells=n, reachable=edge, solid=solid, src=int(src[s]),
                         zombie=bool((cls[s] == K.ID["zombie"]).any())))
    R = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    tab = lambda m: [int(m.sum()), round(float(R["hit"][m].mean()), 3) if m.sum() else None]
    o = {"sleeps": len(rows), "median length": float(np.median(R["len"])), "hit": tab(np.ones(len(rows), bool)),
         "cannot be reached": tab(~R["reachable"]), "can be reached": tab(R["reachable"]),
         "can be reached, some dark": tab(R["reachable"] & R["dark"]), "can be reached, all light": tab(R["reachable"] & ~R["dark"]),
         "can be reached, 4 of 4 neighbours solid": tab(R["reachable"] & (R["solid"] == 4)),
         "can be reached, by solid neighbours 0..3": [tab(R["reachable"] & (R["solid"] == k)) for k in range(4)],
         "cannot be reached, by cells inside": {str(k): tab(~R["reachable"] & (R["cells"] == k)) for k in range(0, 6)},
         "zombie in view at onset": tab(R["zombie"]), "by recording set": {str(k): tab(R["src"] == k) for k in np.unique(R["src"])},
         "length < 5": tab(R["len"] < 5), "length >= 30": tab(R["len"] >= 30)}
    out[name] = o
    print(name, json.dumps(o))
json.dump(out, open(C.OUT / f"sleepcheck_s{C.SEED}.json", "w"), indent=1)
