"""Card 211: the sleeps of a recording of tries, from the raw file (no GPU): by how the try was made, whether a creature
could reach the sleeper (scoring only), how many of its four sides were solid, and whether pain followed.

  python tools/card211/trystats.py <name of runs/181/*.npz> [more names]
"""
import json, sys
from collections import deque
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "card181"))
import common as K
WALK = {K.ID[n] for n in ("grass", "sand", "path")}
MODES = ("none", "here", "front1", "front2", "room1", "room2a", "room2b", "room2seal")


def reach(c):
    seen, q, edge = {(3, 4)}, deque([(3, 4)]), False
    while q:
        i, j = q.popleft()
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if not (0 <= a < 7 and 0 <= b < 9): edge = True; continue
            if (a, b) not in seen and int(c[a, b]) in WALK: seen.add((a, b)); q.append((a, b))
    return edge


def sleeps(D):
    """One row per sleep: the step the sleep action is taken at (onset), its last asleep step, and what followed."""
    sl, ep, hp = D["sleep"].astype(bool), D["ep"], D["inv"][:, 0].astype(int)
    tm = D["trymode"] if "trymode" in D else np.zeros(len(ep), np.int8)
    rows, n, t = [], len(sl), 1
    while t < n:
        if sl[t] and not sl[t - 1] and ep[t] == ep[t - 1]:
            e = t
            while e + 1 < n and sl[e + 1] and ep[e + 1] == ep[t]: e += 1
            e2 = e + 1 if e + 1 < n and ep[e + 1] == ep[t] else e
            d = np.diff(hp[t - 1:e2 + 1])
            rows.append(dict(onset=t - 1, end=e, len=e - t + 1, pain=bool((d < 0).any()), hit=bool((d <= -2).any()), light=float(D["light"][t - 1]),
                             reachable=reach(D["mat"][t - 1]), solid=sum(int(D["mat"][t - 1][a, b]) not in WALK for a, b in ((2, 4), (4, 4), (3, 3), (3, 5))),
                             mode=int(tm[t - 1]), energy=int(D["inv"][t - 1, 3]), ended_episode=bool(e2 == e)))
            t = e
        t += 1
    return rows


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        D = K.load(nm)
        R = sleeps(D)
        A = {k: np.array([r[k] for r in R]) for k in R[0]}
        day = A["light"] >= 0.5
        tab = lambda m: f"{int(m.sum()):5d} sleeps, pain {A['pain'][m].mean() if m.sum() else float('nan'):.3f}, hit {A['hit'][m].mean() if m.sum() else float('nan'):.3f}, median length {np.median(A['len'][m]) if m.sum() else 0:.0f}"
        print(f"{nm}: {len(D['ep'])} steps, {len(np.unique(D['ep']))} episodes, {len(R)} sleeps, {int(day.sum())} start by day")
        print("  by day, reachable:    ", tab(day & A["reachable"]))
        print("  by day, not reachable:", tab(day & ~A["reachable"]))
        for k in range(5):
            print(f"  by day, {k} solid sides: reachable {tab(day & A['reachable'] & (A['solid'] == k))} | not {tab(day & ~A['reachable'] & (A['solid'] == k))}")
        for i, m in enumerate(MODES):
            mm = day & (A["mode"] == i)
            print(f"  by day, try '{m}': {tab(mm)}, reachable {int((mm & A['reachable']).sum())}")
        print("  in the dark:          ", tab(~day), "reachable", int((~day & A["reachable"]).sum()))
