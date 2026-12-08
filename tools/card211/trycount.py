"""Card 211.1: the sleeps of a recording by type of try (record.py's trymode at the step sleep was chosen): how many,
how many were followed by pain, their mean length, and how many a creature could not reach (the simulator's map; for the report).

  bin/prun <python> tools/card211/trycount.py <name> [<name> ...]      reads runs/181/<name>.npz
"""
import sys, collections
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
NAMES = {0: "the script's own sleep", 1: "open ground", 2: "one placed stone", 3: "two placed stones", 4: "dug one, open", 5: "dug two, open, far cell", 6: "dug two, open, first cell",
         7: "dug two, sealed (card 211)", 8: "pair: open, first", 9: "pair: sealed, second", 10: "pair: sealed, first", 11: "pair: open, second", 12: "again: no change", 13: "again: stone placed", 14: "again: stone dug"}
WALK = None
def reach(mat, walk):
    """Can a creature walking on grass, sand or path get to the centre cell of the 7 x 9 view from the view's edge?"""
    seen, q = {(3, 4)}, [(3, 4)]
    while q:
        r, c = q.pop()
        if r in (0, 6) or c in (0, 8): return True
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if n not in seen and int(mat[n]) in walk: seen.add(n); q.append(n)
    return False
for nm in sys.argv[1:]:
    D = np.load(ROOT / "runs" / "181" / f"{nm}.npz")
    sl, ep, tm, hp, light, mat = D["sleep"], D["ep"], D["trymode"], D["inv"][:, 0].astype(int), D["light"], D["mat"]
    if WALK is None:
        sys.path.insert(0, str(ROOT / "tools" / "card181")); import record as R  # noqa: E402
        import crafter; e = crafter.Env(seed=0); ids = e._world._mat_ids; WALK = {int(ids[k]) for k in ("grass", "sand", "path")}
    st = np.flatnonzero(sl[1:] & ~sl[:-1] & (ep[1:] == ep[:-1])) + 1
    c = collections.defaultdict(lambda: np.zeros(4))
    for t in st:
        if light[t - 1] < 0.5: continue
        e_ = t
        while e_ + 1 < len(sl) and sl[e_ + 1] and ep[e_ + 1] == ep[t]: e_ += 1
        e2 = e_ + 1 if e_ + 1 < len(sl) and ep[e_ + 1] == ep[t] else e_
        c[int(tm[t - 1])] += (1, (np.diff(hp[t - 1:e2 + 1]) < 0).any(), e_ - t + 1, not reach(mat[t - 1], WALK))
    print(f"{nm}: {len(set(ep.tolist()))} episodes, {len(ep)} steps; sleeps that start by day:")
    for m, v in sorted(c.items()):
        print(f"  {NAMES.get(m, m):30s} {int(v[0]):5d} sleeps, pain after {v[1] / v[0]:.3f}, mean length {v[2] / v[0]:4.0f}, cannot be reached {int(v[3]):5d}")
