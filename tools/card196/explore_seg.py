"""Card 196, exploration for data check 1: how much of the view changes from one step to the next (cells placed by the
pose), at sleep onsets, wakes, asleep, and awake by day and by night. Truth (sleep, light) is read for the report only."""
import sys

import numpy as np

SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
import mem as M                                         # noqa: E402
from mem import K                                       # noqa: E402

D = K.load("train")
Zw, Zb = M.encode(D, SEED, "_b")
rng = np.random.default_rng(0)
t = rng.integers(0, len(Zw), 300000)
tau = M.two_means(np.linalg.norm(Zw[t, rng.integers(0, 62, len(t))] - Zw[t, rng.integers(0, 62, len(t))], axis=-1))
sd = M.step_distance(D, Zw)                             # (n, 62), nan where the cell was not in view a step earlier
g = np.nanmean(sd > tau, 1)                             # share of the cells seen twice whose token changed
gb = np.linalg.norm(np.diff(Zb, axis=0, prepend=Zb[:1]), axis=-1).max(1)
sl, light, ep = D["sleep"].astype(bool), D["light"], D["ep"]
same = np.r_[False, ep[1:] == ep[:-1]]
onset = same & sl & np.r_[False, ~sl[:-1]]              # asleep now, awake a step earlier
wake = same & ~sl & np.r_[False, sl[:-1]]
groups = dict(onset=onset, wake=wake, asleep=same & sl & ~onset, day=same & ~sl & ~wake & (light > 0.7), dusk=same & ~sl & ~wake & (light <= 0.7) & (light > 0.4),
              night=same & ~sl & ~wake & (light <= 0.4))
print("tau", round(tau, 3), "cut", round(M.two_means(g[same & ~np.isnan(g)]), 3))
for k, m in groups.items():
    v = g[m & ~np.isnan(g)]
    print(f"{k:7s} n {m.sum():6d}  g pct 1/5/50/95/99: {np.round(np.percentile(v, [1, 5, 50, 95, 99]), 3)}")
