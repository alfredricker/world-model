"""Card 193, data check 3: the hazard at the agent's cell inside a closed room with a zombie one and two cells outside the wall,
with walls ignored (cr5) and along walkable cells; and the time the field takes.
  bash tools/card181/run.sh 120 python tools/card193/unit.py   -> runs/193/unit.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.argv += ["--cr5", "--c193", "--arm", "oracle"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card184"))
import run as R                                         # noqa: E402
import crafter                                          # noqa: E402
from crafter import objects                             # noqa: E402

A = R.A
R.RES = RES = R.resources()
out = {}
for gap in (1, 2):
    env = crafter.Env(seed=5)
    obs = env.reset()
    cx, cy = R.clear(env, 8, 6)
    w, p = env._world, env._player
    for c in ((cx - 1, cy), (cx, cy - 1), (cx, cy + 1), (cx + 2, cy), (cx + 1, cy - 1), (cx + 1, cy + 1)):
        w[c] = "stone"                                  # the agent's cell and the one east of it, closed all round
    w.add(objects.Zombie(w, np.array((cx - 1 - gap, cy)), p))
    obs = env.render()
    mem = A.Mem(RES["d"], RES["tau"], RES["boil"], RES["head"], None)
    for dp in (False, True):
        hz = dict(k=RES["haz_k"], on=True, ti=0.5, tr=0.15, lam=10, truth=True, local=False, clear=None, kc=30, ctruth=True, pain=True, sclear=RES["sclear"], dpath=dp, shelter=None)
        ag = A.Agent(env, RES["percept"], mem, RES["stm"], "full", None, np.random.default_rng(0), "block", None, "truth", None, {}, hz, None)
        Zw, Zb, px = ag.percept(env, obs)
        mem.update(p.pos, Zw, px, 0, False)
        t0 = time.perf_counter()
        for _ in range(200):
            ag.field()
        ms = 1000 * (time.perf_counter() - t0) / 200
        out[f"zombie_{gap}_outside_{'walkable' if dp else 'cr5'}"] = dict(hazard_at_agent=float(ag.D[cx, cy]), walls_ignored=float(ag.d_raw), closed=bool(ag.sealed()), field_ms=ms)
        print(gap, dp, out[f"zombie_{gap}_outside_{'walkable' if dp else 'cr5'}"])
json.dump(out, open(R.K.ROOT / "runs" / "193" / "unit.json", "w"), indent=1)
