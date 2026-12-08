"""Card 211: the recordings of sleep tries (runs/181/try211*.npz) as cached sets, as tools/card202/prep2.py makes them.

  MEMMAX=28G bash tools/card181/run.sh 590 python tools/card211/prep_try.py --seed 0   -> runs/202/cache/{meta,win,z}_try211*
"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "card202")); sys.path.insert(0, str(ROOT / "tools" / "card201"))
import prep as P  # noqa: E402
import prep2  # noqa: E402
from prep import K  # noqa: E402
arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
seed = int(arg("--seed", 0))
C = prep2.CACHE
for nm in arg("--names", "try211,try211_test,try211b").split(","):
    t0 = time.time()
    if (C / f"z_{nm}_s{seed}.npy").exists(): continue
    p = K.load(nm)
    T = int(np.bincount(p["ep"]).max())
    ev, tin, last = P.truth(p, T)
    p.update({f"ev_{k}": v for k, v in ev.items()})
    p["tin"], p["last"], p["src"] = tin, last, np.full(len(tin), 40, np.int8)
    z = P.encode(p, seed)
    p["bright"] = p["obs"][:, :49, :63].reshape(len(p["ep"]), -1).mean(1).astype(np.float32)
    del p["obs"]
    np.save(C / f"z_{nm}_s{seed}.npy", z); del z
    if not (C / f"meta_{nm}.npz").exists():
        np.savez(C / f"meta_{nm}.npz", **p)
        np.save(C / f"win_{nm}.npy", P.bank(p["pos"].astype(int), p["ep"]))
    print(f"{nm}: {len(tin)} steps, seed {seed}, {time.time() - t0:.0f} s", flush=True)
