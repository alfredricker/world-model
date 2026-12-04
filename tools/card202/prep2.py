"""Card 202, data: card 201's caches rebuilt over a larger learning set (the recordings of cards 181-188 and `play2`,
400 more episodes of the same script on new worlds), one recording at a time so the frames never sit in memory together.

  MEMMAX=16G bash tools/card181/run.sh 900 python tools/card202/prep2.py [--seed 0]   -> runs/202/cache/{meta,win,z}_learn2*
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card201"))
import prep as P  # noqa: E402
from prep import K  # noqa: E402

CACHE = P.ROOT / "runs" / "202" / "cache"
FILES = ("train", "poke", "revisit", "neglect", "play2_0", "play2_1")


def load(names, seed, device="cuda", win_device="cpu"):
    """One or more cached sets joined (a name or a list). As prep.load; the bank's windows stay on the CPU (they are
    indexed per batch). `lab` is the action to imitate and `lab_ok` whether there is one: the script's own choices in a
    recording, the demonstrator's answer in own play (dagger.py)."""
    import torch
    names = [names] if isinstance(names, str) else list(names)
    metas, zw, zb, wins, off, epoff = [], [], [], [], 0, 0
    for nm in names:
        M = dict(np.load(CACHE / f"meta_{nm}.npz"))
        n = len(M["ep"])
        M = {k: v for k, v in M.items() if len(v) == n}
        if "lab" not in M:
            M["lab"] = M["act"].copy()
        M["lab_ok"] = M["scripted"].astype(bool) & (M["lab"] >= 0)
        M["ep"] = M["ep"].astype(np.int64) + epoff
        epoff = int(M["ep"].max()) + 1
        z = np.load(CACHE / f"z_{nm}_s{seed}.npy", mmap_mode="r")
        zw.append(np.ascontiguousarray(z[:, :62]).reshape(-1, 64))         # joined on the CPU: joining on the GPU needs
        zb.append(np.ascontiguousarray(z[:, 62:]))                         # the whole stream twice
        w = torch.from_numpy(np.load(CACHE / f"win_{nm}.npy")).reshape(n, 2, -1)
        if off:
            w = torch.where(w >= 0, w + off * 62, w)
        wins.append(w)
        metas.append(M)
        off += n
    keys = set(metas[0]).intersection(*[set(m) for m in metas[1:]]) if len(metas) > 1 else set(metas[0])
    D = {k: np.concatenate([m[k] for m in metas]) for k in keys}
    D["zw"] = torch.from_numpy(zw[0] if len(zw) == 1 else np.concatenate(zw)).to(device)
    del zw
    D["zb"] = torch.from_numpy(zb[0] if len(zb) == 1 else np.concatenate(zb)).to(device)
    D["win"] = (wins[0] if len(wins) == 1 else torch.cat(wins)).to(win_device)
    return D


if __name__ == "__main__":
    arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
    seed = int(arg("--seed", 0))
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    metas, zs, off = [], [], 0
    for i, nm in enumerate(FILES):
        p = K.load(nm)
        T = int(np.bincount(p["ep"]).max())
        ev, tin, last = P.truth(p, T)
        p["ep"] = p["ep"].astype(np.int64) + off
        off = int(p["ep"].max()) + 1
        p.update({f"ev_{k}": v for k, v in ev.items()})
        p["tin"], p["last"], p["src"] = tin, last, np.full(len(tin), i, np.int8)
        zs.append(P.encode(p, seed))
        p["bright"] = p["obs"][:, :49, :63].reshape(len(p["ep"]), -1).mean(1).astype(np.float32)
        del p["obs"]
        metas.append(p)
        print(f"{nm}: {len(tin)} steps, {time.time() - t0:.0f} s", flush=True)
    D = {k: np.concatenate([m[k] for m in metas]) for k in metas[0]}
    if not (CACHE / "meta_learn2.npz").exists():
        np.savez(CACHE / "meta_learn2.npz", **D)
    time.sleep(2)
    np.save(CACHE / f"z_learn2_s{seed}.npy", np.concatenate(zs))
    del zs
    time.sleep(2)
    if not (CACHE / "win_learn2.npy").exists():         # the bank holds positions and times only: one for every encoder seed
        np.save(CACHE / "win_learn2.npy", P.bank(D["pos"].astype(int), D["ep"]))
    print(f"learn2: {len(D['ep'])} steps, {int(D['ep'].max()) + 1} episodes, seed {seed}, {time.time() - t0:.0f} s", flush=True)
