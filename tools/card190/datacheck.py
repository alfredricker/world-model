"""Card 190, data check: what the spoiler query (card 183) flags in dark frames and in bright ones.

A frame is dark when its own mean pixel value is in the lowest quarter of the recorded frames (no simulator light).
Per true class of a view cell (scoring only): the share of its tokens the query flags.

  bash tools/card181/run.sh 300 python tools/card190/datacheck.py [--enc _b] [--stm 183]  -> runs/190/datacheck<enc>.json
"""
import json
import sys

import numpy as np
import torch

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
ENC, STM, SEEDS = arg("--enc", "_b"), arg("--stm", "183"), [int(x) for x in arg("--seeds", "0").split(",")]
import mem as M                                         # noqa: E402
from mem import K                                       # noqa: E402

GROUPS = dict(zombie=["zombie"], skeleton=["skeleton"], arrow=["arrow"], cow=["cow"], safe=["grass", "sand", "path", "tree", "stone", "water", "table", "coal", "iron"])
out = {}
for seed in SEEDS:
    stm = torch.load(K.ROOT / "runs" / STM / f"statements_z_s{seed}.pt", weights_only=False)
    w, b = stm["spoiler"]["w"], stm["spoiler"]["b"]
    cls, flag, br, light, ns, awake = [], [], [], [], [], []
    for nm in ("test", "revisit_test"):
        D = K.load(nm)
        D = {k: v[::2] for k, v in D.items()}
        Zw, _ = M.encode(D, seed, ENC)
        flag.append(Zw @ w + b >= 0)
        cls.append(D["cls"][:, M.M62])
        br.append(D["obs"][:, :49, :63].reshape(len(Zw), -1).mean(1))
        light.append(D["light"]); awake.append(~D["sleep"])
        ns.append(K.noise_share(D["light"])[:, M.M62])
        del D, Zw
    cls, flag, br, light, ns, awake = map(np.concatenate, (cls, flag, br, light, ns, awake))
    q25 = np.percentile(br[awake], 25)
    res = dict(dark_cut=float(q25), frames=int(awake.sum()), dark_frames=int((awake & (br <= q25)).sum()),
               mean_light_of_dark_frames=float(light[awake & (br <= q25)].mean()), by={})
    parts = dict(bright=awake & (br > q25), dark=awake & (br <= q25), night=awake & (light < 0.3), deep_night=awake & (light < 0.1))
    for g, names in GROUPS.items():
        m = np.isin(cls, [K.ID[n] for n in names])
        res["by"][g] = {}
        for pn, pm in parts.items():
            mm = m & pm[:, None]
            row = dict(n=int(mm.sum()), flagged=float(flag[mm].mean()) if mm.any() else None)
            if pn in ("night", "deep_night"):           # by the share of the cell's image that is random noise (truth; scoring only)
                for lo, hi in ((0, 0.3), (0.3, 0.55), (0.55, 0.7), (0.7, 1.01)):
                    k = mm & (ns >= lo) & (ns < hi)
                    row[f"noise {lo}-{hi}"] = [float(flag[k].mean()) if k.any() else None, int(k.sum())]
            res["by"][g][pn] = row
        print(seed, g, {pn: (None if r["flagged"] is None else round(r["flagged"], 3), r["n"]) for pn, r in res["by"][g].items()}, flush=True)
        print("    night by noise share:", {k: v for k, v in res["by"][g]["night"].items() if k.startswith("noise")}, flush=True)
    out[f"s{seed}"] = res
json.dump(out, open(K.ROOT / "runs" / "190" / f"datacheck{ENC}.json", "w"), indent=1)
