"""Card 182, data check: how far a cell's token moves between two steps, the cut that splits "same" from "changed"
found with no labels, and whether "same by the tokens" agrees with "same class" when a cell is seen again.

  bash tools/card181/run.sh 300 python tools/card182/datacheck.py [--seed 0]   -> runs/182/datacheck_s<seed>.json
"""
import json
import resource
import sys
import time

import numpy as np

import mem as M
from mem import K

t0 = time.time()
arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED = int(arg("--seed", 0))
D = K.load("train")
Z, _ = M.encode(D, SEED)
sd = M.step_distance(D, Z)
cls = D["cls"][:, M.M62]
light = np.repeat(D["light"][:, None], 62, 1)
ns = K.noise_share(D["light"])[:, M.M62]
asleep = np.repeat(D["sleep"][:, None], 62, 1)
have = ~np.isnan(sd)
tau = M.two_means(sd[have])
res = dict(seed=SEED, tau=tau, step_distance={})
print(f"cut between the two clusters of step-to-step token distance: {tau:.3f}")
prev_cls = np.zeros_like(cls)                           # truth class of the same world cell one step earlier
idx = -np.ones((7, 9), int); idx[M.M62] = np.arange(62)
d = D["pos"][1:].astype(int) - D["pos"][:-1]
for t in range(1, len(cls)):
    r2, c2 = M.RC[:, 0] + d[t - 1, 1], M.RC[:, 1] + d[t - 1, 0]
    ok = (r2 >= 0) & (r2 < 7) & (c2 >= 0) & (c2 < 9)
    j = np.where(ok, idx[np.clip(r2, 0, 6), np.clip(c2, 0, 8)], -1)
    prev_cls[t] = np.where(j >= 0, cls[t - 1][np.clip(j, 0, 61)], 0)
same_cls = have & (prev_cls == cls)
for name, m in (("awake, light 0.5 or more, class unchanged", same_cls & ~asleep & (light >= 0.5)),
                ("awake, night, noise share under 0.3, class unchanged", same_cls & ~asleep & (light < 0.3) & (ns < 0.3)),
                ("awake, night, noise share 0.3 to 0.7, class unchanged", same_cls & ~asleep & (light < 0.3) & (ns >= 0.3) & (ns < 0.7)),
                ("awake, night, noise share 0.7 or more, class unchanged", same_cls & ~asleep & (light < 0.3) & (ns >= 0.7)),
                ("asleep, class unchanged", same_cls & asleep),
                ("class changed", have & (prev_cls != cls) & (prev_cls > 0))):
    x = sd[m]
    res["step_distance"][name] = dict(n=int(m.sum()), median=float(np.median(x)), p90=float(np.percentile(x, 90)), under_cut=float((x < tau).mean()))
    print(f"  {name:55s} n {int(m.sum()):8d} median {np.median(x):.3f} 90th {np.percentile(x, 90):.3f} under the cut {float((x < tau).mean()):.3f}")
P, _ = M.run(D, Z, tau)
same_tok = np.linalg.norm(P["zn"] - P["zl"], axis=-1) < tau
same_true = P["last_cls"] == P["now_cls"]
ba = (same_tok[same_true].mean() + (~same_tok[~same_true]).mean()) / 2
res["pairs"] = dict(n=int(len(same_tok)), true_same_share=float(same_true.mean()), tokens_say_same_when_same=float(same_tok[same_true].mean()),
                    tokens_say_changed_when_changed=float((~same_tok[~same_true]).mean()), balanced=float(ba))
print(f"re-observation pairs {len(same_tok)}; class truly the same in {same_true.mean():.3f}; tokens say same when same {same_tok[same_true].mean():.3f},"
      f" changed when changed {(~same_tok[~same_true]).mean():.3f}; balanced accuracy {ba:.3f}")
b = K.bin_of(P["dt"])
res["pairs_by_gap"] = {}
for i, nm in enumerate(K.BIN_NAMES):
    m = b == i
    for kind, ids in (("static", [K.ID[x] for x in K.STATIC]), ("mob", [K.ID[x] for x in K.MOBS])):
        mm = m & np.isin(P["last_cls"], ids)
        if mm.sum():
            res["pairs_by_gap"][f"{kind}|{nm}"] = dict(n=int(mm.sum()), true_same=float(same_true[mm].mean()), tokens_same=float(same_tok[mm].mean()))
print("pairs by kind last written and gap (n, truly same, same by tokens):",
      {k: (v["n"], round(v["true_same"], 3), round(v["tokens_same"], 3)) for k, v in res["pairs_by_gap"].items()})
res["seconds"] = time.time() - t0
res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f"{res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB")
json.dump(res, open(M.RUNS / f"datacheck_s{SEED}.json", "w"), indent=1)
