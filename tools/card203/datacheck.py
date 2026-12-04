"""Card 203, data check: what needs no trained model (parts 1, 3, 4; part 2 is `dist.py --mode sup`).

  bash tools/card181/run.sh 300 python tools/card203/datacheck.py [--seed 0]   -> runs/203/datacheck_s<seed>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as X  # noqa: E402
from data import K, P  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card201"))
import score as S  # noqa: E402

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED = int(arg("--seed", 0))
torch.cuda.set_per_process_memory_fraction(0.5)
OUT = P.ROOT / "runs" / "203"
res = dict(seed=SEED)
L, E = P.load("learn", SEED), P.load("eval", SEED)
TL, TE = X.truth(L), X.truth(E)
held = E["src"] < 2

# slot check: body tile i shows item i
zb = L["zb"].float()
for item in ("wood_pickaxe", "stone_pickaxe", "stone"):
    i = X.SLOT[item]
    h = torch.as_tensor(L["inv"][:, i] > 0, device="cuda")
    d = (zb[h].mean(0) - zb[~h].mean(0)).norm(dim=-1)
    print(f"slot check {item}: the body tile that differs most when it is held is {int(d.argmax())} (expected {i})")
    res[f"slot_{item}"] = int(d.argmax())

# 1. goals, stages, memory support
res["goals"] = {}
for g in X.GOALS:
    y = TE[f"to_{g}"]
    ok = held & ~np.isnan(y)
    st = {}
    for s in np.unique(TE["stage"][ok]):
        m = ok & (TE["stage"] == s)
        if m.sum() >= 300 and len(np.unique(E["ep"][m])) >= 10:
            st[int(s)] = dict(steps=int(m.sum()), episodes=int(len(np.unique(E["ep"][m]))), median_to_goal=float(np.median(y[m])),
                              iqr=[float(np.percentile(y[m], 25)), float(np.percentile(y[m], 75))],
                              since_stage_corr=X.spearman(TE["since_stage"][m].astype(float), y[m]))
    res["goals"][g] = dict(steps=int(ok.sum()), episodes=int(len(np.unique(E["ep"][ok]))), stages=st)
    print(g, "held-out steps asked", int(ok.sum()), "episodes", res["goals"][g]["episodes"], "stages kept", json.dumps(st))
for name, cid, goal in (("table", K.ID["table"], "table"), ("stone", K.ID["stone"], "stone_pickaxe")):
    r = X.remembered(E, cid) & held & ~np.isnan(TE[f"to_{goal}"])
    res[f"remembered_{name}"] = dict(steps=int(r.sum()), episodes=int(len(np.unique(E["ep"][r]))))
    print(f"{name} out of view and in the bank, goal {goal} still ahead: {int(r.sum())} steps in {res[f'remembered_{name}']['episodes']} episodes")

# 3. deaths by split and the baselines on health and vitals
def fit_logit(Xa, ya, Xb, hidden=0):
    Xa, Xb = torch.as_tensor(Xa, dtype=torch.float32, device="cuda"), torch.as_tensor(Xb, dtype=torch.float32, device="cuda")
    ya = torch.as_tensor(ya, dtype=torch.float32, device="cuda")
    net = torch.nn.Linear(Xa.shape[1], 1).cuda() if not hidden else torch.nn.Sequential(
        torch.nn.Linear(Xa.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1)).cuda()
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    g = torch.Generator("cuda").manual_seed(0)
    for _ in range(3000):
        i = torch.randint(0, len(Xa), (4096,), device="cuda", generator=g)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xa[i])[:, 0], ya[i])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return net(Xb)[:, 0].cpu().numpy()

onehot = lambda v: np.eye(10, dtype=np.float32)[np.clip(v, 0, 9)]
feats = dict(health=lambda D: onehot(D["inv"][:, 0]),
             health_vitals=lambda D: np.concatenate([onehot(D["inv"][:, i]) for i in range(4)], 1))
res["end"] = {}
base = {}
for k in (10, 30):
    ya = TL["ttd"] <= k
    for fname, f in feats.items():
        base[(fname, k)] = fit_logit(f(L), ya, f(E), hidden=64 if fname == "health_vitals" else 0)
for i, split in enumerate(("test", "neglect_test")):
    m = E["src"] == i
    r = dict(steps=int(m.sum()), episodes=int(len(np.unique(E["ep"][m]))), deaths=int(E["ev_death"][m].sum()))
    for k in (10, 30):
        y = TE["ttd"][m] <= k
        r[f"within_{k}"] = int(y.sum())
        for fname in feats:
            r[f"auroc_{fname}_{k}"] = S.auroc(base[(fname, k)][m], y)
    dl = E["light"][m & E["ev_death"]]
    r["deaths_in_dark"] = int((dl < 0.5).sum())
    res["end"][split] = r
    print(split, json.dumps(r))
np.savez(OUT / f"base_end_s{SEED}.npz", **{f"{a}_{b}": v for (a, b), v in base.items()})

# 4. body-token changes and the goal bank G
zbr = torch.round(L["zb"].float() * 200).to(torch.int16).cpu().numpy()            # tokens repeat exactly (card 201)
G = []
for s in range(18):
    u, inv_, cnt = np.unique(zbr[:, s], axis=0, return_inverse=True, return_counts=True)
    first = np.array([np.flatnonzero(inv_ == j)[0] for j in np.flatnonzero(cnt >= 30)])
    G += [(s, int(t)) for t in first]
res["G"] = dict(size=len(G), per_slot=[int(sum(1 for s, _ in G if s == j)) for j in range(18)])
np.save(OUT / f"G_s{SEED}.npy", np.array(G))
ev = np.zeros(len(E["ep"]), bool)
for k in P.EVENTS:
    ev |= E[f"ev_{k}"]
res["changes"] = dict(listed=int((ev & held).sum()), unlisted=int((E["ev_other_body"] & held).sum()),
                      by_class={k: int((E[f"ev_{k}"] & held).sum()) for k in P.EVENTS})
print("goal bank G:", json.dumps(res["G"]), "| held-out body-token changes:", json.dumps(res["changes"]))

# the night in the recordings: sealed or not when dark, and what follows
for name, D, T in (("learn", L, TL), ("held_out", E, TE)):
    dark = D["light"] < 0.3
    s = T["sealed"]
    r = dict(dark_steps=int(dark.sum()), sealed_share=float(s[dark].mean()),
             end_within_30_sealed=float((T["ttd"][dark & s] <= 30).mean()), end_within_30_open=float((T["ttd"][dark & ~s] <= 30).mean()))
    res[f"night_{name}"] = r
    print("night,", name, json.dumps(r))
json.dump(res, open(OUT / f"datacheck_s{SEED}.json", "w"), indent=1)
