"""Card 182.1: card 182's two-slot token memory, with the persistence head trained on every kind of token it is asked
about. Card 182's head learned only from calm tokens and was then queried on tokens written in the dark.

  bash tools/card181/run.sh 400 python tools/card182/belief2.py --seed 0 --head calm|bit|joint [--val] [--enc _b] [--diag]
      -> runs/182/belief2_<tag>_<head>_s<seed>.json

  --head calm   card 182's head (pairs whose stored token is calm; input: the reported token and its age)
  --head bit    pairs from either slot; input adds one bit: was the reported token a calm look?
  --head joint  as bit, and the input adds the cell's other token (the last look of any clarity) and its age
No label reaches the memory or the head. Labels are used by the scorer only.
"""
import json
import resource
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import mem as M
from mem import K

t0 = time.time()
arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, HEAD, ENC = int(arg("--seed", 0)), arg("--head", "joint"), arg("--enc", "_b")
VAL, DIAG, ALL = "--val" in sys.argv, "--diag" in sys.argv, "--all" in sys.argv
KEEP = "--keep" in sys.argv          # a look that agrees with the stored token renews its time and leaves the token
SAVE = "--save" in sys.argv         # read now: encode() clears the arguments
AVG = "--avg" in sys.argv            # a look that agrees with the stored token is averaged into it
ANSWER = arg("--answer", "stored")   # stored: the reported token unless P(same) < 0.5; pred: always the token the head expects at the next clear look
TAG = "val" if VAL else "main"
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.5)
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
NIN = {"calm": M.DIM + 3, "bit": M.DIM + 4, "joint": 2 * M.DIM + 8}[HEAD]


def feats(dt):
    l = torch.log1p(dt.float().clamp(min=1))[:, None]
    return torch.cat([l / 6, torch.sin(l), torch.cos(l)], -1)


def inputs(R):
    """R: dict of tensors zc dtc hc za dta. The reported token is the calm one where it exists, else the other."""
    hc = R["hc"][:, None].float()
    zr = torch.where(R["hc"][:, None], R["zc"], R["za"])
    dtr = torch.where(R["hc"], R["dtc"], R["dta"])
    x = [zr, feats(dtr)]
    if HEAD != "calm":
        x.append(hc)
    if HEAD == "joint":
        newer = (R["dta"] < dtr)[:, None].float()      # a later look of any clarity exists
        x += [R["za"] * newer, feats(R["dta"]) * newer, newer]
    return torch.cat(x, -1), zr, dtr


class Head(nn.Module):
    """P(the reported token is still what is there | the cell's record), and the token expected if not."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(NIN, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.same, self.repl = nn.Linear(256, 1), nn.Linear(256, M.DIM)

    def forward(self, x):
        h = self.body(x)
        return self.same(h)[:, 0], F.normalize(self.repl(h), dim=-1)


def to_t(R, keys=("zc", "dtc", "hc", "za", "dta")):
    return {k: torch.tensor(R[k], device=dev) for k in keys}


def fit_head(P, tau, steps=3000):
    R = to_t(P)
    if HEAD == "calm":                                  # card 182: only pairs whose stored token is a calm one
        keep = R["hc"]
        R = {k: v[keep] for k, v in R.items()}
        zn = torch.tensor(P["zn"], device=dev)[keep]
    else:
        zn = torch.tensor(P["zn"], device=dev)
    x, zr, dtr = inputs(R)
    same = ((zr - zn).norm(dim=-1) < tau).float()       # the target comes from the tokens themselves
    head = Head().to(dev)
    opt = torch.optim.Adam(head.parameters(), 1e-3)
    lb = torch.clamp(torch.log2(dtr.float()).long(), max=9)
    w = 1.0 / torch.bincount(lb, minlength=10).float()[lb]   # evenly over log(gap)
    for i in range(steps):
        j = torch.multinomial(w, 4096, replacement=True)
        logit, repl = head(x[j])
        ch = same[j] == 0
        loss = F.binary_cross_entropy_with_logits(logit, same[j])
        if ANSWER == "pred":                            # the expected token is learned from every pair, changed or not
            loss = loss + (1 - (repl * zn[j]).sum(-1)).mean()
        elif ch.any():
            loss = loss + (1 - (repl[ch] * zn[j][ch]).sum(-1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return head.eval(), int(len(same))


def readout(Z, D):
    """Card 181's read-out: linear, fitted on day tiles of the learning episodes (scoring only)."""
    y = torch.tensor(D["cls"][:, M.M62].reshape(-1).astype(np.int64), device=dev)
    fit = np.repeat((D["light"] >= 0.8) & ~D["sleep"], 62) & (y.cpu().numpy() > 0)
    sel = np.flatnonzero(fit)
    sel = torch.tensor(rng.choice(sel, min(800000, len(sel)), replace=False), device=dev)
    X = torch.tensor(Z.reshape(-1, M.DIM), device=dev)
    cnt = torch.bincount(y[sel], minlength=20).float()
    cw = torch.where(cnt > 0, (cnt.sum() / cnt.clamp(min=1)) ** 0.5, torch.zeros_like(cnt))
    lin = nn.Linear(M.DIM, 20).to(dev)
    opt = torch.optim.Adam(lin.parameters(), 1e-2)
    mu, sd = X[sel].mean(0, keepdim=True), X[sel].std() + 1e-6
    for _ in range(30):
        perm = sel[torch.randperm(len(sel), device=dev)]
        for i in range(0, len(perm), 8192):
            j = perm[i:i + 8192]
            loss = F.cross_entropy(lin((X[j] - mu) / sd), y[j], weight=cw)
            opt.zero_grad(); loss.backward(); opt.step()
    return lambda z: lin((torch.as_tensor(z, device=dev, dtype=torch.float32) - mu) / sd).argmax(1).cpu().numpy()


def ece(p, y, bins=10):
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (p >= lo) & (p < lo + 1 / bins + (lo > 0.89))
        if m.any():
            e += abs(p[m].mean() - y[m].mean()) * m.mean()
    return float(e)


res = dict(seed=SEED, head=HEAD, encoder=f"enc{ENC}", answer=ANSWER, keep=KEEP, avg=AVG)
Dtr, Dte = K.load("train"), K.load("test")
ret = dict(np.load(K.RUNS / "returns_test.npz"))
if VAL:                                                 # settings are chosen on learning episodes 85-99, not on the test bed
    cut_ep = np.unique(Dtr["ep"])[85]
    off = int(np.argmax(Dtr["ep"] >= cut_ep))
    ret = dict(np.load(K.RUNS / "returns_train.npz"))
    ret = {k: v[ret["t"] >= off] for k, v in ret.items()}
    ret["t"] = ret["t"] - off
    Dte = {k: v[off:] for k, v in Dtr.items()}
    Dtr = {k: v[:off] for k, v in Dtr.items()}
Ztr, _ = M.encode(Dtr, SEED, ENC)
Zte, _ = M.encode(Dte, SEED, ENC)
t = rng.integers(0, len(Ztr), 300000)
tau = M.two_means(np.linalg.norm(Ztr[t, rng.integers(0, 62, len(t))] - Ztr[t, rng.integers(0, 62, len(t))], axis=-1))
px_tr = M.step_distance(Dtr, M.world_tiles(Dtr), pixels=True)
px_te = M.step_distance(Dte, M.world_tiles(Dte), pixels=True)
boil = float(np.exp(M.two_means(np.log(px_tr[~np.isnan(px_tr)] + 0.1))) - 0.1)
calm_tr, calm_te = np.nan_to_num(px_tr, nan=1e9) < boil, np.nan_to_num(px_te, nan=1e9) < boil
res.update(tau=tau, boil_cut=boil)
Ptr, _ = M.run3(Dtr, Ztr, tau, calm_tr, see=~Dtr["sleep"], keep=KEEP, avg=AVG)      # declared (card 182): the agent knows when it is asleep
head, npairs = fit_head(Ptr, tau)
res["pairs"] = dict(all=int(len(Ptr["hc"])), with_calm_token=int(Ptr["hc"].sum()), used=npairs)
print(f"cut {tau:.3f}; calm cut {boil:.2f}; pairs {len(Ptr['hc'])}, of which the stored token is a calm one {int(Ptr['hc'].sum())}; head '{HEAD}' trained on {npairs}", flush=True)

if SAVE:                                                # card 184 reads the head and the two cuts
    torch.save(dict(head=head.state_dict(), kind=HEAD, tau=tau, boil=boil), M.RUNS / f"head{ENC}_s{SEED}.pt")
keep = ret["t"] < len(Dte["ep"])
ret = {k: v[keep] for k, v in ret.items()}
Pte, Q = M.run3(Dte, Zte, tau, calm_te, ret=ret, see=~Dte["sleep"], keep=KEEP, avg=AVG)
res["memory_cells_per_episode"] = float(Q.pop("cells_per_episode").mean())
order = np.argsort(Q["i"])
Q = {k: v[order] for k, v in Q.items()}
assert len(Q["i"]) == len(ret["t"]) and (Q["i"] == np.arange(len(ret["t"]))).all()
read = readout(Ztr, Dtr)
with torch.no_grad():
    x, zr, dtr = inputs(to_t(Q))
    logit, repl = head(x)
    p, repl, zr = torch.sigmoid(logit).cpu().numpy(), repl.cpu().numpy(), zr.cpu().numpy()
    Rp = to_t(Pte)
    if HEAD == "calm":
        Rp = {k: v[Rp["hc"]] for k, v in Rp.items()}
    xp, zrp, dtp = inputs(Rp)
    pp = torch.sigmoid(head(xp)[0]).cpu().numpy()
    znp = Pte["zn"][Pte["hc"]] if HEAD == "calm" else Pte["zn"]
    tok_same = ((zrp.cpu().numpy() - znp) ** 2).sum(-1) ** 0.5 < tau
    dtp = dtp.cpu().numpy()
src = np.where(Q["hc"], 1, np.where(Q["ha"], 2, 0))    # where the reported token came from: 1 calm, 2 any, 0 no entry
has = src > 0
mem_cls = np.where(Q["hc"], Q["calm_cls"], Q["any_cls"])
res["query_source"] = dict(calm=float((src == 1).mean()), any=float((src == 2).mean()), none=float((src == 0).mean()))
p = np.where(has, p, 0.0)
prior_tok = Ztr.reshape(-1, M.DIM)[rng.integers(0, Ztr.shape[0] * 62, 200000)]
common = int(np.bincount(read(prior_tok), minlength=20).argmax())
a_last = np.where(has, read(zr), common)
a_mem = np.where((p >= 0.5) & (ANSWER == "stored"), a_last, np.where(has, read(repl), common))
now, last, gap = ret["now"], ret["last"], ret["gap"]
b = K.bin_of(gap)
rtr = dict(np.load(K.RUNS / "returns_train.npz"))
T = np.zeros((len(K.BINS), 20, 20)); np.add.at(T, (K.bin_of(rtr["gap"]), rtr["last"], rtr["now"]), 1)
carried = np.where(T.sum(2) > 0, T.argmax(2), np.arange(20)[None])
arms = dict(nothing=np.full(len(now), common), last_seen=a_last, memory=a_mem, oracle=carried[b, last])
res["cells"] = {}
print(f"{'last seen':13s} {'gap':7s} {'n':>6s} {'nothing':>8s} {'naive':>6s} {'memory':>7s} {'oracle':>7s}  mean P(same)")
for name, names in [("static kinds", K.STATIC), ("mobs", K.MOBS)] + [(x_, [x_]) for x_ in K.STATIC + K.MOBS]:
    ids = [K.ID[x_] for x_ in names]
    for i in range(len(K.BINS)):
        m = np.isin(last, ids) & (b == i)
        if m.sum() < 5:
            continue
        acc = {k: float((v[m] == now[m]).mean()) for k, v in arms.items()}
        res["cells"][f"{name}|{K.BIN_NAMES[i]}"] = dict(n=int(m.sum()), p_same=float(p[m].mean()), has=float(has[m].mean()), **acc)
        if name in ("static kinds", "mobs") or ALL:
            print(f"{name:13s} {K.BIN_NAMES[i]:7s} {int(m.sum()):6d} {acc['nothing']:8.3f} {acc['last_seen']:6.3f} {acc['memory']:7.3f} {acc['oracle']:7.3f}  {p[m].mean():.3f}")

sm = np.isin(last, [K.ID[x_] for x_ in K.STATIC])
mb = np.isin(last, [K.ID[x_] for x_ in K.MOBS])
cs = np.r_[0, np.cumsum(Dte["light"] < 0.3)]
dark = (cs[ret["t"]] - cs[np.maximum(ret["t"] - gap, 0)]) > 0
# static kinds, 20 steps or more: by where the reported token came from and whether the interval was dark
res["static_by_source"] = {}
for nm, v in (("calm", 1), ("any", 2), ("none", 0)):
    for dn, dm in (("dark", dark), ("day", ~dark)):
        m = sm & (gap >= 20) & (src == v) & dm
        if m.any():
            res["static_by_source"][f"{nm}|{dn}"] = dict(n=int(m.sum()), naive=float((a_last[m] == now[m]).mean()), memory=float((a_mem[m] == now[m]).mean()),
                                                         overruled=float((p[m] < 0.5).mean()), stale=float((mem_cls[m] != now[m]).mean()))
print("static kinds, 20+ steps, by source of the reported token and darkness of the interval (overruled: P(same) < 0.5; stale: the token's class is gone):")
for k, v in res["static_by_source"].items():
    print("  ", k, {a: (round(c, 3) if isinstance(c, float) else c) for a, c in v.items()})
# creatures: what the memory held and what the head did
m = mb & (gap > 150)
res["mobs_over_150"] = dict(n=int(m.sum()), token_is_a_creature=float(np.isin(mem_cls[m], [K.ID[x_] for x_ in K.MOBS]).mean()),
                            overruled=float((p[m] < 0.5).mean()), naive=float((a_last[m] == now[m]).mean()), memory=float((a_mem[m] == now[m]).mean()))
print("creatures, over 150 steps:", {a: round(c, 3) for a, c in res["mobs_over_150"].items()})
if DIAG:
    w = sm & (gap >= 20) & has & (a_mem != now)
    stale = mem_cls[w] != now[w]
    any_right = Q["ha"][w] & (Q["any_cls"][w] == now[w]) & (Q["dta"][w] < np.where(Q["hc"][w], Q["dtc"][w], Q["dta"][w]))
    print(f"wrong {int(w.sum())}: stale {int(stale.sum())} (of which a later look of any clarity held the right class {int((stale & any_right).sum())}),"
          f" misread {int((~stale).sum())}, overruled {int((p[w] < 0.5).sum())}")
far = gap > 100
ps, pm = p[far & sm & has], p[far & mb & has]
res["p_same_over_100"] = dict(static=float(ps.mean()), mobs=float(pm.mean()) if len(pm) else None, n_mobs=int(len(pm)))
m20 = dtp >= 20
res["ece"] = dict(tokens_all=ece(pp, tok_same.astype(float)), tokens_20_plus=ece(pp[m20], tok_same[m20].astype(float)), n_20_plus=int(m20.sum()))
m = has & (gap >= 20)
true_same = (now == mem_cls).astype(float)
res["ece"]["bed_returns_20_plus"] = ece(p[m], true_same[m])
res["ece"]["bed_naive_20_plus"] = float(1 - true_same[m].mean())
print("calibration (ECE):", {k: round(v, 4) for k, v in res["ece"].items()})
res["nightfall"] = {}
for i in range(3, len(K.BINS)):
    a_, b_ = sm & (b == i) & dark, sm & (b == i) & ~dark
    res["nightfall"][K.BIN_NAMES[i]] = dict(dark_n=int(a_.sum()), day_n=int(b_.sum()),
                                            dark=float((a_mem[a_] == now[a_]).mean()) if a_.any() else None,
                                            day=float((a_mem[b_] == now[b_]).mean()) if b_.any() else None,
                                            dark_naive=float((a_last[a_] == now[a_]).mean()) if a_.any() else None)
print("static kinds after a dark interval against daylight only:", json.dumps({k: {a: (round(c, 3) if isinstance(c, float) else c) for a, c in v.items()} for k, v in res["nightfall"].items()}))
res["seconds"] = time.time() - t0
res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
print(f"{res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB, peak GPU {res['peak_gpu_gb']:.2f} GB")
json.dump(res, open(M.RUNS / f"belief2_{TAG}_{HEAD}_{ANSWER}{'_keep' if KEEP else ''}{'_avg' if AVG else ''}{ENC}_s{SEED}.json", "w"), indent=1)
