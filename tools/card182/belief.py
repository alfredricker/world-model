"""Card 182: an open-set token memory keyed by world cell, a persistence head learned from the memory's own
re-observations, and its score on card 181's test bed.

  bash tools/card181/run.sh 400 python tools/card182/belief.py --seed 0 [--episodes 10] [--trust agree|all|crisp] [--hist]
      -> runs/182/belief_<tag>_s<seed>.json

No label reaches the memory or the head. Labels are used by the scorer: a linear read-out of tokens fitted on day tiles
(card 181's), and the true class at each return.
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
SEED, NEP, TRUST = int(arg("--seed", 0)), int(arg("--episodes", 0)), arg("--trust", "agree")
TAG = arg("--tag", "main" if not NEP else "gate")
DIAG, ALL, ASLEEP = "--diag" in sys.argv, "--all" in sys.argv, "--asleep" in sys.argv   # read now: encode() clears the arguments
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.5)
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)


def first(D, n):
    if not n:
        return D
    keep = D["ep"] < np.unique(D["ep"])[n - 1] + 1
    return {k: v[keep] for k, v in D.items()}


class Head(nn.Module):
    """P(the token last trusted at a cell is still what is there | that token, steps since), and the token expected if not."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(M.DIM + 3, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.same, self.repl = nn.Linear(256, 1), nn.Linear(256, M.DIM)

    def forward(self, z, dt):
        l = torch.log1p(dt.float())[:, None]
        h = self.body(torch.cat([z, l / 6, torch.sin(l), torch.cos(l)], -1))
        return self.same(h)[:, 0], F.normalize(self.repl(h), dim=-1)


def fit_head(P, tau, steps=3000):
    zl, zn = torch.tensor(P["zl"], device=dev), torch.tensor(P["zn"], device=dev)
    dt = torch.tensor(P["dt"], device=dev)
    same = ((zl - zn).norm(dim=-1) < tau).float()       # the target comes from the tokens themselves
    head = Head().to(dev)
    opt = torch.optim.Adam(head.parameters(), 1e-3)
    # sample evenly over log(gap) so the few long gaps are learned as well as the many short ones
    lb = torch.clamp(torch.log2(dt.float()).long(), max=9)
    w = 1.0 / torch.bincount(lb, minlength=10).float()[lb]
    for i in range(steps):
        j = torch.multinomial(w, 4096, replacement=True)
        logit, repl = head(zl[j], dt[j])
        ch = same[j] == 0
        loss = F.binary_cross_entropy_with_logits(logit, same[j])
        if ch.any():
            loss = loss + (1 - (repl[ch] * zn[j][ch]).sum(-1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return head.eval(), float(same.mean())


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


res = dict(seed=SEED, episodes=NEP or "all", trust=TRUST)
VAL, CALM = "--val" in sys.argv, arg("--calm", "two")
Dtr, Dte = first(K.load("train"), NEP), first(K.load("test"), NEP)
ret = dict(np.load(K.RUNS / "returns_test.npz"))
if VAL:                                                 # settings are chosen on learning episodes 85-99, not on the test bed
    cut_ep = np.unique(Dtr["ep"])[85]
    off = int(np.argmax(Dtr["ep"] >= cut_ep))
    ret = dict(np.load(K.RUNS / "returns_train.npz"))
    ret = {k: v[ret["t"] >= off] for k, v in ret.items()}
    ret["t"] = ret["t"] - off
    Dte = {k: v[off:] for k, v in Dtr.items()}
    Dtr = {k: v[:off] for k, v in Dtr.items()}
    TAG = "val"
Ztr, _ = M.encode(Dtr, SEED)
Zte, _ = M.encode(Dte, SEED)

# the cut for "the same kind of token": the split between the two clusters of distance between two cells of one frame
t = rng.integers(0, len(Ztr), 300000)
tau = M.two_means(np.linalg.norm(Ztr[t, rng.integers(0, 62, len(t))] - Ztr[t, rng.integers(0, 62, len(t))], axis=-1))
res["tau"] = tau

# which looks are clear, with no labels: a look is calm when the cell's picture hardly changes from the step before
# (the cut between the two clusters of log change). The renderer's night noise makes a cell's picture boil.
px_tr = M.step_distance(Dtr, M.world_tiles(Dtr), pixels=True)
px_te = M.step_distance(Dte, M.world_tiles(Dte), pixels=True)
boil = float(np.exp(M.two_means(np.log(px_tr[~np.isnan(px_tr)] + 0.1))) - 0.1)
res["boil_cut"] = boil
calm_tr, calm_te = np.nan_to_num(px_tr, nan=1e9) < boil, np.nan_to_num(px_te, nan=1e9) < boil
# and the frame must be bright: the cut between the two clusters of a frame's mean pixel value (day against night)
br_tr = Dtr["obs"][:, :49, :63].reshape(len(Ztr), -1).mean(1)
br_te = Dte["obs"][:, :49, :63].reshape(len(Zte), -1).mean(1)
bright = M.two_means(br_tr)
res["bright_cut"] = bright
if CALM == "bright":                                    # tried on held-out episodes: the cut does not follow the light; not used
    calm_tr &= (br_tr >= bright)[:, None]; calm_te &= (br_te >= bright)[:, None]
res["bright_cut_light"] = [float(Dtr["light"][br_tr < bright].max()), float(Dtr["light"][br_tr >= bright].min())]
if CALM == "none":                                      # arm: one slot, every agreeing look written
    calm_tr[:], calm_te[:] = True, True
AWAKE = not ASLEEP                      # declared: the agent knows when it is asleep, as it knows its pose
see_tr = ~Dtr["sleep"] if AWAKE else np.ones(len(Ztr), bool)
see_te = ~Dte["sleep"] if AWAKE else np.ones(len(Zte), bool)
print(f"calm cut {boil:.2f} grey levels a step; looks calm {calm_tr.mean():.3f}", flush=True)
Ptr, _ = M.run2(Dtr, Ztr, tau, calm_tr, see=see_tr)
same_tok = np.linalg.norm(Ptr["zn"] - Ptr["zl"], axis=-1) < tau
same_true = Ptr["last_cls"] == Ptr["now_cls"]
res["same_target"] = dict(pairs=int(len(same_tok)), balanced=float((same_tok[same_true].mean() + (~same_tok[~same_true]).mean()) / 2),
                          same_when_same=float(same_tok[same_true].mean()), changed_when_changed=float((~same_tok[~same_true]).mean()))
print(f"cut {tau:.3f}; learning pairs {len(same_tok)}; 'same by tokens' against 'same class': balanced {res['same_target']['balanced']:.3f}"
      f" (same {res['same_target']['same_when_same']:.3f}, changed {res['same_target']['changed_when_changed']:.3f})", flush=True)
head, _ = fit_head(Ptr, tau)

# the test bed's returns (card 181), and the memory's state just before each
keep = ret["t"] < len(Dte["ep"])
ret = {k: v[keep] for k, v in ret.items()}
Pte, Q = M.run2(Dte, Zte, tau, calm_te, ret=ret, see=see_te)
res["memory_cells_per_episode"] = float(Q.pop("cells_per_episode").mean())
order = np.argsort(Q["i"])
Q = {k: v[order] for k, v in Q.items()}
assert len(Q["i"]) == len(ret["t"]) and (Q["i"] == np.arange(len(ret["t"]))).all()
read = readout(Ztr, Dtr)
with torch.no_grad():
    zl, dt = torch.tensor(Q["zl"], device=dev), torch.tensor(np.maximum(Q["dt"], 1), device=dev)
    logit, repl = head(zl, dt)
    p = torch.sigmoid(logit).cpu().numpy()
    repl = repl.cpu().numpy()
    # held-out pairs of the memory itself: is P(same) right about the tokens?
    lp, _ = head(torch.tensor(Pte["zl"], device=dev), torch.tensor(Pte["dt"], device=dev))
    pp = torch.sigmoid(lp).cpu().numpy()
has = Q["has"] > 0
res["query_source"] = dict(calm=float((Q["has"] == 1).mean()), any=float((Q["has"] == 2).mean()), none=float((Q["has"] == 0).mean()))
p = np.where(has, p, 0.0)
prior_tok = Ztr.reshape(-1, M.DIM)[rng.integers(0, Ztr.shape[0] * 62, 200000)]
common = int(np.bincount(read(prior_tok), minlength=20).argmax())      # what a cell with no memory is answered with
a_last = np.where(has, read(Q["zl"]), common)
a_mem = np.where(p >= 0.5, a_last, np.where(has, read(repl), common))
now, last, gap = ret["now"], ret["last"], ret["gap"]
b = K.bin_of(gap)

# the oracle of card 181 (truth classes, fitted on the learning episodes' returns)
rtr = dict(np.load(K.RUNS / "returns_train.npz"))
T = np.zeros((len(K.BINS), 20, 20)); np.add.at(T, (K.bin_of(rtr["gap"]), rtr["last"], rtr["now"]), 1)
carried = np.where(T.sum(2) > 0, T.argmax(2), np.arange(20)[None])
a_or = carried[b, last]
arms = dict(nothing=np.full(len(now), common), last_seen=a_last, memory=a_mem, oracle=a_or)
res["cells"] = {}
print(f"{'last seen':13s} {'gap':7s} {'n':>6s} {'nothing':>8s} {'naive':>6s} {'memory':>7s} {'oracle':>7s}  mean P(same)")
for name, names in [("static kinds", K.STATIC), ("mobs", K.MOBS)] + [(x, [x]) for x in K.STATIC + K.MOBS]:
    ids = [K.ID[x] for x in names]
    for i in range(len(K.BINS)):
        m = np.isin(last, ids) & (b == i)
        if m.sum() < 5:
            continue
        acc = {k: float((v[m] == now[m]).mean()) for k, v in arms.items()}
        res["cells"][f"{name}|{K.BIN_NAMES[i]}"] = dict(n=int(m.sum()), p_same=float(p[m].mean()), has=float(has[m].mean()), **acc)
        if name in ("static kinds", "mobs") or ALL:
            print(f"{name:13s} {K.BIN_NAMES[i]:7s} {int(m.sum()):6d} {acc['nothing']:8.3f} {acc['last_seen']:6.3f} {acc['memory']:7.3f} {acc['oracle']:7.3f}  {p[m].mean():.3f}")

sk = np.isin(last, [K.ID[x] for x in K.STATIC]) & (gap >= 20)
res["static_by_source"] = {nm: dict(n=int((sk & (Q["has"] == v)).sum()), memory=float((a_mem[sk & (Q["has"] == v)] == now[sk & (Q["has"] == v)]).mean()) if (sk & (Q["has"] == v)).any() else None)
                           for nm, v in (("calm", 1), ("any", 2), ("none", 0))}
print("static kinds, 20 steps or more, by where the answer came from:", json.dumps(res["static_by_source"]))
if DIAG:
    for src in (1, 2):
        w = sk & (Q["has"] == src) & (a_mem != now)
        stale = Q["mem_cls"][w] != now[w]
        print(f"source {src}: wrong {int(w.sum())}; memory's token was written on another class (stale) {int(stale.sum())};"
              f" same class but misread {int((~stale).sum())}; P(same) < 0.5 in {int((p[w] < 0.5).sum())}")
        pairs, cnt = np.unique(np.stack([Q["mem_cls"][w], now[w], a_mem[w]], 1), axis=0, return_counts=True)
        top = np.argsort(-cnt)[:8]
        print("   (class when written, class now, answer) x count:", [(K.NAMES[a], K.NAMES[b_], K.NAMES[c], int(n)) for (a, b_, c), n in zip(pairs[top], cnt[top])])
        lw = Dte["light"][ret["t"][w] - np.minimum(Q["dt"][w], ret["t"][w])]
        print("   light when the token was written: under 0.3:", int((lw < 0.3).sum()), "0.3-0.5:", int(((lw >= 0.3) & (lw < 0.5)).sum()), "0.5+:", int((lw >= 0.5).sum()))
# gate item 2: mean P(same) for static kinds against mobs, more than 100 steps unseen
far = gap > 100
ps, pm = p[far & np.isin(last, [K.ID[x] for x in K.STATIC]) & has], p[far & np.isin(last, [K.ID[x] for x in K.MOBS]) & has]
res["p_same_over_100"] = dict(static=float(ps.mean()), mobs=float(pm.mean()) if len(pm) else None, n_mobs=int(len(pm)))
print(f"mean P(same) over 100 steps unseen: static kinds {ps.mean():.3f}, mobs {pm.mean() if len(pm) else float('nan'):.3f} (n {len(pm)})")

# calibration: of the memory's own held-out pairs (tokens), and of the bed's returns (true class of the stored token)
tok_same = (np.linalg.norm(Pte["zn"] - Pte["zl"], axis=-1) < tau).astype(float)
m20 = Pte["dt"] >= 20
res["ece"] = dict(tokens_all=ece(pp, tok_same), tokens_20_plus=ece(pp[m20], tok_same[m20]), n_20_plus=int(m20.sum()),
                  naive_20_plus=float(1 - tok_same[m20].mean()))
m = has & (gap >= 20)
true_same = (now == Q["mem_cls"]).astype(float)    # is the class of the token the memory holds still there?
res["ece"]["bed_returns_20_plus"] = ece(p[m], true_same[m])
res["ece"]["bed_naive_20_plus"] = float(1 - true_same[m].mean())
print("calibration (ECE):", {k: round(v, 4) for k, v in res["ece"].items()})

# nightfall: static kinds, returns whose time unseen included dark steps against returns that stayed in daylight
light, ep_start = Dte["light"], {}
dark = np.zeros(len(now), bool)
cs = np.r_[0, np.cumsum(light < 0.3)]
dark = (cs[ret["t"]] - cs[np.maximum(ret["t"] - gap, 0)]) > 0
sm = np.isin(last, [K.ID[x] for x in K.STATIC])
res["nightfall"] = {}
for i in range(3, len(K.BINS)):
    a_, b_ = sm & (b == i) & dark, sm & (b == i) & ~dark
    res["nightfall"][K.BIN_NAMES[i]] = dict(dark_n=int(a_.sum()), day_n=int(b_.sum()),
                                            dark=float((a_mem[a_] == now[a_]).mean()) if a_.any() else None,
                                            day=float((a_mem[b_] == now[b_]).mean()) if b_.any() else None,
                                            dark_naive=float((a_last[a_] == now[a_]).mean()) if a_.any() else None)
print("static kinds after a dark interval against daylight only:", json.dumps(res["nightfall"]))
res["seconds"] = time.time() - t0
res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
print(f"{res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB, peak GPU {res['peak_gpu_gb']:.2f} GB")
json.dump(res, open(M.RUNS / f"belief_{TAG}_{TRUST}_{CALM}_s{SEED}.json", "w"), indent=1)
