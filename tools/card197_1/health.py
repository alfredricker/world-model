"""Card 197.1, data checks 1-3: health as body slot 0.

  1  the episode's end: which slot and token it needs (contrast, card 183's lift); the transitions of that slot toward and
     away from that token as world events with preconditions (rates that add, card 197's fit).
  2  a penalty on each token of the slot: of the visits recorded play made to token u, the share in which the episode ended
     before the slot was back at its least penalised token (visits the recording cut short are left out).
  3  the forward check on health at two ends: expected transitions over a stretch (rate x length, mean of the two ends).

Reads card 197's cached features (runs/197/cache) and event table (runs/197/events_z_s0.pt); writes runs/197.1/health_*.
  bash tools/card181/run.sh 300 python tools/card197_1/health.py [--tokens z|truth]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, TOK = int(arg("--seed", 0)), arg("--tokens", "z")
OUT = ROOT / "runs" / "197.1"
OUT.mkdir(exist_ok=True)
EV = torch.load(ROOT / "runs" / "197" / f"events_{TOK}_s{SEED}.pt", weights_only=False)
NP, RG, DRIFT = [int(v) for v in EV["np"]], EV["regime"], EV["drift"]
LEARN, TEST = ("train", "poke", "revisit", "neglect"), ("test", "neglect_test")
MIN_SUPPORT = 50


def feats(name):
    f = dict(np.load(ROOT / "runs" / "197" / "cache" / f"f_{name}_{TOK}_s{SEED}.npz"))
    n = int(f["n"])
    same = f["same"]
    last = np.flatnonzero(~same)                        # the last step of each episode
    first = np.r_[0, last[:-1] + 1]
    ep = np.zeros(n, int)
    ep[first[1:]] = 1
    ep = np.cumsum(ep)
    f["ep"], f["first"], f["last"] = ep, first, last
    f["died"] = (last - first + 1) < 600                # an episode that ends early ended in death (as card 197 read it)
    end = np.zeros(n, bool)
    end[last[f["died"]]] = True
    f["end"], f["n"] = end, n
    f["reg"] = RG["side"] * ((((f["G"] - RG["mu"]) / RG["sd"]) @ RG["v"]) - RG["cut"]) > 0
    return f


tr = [feats(n) for n in LEARN]
te = {n: feats(n) for n in TEST}
cat = lambda k, F=tr: np.concatenate([f[k] for f in F])
res = dict(card="197.1", seed=SEED, tokens=TOK)

# ---- 1a. the episode's end: the slot and token it needs, by contrast
idx, end = cat("idx").astype(int), cat("end")
rows = []
for s in range(18):
    for u in range(NP[s]):
        m = idx[:, s] == u
        if m.sum() < MIN_SUPPORT or end[m].sum() < 3:
            continue
        rows.append(dict(slot=s, token=u, n=int(m.sum()), ends=int(end[m].sum()), lift=float(end[m].mean() / end.mean())))          # card 183's lift: the rate at the token over the rate overall
rows.sort(key=lambda r: -r["lift"])
SLOT, ETOK = rows[0]["slot"], rows[0]["token"]
res["end"] = dict(ends=int(end.sum()), episodes=int(sum(len(f["last"]) for f in tr)), needs=dict(slot=SLOT, token=ETOK), top=rows[:5],
                  by_recording={n: int(f["end"].sum()) for n, f in zip(LEARN, tr)})
print("1a the episode's end:", res["end"], flush=True)


# ---- 2. the penalty of each token of that slot
def visits(f):
    """Each visit to a token of the slot: (token, first step, last step, episode's last step, the episode died)."""
    h, ep = f["idx"][:, SLOT].astype(int), f["ep"]
    cut = np.r_[True, (h[1:] != h[:-1]) | (ep[1:] != ep[:-1])]
    a = np.flatnonzero(cut)
    b = np.r_[a[1:] - 1, len(h) - 1]
    return h, a, b, f["last"][ep[a]], f["died"][ep[a]]


def outcomes(f, best):
    """For each visit: 1 the episode ended before the slot was next at `best` after the visit, 0 it came back first,
    -1 the recording stopped before either."""
    h, a, b, el, died = visits(f)
    nxt = np.full(len(h) + 1, len(h) + 1)               # the next step at or after t that shows `best`
    for t in range(len(h) - 1, -1, -1):
        nxt[t] = t if h[t] == best else nxt[t + 1]
    back = nxt[np.minimum(b + 1, len(h))] <= el
    return h[a], np.where(back, 0, np.where(died, 1, -1))


def later_end(f):
    h, a, b, el, died = visits(f)
    return h[a], died.astype(int)


tk, dv = (np.concatenate(x) for x in zip(*[later_end(f) for f in tr]))
raw = {u: float(dv[tk == u].mean()) for u in range(NP[SLOT]) if (tk == u).sum() >= MIN_SUPPORT}
BEST = min(raw, key=raw.get)                            # a first guess: the token the end follows least often
hl, true_h = cat("idx")[:, SLOT].astype(int), cat("inv")[:, 0].astype(float)
BEST_PATH = [int(BEST)]
for _ in range(6):                                      # the card's definition names the least penalised token by the penalty
    tk, oc = (np.concatenate(x) for x in zip(*[outcomes(f, BEST) for f in tr]))     # itself: iterate to a fixed point
    PEN = np.full(NP[SLOT], np.nan)
    for u in range(NP[SLOT]):
        m = (tk == u) & (oc >= 0)
        if m.sum():
            PEN[u] = oc[m].mean()
    nb = int(np.nanargmin(PEN))
    if nb == BEST:
        break
    BEST = nb
    BEST_PATH.append(nb)
tab = []
for u in range(NP[SLOT]):
    m = (tk == u) & (oc >= 0)
    tab.append(dict(token=u, steps=int((hl == u).sum()), visits=int((tk == u).sum()), judged=int(m.sum()), ended=int(oc[m].sum()) if m.sum() else 0,
                    penalty=None if np.isnan(PEN[u]) else round(float(PEN[u]), 3), true_health=round(float(true_h[hl == u].mean()), 2) if (hl == u).any() else None))
tab.sort(key=lambda r: r["true_health"] if r["true_health"] is not None else 99)
ok_tok = [r for r in tab if r["penalty"] is not None]
pen_in_order = [r["penalty"] for r in ok_tok]
rk = lambda x: np.argsort(np.argsort(x))
spear = float(np.corrcoef(rk(pen_in_order), rk([r["true_health"] for r in ok_tok]))[0, 1])
cal = {}
for nm, f in te.items():
    t2, o2 = outcomes(f, BEST)
    cal[nm] = [dict(token=u, judged=int(((t2 == u) & (o2 >= 0)).sum()), observed=round(float(o2[(t2 == u) & (o2 >= 0)].mean()), 3) if ((t2 == u) & (o2 >= 0)).any() else None,
                    penalty=None if np.isnan(PEN[u]) else round(float(PEN[u]), 3)) for u in range(NP[SLOT])]
gaps = [abs(r["observed"] - r["penalty"]) for r in cal["neglect_test"] if r["observed"] is not None and r["penalty"] is not None and r["judged"] >= 20]
res["penalty"] = dict(best=int(BEST), best_path=BEST_PATH, table=tab, min_visits=int(min(r["visits"] for r in tab)), spread=round(float(np.nanmax(PEN) - np.nanmin(PEN)), 3),
                      monotone=bool(all(x >= y - 1e-9 for x, y in zip(pen_in_order, pen_in_order[1:]))), spearman_with_true_health=round(spear, 3),
                      held_out=cal, worst_gap_neglect_test=round(max(gaps), 3) if gaps else None, tokens_judged_neglect_test=len(gaps))
print("2 penalty (ordered by true health):", json.dumps(res["penalty"]["table"]), flush=True)
print("2 best", BEST, "spread", res["penalty"]["spread"], "monotone", res["penalty"]["monotone"], "spearman", spear, "worst gap", res["penalty"]["worst_gap_neglect_test"], flush=True)
print("2 held out:", json.dumps(cal), flush=True)

# ---- 1b. the slot's transitions as world events: toward the end's token (a more penalised token, or the end) and away
PENF = np.where(np.isnan(PEN), np.nanmax(PEN), PEN)
nbrs = {u: set() for u in range(NP[SLOT])}             # the slot's learned transitions (card 197's drift table, either way)
for wh in ("outside", "inside"):
    for (u_, w_) in DRIFT[wh][SLOT]:
        nbrs[u_].add(w_)
        nbrs[w_].add(u_)
dist, q = {ETOK: 0}, [ETOK]
while q:
    c = q.pop(0)
    for n_ in sorted(nbrs[c]):
        if n_ not in dist:
            dist[n_] = dist[c] + 1
            q.append(n_)
RANK = np.array([dist.get(u, max(dist.values()) + 1) for u in range(NP[SLOT])])   # 0 = the token the end needs ... top = the farthest
res["order"] = dict(distance_from_end_token={int(u): int(d) for u, d in dist.items()}, by_penalty=[int(u) for u in np.argsort(-PENF, kind="stable")])
print("1b order (token: transitions from the end's token):", res["order"], flush=True)
NAMES = [("body", s, u) for s in range(1, 18) for u in range(NP[s])] + [("near", d, None) for d in (1, 2, 3, 4)] + [("regime", 0, None)]


def design(f, idx=None, near=None):
    idx = f["idx"] if idx is None else idx
    X = np.zeros((len(idx), len(NAMES)), np.float32)
    col = 0
    for s in range(1, 18):
        X[np.arange(len(idx)), col + idx[:, s]] = 1
        col += NP[s]
    X[:, col:col + 4] = f["near_m"] if near is None else near
    X[:, col + 4] = f["reg"] if near is None else f["reg"][:len(idx)]
    return X


def moves(f):
    r = RANK[f["idx"][:, SLOT].astype(int)]
    d = np.r_[r[1:] - r[:-1], 0] * f["same"]
    return (d < 0) | f["end"], d > 0, np.where(f["end"], r + 1, np.maximum(-d, 0))    # down, up, ranks lost (the end: all of them and one more)


X = np.concatenate([design(f) for f in tr])
dn, up, lost = (np.concatenate(x) for x in zip(*[moves(f) for f in tr]))
out_m = ~cat("inside") & (cat("same") | cat("end"))
ref, col = [], 0
for s_ in range(1, 18):
    ref.append(col + int(np.argmax(X[out_m][:, col:col + NP[s_]].sum(0))))
    col += NP[s_]
fitc = np.ones(len(NAMES), bool)
fitc[ref] = False
sp_ = torch.nn.functional.softplus


def fit(Xk, y):
    """lam = base + sum_i w_i x_i, w_i >= 0 (card 197's joint fit; a slot's most common token is its reference)."""
    Xc, yb = torch.tensor(Xk[:, fitc]), torch.tensor(y.astype(np.float32))
    th = torch.full((Xc.shape[1],), -6.0, requires_grad=True)
    b0 = torch.tensor([-5.0], requires_grad=True)
    opt = torch.optim.LBFGS([th, b0], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        lam = (Xc @ sp_(th) + sp_(b0)).clamp(min=1e-8)
        loss = (lam - yb * torch.log(lam)).mean()
        loss.backward()
        return loss
    for _ in range(3):
        opt.step(closure)
    w = np.zeros(len(NAMES), np.float32)
    w[fitc] = sp_(th).detach().numpy()
    b = float(sp_(b0).detach())
    lam = Xk @ w + b
    share = (Xk[y] * w[None] / lam[y, None]).sum(0)
    return w, b, share


W_DN, B_DN, SH_DN = fit(X[out_m], dn[out_m])
not_best = out_m & (hl != BEST)
W_UP, B_UP, SH_UP = fit(X[not_best], up[not_best])
SEV = float(lost[out_m & dn].mean())                    # ranks lost when the slot steps toward the end's token
inv = cat("inv").astype(int)
empty = {}
for s_, nm in ((1, "food"), (2, "drink"), (3, "energy")):
    u = int(np.argmax([((idx[:, s_] == u_) & (inv[:, s_] == 0)).sum() / max((idx[:, s_] == u_).sum(), 1) for u_ in range(NP[s_])]))
    i = NAMES.index(("body", s_, u))
    empty[nm] = dict(token=u, rate=round(float(W_DN[i]), 4), attributed=round(float(SH_DN[i]), 1), reference=bool(not fitc[i]))
i1 = NAMES.index(("near", 1, None))
v0 = cat("vital0")
up_free, up_empty = float(up[not_best & ~v0].mean()), float(up[not_best & v0].mean())
ins = cat("inside") & cat("same") & (hl != BEST)
res["transitions"] = dict(down=dict(n=int(dn[out_m].sum()), base=round(B_DN, 5), ranks_lost=round(SEV, 2), empty=empty,
                                    adjacent=dict(rate=round(float(W_DN[i1]), 4), attributed=round(float(SH_DN[i1]), 1)),
                                    near=[round(float(W_DN[NAMES.index(("near", d, None))]), 4) for d in (1, 2, 3, 4)], regime=round(float(W_DN[-1]), 4)),
                          up=dict(n=int(up[not_best].sum()), base=round(B_UP, 5), rate_no_vital_empty=round(up_free, 4), rate_a_vital_empty=round(up_empty, 4),
                                  ratio=round(up_free / max(up_empty, 1e-9), 1), inside_a_stretch=round(float(up[ins].mean()), 4) if ins.any() else None))
print("1b transitions:", json.dumps(res["transitions"]), flush=True)


# ---- 3. the forward check on health: the token at the end of a stretch from its start, at two ends, no step loop
def drift_end(i0, s, L):
    R = DRIFT["outside"][s]
    cur, left = int(i0), float(L)
    while True:
        o = {w_: r for (u_, w_), r in R.items() if u_ == cur}
        if not o or 1.0 / sum(o.values()) > left:
            return cur
        left -= 1.0 / sum(o.values())
        cur = max(o, key=o.get)


TOP = int(RANK.max())
chk = {}
for nm, f in te.items():
    r, ins_, iv, n = RANK[f["idx"][:, SLOT].astype(int)], f["inside"], f["inv"].astype(int), f["n"]
    Xf = design(f)
    for L in (20, 50, 100):
        t0 = np.array([t for t in range(0, n - L, 25) if f["ep"][t] == f["ep"][t + L] and not ins_[t:t + L + 1].any()])
        if not len(t0):
            continue
        quiet = np.array([not (np.diff(iv[t:t + L + 1, 1:4], axis=0) > 0).any() for t in t0])      # nothing restored: a "stay"
        i_end = f["idx"][t0].astype(int).copy()
        for k, t in enumerate(t0):
            for s in range(1, 18):
                i_end[k, s] = drift_end(i_end[k, s], s, L)
        Xe_pred = design(f, i_end, np.zeros((len(t0), 4), np.float32))
        Xe_pred[:, -1] = f["reg"][t0]
        Xe_true = Xf[t0 + L]
        for tag, Xe in (("drift", Xe_pred), ("true_ends", Xe_true)):
            ld = ((Xf[t0] + Xe) / 2) @ W_DN + B_DN
            lu = ((Xf[t0] + Xe) / 2) @ W_UP + B_UP
            pred = np.clip(np.rint(r[t0] + L * (lu - SEV * ld)), 0, TOP)
            for sel, m in (("stay", quiet), ("all", np.ones(len(t0), bool))):
                if tag == "true_ends" and sel == "stay" or tag == "drift" and sel == "all":
                    continue
                chk[f"{nm}_L{L}_{sel}_{tag}"] = dict(n=int(m.sum()), within_one=round(float((np.abs(pred - r[t0 + L]) <= 1)[m].mean()), 3) if m.any() else None,
                                                      stays=round(float((np.abs(r[t0] - r[t0 + L]) <= 1)[m].mean()), 3) if m.any() else None,
                                                      mean_abs_err=round(float(np.abs(pred - r[t0 + L])[m].mean()), 2) if m.any() else None,
                                                      stays_abs_err=round(float(np.abs(r[t0] - r[t0 + L])[m].mean()), 2) if m.any() else None)
res["forward"] = chk
for k, v in chk.items():
    print("3", k, v, flush=True)
tot = [(v["n"], v["within_one"], v["stays"]) for k, v in chk.items() if k.endswith("stay_drift") and v["n"]]
N = sum(t[0] for t in tot)
res["forward_stay"] = dict(n=N, within_one=round(sum(t[0] * t[1] for t in tot) / max(N, 1), 3), stays=round(sum(t[0] * t[2] for t in tot) / max(N, 1), 3))
print("3 stay stretches, pooled:", res["forward_stay"], flush=True)

torch.save(dict(slot=SLOT, end_token=ETOK, best=int(BEST), penalty=PEN, rank=RANK, w_down=W_DN, b_down=B_DN, w_up=W_UP, b_up=B_UP, ranks_lost=SEV, names=NAMES),
           OUT / f"health_{TOK}_s{SEED}.pt")
json.dump(res, open(OUT / f"health_{TOK}_s{SEED}.json", "w"), indent=1, default=str)
