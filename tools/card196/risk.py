"""Card 196: one model of the spoiler "pain", and the world's own changes of the body tokens.

Pain is the declared signal (health falls at the next step; an episode that ends early ended in death). One logistic
model gives the chance of pain at the next step from everything the agent has about its state, with no split into
"body" and "near" pain:
  - which known token (card 183's prototypes) each body slot shows, slot 0 left out (its fall is the pain signal);
  - for Chebyshev distance d = 1..4 from the agent, whether a token the spoiler query flags (card 183) lies at d in view;
  - whether the agent is inside a stretch an action set off (card 196's segments; no "asleep" flag).
World events: for each body slot and token, how often per step it changes by itself to another token, on steps of
recorded play whose action changes no body slot by any learned statement and that lie outside a stretch (and, apart,
inside one).

  bash tools/card181/run.sh 500 python tools/card196/risk.py --seed 0   -> runs/196/risk_s<seed>.pt, .json (data checks 2-3)
"""
import json
import sys

import numpy as np
import torch

SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
import mem as M                                         # noqa: E402  (encode() resets sys.argv: flags are read above)
from mem import K                                       # noqa: E402
import agent as A                                       # noqa: E402
import seg                                              # noqa: E402

stm = torch.load(K.ROOT / "runs" / "196" / f"statements_z_s{SEED}.pt", weights_only=False)
sp, protos = stm["spoiler"], stm["protos"]
NP = [len(p) for p in protos]
OFF = np.r_[0, np.cumsum(NP)]
NB = OFF[-1]
CH = np.maximum(np.abs(A.RC[:, 0] - 3), np.abs(A.RC[:, 1] - 4))          # Chebyshev distance of each view cell from the agent
CUT = json.load(open(K.ROOT / "runs" / "196" / "datacheck1.json"))["cut"]
RHEAD = A.load_rhead(K.ROOT / "runs" / "185" / f"rhead_s{SEED}.pt")
BODY_ACTS = sorted({S["action"] for S in stm["statements"] if S["body"]})


def feats(name):
    cf = K.ROOT / "runs" / "196" / "cache" / f"feats_{name}_s{SEED}.npz"
    if cf.exists():
        f = dict(np.load(cf))
        if "dmin_m" not in f:                           # older cache: no moving-only distances, rebuild
            f = None
        if f is not None and "lost" not in f:                             # older cache: health lost from the counts
            h = f["inv"][:, 0]
            f["lost"] = np.where(f["pain"], np.maximum(np.r_[h[:-1] - h[1:], 0], 0), 0).astype(np.float32)
            dead = f["pain"] & ~f["same"]
            f["lost"][dead] = np.maximum(h[dead], 1)
        if f is not None:
            return f
    f = feats_(name)
    cf.parent.mkdir(exist_ok=True)
    np.savez(cf, **f)
    return f


def feats_(name):
    D = K.load(name)
    G = np.concatenate([seg.frame_token(D["obs"][i:i + 20000]) for i in range(0, len(D["ep"]), 20000)])
    _, _, inside = seg.ends(seg.step_change(G, D["ep"], D["pos"]) > CUT, D["ep"], D["pos"])
    Zw, Zb = M.encode(D, SEED, "_b")
    flag = Zw @ sp["w"] + sp["b"] >= 0                  # (n, 62)
    near = np.stack([(flag & (CH == d)[None]).any(1) for d in (1, 2, 3, 4)], 1)
    dmin = np.where(flag.any(1), np.where(flag, CH[None], 9).min(1), 9)
    fx, fy = D["pos"][:, 0][:, None] - 4 + A.RC[None, :, 1], D["pos"][:, 1][:, None] - 3 + A.RC[None, :, 0]
    near_xy = np.stack([np.where(flag, CH[None], 9).argmin(1)], 1)[:, 0]
    tok_xy = np.stack([fx[np.arange(len(fx)), near_xy], fy[np.arange(len(fy)), near_xy]], 1)
    # flagged tokens the region head (card 185) does not expect to stay on their cell 50 steps on: the same rule that
    # makes a sighting in the agent's memory. Only these enter the chase record (a static false alarm does not chase).
    zf = Zw.reshape(-1, Zw.shape[-1])
    mv = np.concatenate([RHEAD(zf[i:i + 400000], np.full(len(zf[i:i + 400000]), 50))[:, 0] < 0.5 for i in range(0, len(zf), 400000)]).reshape(flag.shape)
    flag_m = flag & mv
    dmin_m = np.where(flag_m.any(1), np.where(flag_m, CH[None], 9).min(1), 9)
    j = np.where(flag_m, CH[None], 9).argmin(1)
    tok_xy_m = np.stack([fx[np.arange(len(fx)), j], fy[np.arange(len(fy)), j]], 1)
    del Zw, zf
    idx = np.stack([np.linalg.norm(Zb[:, s, None] - protos[s][None], axis=-1).argmin(1) for s in range(18)], 1)
    inv, ep, n = D["inv"].astype(int), D["ep"], len(D["ep"])
    same = np.r_[ep[1:] == ep[:-1], False]
    pain = (np.r_[inv[:-1, 0] - inv[1:, 0], 0] > 0) & same
    start = np.r_[0, np.flatnonzero(~same[:-1]) + 1]
    end = np.r_[np.flatnonzero(~same[:-1]), n - 1]
    pain[end[(end - start + 1) < 600]] = True           # an episode that ends early ended in death
    lost = np.where(pain, np.maximum(np.r_[inv[:-1, 0] - inv[1:, 0], 0], 0), 0).astype(np.float32)
    dead = end[(end - start + 1) < 600]
    lost[dead] = np.maximum(inv[dead, 0], 1)              # dying loses what health was left
    obj = D["obj"]                                      # truth, for scoring only: a creature within 2 cells
    mob = np.isin(obj[:, 1:6, 2:7], (3, 4, 5)).any((1, 2))
    vital0 = (inv[:, 1:4] == 0).any(1)
    return dict(lost=lost, dmin=dmin, tok_xy=tok_xy, dmin_m=dmin_m, tok_xy_m=tok_xy_m, pos=D["pos"].astype(int), idx=idx, near=near, inside=inside, pain=pain, same=same, mob=mob, vital0=vital0, act=D["act"].astype(int), inv=inv[:, :4], n=n,
                sleep=D["sleep"].astype(bool))


def design(f):
    X = np.zeros((f["n"], NB + 5), np.float32)
    for s in range(1, 18):
        X[np.arange(f["n"]), OFF[s] + f["idx"][:, s]] = 1
    X[:, NB:NB + 4] = f["near"]
    X[:, NB + 4] = f["inside"]
    return X


def auroc(score, y):
    o = np.argsort(score, kind="stable")
    r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1)
    for v in np.unique(score[y]):
        m = score == v
        r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


tr = [feats(n) for n in ("train", "poke", "revisit", "neglect")]
te = {n: feats(n) for n in ("test", "neglect_test")}
X = torch.tensor(np.concatenate([design(f) for f in tr]))
y = torch.tensor(np.concatenate([f["lost"] for f in tr]).astype(np.float32))
# health lost per step: independent causes add, rate = base + one rate per body token + one per flagged-token distance, all
# >= 0 (CHARTER: independence). Fitted as a Poisson rate. Being inside a stretch is not a cause and discounts none: recorded
# play slept only where it was safe, so a factor for it would learn that sleep protects (the user's review, 2026-11-30).
keep = X[:, -1] == 0                                    # fitted on steps outside a stretch: what the recorder chose to sleep through is not evidence
Xc, y = X[keep][:, :-1], y[keep]
th = torch.full((Xc.shape[1],), -6.0, requires_grad=True); b0 = torch.tensor([-5.0], requires_grad=True)
opt = torch.optim.LBFGS([th, b0], max_iter=500, line_search_fn="strong_wolfe")
sp_ = torch.nn.functional.softplus


def closure():
    opt.zero_grad()
    lam = (Xc @ sp_(th) + sp_(b0)).clamp(min=1e-8)
    loss = (lam - y * torch.log(lam)).mean()
    loss.backward()
    return loss
for _ in range(3):
    opt.step(closure)
wn = np.r_[sp_(th).detach().numpy().copy(), 0.0]        # placeholder, replaced below by rate x severity
bn = float(sp_(b0).detach())


def rate_np(Xn):
    return Xn[:, :-1] @ wn[:-1] + bn
used = X[:, :NB].sum(0).numpy()
res = dict(seed=SEED, form="health lost per step, additive rates", steps_fit=int(len(X)), pain_fit=int(y.sum()), rate_near=wn[NB:NB + 4].round(4).tolist(), inside_exponent=round(float(wn[NB + 4]), 3), base_rate=round(bn, 5), auroc={})
for nm, f in te.items():                                # data check 2: one score, both kinds of pain
    h = rate_np(design(f))
    r = {}
    for where, sel in (("all steps", np.ones(f["n"], bool)), ("outside a stretch", ~f["inside"].astype(bool))):
      neg = ~f["pain"] & f["same"] & sel
      for kind, pos in (("creature", f["pain"] & f["mob"]), ("empty_vital", f["pain"] & ~f["mob"] & f["vital0"]), ("all", f["pain"])):
        pos = pos & sel
        m = pos | neg
        r[f"{kind}, {where}"] = dict(n=int(pos.sum()), auroc=auroc(np.round(h[m], 6), pos[m]))
    res["auroc"][nm] = r
    print(nm, r, flush=True)

# data check 2b (diagnostic): the same additive form fitted to whether pain fired (0/1) instead of health lost
yb = torch.tensor(np.concatenate([f["pain"] for f in tr]).astype(np.float32))[keep]
thb = torch.full((Xc.shape[1],), -6.0, requires_grad=True); bb = torch.tensor([-5.0], requires_grad=True)
optb = torch.optim.LBFGS([thb, bb], max_iter=500, line_search_fn="strong_wolfe")


def closure_b():
    optb.zero_grad()
    lam = (Xc @ sp_(thb) + sp_(bb)).clamp(min=1e-8)
    loss = (lam - yb * torch.log(lam)).mean()
    loss.backward()
    return loss
for _ in range(3):
    optb.step(closure_b)
wb, bbn = sp_(thb).detach().numpy(), float(sp_(bb).detach())
# the user's second review: chance of pain (fitted on 0/1, so 2-point hits and deaths do not drown 1-point empty vitals)
# times each cause's mean health lost when it fires. A pain step's health lost is shared among the causes present in
# proportion to their rates (the additive form's own attribution); severity = shared health lost / shared pain count.
lam_b = Xc.numpy() @ wb + bbn
pm = yb.numpy() > 0
resp = Xc.numpy()[pm] * wb[None] / lam_b[pm, None]
yl = y.numpy()[pm]
sev = (resp * yl[:, None]).sum(0) / np.maximum(resp.sum(0), 1e-9)
sev = np.where(resp.sum(0) >= 3, sev, float(yl.mean()))           # a cause seen in under 3 pain steps: the mean
sev0 = float(((bbn / lam_b[pm]) * yl).sum() / max((bbn / lam_b[pm]).sum(), 1e-9))
wn = np.r_[wb * sev, 0.0]                                # expected health lost per step, per cause
bn = bbn * sev0
res["severity"] = dict(near=sev[NB:NB + 4].round(2).tolist(), base=round(sev0, 2),
                       body_mean=round(float(sev[:NB][used[:NB] >= 50].mean()), 2))
res["severity"]["by_count"] = {}
for s_ in (1, 2, 3):
    cnt = np.concatenate([f["inv"][:, s_] for f in tr]); tk = np.concatenate([f["idx"][:, s_] for f in tr])
    res["severity"]["by_count"][s_] = {int(np.bincount(cnt[tk == u]).argmax()): (round(float(sev[OFF[s_] + u]), 2), round(float(resp[:, OFF[s_] + u].sum()), 1))
                                       for u in range(NP[s_]) if used[OFF[s_] + u] >= 50}
print("severity of body tokens (count: severity, pain share):", res["severity"]["by_count"], flush=True)
print("health lost on pain steps:", {int(v): int((yl == v).sum()) for v in np.unique(yl)}, flush=True)
print("severity per cause: near", res["severity"]["near"], "base", res["severity"]["base"], "body mean", res["severity"]["body_mean"], flush=True)
res["auroc_binary_target"] = {}
for nm, f in te.items():
    Xd = design(f)[:, :-1]
    sel = ~f["inside"].astype(bool)
    neg = ~f["pain"] & f["same"] & sel
    for lab, h in (("chance of pain", Xd @ wb + bbn), ("chance x severity (the agent's)", Xd @ wn[:-1] + bn)):
        r = {}
        for kind, pos in (("creature", f["pain"] & f["mob"]), ("empty_vital", f["pain"] & ~f["mob"] & f["vital0"])):
            pos = pos & sel
            m = pos | neg
            r[kind] = dict(n=int(pos.sum()), auroc=auroc(np.round(h[m], 6), pos[m]))
        res["auroc_binary_target"][f"{nm}, {lab}"] = r
        print(f"{lab}, outside a stretch:", nm, r, flush=True)

res["rate_near"] = wn[NB:NB + 4].round(4).tolist(); res["base_rate"] = round(bn, 5)
res["form"] = "chance of pain (0/1 fit) x mean health lost per cause"

# the world's own changes of each body slot's token, per step (no action that a learned statement says changes a body slot)
allf = tr
idx = np.concatenate([f["idx"] for f in allf]); act = np.concatenate([f["act"] for f in allf])
ins = np.concatenate([f["inside"] for f in allf]); same = np.concatenate([f["same"] for f in allf])
quiet = same & ~np.isin(act, BODY_ACTS)
drift = {}
for where, m0 in (("outside", quiet & ~ins & ~np.r_[ins[1:], False]), ("inside", same & ins & np.r_[ins[1:], False])):
    rates = []
    for s in range(18):
        a, nx = idx[:-1, s], idx[1:, s]
        m = m0[:-1]
        R = {}
        for u in range(NP[s]):
            mu = m & (a == u)
            if mu.sum() < 200:
                continue
            to = np.bincount(nx[mu], minlength=NP[s]).astype(float)
            to[u] = 0
            for v in np.flatnonzero(to >= 10):
                R[(u, int(v))] = float(to[v] / mu.sum())
        rates.append(R)
    drift[where] = rates
res["drift_outside"] = {str(s): {f"{u}->{v}": round(r, 4) for (u, v), r in R.items()} for s, R in enumerate(drift["outside"]) if R}

# the world's own change of the nearest flagged token's distance (Chebyshev, states 1, 2, 3, 4 and "none within 4"), and
# what the agent's own step does to it: it stays; it steps to a cell farther from where the token was; it steps closer
def dstate(d):
    return np.minimum(np.where(d >= 9, 5, d), 5) - 1                     # 0..3 for 1..4, 4 for none
chase = {}
for kind in ("stay", "away", "toward"):
    C = np.zeros((5, 5))
    for f in allf:
        ok = f["same"][:-1] & ~f["inside"][:-1] & ~f["inside"][1:]
        mv = (f["pos"][1:] != f["pos"][:-1]).any(1)
        dm, tx = f["dmin_m"], f["tok_xy_m"]             # moving flagged tokens only
        none = dm[:-1] >= 9                              # nothing flagged near: where the agent steps does not matter
        d0 = np.abs(tx[:-1] - f["pos"][:-1]).max(1)
        d1 = np.abs(tx[:-1] - f["pos"][1:]).max(1)       # the agent's new cell against where the token was
        m = ok & (none | (~mv if kind == "stay" else mv & ((d1 > d0) if kind == "away" else (d1 < d0))))
        np.add.at(C, (dstate(dm[:-1][m]), dstate(dm[1:][m])), 1)
    chase[kind] = dict(counts=C.tolist(), P=(C / np.maximum(C.sum(1, keepdims=True), 1)).round(4).tolist())
res["chase"] = chase
print("chase P (stay):", chase["stay"]["P"], flush=True)

# how long a try of a delayed statement lasts, by the token its most-changed slot shows at the start (data, no flag)
dur = {}
for S in stm["statements"]:
    if not S.get("delayed"):
        continue
    k = max(S["body"], key=lambda x: len(x[1]))[0]
    L = {}
    for f in allf:
        G_ins = f["inside"]
        t0 = np.flatnonzero((f["act"] == S["action"]) & ~G_ins & np.r_[G_ins[1:], False] & f["same"])
        for t in t0:
            u = t + 1
            while u < f["n"] and G_ins[u] and f["same"][u - 1]:
                u += 1
            L.setdefault(int(f["idx"][t, k]), []).append(u - t)
    dur[S["action"]] = dict(slot=int(k), by_token={u: float(np.mean(v)) for u, v in L.items()}, mean=float(np.mean(sum(L.values(), []))))
res["delayed_duration"] = {str(a): v for a, v in dur.items()}

# data check 3: the learned sleep statement applied to held-out sleeps that start with drink at 2 or less
mean_rate = {k: float((used[OFF[k]:OFF[k + 1]] / used[OFF[k]:OFF[k + 1]].sum() * wn[OFF[k]:OFF[k + 1]]).sum()) for k in range(1, 18)}
haz_tok = lambda s, u: float(1 - np.exp(-(bn + wn[OFF[s] + u] + sum(v for k, v in mean_rate.items() if k != s))))
base = float(1 - np.exp(-(bn + sum(mean_rate.values()))))
res["hazard_by_token"] = {s: {int(np.bincount(np.concatenate([f["inv"][:, s] for f in tr])[np.concatenate([f["idx"][:, s] for f in tr]) == u]).argmax()): round(haz_tok(s, u), 4)
                              for u in range(NP[s]) if used[OFF[s] + u] >= 50} for s in (1, 2, 3)}
res["hazard_base"] = base
SL = next((S for S in stm["statements"] if S.get("delayed")), None)
if SL is not None:
    rows = []
    for nm, f in te.items():
        sl = f["sleep"]
        starts = np.flatnonzero(~sl & np.r_[sl[1:], False] & f["same"])
        for t in starts:
            u = t + 1
            while u < f["n"] and sl[u] and f["same"][u - 1]:
                u += 1
            if u >= f["n"] or not f["same"][u - 1] or f["inv"][t, 2] > 2:
                continue
            before = f["idx"][t, 2]
            pairs = [(np.linalg.norm(protos[2][before] - bef, axis=1), aft) for k, bef, aft in SL["body"] if k == 2]
            pred, how = None, None
            if pairs:
                d, aft = pairs[0]
                if d.min() < 0.02:
                    pred, how = int(np.linalg.norm(protos[2] - aft[int(d.argmin())], axis=1).argmin()), "statement"
            if pred is None:                            # the world's own change inside a stretch, for as long as the stretch lasts
                dd = dur.get(SL["action"])
                L = dd["by_token"].get(int(f["idx"][t, dd["slot"]]), dd["mean"]) if dd else 30.0
                cur, left = int(before), float(L)
                R2 = drift["inside"][2]
                while True:
                    out = {v: r for (u_, v), r in R2.items() if u_ == cur}
                    if not out:
                        break
                    step = 1.0 / sum(out.values())
                    if step > left:
                        break
                    left -= step
                    cur = max(out, key=out.get)
                pred, how = cur, "world inside"
            rows.append(dict(how=how, drink_before=int(f["inv"][t, 2]), drink_after=int(f["inv"][u, 2]), pred_token=pred, true_token=int(f["idx"][u, 2]),
                             hazard_after_pred=haz_tok(2, pred) if pred is not None else None))
    zero_tok = [u for u in range(NP[2]) if used[OFF[2] + u] >= 50 and res["hazard_by_token"][2].get(0) == round(haz_tok(2, u), 4)]
    res["check3"] = dict(sleeps=len(rows), predicted=sum(r["pred_token"] is not None for r in rows),
                         exact=sum(r["pred_token"] == r["true_token"] for r in rows),
                         flips_to_danger=sum(r["hazard_after_pred"] is not None and r["hazard_after_pred"] >= 5 * base for r in rows),
                         flips_when_truly_empty=sum(r["hazard_after_pred"] is not None and r["hazard_after_pred"] >= 5 * base for r in rows if r["drink_after"] == 0),
                         flips_when_not_empty=sum(r["hazard_after_pred"] is not None and r["hazard_after_pred"] >= 5 * base for r in rows if r["drink_after"] > 0),
                         true_after_empty=sum(r["drink_after"] == 0 for r in rows), rows=rows[:30])
    print("check 3:", {k: v for k, v in res["check3"].items() if k != "rows"}, flush=True)
print("hazard by token (count: per-step pain):", res["hazard_by_token"], "base", round(base, 4))
print("rates near", res["rate_near"], "inside exponent", res["inside_exponent"], "base", res["base_rate"])
torch.save(dict(form="health lost", w=wn, b=bn, off=OFF, protos=protos, used=used, drift=drift, base=base, chase={k: np.array(v["P"]) for k, v in chase.items()}, dur=dur, cut=CUT), K.ROOT / "runs" / "196" / f"risk_s{SEED}.pt")
json.dump(res, open(K.ROOT / "runs" / "196" / f"risk_s{SEED}.json", "w"), indent=1)
