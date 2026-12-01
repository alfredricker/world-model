"""Card 197: one table of condition-change events, for the agent's actions and for the world's own processes.

Every event has one schema: (trigger, preconditions, before -> after, reliability, severity).
  trigger = action  card 183's statements found by contrast, with card 196's segments (a try that takes control away
                    ends when the frame token settles; no "asleep" flag): runs/196/statements_z_s<seed>.pt.
  trigger = world   changes that happen on steps whose action no statement says changes them, found from the same
                    recorded play:
     drift     a body slot's token moves u -> v by itself (per-step rate; outside and inside a stretch);
     approach  the nearest flagged token that moves comes into strike range (Chebyshev 2..4 -> 1), per step, by what
               the agent's step does to its distance (stays, steps away, steps toward, moves across);
     leave     it goes out of strike range (1 -> 2 or more), the same way;
     arrive    a flagged token that moves comes within 4 cells when none was;
     pain      health falls. Its preconditions are found by contrast over every condition the agent has (each body
               slot's token, a moving flagged token at Chebyshev 1..4, the regime of card 196's data check 4): each
               condition's causal power (Cheng 1997, generative causes combined as independent rates) is fitted on
               whether pain fired; a condition whose power is at least 5 times the base rate is a precondition (card
               183's lift test). Severity: health lost when pain fires, shared among the causes present by their rates.
A flagged token "moves" when card 185's region head does not expect a like token on its cell 50 steps on (the rule
that makes a sighting in the agent's memory). The upper bound (--tokens truth) reads true counts and true creatures.

  bash tools/card181/run.sh 590 python tools/card197/events.py --seed 0 [--tokens truth]
      -> runs/197/events_<tokens>_s<seed>.pt, .json (data checks 1 and 2)
"""
import json
import sys

import numpy as np
import torch

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, TOK = int(arg("--seed", 0)), arg("--tokens", "z")
import mem as M                                         # noqa: E402  (encode() resets sys.argv: flags are read above)
from mem import K                                       # noqa: E402
import agent as A                                       # noqa: E402
import seg                                              # noqa: E402

OUT = K.ROOT / "runs" / "197"
OUT.mkdir(exist_ok=True)
(OUT / "cache").mkdir(exist_ok=True)
TRUTH = TOK == "truth"
stm = torch.load(K.ROOT / "runs" / ("183" if TRUTH else "196") / f"statements_{'truth' if TRUTH else 'z'}_s{0 if TRUTH else SEED}.pt", weights_only=False)
sp = stm["spoiler"]
NP = [10] * 18 if TRUTH else [len(p) for p in stm["protos"]]
PROTOS = [np.eye(10, dtype=np.float32)] * 18 if TRUTH else stm["protos"]
OFF = np.r_[0, np.cumsum(NP)]
NB = int(OFF[-1])
CH = np.maximum(np.abs(A.RC[:, 0] - 3), np.abs(A.RC[:, 1] - 4))          # Chebyshev distance of each view cell from the agent
CUT = json.load(open(K.ROOT / "runs" / "196" / "datacheck1.json"))["cut"]
RHEAD = None if TRUTH else A.load_rhead(K.ROOT / "runs" / "185" / f"rhead_s{SEED}.pt")
BODY_ACTS = sorted({S["action"] for S in stm["statements"] if S["body"]} | {6})
LEARN, TEST = ("train", "poke", "revisit", "neglect"), ("test", "neglect_test")
LIFT, MIN_SUPPORT = 5.0, 50                             # card 183's lift test; a condition seen on fewer steps is not judged


def feats(name):
    cf = OUT / "cache" / f"f_{name}_{TOK}_s{SEED}.npz"
    if cf.exists():
        return dict(np.load(cf))
    D = K.load(name)
    n = len(D["ep"])
    G = np.concatenate([seg.frame_token(D["obs"][i:i + 20000]) for i in range(0, n, 20000)])
    _, _, inside = seg.ends(seg.step_change(G, D["ep"], D["pos"]) > CUT, D["ep"], D["pos"])
    if TRUTH:
        flag_m = np.isin(D["cls"][:, M.M62], (K.ID["zombie"], K.ID["skeleton"]))
        idx = np.zeros((n, 18), int)                    # the percept's 18 body slots: 16 counts, two empty
        idx[:, :16] = np.clip(D["inv"].astype(int), 0, 9)
    else:
        Zw, Zb = M.encode(D, SEED, "_b")
        flag = Zw @ sp["w"] + sp["b"] >= 0
        zf = Zw.reshape(-1, Zw.shape[-1])
        mv = np.concatenate([RHEAD(zf[i:i + 400000], np.full(len(zf[i:i + 400000]), 50))[:, 0] < 0.5 for i in range(0, len(zf), 400000)]).reshape(flag.shape)
        flag_m = flag & mv
        del Zw, zf
        idx = np.stack([np.linalg.norm(Zb[:, s, None] - PROTOS[s][None], axis=-1).argmin(1) for s in range(18)], 1)
    near_m = np.stack([(flag_m & (CH == d)[None]).any(1) for d in (1, 2, 3, 4)], 1)
    dmin = np.where(flag_m.any(1), np.where(flag_m, CH[None], 9).min(1), 9)
    fx, fy = D["pos"][:, 0][:, None] - 4 + A.RC[None, :, 1], D["pos"][:, 1][:, None] - 3 + A.RC[None, :, 0]
    j = np.where(flag_m, CH[None], 9).argmin(1)
    tok_xy = np.stack([fx[np.arange(n), j], fy[np.arange(n), j]], 1)
    inv, ep = D["inv"].astype(int), D["ep"]
    same = np.r_[ep[1:] == ep[:-1], False]
    pain = (np.r_[inv[:-1, 0] - inv[1:, 0], 0] > 0) & same
    start = np.r_[0, np.flatnonzero(~same[:-1]) + 1]
    end = np.r_[np.flatnonzero(~same[:-1]), n - 1]
    dead = end[(end - start + 1) < 600]                 # an episode that ends early ended in death
    pain[dead] = True
    lost = np.where(pain, np.maximum(np.r_[inv[:-1, 0] - inv[1:, 0], 0], 0), 0).astype(np.float32)
    lost[dead] = np.maximum(inv[dead, 0], 1)
    mob = np.isin(D["obj"][:, 1:6, 2:7], (3, 4, 5)).any((1, 2))          # truth, for scoring only
    f = dict(G=G.astype(np.float32), inside=inside, idx=idx.astype(np.int16), near_m=near_m, dmin=dmin.astype(np.int8), tok_xy=tok_xy.astype(np.int16),
             pos=D["pos"].astype(np.int16), pain=pain, lost=lost, same=same, mob=mob, vital0=(inv[:, 1:4] == 0).any(1), inv=inv[:, :4].astype(np.int8),
             act=D["act"].astype(np.int8), sleep=D["sleep"].astype(bool), n=n)
    np.savez(cf, **f)
    return f


tr = [feats(n) for n in LEARN]
te = {n: feats(n) for n in TEST}

# ---- the regime (card 196, data check 4): the frame token's first principal component, cut between its two clusters
Gl = np.concatenate([f["G"][~f["inside"] & f["same"]] for f in tr])
mu, sd = Gl.mean(0), Gl.std(0) + 1e-9
v = np.linalg.svd((Gl - mu) / sd, full_matrices=False)[2][0]
x = ((Gl - mu) / sd) @ v
rcut = M.two_means(x)
creg = np.concatenate([f["pain"][~f["inside"] & f["same"]] & f["mob"][~f["inside"] & f["same"]] for f in tr])
side = 1.0 if creg[x > rcut].mean() >= creg[x <= rcut].mean() else -1.0     # the side with more creature pain, found without labels
regime = dict(mu=mu, sd=sd, v=v, cut=float(rcut), side=side)
reg_of = lambda f: (side * ((((f["G"] - mu) / sd) @ v) - rcut) > 0)


# ---- conditions: one column per body slot token (slots 1..17), moving flagged token at 1..4, the regime
NAMES = [("body", s, u) for s in range(1, 18) for u in range(NP[s])] + [("near", d, None) for d in (1, 2, 3, 4)] + [("regime", 0, None)]


def design(f):
    X = np.zeros((f["n"], len(NAMES)), np.float32)
    col = 0
    for s in range(1, 18):
        X[np.arange(f["n"]), col + f["idx"][:, s]] = 1
        col += NP[s]
    X[:, col:col + 4] = f["near_m"]
    X[:, col + 4] = reg_of(f)
    return X


def auroc(score, y):
    o = np.argsort(score, kind="stable")
    r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1)
    for val in np.unique(score[y]):
        m = score == val
        r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


X = np.concatenate([design(f) for f in tr])
keep = np.concatenate([~f["inside"] & (f["same"] | f["pain"]) for f in tr])    # outside a stretch (card 196: sleep is not evidence of safety)
Xk = X[keep]
ybn = np.concatenate([f["pain"] for f in tr])[keep]
yl = np.concatenate([f["lost"] for f in tr])[keep]
support = Xk.sum(0)
# pain's preconditions (the user's choice, 2026-11-30): every condition fitted jointly as independent causes whose rates
# add (Cheng 1997 for concurrent causes), lam = base + sum_i w_i x_i, w_i >= 0, on whether pain fired outside a stretch;
# condition i is a precondition when w_i >= 5 x base (card 183's lift, against the base the joint fit separates out),
# on at least 50 steps, with at least 3 pain steps attributed to it (sum over pain steps of w_i x_i / lam).
# Each body slot always shows one token, so its columns would absorb the base: a slot's most common token is its
# reference (rate fixed at 0) and the base is the rate with every slot at its usual token, nothing flagged near, the
# regime off. (Earlier builds selected one condition at a time; card 197's "as built" table.)
ref = []
col = 0
for s_ in range(1, 18):
    ref.append(col + int(np.argmax(Xk[:, col:col + NP[s_]].sum(0))))
    col += NP[s_]
fitc = np.ones(len(NAMES), bool)
fitc[ref] = False
Xc, yb = torch.tensor(Xk[:, fitc]), torch.tensor(ybn.astype(np.float32))
th = torch.full((Xc.shape[1],), -6.0, requires_grad=True)
b0 = torch.tensor([-5.0], requires_grad=True)
opt = torch.optim.LBFGS([th, b0], max_iter=500, line_search_fn="strong_wolfe")
sp_ = torch.nn.functional.softplus


def closure():
    opt.zero_grad()
    lam = (Xc @ sp_(th) + sp_(b0)).clamp(min=1e-8)
    loss = (lam - yb * torch.log(lam)).mean()
    loss.backward()
    return loss
for _ in range(3):
    opt.step(closure)
w_all = np.zeros(len(NAMES), np.float32)
w_all[fitc] = sp_(th).detach().numpy()
base = float(sp_(b0).detach())
lam_all = Xk @ w_all + base
share = (Xk[ybn] * w_all[None] / lam_all[ybn, None]).sum(0)          # pain steps attributed to each condition
# the user's rule (2026-12-01, third): a precondition when dropping it from the joint fit (w_i = 0, the other rates held
# fixed) lowers the Poisson log-likelihood by more than BIC's threshold, 2 (LL_full - LL_-i) > log N, on at least 50 steps
# with at least 3 pain steps attributed to it; then the rates are refitted on the kept preconditions alone
r_mean = float(ybn.mean())
N = len(ybn)
ll_full = float((ybn * np.log(np.maximum(lam_all, 1e-12)) - lam_all).sum())
dll = np.zeros(len(NAMES))
for i in np.flatnonzero(w_all > 0):
    m = Xk[:, i] > 0
    lam_i = lam_all[m] - w_all[i]
    dll[i] = 2 * (float((ybn[m] * np.log(np.maximum(lam_all[m], 1e-12)) - lam_all[m]).sum())
                  - float((ybn[m] * np.log(np.maximum(lam_i, 1e-12)) - lam_i).sum()))
# and (2026-12-01, fourth message) a joint rate of at least 0.5 x the unconditional rate of pain per step
pre = (dll > np.log(N)) & (w_all >= 0.5 * r_mean) & (support >= MIN_SUPPORT) & (share >= 3)
print(f"BIC threshold log N = {np.log(N):.2f}; top 2dLL:", [(str(NAMES[i]), round(float(dll[i]), 1), int(support[i]), round(float(share[i]), 1)) for i in np.argsort(-dll)[:14]], flush=True)
Xc = torch.tensor(Xk[:, pre])
th = torch.full((Xc.shape[1],), -4.0, requires_grad=True)
b0 = torch.tensor([-5.0], requires_grad=True)
opt = torch.optim.LBFGS([th, b0], max_iter=500, line_search_fn="strong_wolfe")
for _ in range(3):
    opt.step(closure)
power = np.zeros(len(NAMES), np.float32)
power[pre] = sp_(th).detach().numpy()
base = float(sp_(b0).detach())
cand = list(np.flatnonzero(pre))
contrast = {int(i): (float(w_all[i] / r_mean), float(share[i]), int(support[i]), float(dll[i])) for i in range(len(NAMES))}
power_kept = power
lam = Xk @ power + base                                 # severity: health lost shared among the causes present, by their rates
pm = ybn
resp = Xk[pm] * power[None] / lam[pm, None]
sev = (resp * yl[pm, None]).sum(0) / np.maximum(resp.sum(0), 1e-9)
sev = np.where(resp.sum(0) >= 3, sev, float(yl[pm].mean()))
sev0 = float(((base / lam[pm]) * yl[pm]).sum() / max((base / lam[pm]).sum(), 1e-9))
pain_ev = dict(trigger="world", effect="pain", preconditions=[dict(cond=NAMES[i], power=float(power[i]), severity=float(sev[i]), support=int(support[i]),
                                                                  joint=dict(joint_rate_over_mean=contrast[i][0], pain_share=contrast[i][1], n=contrast[i][2], two_dll=contrast[i][3])) for i in np.flatnonzero(pre)],
               base=base, base_severity=sev0, names=NAMES, power=power_kept, severity=sev, reference=ref)

res = dict(seed=SEED, tokens=TOK, pain=dict(base=round(base, 5), candidates=len(cand), preconditions=[dict(cond=list(map(str, p["cond"])), power=round(p["power"], 4), severity=round(p["severity"], 2), support=p["support"],
                                                                              joint={k: round(v, 3) for k, v in p["joint"].items()})
                                                                              for p in pain_ev["preconditions"]]))
# data check 1c: pain's learned preconditions recover both kinds of pain on held-out play
res["check1_pain_auroc"] = {}
for nm, f in te.items():
    h = design(f) @ power_kept + base
    sel = ~f["inside"]
    neg = ~f["pain"] & f["same"] & sel
    r = {}
    for kind, pos in (("creature", f["pain"] & f["mob"]), ("empty_vital", f["pain"] & ~f["mob"] & f["vital0"])):
        pos = pos & sel
        m = pos | neg
        r[kind] = dict(n=int(pos.sum()), auroc=auroc(np.round(h[m], 7), pos[m]))
    res["check1_pain_auroc"][nm] = r
print("pain preconditions:", res["pain"], flush=True)
print("check 1c (pain AUROC, held out, outside a stretch):", res["check1_pain_auroc"], flush=True)

# ---- world events: drift of each body slot, on steps no body statement acts on (outside, and apart inside, a stretch)
idx = np.concatenate([f["idx"] for f in tr]); act = np.concatenate([f["act"] for f in tr])
ins = np.concatenate([f["inside"] for f in tr]); same = np.concatenate([f["same"] for f in tr])
quiet = same & ~np.isin(act, BODY_ACTS)
drift = {}
for where, m0 in (("outside", quiet & ~ins & ~np.r_[ins[1:], False]), ("inside", same & ins & np.r_[ins[1:], False])):
    rates = []
    for s in range(18):
        a, nx, m = idx[:-1, s], idx[1:, s], m0[:-1]
        R = {}
        for u in range(NP[s]):
            mu_ = m & (a == u)
            if mu_.sum() < 200:
                continue
            to = np.bincount(nx[mu_], minlength=NP[s]).astype(float)
            to[u] = 0
            for w_ in np.flatnonzero(to >= 10):
                R[(u, int(w_))] = float(to[w_] / mu_.sum())
        rates.append(R)
    drift[where] = rates


# ---- world events of the moving flagged token: approach (2..4 -> 1), leave (1 -> 2+), arrive (none -> within 4), per
# step, by what the agent's step does to its distance (stay, away, toward, across)
def modes(f):
    mv = (f["pos"][1:] != f["pos"][:-1]).any(1)
    d0 = np.abs(f["tok_xy"][:-1] - f["pos"][:-1]).max(1)
    d1 = np.abs(f["tok_xy"][:-1] - f["pos"][1:]).max(1)
    return np.where(~mv, 0, np.where(d1 > d0, 1, np.where(d1 < d0, 2, 3)))       # stay, away, toward, across
MODES = ["stay", "away", "toward", "across"]
cnt = {k: np.zeros((4, 2)) for k in ("approach", "leave")}
arr = np.zeros(2)
for f in tr:
    ok = f["same"][:-1] & ~f["inside"][:-1] & ~f["inside"][1:]
    d0, d1, md = f["dmin"][:-1], f["dmin"][1:], modes(f)
    for m in range(4):
        a_ = ok & (md == m) & (d0 >= 2) & (d0 <= 4)
        cnt["approach"][m] += [(a_ & (d1 == 1)).sum(), a_.sum()]
        l_ = ok & (md == m) & (d0 == 1)
        cnt["leave"][m] += [(l_ & (d1 >= 2)).sum(), l_.sum()]
    n_ = ok & (d0 >= 9)
    arr += [(n_ & (d1 <= 4)).sum(), n_.sum()]
chase = {k: {MODES[m]: float(c[m, 0] / max(c[m, 1], 1)) for m in range(4)} for k, c in cnt.items()}
chase["arrive"] = float(arr[0] / max(arr[1], 1))
chase["counts"] = {k: c.tolist() for k, c in cnt.items()}
res["chase"] = chase
print("approach / leave / arrive per step:", {k: v for k, v in chase.items() if k != "counts"}, flush=True)

# ---- how long a try of an action that takes control away lasts, by the token its main slot shows at the start
dur = {}
for S in stm["statements"]:
    if not S.get("delayed"):
        continue
    k = max(S["body"], key=lambda x_: len(x_[1]))[0]
    L = {}
    for f in tr:
        G_ins = f["inside"]
        for t in np.flatnonzero((f["act"] == S["action"]) & ~G_ins & np.r_[G_ins[1:], False] & f["same"]):
            u = t + 1
            while u < f["n"] and G_ins[u] and f["same"][u - 1]:
                u += 1
            L.setdefault(int(f["idx"][t, k]), []).append(u - t)
    dur[S["action"]] = dict(slot=int(k), by_token={u: float(np.mean(v_)) for u, v_ in L.items()}, mean=float(np.mean(sum(L.values(), []))))

# ---- data check 1a, 1b: the table holds every action statement (sleep with its side effect) and the vitals' drift
SL = next((S for S in stm["statements"] if S.get("delayed")), None)
res["check1_statements"] = dict(n=len(stm["statements"]), names=[S.get("name") for S in stm["statements"]],
                                sleep=None if SL is None else dict(slots=[int(k) for k, _, _ in SL["body"]], delayed=True))
res["check1_drift"] = {str(s): {f"{u}->{w_}": round(r, 5) for (u, w_), r in drift["outside"][s].items()} for s in (1, 2, 3)}
print("check 1a statements:", res["check1_statements"]["n"], "sleep:", res["check1_statements"]["sleep"], flush=True)
print("check 1b drift (food, drink, energy):", res["check1_drift"], flush=True)


# ---- data check 2 (revised by the user, 2026-11-30): sleep's spoilers found at the stretch's two ends only.
# Every held-out sleep. The state after: the statement's own pairs, the world's drift inside the stretch for its learned
# length; the flagged token by the approach and leave events with the agent still. A condition counts for the stretch's
# length times the mean of its belief at the two ends; p_spoil = 1 - exp(-sum power x steps).
# 2a (sleeps starting with drink at 2 or less): the drink token predicted at waking against the true one (exact >= 85%);
#     "drink empty at waking" (the predicted token is a precondition of pain) against the true count 0 (precision >= 0.80,
#     recall >= 0.70).
# 2b (every sleep): p_spoil separates sleeps a creature spoiled (health fell at a step with a creature within 2 cells, truth)
#     from safe sleeps (health never fell, the episode went on): AUROC >= 0.80.
def drift_end(i0, s, L, where):
    """Where slot s's token is after L steps of the world's own drift: the most frequent next token, each after 1/rate
    steps (expected times added; no step loop)."""
    R = drift[where][s]
    cur, left = int(i0), float(L)
    while True:
        out = {w_: r for (u_, w_), r in R.items() if u_ == cur}
        if not out or 1.0 / sum(out.values()) > left:
            return cur
        left -= 1.0 / sum(out.values())
        cur = max(out, key=out.get)


def p_within(r, L):
    return 1.0 - (1.0 - min(max(r, 0.0), 1.0)) ** max(L, 0)


rows = []
pre_tok = {s_: {u for u in range(NP[s_]) if power_kept[OFF[s_] - NP[0] + u] > 0} for s_ in range(1, 18)}
if SL is not None:
    dd = dur.get(SL["action"])
    for nm, f in te.items():
        ins_ = f["inside"]
        for t in np.flatnonzero((f["act"] == SL["action"]) & ~ins_ & np.r_[ins_[1:], False] & f["same"]):
            u = t + 1
            while u < f["n"] and ins_[u] and f["same"][u - 1]:
                u += 1
            ended = u >= f["n"] or not f["same"][u - 1]
            u1 = min(u, f["n"] - 1)
            hurt = f["inv"][t + 1:u1 + 1, 0] < f["inv"][t:u1, 0]
            creature = bool((hurt & f["mob"][t + 1:u1 + 1]).any())
            L = dd["by_token"].get(int(f["idx"][t, dd["slot"]]), dd["mean"]) if dd else 30.0
            i0 = f["idx"][t].astype(int)
            i1 = i0.copy()
            for s_ in range(1, 18):
                i1[s_] = drift_end(i0[s_], s_, L, "inside")
            for k, bef, aft in SL["body"]:              # the statement's own pairs where they apply; a slot whose pairs all end at one token: that token
                P = PROTOS[k]
                d_ = np.linalg.norm(bef - P[i0[k]], axis=1)
                if d_.min() < 0.02:
                    i1[k] = int(np.linalg.norm(P - aft[int(d_.argmin())], axis=1).argmin())
                elif len(aft) > 1 and np.linalg.norm(aft - aft[0], axis=1).max() < 0.02:
                    i1[k] = int(np.linalg.norm(P - aft[0], axis=1).argmin())
            haz = 0.0
            col = 0
            for s_ in range(1, 18):
                haz += L * (power_kept[col + i0[s_]] + power_kept[col + i1[s_]]) / 2
                col += NP[s_]
            d0 = int(f["dmin"][t])
            b0 = np.array([float(d0 == d) for d in (1, 2, 3, 4)])
            if d0 == 1:
                b1 = np.array([1 - p_within(chase["leave"]["stay"], L), 0, 0, 0])
            elif 2 <= d0 <= 4:
                pa = p_within(chase["approach"]["stay"], L)
                b1 = np.array([pa] + [(1 - pa) * (d0 == d) for d in (2, 3, 4)])
            else:
                b1 = np.zeros(4)
            haz += L * float(((b0 + b1) / 2) @ power_kept[col:col + 4])
            rows.append(dict(set=nm, drink=int(f["inv"][t, 2]), drink_wake=int(f["inv"][u1, 2]), tok_pred=int(i1[2]), tok_true=int(f["idx"][u1, 2]),
                             empty_pred=int(i1[2]) in pre_tok[2], L=round(L, 1), p_spoil=round(float(1 - np.exp(-haz)), 4),
                             creature=creature, safe=bool(not hurt.any() and not ended), ended=bool(ended)))
a = [r for r in rows if r["drink"] <= 2 and not r["ended"]]
ep_, et_ = np.array([r["empty_pred"] for r in a], bool), np.array([r["drink_wake"] == 0 for r in a], bool)
b = [r for r in rows if r["creature"] or r["safe"]]
res["check2"] = dict(sleeps=len(rows),
                     a=dict(n=len(a), exact=float(np.mean([r["tok_pred"] == r["tok_true"] for r in a])) if a else None, empty_true=int(et_.sum()), empty_pred=int(ep_.sum()),
                            precision=float(et_[ep_].mean()) if ep_.any() else None, recall=float(ep_[et_].mean()) if et_.any() else None),
                     b=dict(creature_spoiled=sum(r["creature"] for r in b), safe=sum(r["safe"] for r in b),
                            auroc=auroc(np.array([r["p_spoil"] for r in b]), np.array([r["creature"] for r in b], bool)) if b else None),
                     rows=rows[:80])
print("check 2:", {k: v for k, v in res["check2"].items() if k != "rows"}, flush=True)

torch.save(dict(tokens=TOK, protos=PROTOS, np=NP, off=OFF, pain=pain_ev, drift=drift, chase=chase, dur=dur, regime=regime, cut=CUT,
                statements=stm["statements"]), OUT / f"events_{TOK}_s{SEED}.pt")
json.dump(res, open(OUT / f"events_{TOK}_s{SEED}.json", "w"), indent=1, default=str)
