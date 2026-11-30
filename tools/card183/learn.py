"""Card 183: `if X then Y` statements over token properties, found by contrast between the successes and the failed
tries of an action. Effects are found first, with no vocabulary: recurring changes of body or front-cell tokens that an
action makes far more often than other actions do.

  bash tools/card181/run.sh 500 python tools/card183/learn.py --seed 0 [--tokens z|truth] [--data full|nopoke] [--shots N]
      -> runs/183/learn_<tokens>_<data>[_shotsN]_s<seed>.json

Given to the learner (declared): the pose with its facing direction, which token is which body slot, "asleep", and
(for the spoiler only) a pain signal. Not given: classes, item names, counts, Crafter's rules. Those are used by the
scorer, which reads the rules from the installed crafter/data.yaml.
"""
import json
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, TOK, DATA, SHOTS = int(arg("--seed", 0)), arg("--tokens", "z"), arg("--data", "full"), int(arg("--shots", 0))
QUIET = "--quiet" in sys.argv
BRACKET, OUTD = "--bracket" in sys.argv, arg("--out", "183")      # card 191: a try ends when the agent has control again
SEG = "--seg" in sys.argv                               # card 196: the same, with no "asleep" flag: boundaries in the frame token
BRACKET = BRACKET or SEG

import mem as M                                         # noqa: E402
from mem import K                                       # noqa: E402
from crafter import constants as C                      # noqa: E402

t0 = time.time()
dev = "cuda"
import os                                               # noqa: E402
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
ITEMS, ACH = list(C.items), list(C.achievements)
ACTS = ["noop", "left", "right", "up", "down", "do", "sleep", "place_stone", "place_table", "place_furnace", "place_plant", "make_wood_pickaxe",
        "make_stone_pickaxe", "make_iron_pickaxe", "make_wood_sword", "make_stone_sword", "make_iron_sword"]
IDX62 = -np.ones((7, 9), int); IDX62[M.M62] = np.arange(62)
NEAR1 = [IDX62[r, c] for r in range(2, 5) for c in range(3, 6) if (r, c) != (3, 4)]
NEAR2 = [IDX62[r, c] for r in range(1, 6) for c in range(2, 7) if (r, c) != (3, 4)]
REGIONS = dict(front=None, near1=NEAR1, near2=NEAR2, view=list(range(62)))
COST = dict(front=0, near1=1, near2=2, view=3)
MIN_EFFECT = 30


def load(names):
    parts, off = [], 0
    for nm in names:
        p = K.load(nm)
        p["ep"] = p["ep"].astype(np.int64) + off
        off = int(p["ep"].max()) + 1
        parts.append(p)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def toks(D):
    n = len(D["ep"])
    if TOK == "truth":                                  # the gate's upper bound: true classes and counts as one-hot tokens
        Zw = np.eye(20, dtype=np.float32)[D["cls"][:, M.M62]]
        Zb = np.zeros((n, 18, 10), np.float32)
        Zb[np.arange(n)[:, None], np.arange(16)[None], np.clip(D["inv"], 0, 9)] = 1
        return Zw, Zb
    return M.encode(D, SEED, "_b")


def table(D, Zw, Zb, tau):
    """Per step: the try, the body tokens, the front cell, and what changed by the next step."""
    n = len(D["ep"])
    nxt = np.r_[D["ep"][1:] == D["ep"][:-1], False]
    front = IDX62[3 + D["face"][:, 1], 4 + D["face"][:, 0]]
    stay = np.r_[(D["pos"][1:] == D["pos"][:-1]).all(1), False] & nxt
    f0 = Zw[np.arange(n), front]
    f1 = np.concatenate([Zw[1:][np.arange(n - 1), front[:-1]], f0[-1:]])
    T = dict(n=n, ok=nxt & ~D["sleep"], act=D["act"].astype(int), front=front, ep=D["ep"],
             fch=stay & (np.linalg.norm(f1 - f0, axis=-1) > tau), f0=f0, f1=f1, Zw=Zw, Zb=Zb)
    T["end"], T["awake"] = ends(D), ~D["sleep"]
    if BRACKET:                                         # a try whose action leaves the agent without control ends when control is back
        T["ok"] = ~D["sleep"] & (T["end"] < n) & (D["ep"][np.minimum(T["end"], n - 1)] == D["ep"])
    if SEG:                                             # card 196: an action takes control away when most of its tries open a stretch;
        held = T["end"] - np.arange(n) > 1              # the few tries of other actions that opened one (a placement that changed the frame) are left out
        a_ = T["act"]
        share = np.array([held[T["ok"] & (a_ == a)].mean() if (T["ok"] & (a_ == a)).any() else 0.0 for a in range(len(ACTS))])
        T["ok"] &= ~(held & (share[a_] <= 0.5))
    return T


def ends(D):
    """Card 191. Where a try ends: the next step, or, when the agent is asleep at the next step (declared "asleep":
    it has no control), the first step it is awake again. n where there is none."""
    n = len(D["ep"])
    if not BRACKET:
        return np.arange(n) + 1
    first_awake = np.minimum.accumulate(np.where(~D["sleep"], np.arange(n), n)[::-1])[::-1]
    return np.r_[first_awake[1:], n]


def body_states(Zb):
    """A body slot's token takes a few exact values; number them (per slot)."""
    S, protos = np.zeros(Zb.shape[:2], np.int32), []
    for k in range(Zb.shape[1]):
        U, inv = np.unique(np.round(Zb[:, k], 3), axis=0, return_inverse=True)
        lab = np.arange(len(U))
        for i in range(len(U)):
            d = np.linalg.norm(U[:i] - U[i], axis=-1)
            if i and d.min() < 0.01:
                lab[i] = lab[int(d.argmin())]
        S[:, k] = lab[inv.reshape(-1)]
        protos.append({int(l): U[l] / max(np.linalg.norm(U[l]), 1e-9) if Zb.shape[-1] == 64 else U[l] for l in np.unique(lab)})
    return S, protos


def leader(X, r, cap=200):
    """Greedy clusters of radius r: the first unassigned token starts a cluster and takes every token within r."""
    lab = -np.ones(len(X), int)
    for c in range(cap):
        free = np.flatnonzero(lab < 0)
        if not len(free):
            break
        lab[free[np.linalg.norm(X[free] - X[free[0]], axis=-1) < r]] = c
    return lab


def find_effects(T, tau):
    """Effects of each action: token changes the action makes at least five times as often as the other actions do,
    grouped when they happen together (and, for one body slot, when they are moves of that slot)."""
    S, protos = body_states(T["Zb"])
    T["protos"] = protos
    ok, n = T["ok"], T["n"]
    end = np.minimum(T["end"], n - 1)
    held = ok & (T["end"] - np.arange(n) > 1)           # tries that ran over more than one step (none without --bracket)
    step, key = [], []
    for k in range(S.shape[1]):
        ch = np.flatnonzero(ok & (S[end, k] != S[:, k]))
        step.append(ch); key += [("b", k, int(a), int(b)) for a, b in zip(S[ch, k], S[end[ch], k])]
    ch = np.flatnonzero(ok & T["fch"] & ~held)          # the front cell is compared one step on only
    kinds = leader(np.concatenate([T["f0"][ch], T["f1"][ch]]), tau)
    step.append(ch); key += [("f", 0, int(a), int(b)) for a, b in zip(kinds[:len(ch)], kinds[len(ch):])]
    step = np.concatenate(step)
    types = {u: i for i, u in enumerate(sorted(set(key)))}
    tid = np.array([types[u] for u in key])
    names = sorted(types, key=types.get)
    out = []
    for a in range(len(ACTS)):
        ma = ok & (T["act"] == a)
        Na, No = int(ma.sum()), int((ok & ~ma).sum())
        if Na < MIN_EFFECT:
            continue
        ina = ma[step]
        na, no = np.bincount(tid[ina], minlength=len(types)), np.bincount(tid[~ina], minlength=len(types))
        lifted = np.flatnonzero((na >= 3) & (na / Na >= 5 * (no + 1) / No))
        delayed = bool((ma & held).any())
        if delayed:                                     # card 191: the same test against stretches of the same length without the action
            lifted = lifted_over_time(T, S, a, ma, na, names)
        lifted = [u for u in lifted if names[u][0] == "b" or (names[u][2] >= 0 and names[u][3] >= 0)]
        sets = {u: set(step[ina & (tid == u)].tolist()) for u in lifted}
        par = {u: u for u in lifted}

        def find(u):
            while par[u] != u:
                u = par[u]
            return u
        for i, u in enumerate(lifted):                 # moves of one body slot are one variable changing
            for v in lifted[:i]:
                if names[u][0] == "b" and names[v][0] == "b" and names[u][1] == names[v][1]:
                    par[find(u)] = find(v)
        while True:                                     # then changes that happen together (half of the rarer one's occurrences)
            groups = {}
            for u in lifted:
                groups.setdefault(find(u), set()).update(sets[u])
            roots = sorted(groups, key=lambda r: -len(groups[r]))
            pair = next(((r, q) for i, r in enumerate(roots) for q in roots[:i]
                         if len(groups[r] & groups[q]) >= 0.5 * min(len(groups[r]), len(groups[q]))), None)
            if pair is None:
                break
            par[pair[0]] = pair[1]
        groups = {}
        for u in lifted:
            groups.setdefault(find(u), []).append(u)
        for g in groups.values():
            succ = np.zeros(n, bool)
            succ[sorted(set().union(*[sets[u] for u in g]))] = True
            if succ.sum() >= MIN_EFFECT:
                slots = sorted({names[u][1] for u in g if names[u][0] == "b"})
                body = [(k, np.stack([protos[k][names[u][2]] for u in g if names[u][:2] == ("b", k)]),
                         np.stack([protos[k][names[u][3]] for u in g if names[u][:2] == ("b", k)])) for k in slots]
                fa = None
                if any(names[u][0] == "f" for u in g) and (succ & T["fch"]).any():
                    fa = T["f1"][succ & T["fch"]].mean(0)
                    fa = fa / max(np.linalg.norm(fa), 1e-9) if fa.shape[-1] == 64 else fa
                out.append(dict(action=a, succ=succ, slots=slots, front=any(names[u][0] == "f" for u in g), transitions=len(g), body=body, front_after=fa,
                                delayed=delayed))
    return out


def lifted_over_time(T, S, a, ma, na, names):
    """Card 191. An action whose tries run over several steps: a body token's change counts as its effect when the
    tries make it at least five times as often as stretches of recorded play of the same length do, in which the agent
    had control throughout and did not take the action. (For tries of one step this is card 183's test.)"""
    n, ep, Na = T["n"], T["ep"], int(ma.sum())
    L = (T["end"] - np.arange(n))[ma]
    lens, cnt = np.unique(L, return_counts=True)
    cand = [u for u in np.flatnonzero(na >= 3) if names[u][0] == "b"]
    bad = np.r_[0, np.cumsum(~T["awake"] | (T["act"] == a))]         # steps without control, or with the action
    base = np.zeros(len(cand))
    for l, c in zip(lens, cnt):
        t = np.arange(n - l)
        valid = (ep[t] == ep[t + l]) & (bad[t + l + 1] - bad[t] == 0)
        No = max(int(valid.sum()), 1)
        for j, u in enumerate(cand):
            _, k, x, y = names[u]
            base[j] += c / Na * (int((valid & (S[t, k] == x) & (S[t + l, k] == y)).sum()) + 1) / No
    T.setdefault("lift", {})[a] = [(names[u], int(na[u]), float(na[u] / Na), float(b)) for u, b in zip(cand, base)]
    return np.array([u for u, b in zip(cand, base) if na[u] / Na >= 5 * b], int)


def feats(T, cand, idx):
    kind, which = cand
    if kind == "body":
        return torch.tensor(T["Zb"][idx, which][:, None], device=dev)
    if which == "front":
        return torch.tensor(T["f0"][idx][:, None], device=dev)
    return torch.tensor(T["Zw"][idx][:, REGIONS[which]], device=dev)


def fit(X, y, steps=250):
    """A property of a token: one linear scorer; a region is scored by its best token (exists a token with the property)."""
    w = torch.zeros(X.shape[-1], device=dev, requires_grad=True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    wt = torch.where(y > 0, 0.5 / y.sum().clamp(min=1), 0.5 / (1 - y).sum().clamp(min=1))
    opt = torch.optim.Adam([w, b], 0.1)
    for _ in range(steps):
        s = (X @ w).max(1).values + b
        loss = (F.binary_cross_entropy_with_logits(s, y, reduction="none") * wt).sum() + 1e-4 * (w ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        s = (X @ w).max(1).values + b
        pos = s[y > 0]
        thr = min(0.0, float(torch.quantile(pos, 0.02))) if len(pos) else 0.0     # nearly every success must satisfy it
    return w.detach(), float(b.detach()), thr


def holds(T, cond, idx):
    with torch.no_grad():
        X = feats(T, cond["cand"], idx)
        return (((X @ cond["w"]).max(1).values + cond["b"]) >= cond["thr"]).cpu().numpy()


def statement(T, succ, tries):
    """Contrast between the successes and the failed tries of one action, in focal sets (Cheng 1997).
    Repeat: among the tries that have every condition found so far, fit each candidate property (of one body slot's
    token, or "a token with the property exists" in a region) and judge it on tries held out of the fit. The one whose
    absence explains the most failures is kept, if nearly every success has it and tries without it nearly never
    succeed. Last, a condition is dropped if it adds nothing once the others hold, or if tries without it then succeed."""
    cands = [("body", k) for k in range(T["Zb"].shape[1])] + [("world", r) for r in REGIONS]
    ep_fold = (T["ep"] * 2654435761 % 97) % 2                                   # two folds, by episode
    focal, conds = tries.copy(), []
    for depth in range(5):
        idx = np.flatnonzero(focal)
        y = succ[idx]
        if (~y).sum() < 3 or y.sum() < 5:
            break
        fold = ep_fold[idx]
        if min((~y[fold == 0]).sum(), (~y[fold == 1]).sum()) < 2 or min(y[fold == 0].sum(), y[fold == 1].sum()) < 3:
            fold = np.zeros(len(idx), int)                                       # too few for a split by episode: split the tries
            for v in (True, False):
                k = np.flatnonzero(y == v)
                fold[k[np.random.default_rng(depth).permutation(len(k))[::2]]] = 1
        yt = torch.tensor(y.astype(np.float32), device=dev)
        best = None
        for cand in cands:
            if any(c["cand"] == cand for c in conds):
                continue
            X = feats(T, cand, idx)
            pred = np.ones(len(idx), bool)
            for f in (0, 1):
                tr, te = fold != f, fold == f
                if y[tr].sum() < 3 or (~y[tr]).sum() < 1 or not te.any():
                    continue
                w, b, thr = fit(X[torch.tensor(tr, device=dev)], yt[torch.tensor(tr, device=dev)])
                with torch.no_grad():
                    pred[te] = (((X[torch.tensor(te, device=dev)] @ w).max(1).values + b) >= thr).cpu().numpy()
            rec, n_rej = pred[y].mean(), int((~pred[~y]).sum())
            p_not = y[~pred].mean() if (~pred).any() else 1.0
            if rec >= 0.95 and p_not <= 0.05 and n_rej >= 3:
                score = n_rej / (~y).sum() - 0.03 * (COST[cand[1]] if cand[0] == "world" else 0)
                if best is None or score > best[0]:
                    best = (score, cand, rec, n_rej / (~y).sum(), p_not, n_rej)
        if best is None:
            break
        w, b, thr = fit(feats(T, best[1], idx), yt)
        cond = dict(cand=best[1], w=w, b=b, thr=thr, held_out=dict(success_has_it=float(best[2]), failures_explained=float(best[3]),
                                                                   success_without_it=float(best[4]), n_explained=best[5]))
        conds.append(cond)
        focal[idx] = holds(T, cond, idx)
    idx = np.flatnonzero(tries)
    y = succ[idx]
    for c in conds:
        c["h"] = holds(T, c, idx)
    while True:
        drop = None
        for j, c in enumerate(conds):
            others = np.all([o["h"] for i, o in enumerate(conds) if i != j], 0) if len(conds) > 1 else np.ones(len(idx), bool)
            lack = others & ~c["h"]
            c["without_it_others_hold"] = dict(n=int(lack.sum()), success=float(y[lack].mean()) if lack.any() else None)
            c["tested"] = bool(lack.sum() >= 3)
            if lack.sum() == 0 or (lack.sum() >= 3 and y[lack].mean() > 0.05):
                drop = j
                break
        if drop is None:
            break
        conds.pop(drop)
    hold = np.all([c["h"] for c in conds], 0) if conds else np.ones(len(idx), bool)
    left = int((hold & ~y).sum())                       # failed tries no condition explains
    return conds, (float(y[hold].mean()) if hold.any() else None), left


# ---------------------------------------------------------------- truth, for scoring only
def truth(D):
    n = len(D["ep"])
    nxt = np.r_[D["ep"][1:] == D["ep"][:-1], False]
    gain = np.zeros((n, len(ACH)), bool)
    gain[:-1] = D["ach"][1:] > D["ach"][:-1]
    gain &= nxt[:, None]
    if BRACKET:                                         # over the try: an achievement gained by the step control is back
        e = ends(D)
        okb = (e < n) & (D["ep"][np.minimum(e, n - 1)] == D["ep"])
        gain = (D["ach"][np.minimum(e, n - 1)] > D["ach"]) & okb[:, None]
    fr, fc = 3 + D["face"][:, 1], 4 + D["face"][:, 0]
    fmat, fobj = D["mat"][np.arange(n), fr, fc], D["obj"][np.arange(n), fr, fc]
    near = D["mat"][:, 2:5, 3:6].reshape(n, 9)
    inv = {it: D["inv"][:, i] for i, it in enumerate(ITEMS)}
    R = {}
    for mat, info in C.collect.items():
        for item in info["receive"]:
            if mat not in K.ID:
                continue
            conds = {f"front is {mat}": ("world", (fmat == K.ID[mat]) & (fobj == 0), [K.ID[mat]])}
            conds.update({f"holds {k}": ("body", inv[k] >= v, ITEMS.index(k)) for k, v in info["require"].items()})
            conds[f"has room for {item}"] = ("body", inv[item] < 9, ITEMS.index(item))      # an inventory count stops at 9
            R[f"collect_{item}"] = dict(action=5, conds=conds)
    for name, info in C.place.items():
        where = [K.ID[m] for m in info["where"]]
        conds = {"front is free " + "/".join(info["where"]): ("world", np.isin(fmat, where) & (fobj == 0), where)}
        conds.update({f"holds {v} {k}": ("body", inv[k] >= v, ITEMS.index(k)) for k, v in info["uses"].items()})
        R[f"place_{name}"] = dict(action=ACTS.index(f"place_{name}"), conds=conds)
    for name, info in C.make.items():
        conds = {f"{u} within one cell": ("world", (near == K.ID[u]).any(1), [K.ID[u]]) for u in info["nearby"]}
        conds.update({f"holds {v} {k}": ("body", inv[k] >= v, ITEMS.index(k)) for k, v in info["uses"].items()})
        R[f"make_{name}"] = dict(action=ACTS.index(f"make_{name}"), conds=conds)
    R["eat_cow"] = dict(action=5, conds={"front is cow": ("world", fobj == 2, [K.ID["cow"]])})
    R["defeat_zombie"] = dict(action=5, conds={"front is zombie": ("world", fobj == 3, [K.ID["zombie"]])})
    R["defeat_skeleton"] = dict(action=5, conds={"front is skeleton": ("world", fobj == 4, [K.ID["skeleton"]])})
    if BRACKET:
        R["wake_up"] = dict(action=6, conds={"energy is not full": ("body", inv["energy"] < 9, ITEMS.index("energy"))})
    return R, gain


def agree(a, b):
    if b.sum() < 10 or (~b).sum() < 10:
        return None
    return float((a[b].mean() + (~a[~b]).mean()) / 2)


def auroc(s, y):
    if y.sum() < 5 or (~y).sum() < 5:
        return None
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


# ---------------------------------------------------------------- run
Dtr = load(["train"] + (["poke"] if DATA == "full" else []))
Dte = load(["test", "poke_test"])
if SEG:                                                 # card 196: "no control" is the inside of a stretch an action set off; truth kept for scoring
    import seg as SG
    for D_ in (Dtr, Dte):
        D_["G"] = np.concatenate([SG.frame_token(D_["obs"][i:i + 20000]) for i in range(0, len(D_["ep"]), 20000)])
    SEG_CUT = SG.cut_of(SG.step_change(Dtr["G"], Dtr["ep"], Dtr["pos"]), Dtr["ep"])
    for D_ in (Dtr, Dte):
        _, opened_, inside_ = SG.ends(SG.step_change(D_["G"], D_["ep"], D_["pos"]) > SEG_CUT, D_["ep"], D_["pos"])
        D_["sleep_true"], D_["sleep"] = D_["sleep"], inside_
    print(f"card 196 segments: cut {SEG_CUT:.4f}; stretches opened {int(opened_.sum())} on test; steps inside, learning {Dtr['sleep'].mean():.3f}"
          f" (true asleep {Dtr['sleep_true'].mean():.3f})", flush=True)
Ztr_w, Ztr_b = toks(Dtr)
Zte_w, Zte_b = toks(Dte)
if TOK == "truth":
    tau = 0.6
else:
    t = rng.integers(0, len(Ztr_w), 300000)
    tau = M.two_means(np.linalg.norm(Ztr_w[t, rng.integers(0, 62, len(t))] - Ztr_w[t, rng.integers(0, 62, len(t))], axis=-1))
Ttr, Tte = table(Dtr, Ztr_w, Ztr_b, tau), table(Dte, Zte_w, Zte_b, tau)
Rtr, gtr = truth(Dtr)
Rte, gte = truth(Dte)
effects = find_effects(Ttr, tau)
res = dict(seed=SEED, tokens=TOK, data=DATA, shots=SHOTS, tau=tau, steps=dict(learning=int(Ttr["n"]), test=int(Tte["n"])), statements={}, unmatched_effects=[])
print(f"learning steps {Ttr['n']}, test steps {Tte['n']}; effects found {len(effects)}; {time.time() - t0:.0f} s", flush=True)

mem_tok = None
if TOK == "z":                                          # what card 182's memory holds at the end of each test episode
    px_tr = M.step_distance(Dtr, M.world_tiles(Dtr), pixels=True)
    boil = float(np.exp(M.two_means(np.log(px_tr[~np.isnan(px_tr)] + 0.1))) - 0.1)
    del px_tr
    px = M.step_distance(Dte, M.world_tiles(Dte), pixels=True)
    dump = []
    M.run3(Dte, Zte_w, tau, np.nan_to_num(px, nan=1e9) < boil, see=~Dte["sleep"], dump=dump)
    mem_tok = (np.concatenate([d[0] for d in dump]), np.concatenate([d[1] for d in dump]))
    res["memory_tokens"] = int(len(mem_tok[1]))

tot = dict(learned=0, correct=0, truth=0, recovered=0)
export = []


def pack(e, name, conds, reliab):
    return dict(name=name, action=int(e["action"]), reliability=reliab, n=int(e["succ"].sum()), body=e["body"], front_after=e["front_after"], delayed=e.get("delayed", False),
                conds=[dict(kind=c["cand"][0], where=c["cand"][1], w=c["w"].cpu().numpy(), b=c["b"], thr=c["thr"]) for c in conds])


for e in effects:
    a = e["action"]
    tries = Ttr["ok"] & (Ttr["act"] == a)
    succ = e["succ"]
    # which of Crafter's interactions is this effect? (scoring only)
    best, name = 0.0, None
    for nm, r in Rtr.items():
        if r["action"] != a:
            continue
        g = gtr[:, ACH.index(nm)] & tries
        j = (g & succ).sum() / max((g | succ).sum(), 1)
        if j > best:
            best, name = j, nm
    if best < 0.7:
        res["unmatched_effects"].append(dict(action=ACTS[a], successes=int(succ.sum()), body_slots=[ITEMS[k] if k < 16 else k for k in e["slots"]],
                                             front_changes=e["front"], nearest=name, overlap=float(best)))
        if not SHOTS and DATA == "full":
            export.append(pack(e, None, *statement(Ttr, succ, tries)[:2]))
        continue
    if SHOTS:                                           # few-shot: this many successes, and failed tries in the same proportion
        s_idx, f_idx = np.flatnonzero(tries & succ), np.flatnonzero(tries & ~succ)
        if len(s_idx) < SHOTS:
            continue
        keep = np.r_[rng.choice(s_idx, SHOTS, replace=False), rng.choice(f_idx, min(len(f_idx), max(SHOTS, int(round(SHOTS * len(f_idx) / len(s_idx))))), replace=False)]
        tries = np.zeros_like(tries); tries[keep] = True
    conds, reliab, left_open = statement(Ttr, succ, tries)
    export.append(pack(e, name, conds, reliab))
    # score on the test episodes
    tt = Tte["ok"] & (Tte["act"] == a)
    idx = np.flatnonzero(tt)
    out_true = gte[idx, ACH.index(name)]
    H = [holds(Tte, c, idx) for c in conds]
    pred = np.stack(H, 1).all(1) if H else np.ones(len(idx), bool)
    tc = {k: v for k, v in Rte[name]["conds"].items()}
    ltr = np.flatnonzero(tries)
    contrast = {}                                       # learning tries that lack this condition while Crafter's others hold
    for k in tc:
        others = np.all([v[1][ltr] for kk, v in Rtr[name]["conds"].items() if kk != k], 0) if len(tc) > 1 else np.ones(len(ltr), bool)
        contrast[k] = int((others & ~Rtr[name]["conds"][k][1][ltr]).sum())
    testable = {k: v for k, v in tc.items() if contrast[k] >= 5 and agree(v[1][idx], v[1][idx]) is not None}
    rows, got = [], set()
    for c, h in zip(conds, H):
        ag = {k: agree(h, v[1][idx]) for k, v in tc.items() if v[0] == c["cand"][0] and agree(h, v[1][idx]) is not None}
        k_best = max(ag, key=ag.get) if ag else None
        okc = k_best is not None and ag[k_best] >= 0.9
        if okc and k_best in testable:
            got.add(k_best)
        row = dict(kind=c["cand"][0], where=(ITEMS[c["cand"][1]] if c["cand"][1] < 16 else f"slot {c['cand'][1]}") if c["cand"][0] == "body" else c["cand"][1],
                   matches=k_best, agreement=ag.get(k_best) if k_best else None, correct=bool(okc), tested=c["tested"], held_out=c["held_out"],
                   without_it_others_hold=c["without_it_others_hold"])
        if c["cand"][0] == "world" and mem_tok is not None and k_best is not None:
            with torch.no_grad():
                s = (torch.tensor(mem_tok[0], device=dev) @ c["w"]).cpu().numpy()
            row["memory_auroc"] = auroc(s, np.isin(mem_tok[1], tc[k_best][2]))
        rows.append(row)
    ba = agree(pred, out_true)
    eff = None
    if e.get("delayed"):                                # the token each changed slot shows when control is back, predicted from the token at the action
        e_te = np.minimum(Tte["end"][idx], Tte["n"] - 1)
        eff = {}
        for k, bef, aft in e["body"]:
            d0 = np.linalg.norm(Tte["Zb"][idx, k][:, None] - bef[None], axis=-1)
            hit = d0.min(1) < 0.02
            pr = aft[d0.argmin(1)]
            right = np.linalg.norm(pr - Tte["Zb"][e_te, k], axis=-1) < 0.02
            lens = e_te - idx
            eff[ITEMS[k] if k < 16 else str(k)] = dict(tries=int(len(idx)), token_seen_before=float(hit.mean()), token_after_predicted=float((hit & right).mean()),
                                                      slot_changed=float((np.linalg.norm(Tte["Zb"][e_te, k] - Tte["Zb"][idx, k], axis=-1) >= 0.02).mean()),
                                                      steps=dict(mean=float(lens.mean()), max=int(lens.max())))
    st = dict(delayed=bool(e.get("delayed")), effect_on_test=eff, lift=[(str(u), n_, round(r, 4), round(b, 5)) for u, n_, r, b in Ttr.get("lift", {}).get(a, [])] if e.get("delayed") else None, action=ACTS[a], overlap_with_interaction=float(best), learning=dict(tries=int(tries.sum()), successes=int((tries & succ).sum())),
              test=dict(tries=int(len(idx)), successes=int(out_true.sum())), conditions=rows, reliability=reliab,
              truth_conditions=list(tc), testable_truth=list(testable), contrast_in_learning=contrast, recovered=sorted(got), predicts_outcome_balanced=ba,
              unexplained_failures=left_open,
              action_only_balanced=0.5)
    res["statements"][name] = st
    tot["learned"] += len(rows); tot["correct"] += sum(r["correct"] for r in rows); tot["truth"] += len(testable); tot["recovered"] += len(got)
    if not QUIET:
        print(f"{name:20s} tries {st['learning']['tries']:5d} succ {st['learning']['successes']:5d} | reliability {reliab if reliab is None else round(reliab, 3)}"
              f" | predicts outcome on test {ba if ba is None else round(ba, 3)} ({len(idx)} tries, {int(out_true.sum())} succ)")
        for r in rows:
            print(f"      {'OK ' if r['correct'] else 'BAD'} {r['kind']:5s} {str(r['where']):14s} ~ {r['matches']} ({None if r['agreement'] is None else round(r['agreement'], 3)})"
                  f" explains {r['held_out']['failures_explained']:.2f} of failures; memory AUROC {r.get('memory_auroc') and round(r['memory_auroc'], 3)}; tested {r['tested']}")
        miss = [k for k in testable if k not in got]
        if True:
            print("      missed:", miss)
        print("      no contrast (tries lacking it while the others hold):", {k: contrast[k] for k in tc if k not in testable}, "| failed tries left unexplained:", left_open)
# ---- spoiler: what is near when the body is hurt (declared: a pain signal, the health count falling)
def hurt_of(D):
    return np.r_[D["inv"][1:, 0] < D["inv"][:-1, 0], False] & np.r_[D["ep"][1:] == D["ep"][:-1], False]


if not SHOTS:
    htr, hte = hurt_of(Dtr), hurt_of(Dte)
    sub = np.r_[np.flatnonzero(htr), rng.choice(np.flatnonzero(~htr & Ttr["ok"]), 6000, replace=False)]
    y = torch.tensor(htr[sub].astype(np.float32), device=dev)
    fold = ((Ttr["ep"][sub] * 2654435761 % 97) % 2)
    best = None
    for reg in ("near1", "near2", "view"):
        X = feats(Ttr, ("world", reg), sub)
        pred = np.zeros(len(sub), bool)
        for f in (0, 1):
            w, b, _ = fit(X[torch.tensor(fold != f, device=dev)], y[torch.tensor(fold != f, device=dev)])
            with torch.no_grad():
                pred[fold == f] = (((X[torch.tensor(fold == f, device=dev)] @ w).max(1).values + b) >= 0).cpu().numpy()
        ba = agree(pred, htr[sub])
        if best is None or ba > best[0] + 0.01:
            best = (ba, reg)
    w, b, _ = fit(feats(Ttr, ("world", best[1]), sub), y)
    te = np.flatnonzero(Tte["ok"] | hte)
    with torch.no_grad():
        sc = feats(Tte, ("world", best[1]), te) @ w
        pred, top = ((sc.max(1).values + b) >= 0).cpu().numpy(), sc.argmax(1).cpu().numpy()
    cls_top = Dte["cls"][:, M.M62][te][:, REGIONS[best[1]]][np.arange(len(te)), top]
    names_top = {K.NAMES[c]: int(n) for c, n in zip(*np.unique(cls_top[pred & hte[te]], return_counts=True))}
    spoil = dict(region=best[1], w=w.cpu().numpy(), b=b)
    res["spoiler"] = dict(region=best[1], held_out_balanced=float(best[0]), test_balanced=agree(pred, hte[te]), hurt_steps_test=int(hte[te].sum()),
                          warned_when_hurt=float(pred[hte[te]].mean()), false_alarm=float(pred[~hte[te]].mean()), best_token_when_hurt_and_warned=names_top)
    print("spoiler (the body is hurt):", res["spoiler"])
res["totals"] = dict(**tot, precision=tot["correct"] / max(tot["learned"], 1), recall=tot["recovered"] / max(tot["truth"], 1))
print("totals:", res["totals"])
print("effects with no interaction of Crafter's (overlap under 0.8):", [(u["action"], u["successes"], u["body_slots"], u["front_changes"], u["nearest"], round(u["overlap"], 2)) for u in res["unmatched_effects"]])
res["seconds"] = time.time() - t0
res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
print(f"{res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB, peak GPU {res['peak_gpu_gb']:.2f} GB")
if not SHOTS and DATA == "full":                         # card 184 reads these
    torch.save(dict(statements=export, spoiler=spoil, tau=tau, protos=[np.stack(list(p.values())) for p in Ttr["protos"]]),
               K.ROOT / "runs" / OUTD / f"statements_{TOK}_s{SEED}.pt")
json.dump(res, open(K.ROOT / "runs" / OUTD / f"learn_{TOK}_{DATA}{f'_shots{SHOTS}' if SHOTS else ''}_s{SEED}.json", "w"), indent=1)
