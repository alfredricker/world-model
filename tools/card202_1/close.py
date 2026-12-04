"""Card 202.1: System 1 chooses by its learned closeness. Training and the offline gate.

Card 202's network (state from body tokens, facing, the action before and the token bank read as a map), with no action
copied for a goal:
  closeness  d(phi(h, a), psi(g)), MRN: how far action a in state h leaves the agent from goal g (one token: a body
             token, a world token at an offset from the agent, or "ended").
    arm A    card 202's contrastive loss alone: which state-action pairs a goal followed.
    arm B    A, plus the same loss on the state with no action, V(h) = phi(h, none), and TMD's consistency term (its
             equation 14): d(phi(h, a), g) is pulled to d(V(h'), g) + log(1 / gamma), the next state's closeness one
             step on (the target is not trained through).
    arm sup  upper bound for the gate: a head told, from labels, which moves lower the distance in cells to the goal.
    arm td   card 202.2, closeness by propagation: c = exp(-d) is fitted to 1 when the goal holds in the next state and
             otherwise to gamma times the best c from the next state (over the actions the support head gives 2% or
             more there; the next state read by a slowly following copy of the network). Whether a goal holds is read
             from tokens. No contrastive term.
  support    pi0(a | h): the action the data took, with no goal. Acting only uses it to rule out actions never taken in
             like states (2% or more).
Goals in training are hindsight goals as in card 202, with the view cell of a world goal drawn nearer the agent more
often (weight 1 / (|dx| + |dy|)^2: goals are mostly about what the body can touch).

  bash tools/card181/run.sh 590 python tools/card202_1/close.py --arm A|B|sup [--read conv|sum] [--seed 0] [--secs 420]
      [--data learn2,dag1,...] [--init <ckpt>] [--tag x] [--zeta 0.1]
      -> runs/202.1/cl_<arm>_<read>[_tag]_s<seed>.{pt,json}      (the offline gate's measures on held-out recordings)
"""
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card202"))
import policy as PL  # noqa: E402
import prep2  # noqa: E402
from policy import K, NA, OFF, P, W, X, arg, mrn  # noqa: E402

ARM, ZETA = arg("--arm", "A"), float(arg("--zeta", 0.1))
SEED, SECS, TAG, B, GAMMA = PL.SEED, float(arg("--secs", 420)), PL.TAG, PL.B, PL.GAMMA
PL.READ = arg("--read", "conv")
PL.NEARON = False
dev = "cuda"
OUT = P.ROOT / "runs" / arg("--out", "202.1")            # card 202.2 writes to runs/202.2
NAME = f"cl_{ARM}_{PL.READ}{TAG}_s{SEED}"
TH_COS, TH_BODY, EMA, P_NEXT, P_FUT, P_END = float(arg("--thcos", 0.995)), 1e-2, 0.02, 0.2, 0.5, 0.05
HEAD = arg("--head", "mrn")               # post-gate diagnostic: "mlp" scores a state-action and a goal with a free network
NOHOLD = "--nohold" in sys.argv          # post-gate diagnostic of card 202.2: goals that already hold are not drawn
KINDS4 = ("tree", "stone", "water", "table")
MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]])          # actions 1..4: left, right, up, down
NB4 = np.flatnonzero(np.abs(OFF).sum(1) == 1)                     # the four view cells beside the agent
CELLW = 1.0 / np.abs(OFF).sum(1).astype(np.float64) ** 2
SIDE = 2 * W + 1


class Net(PL.Net):
    def __init__(s):
        super().__init__()
        s.dirh = PL.G201.mlp(PL.HID + PL.LAT, PL.HID, 4)          # arm sup only
        # arm td starts far from every goal (c about 0.05), so that nearness spreads outward from where goals hold;
        # starting near (c about 1) it would have to be unlearned one discount at a time
        s.qbias = nn.Parameter(torch.full((PL.LAT,), 3.0 if ARM == "td" and HEAD == "mrn" else 0.0))

        if HEAD == "mlp":
            s.chead = PL.G201.mlp(2 * PL.LAT, PL.HID, 1)

    def q(s, h, a):
        return super().q(h, a) + s.qbias

    def dist(s, x, y):
        """The distance of the closeness, c = exp(-d): MRN, or (diagnostic) a free network of the pair, started far."""
        if HEAD == "mlp":
            x, y = torch.broadcast_tensors(x, y)
            return F.softplus(s.chead(torch.cat([x, y], -1))[..., 0] + 3.0)
        return mrn(x, y)

    def goal_set(s, z):
        """A world token beside the agent: its four goals, one per neighbouring cell. z (m, 64) -> (m, 4, LAT)."""
        c = torch.as_tensor(NB4, device=z.device)
        return s.psi_world(z[:, None].expand(-1, 4, -1), c[None].expand(len(z), -1))

    def closeness(s, h, goals, acts=None):
        """h (m, HID), goals (m, G, LAT) -> (m, A): for each action the distance to the nearest goal of the set."""
        acts = torch.arange(NA, device=h.device) if acts is None else acts
        x = s.q(h[:, None].expand(-1, len(acts), -1), acts[None].expand(len(h), -1))      # (m, A, LAT)
        return s.dist(x[:, :, None], goals[:, None]).amin(-1)


def sample_goals(net, D, t, g):
    """As card 202's, with the view cell of a world goal drawn nearer the agent more often."""
    m = len(t)
    k = torch.empty(m, device=dev).geometric_(1 - GAMMA, generator=g).long()
    u = t + k
    past = u > D["lastidx_t"][t]
    isend = past & D["died_t"][t]
    valid = ~past | isend
    u = torch.minimum(u, D["lastidx_t"][t])
    typ = torch.where(isend, 2, torch.randint(0, 2, (m,), device=dev, generator=g))
    slot = D["used_idx"][torch.randint(0, len(D["used_idx"]), (m,), device=dev, generator=g)]
    cell = torch.multinomial(D["cellw"], m, replacement=True, generator=g)
    gb, gw = D["zbs"][u, slot].float(), D["zw"][u * 62 + cell].float()
    y = torch.where((typ == 0)[:, None], net.psi_body(gb, slot),
                    torch.where((typ == 1)[:, None], net.psi_world(gw, cell), net.gend[None].expand(m, -1)))
    same_b = (slot[:, None] == slot[None]) & ((gb[:, None] - gb[None]).abs().amax(-1) < 1e-3)
    same_w = (cell[:, None] == cell[None]) & ((gw[:, None] - gw[None]).abs().amax(-1) < 1e-3)
    ty = typ[:, None]
    dup = (ty == typ[None]) & torch.where(ty == 0, same_b, torch.where(ty == 1, same_w, torch.ones_like(same_b)))
    return y, typ, dup & ~torch.eye(m, dtype=torch.bool, device=dev), valid


def targets(D, t, kind):
    """Truth for scoring (and for arm sup): the nearest bank entries of a kind. -> dmin (m,) cells (inf: none in the
    bank), lowers (m, 4) which moves bring the nearest nearer, the token of one nearest entry, whether a nearest entry
    is in the current view, whether any entry of the kind is."""
    win = D["win"]
    e = (win[t.to(win.device), 0].to(dev) if win.device.type == "cpu" else win[t, 0]).long()         # (m, 625)
    ok = e >= 0
    ec = e.clamp(min=0)
    isk = ok & (D["clsflat"][ec // 62, ec % 62] == K.ID[kind])
    lin = torch.arange(SIDE * SIDE, device=dev)
    dx, dy = lin // SIDE - W, lin % SIDE - W
    dist = (dx.abs() + dy.abs()).float()
    big = torch.full((len(t), SIDE * SIDE), 1e9, device=dev)
    dk = torch.where(isk, dist[None], big)
    dmin, arg_ = dk.min(1)
    mv = MOVES.to(dev)
    dm = torch.stack([torch.where(isk, ((dx - mv[a, 0]).abs() + (dy - mv[a, 1]).abs()).float()[None], big).amin(1) for a in range(4)], 1)
    now = ok & (ec // 62 == t[:, None])
    z = D["zw"][ec.gather(1, arg_[:, None])[:, 0]].float()
    near_in_view = (isk & now & (dk == dmin[:, None])).any(1)
    return dmin, dm < dmin[:, None], z, near_in_view, (isk & now).any(1)


def losses(net, D, g):
    n = D["n"]
    t = torch.randint(0, n, (B,), device=dev, generator=g)
    r = torch.rand(B, device=dev, generator=g)
    cut = torch.exp(torch.rand(B, device=dev, generator=g) * math.log(1000.0)).long()
    keep_age = torch.where(r < PL.P_CLEAR, 0, torch.where(r < PL.P_CLEAR + PL.P_CUT, cut, 10 ** 6))
    pact = torch.where(torch.rand(B, device=dev, generator=g) < PL.P_NOACT, NA, D["pact"][t])
    h = net.state(D, t, pact, keep_age)
    act = D["act"][t]
    out = dict(bc=F.cross_entropy(net.policy(h, net.gnull[None].expand(B, -1)), act))
    if ARM == "sup":
        kind = KINDS4[int(torch.randint(0, 4, (1,), device=dev, generator=g))]
        dmin, lowers, z, _, _ = targets(D, t, kind)
        m = (dmin >= 2) & (dmin <= 12)
        if m.any():
            lg = net.dirh(torch.cat([h[m], net.goal_set(z[m]).mean(1)], -1))
            out["sup"] = F.binary_cross_entropy_with_logits(lg, lowers[m].float())
        return out
    if ARM == "td":
        out.update(td_loss(net, D, g, t, h, act, pact, keep_age))
        return out
    y, typ, dup, valid = sample_goals(net, D, t, g)
    v = torch.nonzero(valid)[:, 0]
    tgt = torch.arange(len(v), device=dev)
    x = net.q(h[v], act[v])
    d = mrn(x[None, :, :], y[v][:, None, :])                                                          # [goal i, state-action j]
    dupv = dup[v][:, v]
    out["nce"] = F.cross_entropy((-d).masked_fill(dupv, -1e9), tgt)
    if ARM == "B":
        none = torch.full((len(v),), NA, dtype=torch.long, device=dev)
        dv = mrn(net.q(h[v], none)[None, :, :], y[v][:, None, :])
        out["nce_v"] = F.cross_entropy((-dv).masked_fill(dupv, -1e9), tgt)
        tv = t[v]
        has = tv < D["lastidx_t"][tv]
        with torch.no_grad():                                                                         # the next state's closeness
            t1 = (tv + 1).clamp(max=n - 1)
            h1 = net.state(D, t1, torch.where(pact[v] == NA, NA, act[v]), keep_age[v])
            d1 = mrn(net.q(h1, none)[None, :, :], y[v].detach()[:, None, :]) - math.log(GAMMA)
        lt = torch.exp((d - d1).clamp(max=5.0)) - d
        w = (has[None, :] & ~dupv).float()
        out["cons"] = ZETA * (lt * w).sum() / w.sum().clamp(min=1)
        out["_gap"] = ((d - d1).abs() * w).sum().detach() / w.sum().clamp(min=1)
    return out


def td_goals(D, t, g, cands=4):
    """For transitions t -> t + 1: a goal each. Its token comes from the next state (P_NEXT), from later in the same
    episode (P_FUT, hindsight) or from any other recorded step. Each transition draws `cands` such goals and keeps one,
    rarer tokens more often (weight 1 / how many of the batch's candidates show the same token; no labels): otherwise
    most goals are grass beside the agent or a body token that never changes (card 202.2, data check 2).
    -> typ (0 body, 1 world, 2 "ended"), slot, cell, token."""
    m, n = len(t), D["n"]
    tt = t[:, None].expand(-1, cands).reshape(-1)
    M = len(tt)
    r = torch.rand(M, device=dev, generator=g)
    k = torch.empty(M, device=dev).geometric_(1 - GAMMA, generator=g).long()
    last = D["lastidx_t"][tt]
    u = torch.where(r < P_NEXT, torch.minimum(tt + 1, last), torch.where(r < P_NEXT + P_FUT, torch.minimum(tt + k, last),
                                                                         torch.randint(0, n, (M,), device=dev, generator=g)))
    typ = torch.randint(0, 2, (M,), device=dev, generator=g)
    slot = D["used_idx"][torch.randint(0, len(D["used_idx"]), (M,), device=dev, generator=g)]
    cell = torch.multinomial(D["cellw"], M, replacement=True, generator=g)
    tok = torch.where((typ == 0)[:, None], D["zbs"][u, slot].float(), D["zw"][u * 62 + cell].float())
    if cands > 1:
        now = goal_holds(D, tt, typ, slot, cell, tok) if NOHOLD else None      # asked only while the goal does not hold
        same_w = (tok @ tok.T > TH_COS) & (typ[:, None] == 1) & (typ[None] == 1)
        same_b = (torch.cdist(tok, tok, p=float("inf")) < TH_BODY) & (slot[:, None] == slot[None]) & (typ[:, None] == 0) & (typ[None] == 0)
        w = 1.0 / (same_w | same_b).sum(1).float().clamp(min=1)
        if NOHOLD:
            w = torch.where(now, w * 1e-6, w)
        pick = torch.multinomial(w.view(m, cands), 1, generator=g)[:, 0] + torch.arange(m, device=dev) * cands
        typ, slot, cell, tok = typ[pick], slot[pick], cell[pick], tok[pick]
    typ = torch.where(torch.rand(m, device=dev, generator=g) < P_END, 2, typ)
    return typ, slot, cell, tok


def goal_holds(D, t1, typ, slot, cell, tok):
    """Read from tokens: the goal's token is observed where the goal says in state t1. ("ended" never holds in a state.)"""
    hb = (D["zbs"][t1, slot].float() - tok).abs().amax(-1) < TH_BODY
    hw = (D["zw"][t1 * 62 + cell].float() * tok).sum(-1) > TH_COS
    return torch.where(typ == 0, hb, torch.where(typ == 1, hw, torch.zeros_like(hb)))


def embed_goal(net, typ, slot, cell, tok):
    return torch.where((typ == 0)[:, None], net.psi_body(tok, slot),
                       torch.where((typ == 1)[:, None], net.psi_world(tok, cell), net.gend[None].expand(len(typ), -1)))


def td_loss(net, D, g, t, h, act, pact, keep_age):
    n = D["n"]
    typ, slot, cell, tok = td_goals(D, t, g)
    last = D["lastidx_t"][t]
    has = t < last                                              # a next state was recorded
    died = ~has & D["died_t"][t]                                # the episode ended after this step
    t1 = (t + 1).clamp(max=n - 1)
    with torch.no_grad():
        hold = goal_holds(D, t1, typ, slot, cell, tok) & has
        h1 = TNET.state(D, t1, torch.where(pact == NA, NA, act), keep_age)
        q1 = TNET.q(h1[:, None].expand(-1, NA, -1), torch.arange(NA, device=dev)[None].expand(len(t), -1))
        d1 = TNET.dist(q1, embed_goal(TNET, typ, slot, cell, tok)[:, None])                           # (m, NA)
        p0 = torch.softmax(TNET.policy(h1, TNET.gnull[None].expand(len(t), -1)), 1)
        ok = (p0 >= 0.02) | (p0 == p0.amax(1, keepdim=True))
        c1 = torch.exp(-d1.masked_fill(~ok, 1e9).amin(1))
        target = torch.where(hold, torch.ones_like(c1), GAMMA * c1)
        target = torch.where(died, (typ == 2).float(), target)   # after the last step: only "ended" is reached
        w = (has | died).float()
    d = net.dist(net.q(h, act), embed_goal(net, typ, slot, cell, tok))
    ce = target * d - (1 - target) * torch.log((-torch.expm1(-d)).clamp(min=1e-6))
    return dict(td=(ce * w).sum() / w.sum().clamp(min=1), _hold=hold.float().mean(), _target=target.mean(), _c=torch.exp(-d).mean().detach())


TNET = None


def train(net, D):
    global TNET
    if ARM == "td":
        import copy
        TNET = copy.deepcopy(net).eval()
        for p_ in TNET.parameters():
            p_.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    g = torch.Generator(device=dev).manual_seed(SEED)
    t0, it, log = time.time(), 0, []
    while True:
        el = time.time() - t0
        if el > SECS:
            break
        for pg in opt.param_groups:
            pg["lr"] = 5e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * el / SECS)) * 0.95 + 0.05)
        out = losses(net, D, g)
        loss = sum(v for k, v in out.items() if not k.startswith("_"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if TNET is not None:
            with torch.no_grad():
                for pt, pn in zip(TNET.parameters(), net.parameters()):
                    pt.lerp_(pn, EMA)
        if it % 200 == 0:
            rec = dict(it=it, secs=round(el, 1), **{k: float(v.detach()) for k, v in out.items()})
            log.append(rec)
            print(" ".join(f"{k} {v:.4g}" for k, v in rec.items()), flush=True)
        it += 1
    return log, it


def attach(D):
    """What sampling and scoring need beyond card 202's prepare()."""
    D["cellw"] = torch.as_tensor(CELLW, device=dev).float()
    if "cls" in D:
        D["clsflat"] = torch.as_tensor(D["cls"].reshape(len(D["ep"]), -1)[:, X.C62].astype(np.int64), device=dev)


@torch.no_grad()
def offline(net, E, held, arm=None):
    """The gate's offline measures on held-out recordings: does the closeness point the way to a remembered token?"""
    arm = arm or ARM
    net.eval()
    idx = np.flatnonzero(held & (E["light"] >= 0.5) & ~E["sleep"])
    mv = torch.arange(1, 5, device=dev)
    rows = {k: [] for k in ("kind", "dmin", "chance", "hit", "hit_clear", "close", "inview", "anyview", "ep", "over")}
    for ki, kind in enumerate(KINDS4):
        for i in range(0, len(idx), 1024):
            t = torch.as_tensor(idx[i:i + 1024], device=dev)
            dmin, lowers, z, niv, anyv = targets(E, t, kind)
            m = (dmin >= 2) & (dmin <= 12)
            if not m.any():
                continue
            t, lowers, z = t[m], lowers[m], z[m]
            goals = net.goal_set(z)
            res = []
            for ka in (None, torch.zeros(len(t), dtype=torch.long, device=dev)):
                h = net.state(E, t, E["pact"][t], ka)
                if arm == "sup":
                    sc = -net.dirh(torch.cat([h, goals.mean(1)], -1))
                else:
                    sc = net.closeness(h, goals, mv)
                res.append(sc)
            pref, prefc = res[0].argmin(1), res[1].argmin(1)
            rows["kind"].append(np.full(len(t), ki)); rows["dmin"].append(dmin[m].cpu().numpy())
            rows["chance"].append(lowers.float().mean(1).cpu().numpy())
            rows["hit"].append(lowers.gather(1, pref[:, None])[:, 0].cpu().numpy())
            rows["hit_clear"].append(lowers.gather(1, prefc[:, None])[:, 0].cpu().numpy())
            rows["close"].append(res[0].amin(1).cpu().numpy())
            rows["over"].append((torch.exp(-res[0].amin(1)) > 1.1 * GAMMA ** (dmin[m] - 2)).cpu().numpy())
            rows["inview"].append(niv[m].cpu().numpy()); rows["anyview"].append(anyv[m].cpu().numpy())
            rows["ep"].append(E["ep"][t.cpu().numpy()])
    R = {k: np.concatenate(v) for k, v in rows.items()}

    def part(m):
        if m.sum() == 0:
            return None
        hm = R["hit"][m]
        ci = X.boot_ci(lambda ii: float(hm[ii].mean()), R["ep"][m], n_boot=300) if m.sum() > 50 else None
        return dict(steps=int(m.sum()), prefers_lowering_move=float(R["hit"][m].mean()), ci=ci, bank_cleared=float(R["hit_clear"][m].mean()),
                    chance=float(R["chance"][m].mean()), over_estimate=float(R["over"][m].mean()),
                    rank_corr=float(np.mean([X.spearman(R["close"][m & (R["kind"] == k)], R["dmin"][m & (R["kind"] == k)])
                                             for k in range(4) if (m & (R["kind"] == k)).sum() > 30])),
                    by_kind={KINDS4[k]: [float(R["hit"][m & (R["kind"] == k)].mean()), int((m & (R["kind"] == k)).sum())] for k in range(4) if (m & (R["kind"] == k)).any()},
                    by_distance={f"{lo}-{hi}": [float(R["hit"][m & (R["dmin"] >= lo) & (R["dmin"] <= hi)].mean()), int((m & (R["dmin"] >= lo) & (R["dmin"] <= hi)).sum())]
                                 for lo, hi in ((2, 3), (4, 6), (7, 12)) if (m & (R["dmin"] >= lo) & (R["dmin"] <= hi)).any()})
    inv, bank = R["inview"], ~R["anyview"]
    return dict(in_view=part(inv), bank_only=part(bank), all=part(np.ones(len(inv), bool)))


def load_net(name):
    global HEAD
    ck = torch.load(OUT / f"{name}.pt")
    HEAD = ck.get("head", "mrn")
    PL.READ, PL.NEARON, PL.BANK = ck["read"], False, "full"
    net = Net().to(dev)
    net.load_state_dict(ck["net"], strict=False)                  # card 202.1's checkpoints have no qbias (zero)
    if "qbias" not in ck["net"]:
        net.qbias.data.zero_()
    return net.eval(), ck


if __name__ == "__main__":
    t00 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.85)))
    torch.manual_seed(SEED); np.random.seed(SEED)
    INIT = arg("--init", None)
    ck0 = torch.load(OUT / f"{INIT}.pt") if INIT else None
    if ck0:
        PL.READ, HEAD = ck0["read"], ck0.get("head", "mrn")
    L = prep2.load(arg("--data", "learn2").split(","), SEED)
    stats = PL.prepare(L, ck0["stats"] if ck0 else None)
    attach(L)
    net = Net().to(dev)
    if ck0:
        net.load_state_dict(ck0["net"])
    log, iters = train(net, L)
    pool_t = torch.randint(0, L["n"], (4096,), device=dev)
    pool_s = L["used_idx"][torch.randint(0, len(L["used_idx"]), (4096,), device=dev)]
    gpool = dict(tok=L["zbs"][pool_t, pool_s].float().cpu(), slot=pool_s.cpu())                       # body tokens seen in the data
    torch.save(dict(net=net.state_dict(), stats=stats, seed=SEED, arm=ARM, read=PL.READ, gamma=GAMMA, head=HEAD, gpool=gpool, data=arg("--data", "learn2")), OUT / f"{NAME}.pt")
    nL, nepL = L["n"], int(L["ep"].max()) + 1
    del L
    torch.cuda.empty_cache()
    E = P.load("eval", SEED)
    PL.prepare(E, stats)
    attach(E)
    res = dict(arm=ARM, read=PL.READ, seed=SEED, secs=SECS, gamma=GAMMA, iters=iters, batch=B, zeta=ZETA, log=log, learn_steps=nL, learn_episodes=nepL,
               data=arg("--data", "learn2"), params=sum(p.numel() for p in net.parameters()))
    res["offline"] = offline(net, E, E["src"] < 2)
    res["seconds"] = time.time() - t00
    res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(res, open(OUT / f"{NAME}.json", "w"), indent=1)
    print(f"\n{NAME}: {iters} iterations on {nL} steps of {nepL} episodes, {res['seconds']:.0f} s, RAM {res['peak_ram_gb']:.1f} GB, GPU {res['peak_gpu_gb']:.1f} GB")
    print("offline:", json.dumps(res["offline"]))
