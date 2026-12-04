"""Card 203: one contrastive quasimetric distance d(s, g) over (frame tokens + a learned read of the token bank).

  state  s_t   the 18 scaled body tokens, the facing, and an additive read of the bank's 25 x 25 window around the
               agent: every entry (latest look and the look of the visit before) with its offset, its age and its
               token through one small network, summed. Entries of age 0 are the current view.
  goal   g     one token and what it is: (a) a body slot's token, (b) a world token with its offset from the agent,
               (c) "the episode has ended".
  distance     MRN (TMD's equation 9): d(x, y) = mean over K groups of max over M of relu(x - y), x = phi(s), y = psi(g).
  loss         TMD's equation 7: for each goal that did follow a state (k steps on, k geometric), that state against the
               batch's other states, f = -d. A state whose own goal equals this goal is left out of the denominator.

  --mode sup   the labelled upper bound and data check 2: the same state encoder with heads fitted on recorded
               steps-to-goal and on "ends within 10 / 30 steps".
  --bank frame the baseline without memory: only entries of age 0 are read (training and test).

  bash tools/card181/run.sh 400 python tools/card203/dist.py --mode nce --bank full --seed 0 [--secs 150]
      -> runs/203/<mode>_<bank>[_tag]_s<seed>.json, .pt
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as X  # noqa: E402
from data import K, OFF, P, W  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card201"))
import gated as G201  # noqa: E402   (prepare(): the body tokens' scaling)
import score as S  # noqa: E402

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
MODE, BANK, SEED = arg("--mode", "nce"), arg("--bank", "full"), int(arg("--seed", 0))
SECS, TAG, GAMMA = float(arg("--secs", 150)), arg("--tag", ""), float(arg("--gamma", 0.98))
B, LAT, MG = int(arg("--bs", 384)), int(arg("--lat", 256)), 8
dev = "cuda"
OUT = P.ROOT / "runs" / "203"
NAME = f"{MODE}_{BANK}{TAG}_s{SEED}"
PF = 2 + 4 * 5


def posfeat(xy):
    """Offsets in cells -> features: the offset over W and five octaves of sines and cosines."""
    q = xy.float() / W
    f = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0], device=xy.device)
    return torch.cat([q, G201.fourier(q, f).flatten(-2)], -1)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        lin = torch.arange((2 * W + 1) ** 2)
        s.register_buffer("wpos", posfeat(torch.stack([lin // (2 * W + 1) - W, lin % (2 * W + 1) - W], -1)))   # (625, PF)
        s.register_buffer("vpos", posfeat(torch.as_tensor(OFF)))                                               # (62, PF)
        s.register_buffer("agef", torch.tensor([1.0, 2.0, 4.0]))
        s.entry = G201.mlp(64 + PF + 8 + 1, 128, 129)
        s.zlin = nn.Linear(64, 128, bias=False)
        s.rnorm = nn.LayerNorm(128)
        s.slot_emb = nn.Embedding(18, 32)
        s.body = G201.mlp(64 + 32, 128, 128)
        s.bnorm = nn.LayerNorm(128)
        s.trunk = G201.mlp(128 + 128 + 2, 512, LAT)
        s.gbody = G201.mlp(64 + 32, 256, LAT)
        s.gworld = G201.mlp(64 + PF, 256, LAT)
        s.gend = nn.Parameter(torch.zeros(LAT))
        s.sup = G201.mlp(LAT, 256, 5)

    def read(s, D, steps, clear=False):
        e = D["win"][steps].long()                                                                   # (m, 2, 625)
        mask = e >= 0
        ec = e.clamp(min=0)
        age_steps = steps[:, None, None] - ec // 62
        if clear or BANK == "frame":
            mask = mask & (age_steps == 0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = D["zw"][ec]
            a = torch.log1p(age_steps.float()) / math.log(1000.0)
            agefeat = torch.cat([a[..., None], (a == 0)[..., None].float(), G201.fourier(a, s.agef)], -1)
            rank = torch.zeros_like(a); rank[:, 1] = 1
            feat = torch.cat([z, s.wpos[None, None].expand(len(steps), 2, -1, -1), agefeat, rank[..., None]], -1)
            o = s.entry(feat)
            u = (o[..., 1:] + s.zlin(z)) * (torch.sigmoid(o[..., :1]) * mask[..., None])
            r = u.sum((1, 2))
        return s.rnorm(r.float())

    def phi(s, D, steps, clear=False):
        b = s.body(torch.cat([D["zbs"][steps].float(), s.slot_emb.weight[None].expand(len(steps), -1, -1)], -1)).sum(1)
        return s.trunk(torch.cat([s.read(D, steps, clear), s.bnorm(b), D["face"][steps]], -1))

    def psi_body(s, tok, slot):
        return s.gbody(torch.cat([tok.float(), s.slot_emb(slot)], -1))

    def psi_world(s, tok, cell):
        return s.gworld(torch.cat([tok.float(), s.vpos[cell]], -1))


def mrn(x, y):
    """x: (..., LAT) states, y: (..., LAT) goals, broadcast -> d(x, y) >= 0."""
    d = torch.relu(x - y)
    return d.view(*d.shape[:-1], LAT // MG, MG).amax(-1).mean(-1)


def to_dev(D, T):
    D["lastidx_t"] = torch.as_tensor(T["lastidx"], device=dev)
    D["died_t"] = torch.as_tensor(T["died"], device=dev)


def nce_loss(net, D, g):
    n = D["n"]
    t = torch.randint(0, n, (3 * B,), device=dev, generator=g)
    k = torch.empty(3 * B, device=dev).geometric_(1 - GAMMA, generator=g).long()
    u = t + k
    past = u > D["lastidx_t"][t]
    isend = past & D["died_t"][t]
    keep = torch.nonzero(~past | isend)[:B, 0]
    t, u, isend = t[keep], torch.minimum(u, D["lastidx_t"][t])[keep], isend[keep]
    m = len(t)
    typ = torch.where(isend, 2, torch.randint(0, 2, (m,), device=dev, generator=g))
    slot = D["used_idx"][torch.randint(0, len(D["used_idx"]), (m,), device=dev, generator=g)]
    cell = torch.randint(0, 62, (m,), device=dev, generator=g)
    gb, gw = D["zbs"][u, slot].float(), D["zw"][u * 62 + cell].float()
    y = torch.where((typ == 0)[:, None], net.psi_body(gb, slot),
                    torch.where((typ == 1)[:, None], net.psi_world(gw, cell), net.gend[None].expand(m, -1)))
    x = net.phi(D, t)
    logit = -mrn(x[None, :, :], y[:, None, :])                                                       # [goal i, state j]
    same_b = (slot[:, None] == slot[None]) & ((gb[:, None] - gb[None]).abs().amax(-1) < 1e-3)
    same_w = (cell[:, None] == cell[None]) & ((gw[:, None] - gw[None]).abs().amax(-1) < 1e-3)
    ty = typ[:, None]
    dup = (ty == typ[None]) & torch.where(ty == 0, same_b, torch.where(ty == 1, same_w, torch.ones_like(same_b)))
    dup = dup & ~torch.eye(m, dtype=torch.bool, device=dev)
    ce = F.cross_entropy(logit.masked_fill(dup, -1e9), torch.arange(m, device=dev), reduction="none")
    out = dict(nce=ce.mean())
    for i, nm in enumerate(("body", "world", "end")):
        if (typ == i).any():
            out[f"_{nm}"] = ce[typ == i].mean().detach()
    return out


def sup_targets(D, T):
    y = np.stack([np.log1p(np.nan_to_num(T[f"to_{g}"], nan=0.0)) for g in X.GOALS], 1)
    ok = np.stack([~np.isnan(T[f"to_{g}"]) for g in X.GOALS], 1)
    D["sup_y"], D["sup_ok"] = torch.as_tensor(y, device=dev).float(), torch.as_tensor(ok, device=dev)
    D["sup_end"] = torch.as_tensor(np.stack([T["ttd"] <= 10, T["ttd"] <= 30], 1), device=dev).float()


def sup_loss(net, D, g):
    t = torch.randint(0, D["n"], (B,), device=dev, generator=g)
    o = net.sup(net.phi(D, t))
    ok = D["sup_ok"][t]
    reg = ((o[:, :3] - D["sup_y"][t]) ** 2 * ok).sum() / ok.sum().clamp(min=1)
    pw = torch.tensor([30.0, 10.0], device=dev)
    return dict(steps_to_goal=reg, ends=F.binary_cross_entropy_with_logits(o[:, 3:], D["sup_end"][t], pos_weight=pw))


def train(net, D):
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    g = torch.Generator(device=dev).manual_seed(SEED)
    t0, it, log = time.time(), 0, []
    fn = nce_loss if MODE == "nce" else sup_loss
    while True:
        el = time.time() - t0
        if el > SECS:
            break
        for pg in opt.param_groups:
            pg["lr"] = 5e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * el / SECS)) * 0.95 + 0.05)
        out = fn(net, D, g)
        loss = sum(v for k, v in out.items() if not k.startswith("_"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if it % 100 == 0:
            rec = dict(it=it, secs=round(el, 1), **{k: float(v.detach()) for k, v in out.items()})
            log.append(rec)
            print(" ".join(f"{k} {v:.4g}" for k, v in rec.items()), flush=True)
        it += 1
    return log, it


@torch.no_grad()
def phi_all(net, D, clear=False, sel=None):
    idx = torch.arange(D["n"], device=dev) if sel is None else torch.as_tensor(sel, device=dev)
    return torch.cat([net.phi(D, idx[i:i + 1024], clear) for i in range(0, len(idx), 1024)])


@torch.no_grad()
def dist_to(Phi, Y):
    """Phi: (n, LAT), Y: (g, LAT) -> (n, g)"""
    return torch.cat([mrn(Phi[i:i + 2048, None], Y[None]) for i in range(0, len(Phi), 2048)])


def evaluate(net, L, E, TL, TE):
    res = {}
    net.eval()
    held = E["src"] < 2
    ep = E["ep"]
    PhiE = phi_all(net, E)
    with torch.no_grad():
        o = net.sup(PhiE).cpu().numpy() if MODE == "sup" else None
        # goals given as examples from the learning recordings (C1): one body token each; a table token at any view cell
        ex = {}
        for g in ("wood_pickaxe", "stone_pickaxe"):
            t = int(np.flatnonzero(L["inv"][:, X.SLOT[g]] > 0)[0])
            ex[g] = net.psi_body(L["zbs"][t, X.SLOT[g]][None], torch.tensor([X.SLOT[g]], device=dev))
        tt, rr, cc = np.nonzero((L["cls"] == K.ID["table"]) & (L["light"] >= 0.8)[:, None, None])
        j = int(np.flatnonzero(X.C62 == rr[0] * 9 + cc[0])[0])
        ztab = L["zw"][int(tt[0]) * 62 + j]
        ex["table"] = net.psi_world(ztab[None].expand(62, -1), torch.arange(62, device=dev))
        Gb = np.load(OUT / f"G_s{SEED}.npy")
        YG = torch.cat([net.psi_body(L["zbs"][torch.as_tensor(Gb[:, 1], device=dev), torch.as_tensor(Gb[:, 0], device=dev)],
                                     torch.as_tensor(Gb[:, 0], device=dev)), net.gend[None]])
    if MODE == "nce":
        dgoal = {g: dist_to(PhiE, y).amin(1).cpu().numpy() for g, y in ex.items()}
        dend = dist_to(PhiE, net.gend[None])[:, 0].cpu().numpy()
    else:
        dgoal = {g: o[:, i] for i, g in enumerate(X.GOALS)}

    # bar 1: closeness within an inventory stage
    b1 = {}
    for g in X.GOALS:
        sc = X.stage_corr(dgoal[g], TE, E, g, held)
        base = X.stage_corr(TE["since_stage"].astype(float), TE, E, g, held)
        b1[g] = dict(stages={str(k): dict(corr=v[0], steps=v[1], since_stage=base[k][0]) for k, v in sc.items()},
                     mean=float(np.mean([v[0] for v in sc.values()])), since_stage_abs=float(np.mean([abs(v[0]) for v in base.values()])))
    b1["mean"] = float(np.mean([v["corr"] for g in X.GOALS for v in b1[g]["stages"].values()]))
    b1["since_stage_abs"] = float(np.mean([abs(v["since_stage"]) for g in X.GOALS for v in b1[g]["stages"].values()]))
    res["bar1"] = b1
    if MODE == "nce" and BANK == "full":                # the counterfactual: the same state with the bank cleared
        cf = {}
        for name, cid, goal in (("table", K.ID["table"], "table"), ("stone", K.ID["stone"], "stone_pickaxe")):
            m = np.flatnonzero(X.remembered(E, cid) & held & ~np.isnan(TE[f"to_{goal}"]))
            dc = dist_to(phi_all(net, E, clear=True, sel=m), ex[goal]).amin(1).cpu().numpy()
            shift = dc - dgoal[goal][m]
            cf[name] = dict(steps=int(len(m)), share_up=float((shift > 0).mean()), median_shift=float(np.median(shift)),
                            median_ci=_boot(lambda ix: float(np.median(shift[ix])), ep[m], np.arange(len(m))),
                            d_full_median=float(np.median(dgoal[goal][m])))
            cf[name + "_shift"] = shift
        allshift = np.concatenate([cf.pop("table_shift"), cf.pop("stone_shift")])
        cf["pooled_share_up"] = float((allshift > 0).mean())
        res["bar1"]["counterfactual"] = cf

    # bar 2: early end
    base = np.load(OUT / f"base_end_s{SEED}.npz")
    b2 = {}
    for i, split in enumerate(("test", "neglect_test")):
        m = E["src"] == i
        for kk, col in ((10, 3), (30, 4)):
            y = TE["ttd"] <= kk
            score = -dend if MODE == "nce" else o[:, col]
            r = dict(model=S.auroc(score[m], y[m]))
            for bn in ("health", "health_vitals"):
                bs = base[f"{bn}_{kk}"]
                r[bn] = S.auroc(bs[m], y[m])
                idx = np.flatnonzero(m)
                r[f"diff_ci_{bn}"] = _boot(lambda ix: S.auroc(score[ix], y[ix]) - S.auroc(bs[ix], y[ix]) if y[ix].any() else float("nan"), ep, idx)
            b2[f"{split}_{kk}"] = r
    res["bar2"] = b2

    if MODE == "nce":
        # bar 3: distance jumps at body-token changes
        Dall = dist_to(PhiE, YG)
        J = torch.zeros_like(Dall)
        J[1:] = (Dall[1:] - Dall[:-1]).abs()
        ev = np.zeros(E["n"], bool)
        for k in P.EVENTS:
            ev |= E[f"ev_{k}"]
        ch = (ev | E["ev_other_body"]) & held & (E["tin"] > 0)
        body_change = S.change_signal(E)[0]
        Jmax, Jmean, Jend = J.amax(1).cpu().numpy(), J.mean(1).cpu().numpy(), J[:, -1].cpu().numpy()
        b3 = dict(changes=int(ch.sum()), listed=int((ev & ch).sum()),
                  auroc_Jmax=S.auroc(Jmax[ch], ev[ch]), auroc_Jmean=S.auroc(Jmean[ch], ev[ch]), auroc_Jend=S.auroc(Jend[ch], ev[ch]),
                  auroc_body_change=S.auroc(body_change[ch], ev[ch]))
        unl = E["ev_other_body"] & ch
        b3["by_class"] = {k: dict(n=int((E[f"ev_{k}"] & ch).sum()),
                                  auroc_vs_unlisted=S.auroc(np.r_[Jmax[E[f"ev_{k}"] & ch], Jmax[unl]],
                                                            np.r_[np.ones(int((E[f"ev_{k}"] & ch).sum()), bool), np.zeros(int(unl.sum()), bool)]),
                                  median_J=float(np.median(Jmax[E[f"ev_{k}"] & ch])) if (E[f"ev_{k}"] & ch).any() else None) for k in P.EVENTS}
        b3["median_J_unlisted"] = float(np.median(Jmax[unl]))
        b3["ci_Jmax"] = _boot(lambda ix: S.auroc(Jmax[ix], ev[ix]), ep, np.flatnonzero(ch), 200)
        res["bar3"] = b3
        # the night (diagnostic): does the distance to the end read a closed pocket in the dark
        dark = (E["light"] < 0.3) & held
        s = TE["sealed"]
        res["night"] = dict(dark_steps=int(dark.sum()), sealed=int((dark & s).sum()),
                            auroc_sealed_by_dend=S.auroc(dend[dark], s[dark]),
                            dend_median=dict(day=float(np.median(dend[held & (E["light"] >= 0.8)])), dark_sealed=float(np.median(dend[dark & s])),
                                             dark_open=float(np.median(dend[dark & ~s]))),
                            auroc_end30_dark=S.auroc(-dend[dark], TE["ttd"][dark] <= 30),
                            auroc_end30_dark_health=S.auroc(base["health_30"][dark], TE["ttd"][dark] <= 30),
                            auroc_end30_dark_health_vitals=S.auroc(base["health_vitals_30"][dark], TE["ttd"][dark] <= 30))
        # irreversibility (diagnostic): 10 steps after a slot changes, the distance back to its old token
        zb = E["zbs"].float()
        chg = ((zb[1:] - zb[:-1]).abs().amax(-1) > 1e-3).cpu().numpy()                               # (n-1, 18): slot changes at t+1
        tt, ss = np.nonzero(chg)
        tt = tt + 1
        okc = (E["tin"][tt] > 0) & held[tt] & (TE["lastidx"][tt] - tt >= 10)
        tt, ss = tt[okc], ss[okc]
        rng = np.random.default_rng(0)
        pick = rng.choice(len(tt), min(len(tt), 4000), replace=False)
        tt, ss = tt[pick], ss[pick]
        old = zb[torch.as_tensor(tt - 1, device=dev), torch.as_tensor(ss, device=dev)]
        with torch.no_grad():
            dback = mrn(PhiE[torch.as_tensor(tt + 10, device=dev)], net.psi_body(old, torch.as_tensor(ss, device=dev))).cpu().numpy()
        never = np.zeros(len(tt), bool)
        zbn = zb.cpu().numpy()
        for i, (t, sl) in enumerate(zip(tt, ss)):
            fut = zbn[t:TE["lastidx"][t] + 1, sl]
            never[i] = not (np.abs(fut - zbn[t - 1, sl]).max(-1) < 1e-3).any()
        res["irreversible"] = dict(changes=int(len(tt)), never_undone=float(never.mean()), auroc=S.auroc(dback, never))
        # cost of one step: the state and its distance to every goal of G
        steps = torch.arange(1000, 1300, device=dev)
        with torch.no_grad():
            for rep in range(2):
                torch.cuda.synchronize(); t0 = time.time()
                for i in range(len(steps)):
                    mrn(net.phi(E, steps[i:i + 1])[:, None], YG[None])
                torch.cuda.synchronize()
                res["ms_per_step"] = (time.time() - t0) / len(steps) * 1000
        np.savez(OUT / f"{NAME}_scores.npz", dend=dend, Jmax=Jmax, **{f"d_{g}": v for g, v in dgoal.items()})
    else:
        # upper bound 3: listed against unlisted body-token changes, from the body tokens of the two frames (labels)
        def pairs(D):
            ev = np.zeros(D["n"], bool)
            for k in P.EVENTS:
                ev |= D[f"ev_{k}"]
            ch = np.flatnonzero((ev | D["ev_other_body"]) & (D["tin"] > 0))
            t = torch.as_tensor(ch, device=dev)
            return torch.cat([D["zbs"][t].float().flatten(1), D["zbs"][t - 1].float().flatten(1)], 1), ev[ch], ch
        Xa, ya, _ = pairs(L)
        Xb, yb, chb = pairs(E)
        clf = G201.mlp(Xa.shape[1], 256, 1).to(dev)
        opt = torch.optim.Adam(clf.parameters(), 1e-3)
        yat = torch.as_tensor(ya, device=dev).float()
        for _ in range(1500):
            i = torch.randint(0, len(Xa), (2048,), device=dev)
            loss = F.binary_cross_entropy_with_logits(clf(Xa[i])[:, 0], yat[i])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            sc = clf(Xb)[:, 0].cpu().numpy()
        hb = held[chb]
        res["bar3_upper"] = dict(auroc=S.auroc(sc[hb], yb[hb]), changes=int(hb.sum()))
    return res


def _boot(fn, ep, idx, n_boot=300):
    """95% interval of fn(indices) over episodes resampled with replacement; idx are the steps used, ep their episodes
    (ep is indexed by idx when it is as long as the whole set, else it is parallel to idx)."""
    e = ep[idx] if len(ep) != len(idx) else ep
    rng = np.random.default_rng(0)
    eps = np.unique(e)
    by = {k: idx[e == k] for k in eps}
    v = []
    for _ in range(n_boot):
        x = fn(np.concatenate([by[k] for k in rng.choice(eps, len(eps))]))
        if x == x:
            v.append(x)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


if __name__ == "__main__":
    t00 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.5)))
    torch.manual_seed(SEED); np.random.seed(SEED)
    L = P.load("learn", SEED)
    TL = X.truth(L)
    stats = G201.prepare(L)
    L["used_idx"] = torch.nonzero(L["slot_used"])[:, 0]
    to_dev(L, TL)
    sup_targets(L, TL)
    net = Net().to(dev)
    log, iters = train(net, L)
    E = P.load("eval", SEED)
    TE = X.truth(E)
    G201.prepare(E, stats)
    res = dict(mode=MODE, bank=BANK, seed=SEED, secs=SECS, gamma=GAMMA, iters=iters, batch=B, log=log,
               params=sum(p.numel() for p in net.parameters()))
    res.update(evaluate(net, L, E, TL, TE))
    res["seconds"] = time.time() - t00
    res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(res, open(OUT / f"{NAME}.json", "w"), indent=1)
    torch.save(net.state_dict(), OUT / f"{NAME}.pt")
    b1 = res["bar1"]
    print(f"\n{NAME}: {iters} iterations, {res['seconds']:.0f} s, RAM {res['peak_ram_gb']:.1f} GB, GPU {res['peak_gpu_gb']:.1f} GB")
    print("bar 1 within-stage rank correlation: mean", round(b1["mean"], 3), {g: round(b1[g]["mean"], 3) for g in X.GOALS},
          "| steps since the stage began (abs)", round(b1["since_stage_abs"], 3))
    if "counterfactual" in b1:
        print("  bank cleared:", json.dumps(b1["counterfactual"]))
    print("bar 2:", json.dumps({k: {a: (round(b, 3) if isinstance(b, float) else [round(x, 3) for x in b]) for a, b in v.items()} for k, v in res["bar2"].items()}))
    for k in ("bar3", "bar3_upper", "night", "irreversible", "ms_per_step"):
        if k in res:
            print(k + ":", json.dumps(res[k]))
