"""Card 208: the one-step model on tokens. T(state, action) -> the change of the agent's pose, the next token at every
position of the map, the next token of every body slot.

The state is card 202's (view tokens at their offsets and the bank read as a 25 x 25 map through convolutions, body
tokens, facing, the action before). The action is joined to every position of the map (DINO-WM). The world is predicted
in the frame of the current pose: a position's next token is its last-seen token plus a learned change (declared
default: nothing changes). The imagined next view is those tokens read around the predicted pose.

  --target tok   the encoder's tokens (the card's model)        --target lab   the simulator's labels (gate: upper bound)
  --noact        the action withheld (gate: trivial baseline)
  --baselines <ckpt>   nothing-changes, every-move-goes-through and the true next tokens, scored by the same measures

  MEMMAX=24G bash tools/card181/run.sh 590 python tools/card208/step.py --seed 0 [--secs 400] [--target lab] [--noact]
      -> runs/208/t_<target>[_noact]_s<seed>.{json,pt}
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

if "--read" not in sys.argv:
    sys.argv += ["--read", "conv"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card202"))
import policy as PL  # noqa: E402
import prep2  # noqa: E402
from policy import G201, K, NA, OFF, P, W, X, arg, dev  # noqa: E402
import check208 as DC  # noqa: E402

TARGET, NOACT, BASE = arg("--target", "tok"), "--noact" in sys.argv, arg("--baselines", None)
PLAIN = "--plain" in sys.argv      # diagnostic after the gate: every target weighs the same (no averaging of changed targets apart)
SEED, SECS, TAG, B = PL.SEED, float(arg("--secs", 400)), PL.TAG, int(arg("--bs", 256))
OUT = P.ROOT / "runs" / "208"
NAME = f"t_{TARGET}{'_noact' if NOACT else ''}{TAG}_s{SEED}"
TH, THB, NCLS, NCNT, SIDE, C = 0.995, 1e-2, 24, 10, 2 * W + 1, PL.CW
KINDS4 = ("tree", "stone", "water", "table")
OFFT = torch.as_tensor(OFF, device=dev).long()                    # (62, 2) view cell -> offset
NB4 = torch.as_tensor(np.flatnonzero(np.abs(OFF).sum(1) == 1), device=dev)
D5 = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]] + [[0, 0]] * 12, device=dev)   # the shift a free move makes (scoring only)
CELL = torch.as_tensor(DC.CELL, device=dev)                       # [dx + 4, dy + 3] -> view cell
ACTK = {"do": [5], "sleep": [6], "place": [7, 8, 9, 10], "make": list(range(11, 17))}


def mapi(dx, dy):
    return (dx + W) * SIDE + (dy + W)


class Net(PL.Net):
    def __init__(s):
        super().__init__()
        ow, ob = (64, 64) if TARGET == "tok" else (NCLS, NCNT)
        s.aemb = nn.Embedding(NA, 32)
        s.hproj = nn.Linear(PL.HID + 32, C)
        s.tin = nn.Conv2d(2 * C + PL.PF, C, 1)
        s.tblocks = nn.ModuleList([nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.ReLU(), nn.Conv2d(C, C, 3, padding=1)) for _ in range(2)])
        s.wout = nn.Sequential(nn.Conv2d(C, 128, 1), nn.ReLU(), nn.Conv2d(128, ow, 1))
        s.posehead = G201.mlp(PL.HID + 32, PL.HID, 4)             # shift (2), next facing (2)
        s.bodyhead = G201.mlp(PL.HID + 32 + 64 + 32, PL.HID, ob)

    def encode(s, D, t):
        """-> the map's features (m, C, 25, 25), the state h, each position's last-seen token, whether it has one, its entry."""
        win = D["win"]
        e = (win[t.to(win.device)].to(dev) if win.device.type == "cpu" else win[t]).long()
        mask = e >= 0
        ec = e.clamp(min=0)
        age = t[:, None, None] - ec // 62
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = D["zw"][ec]
            a = torch.log1p(age.float()) / math.log(1000.0)
            mf = mask[..., None].float()
            f = torch.cat([s.zp(z) * mf, a[..., None] * mf, ((age == 0)[..., None] & mask[..., None]).float(), mf], -1)
            x = f.permute(0, 1, 3, 2).reshape(len(t), 2 * 43, SIDE, SIDE)
            x = s.cin(x)
            for blk in s.cblocks:
                x = torch.relu(x + blk(x))
            r = torch.cat([x[:, :, W - 1:W + 2, W - 1:W + 2].flatten(1), x.amax((2, 3))], 1)
        zbs = D["zbs"][t].float()
        b = s.body(torch.cat([zbs, s.slot_emb.weight[None].expand(len(t), -1, -1)], -1)).sum(1)
        h = s.trunk(torch.cat([s.cnorm(r.float()), s.bnorm(b), D["face"][t], s.act_emb(D["pact"][t])], -1))
        return dict(x=x.float(), h=h, z0=z[:, 0].float() * mask[:, 0, :, None], m0=mask[:, 0], e0=e[:, 0], age0=age[:, 0], zbs=zbs, t=t)

    def heads(s, S, act):
        m = len(act)
        ae = s.aemb(act)
        if NOACT:
            ae = torch.zeros_like(ae)
        ha = torch.cat([S["h"], ae], -1)
        pos = s.wpos.T.reshape(1, PL.PF, SIDE, SIDE).expand(m, -1, -1, -1)
        y = s.tin(torch.cat([S["x"], s.hproj(ha)[:, :, None, None].expand(-1, -1, SIDE, SIDE), pos], 1))
        for blk in s.tblocks:
            y = torch.relu(y + blk(y))
        o = s.wout(y).flatten(2).transpose(1, 2)                  # (m, 625, 64 or NCLS)
        bo = s.bodyhead(torch.cat([ha[:, None].expand(-1, 18, -1), S["zbs"], s.slot_emb.weight[None].expand(m, -1, -1)], -1))
        if TARGET == "tok":
            o = F.normalize(S["z0"] + o, dim=-1)
            bo = S["zbs"] + bo
        return o, s.posehead(ha), bo


def attach(D):
    """What training and scoring need beyond card 202's prepare(). The shift comes from the stored pose, or (own play,
    where the pose was not stored) from how the bank's entries move, which the data check found equal on every step."""
    n = D["n"]
    ep = D["ep"]
    nxt = np.r_[ep[1:] == ep[:-1], False]
    D["nxt"] = torch.as_tensor(nxt, device=dev)
    if "pos" in D:
        sh = np.r_[D["pos"][1:].astype(int) - D["pos"][:-1].astype(int), [[0, 0]]]
        sh[~nxt] = 0
        D["shift"] = torch.as_tensor(sh, device=dev).long()
    else:
        D["shift"] = torch.zeros(n, 2, dtype=torch.long, device=dev)
        t = torch.as_tensor(np.flatnonzero(nxt))
        for i in range(0, len(t), 4000):
            D["shift"][t[i:i + 4000].to(dev)] = DC.shift_from_bank(D["win"].cpu(), t[i:i + 4000])[0]
    D["dark"] = torch.as_tensor(D["light"] < 0.5, device=dev)
    D["sleepb"] = torch.as_tensor(D["sleep"].astype(bool), device=dev)
    if "mat" in D:
        cls = np.where(D["obj"] > 0, 12 + D["obj"], D["mat"])
        D["clsflat"] = torch.as_tensor(cls.reshape(n, -1)[:, X.C62].astype(np.int64), device=dev)
        D["matflat"] = torch.as_tensor(D["mat"].reshape(n, -1)[:, X.C62].astype(np.int64), device=dev)
        D["invt"] = torch.as_tensor(D["inv"].astype(np.int64), device=dev).clamp(0, NCNT - 1)
    D["facel"] = D["face"].long()


def next_targets(D, t):
    """The 62 world tokens seen at t+1, and the map position (in the frame of step t) each of them stands at."""
    s = D["shift"][t]
    idx = mapi(OFFT[None, :, 0] + s[:, None, 0], OFFT[None, :, 1] + s[:, None, 1])
    return idx, D["zw"].view(-1, 62, 64)[t + 1].float()


def gmean(l, m):
    return (l * m).sum() / m.sum().clamp(min=1)


def loss_fn(net, D, t):
    act = D["act"][t]
    S = net.encode(D, t)
    o, pose, bo = net.heads(S, act)
    idx, ztgt = next_targets(D, t)
    e_at = S["e0"].gather(1, idx)
    seen = e_at >= 0
    if TARGET == "tok":
        pred = o.gather(1, idx[..., None].expand(-1, -1, 64))
        l = (pred - ztgt).pow(2).sum(-1)
        ch = seen & ((S["z0"].gather(1, idx[..., None].expand(-1, -1, 64)) * ztgt).sum(-1) < TH)
        tb = D["zbs"][t + 1].float()
        lb = (bo - tb).pow(2).sum(-1)
        chb = (tb - S["zbs"]).abs().amax(-1) > THB
        used = D["slot_used"][None].expand_as(chb)
    else:
        ctgt = D["clsflat"][t + 1]
        l = F.cross_entropy(o.gather(1, idx[..., None].expand(-1, -1, NCLS)).reshape(-1, NCLS), ctgt.reshape(-1), reduction="none").view_as(ctgt)
        ec = e_at.clamp(min=0)
        ch = seen & (D["clsflat"][ec // 62, ec % 62] != ctgt)
        tb = D["invt"][t + 1]
        lb = F.cross_entropy(bo[:, :16].reshape(-1, NCNT), tb.reshape(-1), reduction="none").view_as(tb)
        chb = tb != D["invt"][t]
        used = torch.ones_like(chb)
    lw = gmean(l, seen & ~ch) + gmean(l, ch) + gmean(l, ~seen)
    lbody = gmean(lb, used & ~chb) + gmean(lb, used & chb)
    if PLAIN:
        lw, lbody = l.mean() * 62, gmean(lb, used) * 16           # summed over a step's targets, averaged over steps
    sh = D["shift"][t]
    lp = (pose - torch.cat([sh.float(), D["face"][t + 1]], -1)).pow(2).sum(-1)
    mv = (act >= 1) & (act <= 4)
    blk = mv & (sh == 0).all(1)
    lpose = gmean(lp, ~mv) + gmean(lp, mv & ~blk) + gmean(lp, blk)
    if PLAIN:
        lpose = lp.mean()
    return lw + lbody + lpose, {k: float(v.detach()) for k, v in dict(world=lw, w_changed=gmean(l, ch), body=lbody, pose=lpose, pose_blocked=gmean(lp, blk)).items()}


def train(net, D):
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    g = torch.Generator(device=dev).manual_seed(SEED)
    valid = torch.nonzero(D["nxt"])[:, 0]
    t0, it, log = time.time(), 0, []
    while True:
        el = time.time() - t0
        if el > SECS:
            break
        for pg in opt.param_groups:
            pg["lr"] = 5e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * el / SECS)) * 0.95 + 0.05)
        t = valid[torch.randint(0, len(valid), (B,), device=dev, generator=g)]
        loss, parts = loss_fn(net, D, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if it % 500 == 0:
            log.append(dict(it=it, secs=el, **parts))
            print("it", it, "secs", round(el, 1), " ".join(f"{k} {v:.4g}" for k, v in parts.items()), flush=True)
        it += 1
    return it, log


# ----------------------------------------------------------------------------------------------------------- predictors

class Model:
    """What the scorer asks of a predictor: begin(D, t) once per batch, then for an action the rounded shift, the map
    (tokens, or class probabilities) and the body slots (tokens, or counts)."""
    def __init__(s, net):
        s.net, s.kind = net, TARGET

    def begin(s, D, t):
        s.S = s.net.encode(D, t)
        return s.S

    def __call__(s, D, t, act):
        o, pose, bo = s.net.heads(s.S, act)
        if s.kind == "lab":
            o, bo = torch.softmax(o, -1), bo[:, :16].argmax(-1)
        return torch.round(pose[:, :2]).long().clamp(-1, 1), o, bo


class Baseline:
    """copy: nothing changes and the agent stays. moves: every move goes through (the shift an action's name implies,
    scoring only) and nothing else changes. oracle: the true shift and the true next tokens, for the action taken."""
    def __init__(s, net, how):
        s.net, s.how, s.kind = net, how, "tok"

    def begin(s, D, t):
        s.S = s.net.encode(D, t)
        return s.S

    def __call__(s, D, t, act):
        o, bo = F.normalize(s.S["z0"], dim=-1), s.S["zbs"]
        sh = torch.zeros(len(t), 2, dtype=torch.long, device=dev)
        if s.how == "moves":
            sh = D5[act]
        if s.how == "oracle":
            sh = D["shift"][t]
            idx, ztgt = next_targets(D, t)
            o = o.scatter(1, idx[..., None].expand(-1, -1, 64), ztgt)
            bo = D["zbs"][t + 1].float()
        return sh, o, bo


# -------------------------------------------------------------------------------------------------------------- scoring

def kind_rows(D, t, kind):
    """Card 202.1's truth: the nearest bank entry of a kind -> distance in cells, which moves bring it nearer, its token,
    whether it is in the current view."""
    win = D["win"]
    e = (win[t.to(win.device), 0].to(dev) if win.device.type == "cpu" else win[t, 0]).long()
    ok = e >= 0
    ec = e.clamp(min=0)
    isk = ok & (D["clsflat"][ec // 62, ec % 62] == K.ID[kind])
    lin = torch.arange(SIDE * SIDE, device=dev)
    dx, dy = lin // SIDE - W, lin % SIDE - W
    dist = (dx.abs() + dy.abs()).float()
    big = torch.full((len(t), SIDE * SIDE), 1e9, device=dev)
    dk = torch.where(isk, dist[None], big)
    dmin, arg_ = dk.min(1)
    dm = torch.stack([torch.where(isk, ((dx - D5[a + 1, 0]).abs() + (dy - D5[a + 1, 1]).abs()).float()[None], big).amin(1) for a in range(4)], 1)
    now = ok & (ec // 62 == t[:, None])
    z = D["zw"][ec.gather(1, arg_[:, None])[:, 0]].float()
    return dmin, dm < dmin[:, None], z, (isk & now & (dk == dmin[:, None])).any(1)


def body_names(bo, proto, pok):
    """The count each predicted body token names: the nearest stored token of its slot. bo (m, 18, 64) -> (m, 16)."""
    d = (bo[:, :16, None] - proto[None]).pow(2).sum(-1)           # (m, 16, NCNT)
    return d.masked_fill(~pok[None], 1e9).argmin(-1)


@torch.no_grad()
def evaluate(M, D, proto=None, pok=None, four=True):
    full = "clsflat" in D
    held = D["nxt"] & (torch.as_tensor(D["src"] < 2, device=dev) if full else True)
    te = torch.nonzero(held)[:, 0]
    R = {k: [] for k in ("act", "dark", "sleep", "sh_ok", "blocked", "ahead", "ich", "imatch", "iall", "inothing", "ifalse", "bstrict_ch", "bstrict_ok")}
    G = torch.zeros(2, 5, 2, device=dev)                          # [day/dark, group, (n, matched)]
    for i in range(0, len(te), 384):
        t = te[i:i + 384]
        act = D["act"][t]
        S = M.begin(D, t)
        sh, o, bo = M(D, t, act)
        dark = D["dark"][t]
        strue = D["shift"][t]
        R["act"].append(act); R["dark"].append(dark); R["sleep"].append(D["sleepb"][t])
        R["sh_ok"].append((sh == strue).all(1)); R["blocked"].append((strue == 0).all(1))
        # every position seen at t+1, by what the agent knew of it
        idx, ztgt = next_targets(D, t)
        e_at = S["e0"].gather(1, idx)
        seen, fresh = e_at >= 0, S["age0"].gather(1, idx) == 0
        if full:
            ctgt = D["clsflat"][t + 1]
            ec = e_at.clamp(min=0)
            ch = seen & (D["clsflat"][ec // 62, ec % 62] != ctgt)
        else:
            ch = seen & ((S["z0"].gather(1, idx[..., None].expand(-1, -1, 64)) * ztgt).sum(-1) < TH)
        if M.kind == "tok":
            match = (o.gather(1, idx[..., None].expand(-1, -1, 64)) * ztgt).sum(-1) > TH
        else:
            match = o.gather(1, idx[..., None].expand(-1, -1, NCLS)).argmax(-1) == ctgt
        isact = (act >= 5)[:, None].expand_as(ch)
        for gi, gm in enumerate((seen & fresh & ~ch, seen & ~fresh & ~ch, ~seen, ch & isact, ch & ~isact)):
            for dk in (0, 1):
                mm = gm & (dark == bool(dk))[:, None]
                G[dk, gi, 0] += mm.sum(); G[dk, gi, 1] += (mm & match).sum()
        if not full:
            for k in ("ahead", "ich", "imatch", "iall", "inothing", "ifalse", "bstrict_ch", "bstrict_ok"):
                R[k].append(torch.zeros(len(t), device=dev))
            continue
        a4 = act.clamp(max=4)
        R["ahead"].append(D["clsflat"][t, CELL[D5[a4, 0] + 4, D5[a4, 1] + 3].clamp(min=0)])
        # the faced position and the item slots, on steps where the agent does not move
        f = D["facel"][t]
        c = CELL[f[:, 0] + 4, f[:, 1] + 3].clamp(min=0)
        ar = torch.arange(len(t), device=dev)
        fidx = mapi(f[:, 0], f[:, 1])
        pf = o[ar, fidx]
        c0, c1 = D["clsflat"][t, c], D["clsflat"][t + 1, c]
        fch = D["matflat"][t, c] != D["matflat"][t + 1, c]
        if M.kind == "tok":
            fmatch = (pf * D["zw"].view(-1, 62, 64)[t + 1, c].float()).sum(-1) > TH
            fpred = (pf * D["zw"].view(-1, 62, 64)[t, c].float()).sum(-1) <= TH
            name = body_names(bo, proto, pok)
            strict = (bo - D["zbs"][t + 1].float()).abs().amax(-1)[:, :16] < THB
        else:
            fmatch, fpred = pf.argmax(-1) == c1, pf.argmax(-1) != c0
            name = bo
            strict = name == D["invt"][t + 1]
        i0, i1 = D["invt"][t], D["invt"][t + 1]
        d = i1 - i0
        eff = d != 0
        eff[:, :4] = False
        eff[:, 1:3] = d[:, 1:3] > 0
        bmatch, bpred = name == i1, name != i0
        nch = fch.long() + eff.sum(1)
        nmt = (fch & fmatch).long() + (eff & bmatch).sum(1)
        R["ich"].append(nch); R["imatch"].append(nmt); R["iall"].append((nch > 0) & (nmt == nch))
        nothing = (c0 == c1) & (d == 0).all(1)
        R["inothing"].append(nothing); R["ifalse"].append(nothing & (fpred | bpred.any(1)))
        R["bstrict_ch"].append(eff.sum(1)); R["bstrict_ok"].append((eff & strict).sum(1))
    R = {k: torch.cat(v).float().cpu().numpy() for k, v in R.items()}
    act, dark = R["act"].astype(int), R["dark"] > 0
    mv = (act >= 1) & (act <= 4)
    res = dict(steps=int(len(te)))
    names = ("in_view_unchanged", "from_bank_unchanged", "never_seen", "changed_at_an_interaction", "changed_otherwise")
    for dk, lab in ((0, "day"), (1, "dark")):
        m = dark == bool(dk)
        r = dict(pose=dict(blocked_recognised=[float(R["sh_ok"][m & mv & (R["blocked"] > 0)].mean()), int((m & mv & (R["blocked"] > 0)).sum())],
                           free_right=[float(R["sh_ok"][m & mv & (R["blocked"] == 0)].mean()), int((m & mv & (R["blocked"] == 0)).sum())],
                           other_actions_zero=float(R["sh_ok"][m & ~mv].mean())),
                 world={names[gi]: [float(G[dk, gi, 1] / G[dk, gi, 0].clamp(min=1)), int(G[dk, gi, 0])] for gi in range(5)})
        if full:
            ah = R["ahead"].astype(int)
            bl = m & mv & (R["blocked"] > 0)
            r["pose"]["blocked_by"] = {(K.NAMES[k] if k < len(K.NAMES) else str(k)): [float(R["sh_ok"][bl & (ah == k)].mean()), int((bl & (ah == k)).sum())]
                                       for k in np.unique(ah[bl]) if (bl & (ah == k)).sum() >= 20}
            inter = {}
            for kind, ids in list(ACTK.items()) + [("do_place_make", ACTK["do"] + ACTK["place"] + ACTK["make"])]:
                mk = m & np.isin(act, ids)
                inter[kind] = dict(changed_targets=int(R["ich"][mk].sum()), matched=float(R["imatch"][mk].sum() / max(R["ich"][mk].sum(), 1)),
                                   steps_with_effect=int((mk & (R["ich"] > 0)).sum()), all_matched=float(R["iall"][mk & (R["ich"] > 0)].mean()) if (mk & (R["ich"] > 0)).any() else None,
                                   nothing_steps=int((mk & (R["inothing"] > 0)).sum()),
                                   false_change=float(R["ifalse"][mk & (R["inothing"] > 0)].mean()) if (mk & (R["inothing"] > 0)).any() else None,
                                   body_strict=float(R["bstrict_ok"][mk].sum() / max(R["bstrict_ch"][mk].sum(), 1)))
            r["interactions"] = inter
        res[lab] = r
    if full:
        res.update(arrival(M, D, te, four))
    return res


@torch.no_grad()
def arrival(M, D, te, four):
    """Rows of card 202.2: a test-kind token exactly two cells away, in view, and a move taken."""
    from sklearn.metrics import roc_auc_score
    g = torch.Generator(device=dev).manual_seed(0)
    rows = {k: [] for k in ("score", "y", "hit", "chance", "dark", "kind")}
    for ki, kind in enumerate(KINDS4):
        for i in range(0, len(te), 1024):
            t = te[i:i + 1024]
            dmin, lowers, z, niv = kind_rows(D, t, kind)
            act = D["act"][t]
            m = (dmin == 2) & niv & (act >= 1) & (act <= 4) & ~D["sleepb"][t]
            if not m.any():
                continue
            t, lowers, z, act = t[m], lowers[m], z[m], act[m]
            M.begin(D, t)
            sc = []
            for a in range(1, 5):
                if not four and a > 1:
                    break
                aa = torch.full_like(act, a) if four else act
                sh, o, _ = M(D, t, aa)
                nidx = mapi(sh[:, None, 0] + OFFT[NB4][None, :, 0], sh[:, None, 1] + OFFT[NB4][None, :, 1])      # (m, 4)
                if M.kind == "tok":
                    s4 = (o.gather(1, nidx[..., None].expand(-1, -1, 64)) * z[:, None]).sum(-1)
                else:
                    s4 = o.gather(1, nidx[..., None].expand(-1, -1, NCLS))[..., K.ID[kind]]
                sc.append(s4.amax(1))
            sc = torch.stack(sc, 1)
            taken = sc.gather(1, (act - 1)[:, None])[:, 0] if four else sc[:, 0]
            pref = (sc + 1e-5 * torch.rand(sc.shape, device=dev, generator=g)).argmax(1)
            rows["score"].append(taken); rows["y"].append((D["clsflat"][t + 1][:, NB4] == K.ID[kind]).any(1))
            rows["hit"].append(lowers.gather(1, pref[:, None])[:, 0] if four else torch.zeros_like(taken))
            rows["chance"].append(lowers.float().mean(1)); rows["dark"].append(D["dark"][t]); rows["kind"].append(torch.full_like(act, ki))
    R = {k: torch.cat(v).float().cpu().numpy() for k, v in rows.items()}
    out = {}
    for dk, lab in ((0, "day"), (1, "dark")):
        m = R["dark"] == dk
        if m.sum() < 20 or len(np.unique(R["y"][m])) < 2:
            continue
        out[lab] = dict(rows=int(m.sum()), arrivals=int(R["y"][m].sum()), auroc=float(roc_auc_score(R["y"][m], R["score"][m])),
                        says_arrives_when_it_does=float((R["score"][m & (R["y"] > 0)] > (TH if M.kind == "tok" else 0.5)).mean()),
                        says_arrives_when_it_does_not=float((R["score"][m & (R["y"] == 0)] > (TH if M.kind == "tok" else 0.5)).mean()),
                        preferred_move_brings_nearer=float(R["hit"][m].mean()) if four else None, chance=float(R["chance"][m].mean()),
                        auroc_by_kind={KINDS4[k]: float(roc_auc_score(R["y"][m & (R["kind"] == k)], R["score"][m & (R["kind"] == k)]))
                                       for k in range(4) if len(np.unique(R["y"][m & (R["kind"] == k)])) == 2})
    return dict(arrival=out)


def prototypes(L):
    """Per item slot and count, the mean stored body token (scoring only: names a predicted token by the simulator's count)."""
    proto, pok = torch.zeros(16, NCNT, 64, device=dev), torch.zeros(16, NCNT, dtype=torch.bool, device=dev)
    for k in range(16):
        for v in range(NCNT):
            m = L["invt"][:, k] == v
            if m.sum() >= 5:
                proto[k, v], pok[k, v] = L["zbs"][m, k].float().mean(0), True
    return proto, pok


if __name__ == "__main__":
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.44)))
    torch.manual_seed(SEED); np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    if BASE:
        ck = torch.load(OUT / f"{BASE}.pt")
        net = Net().to(dev).eval()
        E = P.load("eval", SEED); PL.prepare(E, ck["stats"]); attach(E)
        res = {how: evaluate(Baseline(net, how), E, ck["proto"], ck["pok"], four=how != "oracle") for how in ("copy", "moves", "oracle")}
        json.dump(res, open(OUT / f"baselines_s{SEED}.json", "w"), indent=1)
        print(json.dumps(res))
        sys.exit()
    L = prep2.load(arg("--data", "learn2").split(","), SEED)
    stats = PL.prepare(L); attach(L)
    proto, pok = prototypes(L)
    net = Net().to(dev)
    iters, log = train(net, L)
    nL = L["n"]
    del L
    torch.cuda.empty_cache()
    net.eval()
    torch.save(dict(net=net.state_dict(), stats=stats, seed=SEED, target=TARGET, noact=NOACT, plain=PLAIN, proto=proto, pok=pok), OUT / f"{NAME}.pt")
    E = P.load("eval", SEED); PL.prepare(E, stats); attach(E)
    res = dict(name=NAME, seed=SEED, target=TARGET, noact=NOACT, plain=PLAIN, iters=iters, train_steps=nL, held_out=evaluate(Model(net), E, proto, pok), log=log)
    with torch.no_grad():                                         # one state, one action: the time a step of acting would add
        t1 = torch.nonzero(E["nxt"])[:200, 0]
        torch.cuda.synchronize(); ta = time.time()
        for j in range(200):
            S = net.encode(E, t1[j:j + 1]); net.heads(S, E["act"][t1[j:j + 1]])
        torch.cuda.synchronize(); res["ms_per_step"] = (time.time() - ta) / 200 * 1000
    del E
    torch.cuda.empty_cache()
    if TARGET == "tok" and not NOACT and SEED == 0 and "--no-own" not in sys.argv:        # states the script does not visit (no labels there)
        O = prep2.load("dag5", SEED); PL.prepare(O, stats); attach(O)
        res["own_play"] = evaluate(Model(net), O)
    res["seconds"] = time.time() - t0
    res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(res, open(OUT / f"{NAME}.json", "w"), indent=1)
    print(f"\n{NAME}: {iters} iterations, {res['seconds']:.0f} s, RAM {res['peak_ram_gb']:.1f} GB, GPU {res['peak_gpu_gb']:.1f} GB, {res['ms_per_step']:.2f} ms a step")
    print(json.dumps(res["held_out"]))
