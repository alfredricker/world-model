"""Card 208: the one-step model on tokens. T(state, action) -> the change of the agent's pose, the next token at every
position of the map, the next token of every body slot.

The state is card 202's (view tokens at their offsets and the bank read as a 25 x 25 map through convolutions, body
tokens, facing, the action before). The action is joined to every position of the map (DINO-WM). The world is predicted
in the frame of the current pose: a position's next token is its last-seen token plus a learned change (declared
default: nothing changes). The imagined next view is those tokens read around the predicted pose.

  --target tok   the encoder's tokens (the card's model)        --target lab   the simulator's labels (gate: upper bound)
  --noact        the action withheld (gate: trivial baseline)
  --baselines <ckpt>   nothing-changes, every-move-goes-through and the true next tokens, scored by the same measures
                       (<ckpt> in --out's folder, or "208/t_lab_s0" for another card's)
  --plain              card 208.1: every target weighs the same        --out 208.1   the folder under runs/ (default 208)
  --own dag1,dag2      the own-play sets scored without labels (seed 0, token model; default dag5)
  --loss code          card 208.2: the predicted vector is scored by the likelihood of the next token's code, a softmax of
                       negative squared distances to the codes of tools/card208_2/codes.py (--codes <file>); the imagined
                       token is the most probable code
  --balance            card 208.2: half of every batch is drawn evenly over actions (a weighting by the input, not the outcome)
  --codemask           card 208.3: a world target with no code within the match tolerance carries no likelihood term
  --iters 13000        card 208.3: the fit's length in iterations (--secs is then only a cap)
  --und grass          card 208.3, scoring: `do` at these faced kinds is counted with the outcomes the state does not decide
  --posew 100          card 208.2, diagnostic: the pose's squared error times a constant
  --poselik            card 208.2, diagnostic: the pose's error as a Gaussian likelihood with a learned spread (as tau for codes)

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
OUT = P.ROOT / "runs" / arg("--out", "208")
OWN = arg("--own", "dag5").split(",")
CODE, BALANCE = arg("--loss", "mse") == "code", "--balance" in sys.argv
POSEW, POSELIK = float(arg("--posew", 1)), "--poselik" in sys.argv
CODEMASK, ITERS, SIGMIN = "--codemask" in sys.argv, int(arg("--iters", 0)), 0.02
UND = [K.ID[k] for k in arg("--und", "").split(",") if k]
NAME = (f"t_{TARGET}{'_noact' if NOACT else ''}{'_plain' if PLAIN else ''}{'_code' if CODE else ''}{'_mask' if CODEMASK else ''}{'_bal' if BALANCE else ''}"
        f"{f'_pw{POSEW:g}' if POSEW != 1 else ''}{'_plik' if POSELIK else ''}{TAG}_s{SEED}")
CW = CB = None                                                    # the codebooks (world: unit vectors; body: prepared tokens)
if CODE or "--codes" in sys.argv:
    _ck = torch.load(arg("--codes", str(P.ROOT / "runs" / "208.2" / f"codes_s{SEED}.pt")))
    CW, CB = _ck["world"].to(dev).float(), _ck["body"].to(dev).float()
VIEW_ONLY = False
SINCE = None                                                      # card 210.3: per row, the first step whose view may be read (what was seen before it is forgotten)
OBJ0 = 13                                                         # scoring only: a faced class from here on is a creature or another object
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
        if CODE:                                                  # temperatures start at a code's squared distance to its nearest other code
            dw = (2 - 2 * (CW @ CW.T)).fill_diagonal_(9).amin(1).median()
            db = torch.cdist(CB, CB).pow(2).fill_diagonal_(9e9).amin(1).median()
            s.ltau = nn.Parameter(torch.log(torch.stack([dw, db])))
        if POSELIK:
            s.lsig = nn.Parameter(torch.zeros(()))

    def encode(s, D, t):
        """-> the map's features (m, C, 25, 25), the state h, each position's last-seen token, whether it has one, its entry."""
        win = D["win"]
        e = (win[t.to(win.device)].to(dev) if win.device.type == "cpu" else win[t]).long()
        mask = e >= 0
        ec = e.clamp(min=0)
        age = t[:, None, None] - ec // 62
        if VIEW_ONLY:                                             # card 209, a baseline: the bank cleared, only the current view is read
            mask = mask & (age == 0)
        if SINCE is not None:
            mask = mask & (ec // 62 >= SINCE[:, None, None])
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
        if CODE:                                                  # -log p(next code), p a softmax of negative squared distances to the codes
            tau = net.ltau.exp()
            sim = ztgt @ CW.T
            l = F.cross_entropy((2 * (pred @ CW.T) / tau[0]).reshape(-1, len(CW)), sim.argmax(-1).reshape(-1), reduction="none").view(len(t), 62)
            if CODEMASK:                                          # no code within the tolerance: no target
                l = l * (sim.amax(-1) > TH)
            db = torch.cdist(bo.reshape(-1, 64), CB).pow(2)
            lb = F.cross_entropy(-db / tau[1], torch.cdist(tb.reshape(-1, 64), CB).argmin(-1), reduction="none").view(len(t), 18)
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
        lpose = lp.mean() * POSEW
    if POSELIK:                                                   # -log N(error; 0, sigma^2) over the pose's 4 numbers, sigma learned
        ls = net.lsig.clamp(min=math.log(SIGMIN))
        lpose = (lp / (2 * torch.exp(2 * ls)) + 4 * ls).mean()
    return lw + lbody + lpose, {k: float(v.detach()) for k, v in dict(world=lw, w_changed=gmean(l, ch), body=lbody, pose=lpose, pose_blocked=gmean(lp, blk)).items()}


def train(net, D):
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    g = torch.Generator(device=dev).manual_seed(SEED)
    valid = torch.nonzero(D["nxt"])[:, 0]
    if BALANCE:                                                   # the steps of each action, side by side
        av = D["act"][valid]
        order = torch.argsort(av, stable=True)
        cnt = torch.bincount(av, minlength=NA)
        offs, acts = torch.cumsum(cnt, 0) - cnt, torch.nonzero(cnt > 0)[:, 0]
    t0, it, log = time.time(), 0, []
    while True:
        el = time.time() - t0
        if el > SECS or (ITERS and it >= ITERS):
            break
        frac = it / ITERS if ITERS else el / SECS
        for pg in opt.param_groups:
            pg["lr"] = 5e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        t = valid[torch.randint(0, len(valid), (B,), device=dev, generator=g)]
        if BALANCE:
            a = acts[torch.randint(0, len(acts), (B // 2,), device=dev, generator=g)]
            r = (torch.rand(B // 2, device=dev, generator=g) * cnt[a]).long().clamp(max=cnt[a] - 1)
            t = torch.cat([t[:B - B // 2], valid[order[offs[a] + r]]])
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
        s.net, s.kind, s.code = net, TARGET, CODE and TARGET == "tok"

    def begin(s, D, t):
        s.S = s.net.encode(D, t)
        return s.S

    def __call__(s, D, t, act):
        o, pose, bo = s.net.heads(s.S, act)
        if s.kind == "lab":
            o, bo = torch.softmax(o, -1), bo[:, :16].argmax(-1)
        if s.code:                                                # the distribution over codes is kept; the imagined token is the most probable code
            s.pw = torch.softmax(2 * (o @ CW.T) / s.net.ltau[0].exp(), -1)
            o = CW[s.pw.argmax(-1)]
            bo = CB[torch.cdist(bo.reshape(-1, 64), CB).argmin(-1)].view(len(act), 18, 64)
        return torch.round(pose[:, :2]).long().clamp(-1, 1), o, bo


class Baseline:
    """copy: nothing changes and the agent stays. moves: every move goes through (the shift an action's name implies,
    scoring only) and nothing else changes. oracle: the true shift and the true next tokens, for the action taken.
    oracle_code: the same with each true next token replaced by its code (what the codebook itself loses)."""
    code = False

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
        if s.how in ("oracle", "oracle_code"):
            sh = D["shift"][t]
            idx, ztgt = next_targets(D, t)
            bo = D["zbs"][t + 1].float()
            if s.how == "oracle_code":
                ztgt = CW[(ztgt @ CW.T).argmax(-1)]
                bo = CB[torch.cdist(bo.reshape(-1, 64), CB).argmin(-1)].view(len(t), 18, 64)
            o = o.scatter(1, idx[..., None].expand(-1, -1, 64), ztgt)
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
    LABK = ("ahead", "ich", "imatch", "iall", "inothing", "ifalse", "bstrict_ch", "bstrict_ok", "c0", "pch", "fch", "pk", "kch")
    code = getattr(M, "code", False)
    if code and full:                                             # each code's kind, by majority over the scored tokens (scoring only)
        tab = torch.zeros(len(CW), 40, device=dev)
        for i in range(0, len(te), 3840):
            tt = te[i:i + 384]
            cd = (D["zw"].view(-1, 62, 64)[tt].float() @ CW.T).argmax(-1).reshape(-1)
            tab.index_put_((cd, D["clsflat"][tt].reshape(-1)), torch.ones(len(cd), device=dev), accumulate=True)
        ckind = torch.where(tab.sum(1) > 0, tab.argmax(1), torch.full((len(CW),), -1, device=dev))
    R = {k: [] for k in ("act", "dark", "sleep", "sh_ok", "blocked") + LABK}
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
            for k in LABK:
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
            zc, zn = D["zw"].view(-1, 62, 64)[t, c].float(), D["zw"].view(-1, 62, 64)[t + 1, c].float()
            fmatch = (pf * zn).sum(-1) > TH
            fpred = (pf * zc).sum(-1) <= TH
            name = body_names(bo, proto, pok)
            strict = (bo - D["zbs"][t + 1].float()).abs().amax(-1)[:, :16] < THB
            # the faced position's token changes: the event, and the probability the model gives it
            fev = (zc * zn).sum(-1) <= TH
            pch = 1 - (M.pw[ar, fidx] * ((zc @ CW.T) > TH).float()).sum(-1) if M.code else fpred.float()
        else:
            fmatch, fpred = pf.argmax(-1) == c1, pf.argmax(-1) != c0
            name = bo
            strict = name == D["invt"][t + 1]
            fev, pch = c0 != c1, 1 - pf.gather(1, c0[:, None])[:, 0]
        R["c0"].append(c0); R["pch"].append(pch); R["fch"].append(fev)
        # the faced kind is gone: the event by the simulator, and the mass on codes of another kind
        R["kch"].append(c0 != c1); R["pk"].append(1 - (M.pw[ar, fidx] * (ckind[None] == c0[:, None])).sum(-1) if code else pch)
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
            def inter_of(sel):
              inter = {}
              for kind, ids in list(ACTK.items()) + [("do_place_make", ACTK["do"] + ACTK["place"] + ACTK["make"])]:
                mk = m & sel & np.isin(act, ids)
                inter[kind] = dict(changed_targets=int(R["ich"][mk].sum()), matched=float(R["imatch"][mk].sum() / max(R["ich"][mk].sum(), 1)),
                                   steps_with_effect=int((mk & (R["ich"] > 0)).sum()), all_matched=float(R["iall"][mk & (R["ich"] > 0)].mean()) if (mk & (R["ich"] > 0)).any() else None,
                                   nothing_steps=int((mk & (R["inothing"] > 0)).sum()),
                                   false_change=float(R["ifalse"][mk & (R["inothing"] > 0)].mean()) if (mk & (R["inothing"] > 0)).any() else None,
                                   body_strict=float(R["bstrict_ok"][mk].sum() / max(R["bstrict_ch"][mk].sum(), 1)))
              return inter
            r["interactions"] = inter_of(np.ones(len(act), bool))
            r["interactions_decided"] = inter_of((R["c0"] < OBJ0) & ~((act == 5) & np.isin(R["c0"], UND)))   # the state and the action decide the outcome
            for k in UND:
                mk = m & (act == 5) & (R["c0"] == k)
                no = mk & (R["inothing"] > 0)
                r.setdefault("do_undecided_other", {})[K.NAMES[k]] = dict(steps=int(mk.sum()), nothing_steps=int(no.sum()), false_change=float(R["ifalse"][no].mean()) if no.any() else None)
            und = {}
            for kname in ("cow", "zombie"):                               # a faced creature: its hidden health and its own step decide
                mk = m & (act == 5) & (R["c0"] == K.ID[kname])
                if mk.sum() < 20:
                    continue
                no = mk & (R["inothing"] > 0)
                und[kname] = dict(steps=int(mk.sum()), faced_token_changes=float(R["fch"][mk].mean()), mean_probability_given=float(R["pch"][mk].mean()),
                                  faced_kind_changes=float(R["kch"][mk].mean()), mean_probability_kind_changes=float(R["pk"][mk].mean()),
                                  nothing_steps=int(no.sum()), false_change=float(R["ifalse"][no].mean()) if no.any() else None)
            mk = m & (act == 5) & np.isin(R["c0"], [K.ID["cow"], K.ID["zombie"]])
            if mk.any():
                no = mk & (R["inothing"] > 0)
                und["both"] = dict(steps=int(mk.sum()), nothing_steps=int(no.sum()), false_change=float(R["ifalse"][no].mean()) if no.any() else None,
                                   brier=float(((R["pch"] - R["fch"]) ** 2)[mk].mean()), brier_of_the_base_rate=float(R["fch"][mk].mean() * (1 - R["fch"][mk].mean())))
            r["do_at_a_creature"] = und
        res[lab] = r
    if full:
        res.update(arrival(M, D, te, four))
    return res


@torch.no_grad()
def arrival(M, D, te, four):
    """Rows of card 202.2: a test-kind token exactly two cells away, in view, and a move taken."""
    from sklearn.metrics import roc_auc_score
    g = torch.Generator(device=dev).manual_seed(0)
    rows = {k: [] for k in ("score", "y", "hit", "chance", "dark", "kind", "blk", "toward")}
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
                if M.code:                                        # the probability that a neighbour shows a token matching the target
                    s4 = (M.pw.gather(1, nidx[..., None].expand(-1, -1, len(CW))) * ((z @ CW.T) > TH).float()[:, None]).sum(-1)
                elif M.kind == "tok":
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
            # card 208.1: the move taken was blocked; had it gone through, the token would be beside the agent
            rows["blk"].append((D["shift"][t] == 0).all(1)); rows["toward"].append(lowers.gather(1, (act - 1)[:, None])[:, 0])
    R = {k: torch.cat(v).float().cpu().numpy() for k, v in rows.items()}
    out = {}
    for dk, lab in ((0, "day"), (1, "dark")):
        m = R["dark"] == dk
        if m.sum() < 20 or len(np.unique(R["y"][m])) < 2:
            continue
        th = TH if M.kind == "tok" and not M.code else 0.5
        bl = m & (R["blk"] > 0)
        bt = bl & (R["toward"] > 0)
        out[lab] = dict(rows=int(m.sum()), arrivals=int(R["y"][m].sum()), auroc=float(roc_auc_score(R["y"][m], R["score"][m])),
                        blocked_rows=int(bl.sum()), blocked_toward_rows=int(bt.sum()), blocked_toward_arrivals=int(R["y"][bt].sum()),
                        blocked_arrival_accuracy=float((R["score"][bt] <= th).mean()) if bt.any() else None,
                        blocked_any_says_no_arrival=float((R["score"][bl] <= th).mean()) if bl.any() else None,
                        says_arrives_when_it_does=float((R["score"][m & (R["y"] > 0)] > th).mean()),
                        says_arrives_when_it_does_not=float((R["score"][m & (R["y"] == 0)] > th).mean()),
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
        ck = torch.load((P.ROOT / "runs" / f"{BASE}.pt") if "/" in BASE else (OUT / f"{BASE}.pt"))
        net = Net().to(dev).eval()
        E = P.load("eval", SEED); PL.prepare(E, ck["stats"]); attach(E)
        res = {how: evaluate(Baseline(net, how), E, ck["proto"], ck["pok"], four="oracle" not in how) for how in ("copy", "moves", "oracle") + (("oracle_code",) if CW is not None else ())}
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
    torch.save(dict(net=net.state_dict(), stats=stats, seed=SEED, target=TARGET, noact=NOACT, plain=PLAIN, code=CODE, balance=BALANCE, codemask=CODEMASK, poselik=POSELIK, proto=proto, pok=pok), OUT / f"{NAME}.pt")
    E = P.load("eval", SEED); PL.prepare(E, stats); attach(E)
    res = dict(name=NAME, seed=SEED, target=TARGET, noact=NOACT, plain=PLAIN, code=CODE, balance=BALANCE, tau=(net.ltau.exp().tolist() if CODE else None), codemask=CODEMASK, poselik=POSELIK,
               sigma=(float(net.lsig.exp()) if POSELIK else None), sigma_floor=SIGMIN, iters_asked=ITERS, bs=B, iters=iters, train_steps=nL, held_out=evaluate(Model(net), E, proto, pok), log=log)
    with torch.no_grad():                                         # one state, one action: the time a step of acting would add
        t1 = torch.nonzero(E["nxt"])[:200, 0]
        torch.cuda.synchronize(); ta = time.time()
        for j in range(200):
            S = net.encode(E, t1[j:j + 1]); net.heads(S, E["act"][t1[j:j + 1]])
        torch.cuda.synchronize(); res["ms_per_step"] = (time.time() - ta) / 200 * 1000
    del E
    torch.cuda.empty_cache()
    if TARGET == "tok" and not NOACT and SEED == 0 and "--no-own" not in sys.argv:        # states the script does not visit (no labels there)
        O = prep2.load(OWN, SEED); PL.prepare(O, stats); attach(O)
        res["own_play"] = evaluate(Model(net), O)
    res["seconds"] = time.time() - t0
    res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(res, open(OUT / f"{NAME}.json", "w"), indent=1)
    print(f"\n{NAME}: {iters} iterations, {res['seconds']:.0f} s, RAM {res['peak_ram_gb']:.1f} GB, GPU {res['peak_gpu_gb']:.1f} GB, {res['ms_per_step']:.2f} ms a step")
    print(json.dumps(res["held_out"]))
