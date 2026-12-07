"""Card 209: the closeness of an action is the closeness of the state the one-step model says it leads to.

Card 208.3's one-step model T is frozen. The imagined next state T(s, a) is the map of most probable next tokens, placed
by the imagined shift, the imagined body tokens and facing. One network c reads an imagined state and a goal (a world
token at an offset from the agent, or a body token in its slot) and gives a closeness between 0 and 1.
  --arm td   propagation over recorded steps (card 202.2's objective):
               c(T(s_t, a_t), g) -> 1                                       if g is observed in s_t+1 (read from tokens)
                                    gamma * max over a' of c(T(s_t+1, a'), g)   otherwise (a slowly following copy of c)
             c only ever reads imagined states, one imagined step from a recorded state: no chain of imagined steps.
  --arm sup  the gate's upper bound: the same reads, told from labels which moves bring the nearest token of a kind nearer.
  --goal after   the goal enters after the read, beside the state (cards 202.1 and 202.2)
  --goal before  as `after`, and the goal is first matched against the imagined map: one channel marks the positions
                 whose token matches the goal's, one marks where the goal asks for it (body: the goal's slot, and whether
                 it matches)
Acting and scoring: the action whose imagined next state is closest to the goal.

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 1500 python tools/card209/close.py --seed 0 --arm td --goal before
      [--iters 6000] [--secs 1300] [--gamma 0.9] [--bs 256] [--tag _x] [--model <run/fit>] [--data learn2,own1s0 --ownshare 0.25] [--mapread view] [--boot data --expectile 0.9] [--hind located] [--form prop --kiter 30]
      -> runs/209/cl_<arm>_<goal>[_tag]_s<seed>.{pt,json}     (card 202.1's offline measure on held-out recordings)
  ... --datacheck      no fit: is a goal's holding in the next state read from the imagined state?
"""
import copy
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

ROOT = Path(__file__).resolve().parents[2]
_seed = sys.argv[sys.argv.index("--seed") + 1] if "--seed" in sys.argv else "0"
if "--codes" not in sys.argv:
    sys.argv += ["--codes", str(ROOT / "runs" / "208.3" / f"codes_s{_seed}.pt")]
if "--out" not in sys.argv:
    sys.argv += ["--out", "209"]
sys.argv += ["--target", "tok", "--plain", "--loss", "code", "--codemask", "--balance", "--poselik"]      # the one-step model's form
sys.path.insert(0, str(ROOT / "tools" / "card208"))
import step as S  # noqa: E402
from step import G201, K, NA, OFF, P, PL, W, X, arg, dev, mapi, prep2  # noqa: E402

ARM, GOAL, SEED, TAG = arg("--arm", "td"), arg("--goal", "before"), S.SEED, S.TAG
ITERS, SECS, B, GAMMA = int(arg("--iters", 6000)), float(arg("--secs", 1300)), int(arg("--bs", 256)), float(arg("--gamma", 0.9))
MODEL = arg("--model", f"208.3/t_tok_plain_code_mask_bal_plik_s{SEED}")
READ = arg("--mapread", "all")                                       # card 209.2: "view" = the imagined view is written over the bank, which keeps every other position (card 209: "all")
BOOT, XT = arg("--boot", "max"), float(arg("--expectile", 0.9))    # card 209.3: "data" = the target reads the state imagined for the action the data took next, fitted at an upper expectile (card 209: "max" over all 17)
FORM, KIT = arg("--form", "read"), int(arg("--kiter", 30))         # card 210.1: "prop" = a world-token goal's closeness is carried across the map, position to neighbouring position
PRIOR = arg("--prior", "none")                                    # card 210.3: what a map position nothing is known about holds. "flat" = every such position alike; "net" = from the known map around it
HIND = arg("--hind", "any")                                        # card 210: "located" = a goal drawn from the trajectory's own future must be a token the bank already holds, where it is later met
OWNSHARE = float(arg("--ownshare", 0))                            # card 209.1: this share of each batch is drawn from the agent's own play (sets with src >= 30)
OUT = S.OUT
NAME = f"cl_{ARM}_{GOAL}{TAG}_s{SEED}"
TH, THB, SIDE, EMA, P_NEXT, P_FUT, CANDS = S.TH, S.THB, S.SIDE, 0.02, 0.2, 0.5, 4
KINDS4 = S.KINDS4
CW, CB = S.CW, S.CB
OFFT, NB4 = S.OFFT, S.NB4
LIN = torch.arange(SIDE * SIDE, device=dev)
DX, DY = LIN // SIDE - W, LIN % SIDE - W
VCELL = mapi(OFFT[:, 0], OFFT[:, 1])                              # view cell -> map position
VIEW = torch.zeros(SIDE * SIDE, dtype=torch.bool, device=dev)
VIEW[VCELL] = True
CELLW = torch.as_tensor(1.0 / np.abs(OFF).sum(1).astype(np.float64) ** 2, device=dev).float()
MOVES = torch.tensor([[-1, 0], [1, 0], [0, -1], [0, 1]], device=dev)


# ------------------------------------------------------------------------------------------------- the imagined state

@torch.no_grad()
def imagine(M, St, act):
    """The state the one-step model says an action leads to, in the next step's frame: per map position the most
    probable code and whether anything is known there; the body tokens; the facing."""
    o, pose, bo = M.heads(St, act)
    code = (o @ CW.T).argmax(-1)                                  # (m, 625)
    bo = CB[torch.cdist(bo.reshape(-1, 64), CB).argmin(-1)].view(len(act), 18, 64)
    sh = torch.round(pose[:, :2]).long().clamp(-1, 1)
    x, y = DX[None] + sh[:, :1], DY[None] + sh[:, 1:]             # a position of the next frame stands here in this one
    ok = (x.abs() <= W) & (y.abs() <= W)
    src = (x.clamp(-W, W) + W) * SIDE + y.clamp(-W, W) + W
    known = (St["m0"].gather(1, src) & ok) | VIEW[None]
    if PRIOR != "none":                                           # card 210.3: imagining a move does not reveal what the agent has not seen; the prior speaks for those positions
        known = St["m0"].gather(1, src) & ok
    code = code.gather(1, src)
    if READ == "view":                                            # the model has a target at the next view's positions only: elsewhere the bank's token stays
        if "cur" not in St:
            St["cur"] = (St["z0"] @ CW.T).argmax(-1)
        code = torch.where(VIEW[None], code, St["cur"].gather(1, src))
    out = dict(code=code, known=known, body=bo, face=torch.round(pose[:, 2:]).clamp(-1, 1), shift=sh)
    if "rfield" in St:                                            # card 211: the reader's answer per remembered position moves with the map
        out["rsrc"] = St["rfield"].gather(1, src) * ok.float()
    return out


def holds_imagined(st, typ, slot, cell, tok):
    """Read from the imagined state as from a recorded one: the goal's token where the goal says."""
    ar = torch.arange(len(typ), device=dev)
    hb = (st["body"][ar, slot] - tok).abs().amax(-1) < THB
    hw = ((tok @ CW.T) > TH).gather(1, st["code"].gather(1, VCELL[cell][:, None]))[:, 0]
    return torch.where(typ == 0, hb, hw)


def goal_holds(D, t1, typ, slot, cell, tok):
    hb = (D["zbs"][t1, slot].float() - tok).abs().amax(-1) < THB
    hw = (D["zw"][t1 * 62 + cell].float() * tok).sum(-1) > TH
    return torch.where(typ == 0, hb, hw)


# ----------------------------------------------------------------------------------------------------- the closeness

class Prior(nn.Module):
    """Card 210.3: the token at a map position nothing is known about, as a distribution over codes, from the known map."""
    def __init__(s, width=96):
        super().__init__()
        s.inp = nn.Conv2d(64 + 1, width, 1)
        s.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(width, width, 3, padding=d, dilation=d), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1)) for d in (1, 2, 4, 1, 2, 4)])
        s.out = nn.Conv2d(width, CW.shape[0], 1)

    def forward(s, code, known):
        """(m, 625) codes and whether known -> logits over codes at every position, (m, 625, codes)."""
        m = len(code)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.cat([CW[code] * known[..., None], known[..., None].float()], -1).view(m, SIDE, SIDE, 65).permute(0, 3, 1, 2)
            x = s.inp(x)
            for blk in s.blocks:
                x = torch.relu(x + blk(x))
            o = s.out(x)
        return o.flatten(2).transpose(1, 2).float()


READER, _VK = None, None                                          # card 211: the condition of "standing at p shows a token of code k that memory does not hold"


@torch.no_grad()
def reader_field(St, tok):
    """Card 211, the "where" read: for every remembered position from which a position not yet known would be in view,
    the chance that standing there shows the goal's token. Elsewhere the event cannot happen. -> (m, 625)."""
    global _VK
    m = len(tok)
    if "cur" not in St:
        St["cur"] = (St["z0"] @ CW.T).argmax(-1)
    code, known = St["cur"], St["m0"]
    if _VK is None:
        _VK = torch.zeros(1, 1, 9, 9, device=dev)
        _VK[0, 0, 4 + OFFT[:, 0], 4 + OFFT[:, 1]] = 1
    cand = known.view(m, SIDE, SIDE) & (F.conv2d((~known).float().view(m, 1, SIDE, SIDE), _VK, padding=4)[:, 0] > 0)
    cand[:, :4] = False; cand[:, -4:] = False; cand[:, :, :4] = False; cand[:, :, -4:] = False
    gm = ((tok @ CW.T) > TH).float()
    out = torch.zeros(m, SIDE * SIDE, device=dev)
    b, x, y = torch.nonzero(cand, as_tuple=True)
    for i in range(0, len(b), 4096):
        bb, xx, yy = b[i:i + 4096], x[i:i + 4096], y[i:i + 4096]
        px, py = xx[:, None] - W + READER.off[None, :, 0], yy[:, None] - W + READER.off[None, :, 1]
        inside = (px.abs() <= W) & (py.abs() <= W)
        idx = (px.clamp(-W, W) + W) * SIDE + py.clamp(-W, W) + W
        k = known[bb].gather(1, idx) & inside
        pr = torch.sigmoid(READER(CW[code[bb].gather(1, idx)], k, inside))
        out[bb, xx * SIDE + yy] = 1 - torch.prod(1 - pr * gm[bb], 1)
    return out


class Close(nn.Module):
    def __init__(s):
        super().__init__()
        C = 64
        s.zp = nn.Linear(64, 40, bias=False)
        s.cin = nn.Conv2d(40 + 4, C, 1)
        s.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(C, C, 3, padding=1), nn.ReLU(), nn.Conv2d(C, C, 3, padding=1)) for _ in range(4)])
        s.cnorm = nn.LayerNorm(10 * C)
        s.slot_emb = nn.Embedding(18, 32)
        s.body = G201.mlp(64 + 32 + 2, 128, 128)
        s.bnorm = nn.LayerNorm(128)
        s.trunk = G201.mlp(10 * C + 128 + 2, 512, 512)
        s.gbody = G201.mlp(64 + 32, 256, 256)
        s.gworld = G201.mlp(64 + PL.PF, 256, 256)
        s.register_buffer("vpos", PL.posfeat(torch.as_tensor(OFF)))
        s.head = G201.mlp(512 + 256, 512, 1)
        s.bias = nn.Parameter(torch.tensor(-3.0))                 # starts far from every goal: nearness spreads from where goals hold
        if FORM == "prop":                                        # can a step be taken onto a position holding this token? learned from the closeness's own loss
            s.passable = G201.mlp(40, 64, 1)
            s.pass_unknown = nn.Parameter(torch.tensor(2.0))
            if PRIOR == "net":
                s.prior = Prior()
            elif PRIOR == "flat":                                 # how often each code is what an unknown position turns out to hold
                s.register_buffer("prior_flat", torch.full((CW.shape[0],), 1.0 / CW.shape[0]))

    def carried(s, st, cell, tok):
        """Card 210.1: the closeness of "this token at this view position" by propagation over the map. A position where the
        agent would stand with the token at the goal's offset is worth 1; every other position is worth the discount times
        its best neighbour, if a step can be taken onto it. -> the value at the agent's position, (m,)."""
        m = len(cell)
        code, known = st["code"], st["known"]
        gm = (tok @ CW.T) > TH                                    # the codes that count as the goal's token
        match = (gm.gather(1, code) & known).float()
        pw = torch.sigmoid(s.passable(s.zp(CW))[:, 0] + 2.0)      # per code; starts passable
        pas = torch.where(known, pw[code], torch.sigmoid(s.pass_unknown))
        if PRIOR in ("flat", "net"):                              # card 210.3: an unknown position is the tokens experience says it may hold
            if "pu" not in st:
                st["pu"] = torch.softmax(s.prior(code, known), -1) if PRIOR == "net" else s.prior_flat[None, None].expand(m, SIDE * SIDE, -1)
            match = torch.where(known, match, (st["pu"] * gm[:, None].float()).sum(-1))
            pas = torch.where(known, pas, (st["pu"] * pw[None, None]).sum(-1))
        pas = pas.view(m, SIDE, SIDE)
        o = OFFT[cell]
        x, y = DX[None] + o[:, :1], DY[None] + o[:, 1:]           # standing at a position, the goal's cell is here
        idx = (x.clamp(-W, W) + W) * SIDE + y.clamp(-W, W) + W
        src = (match.gather(1, idx) * ((x.abs() <= W) & (y.abs() <= W)).float()).view(m, SIDE, SIDE)
        if PRIOR == "reader" and "rsrc" in st:                    # card 211: a position where standing may show the goal's token is a source worth that chance
            src = torch.maximum(src, st["rsrc"].view(m, SIDE, SIDE))
        V = src * pas
        best = lambda V_: torch.stack([F.pad(V_, (0, 0, 1, 0))[:, :-1], F.pad(V_, (0, 0, 0, 1))[:, 1:], F.pad(V_, (1, 0))[:, :, :-1], F.pad(V_, (0, 1))[:, :, 1:]], 0).amax(0)
        for _ in range(KIT):
            V = torch.maximum(src, GAMMA * best(V)) * pas
        return torch.maximum(src, GAMMA * best(V))[:, W, W]        # the agent stands where it stands: its own position needs no step

    def forward(s, st, typ, slot, cell, tok):
        """-> the logit of the closeness of an imagined state to a goal, (m,)."""
        m = len(typ)
        code, known = st["code"], st["known"]
        isw = typ == 1
        match = torch.zeros(m, SIDE * SIDE, device=dev)
        want = torch.zeros(m, SIDE * SIDE, device=dev)
        bg = torch.zeros(m, 18, 2, device=dev)
        if GOAL == "before":
            match = (((tok @ CW.T) > TH).gather(1, code) & known & isw[:, None]).float()
            want.scatter_(1, VCELL[cell][:, None], isw[:, None].float())
            isg = (torch.arange(18, device=dev)[None] == slot[:, None]) & ~isw[:, None]
            bg = torch.stack([isg, isg & ((st["body"] - tok[:, None]).abs().amax(-1) < THB)], -1).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = s.zp(CW)[code] * known[..., None]
            f = torch.cat([e, known[..., None].float(), VIEW[None, :, None].expand(m, -1, -1).float(), match[..., None], want[..., None]], -1)
            x = s.cin(f.transpose(1, 2).reshape(m, -1, SIDE, SIDE))
            for blk in s.blocks:
                x = torch.relu(x + blk(x))
            r = torch.cat([x[:, :, W - 1:W + 2, W - 1:W + 2].flatten(1), x.amax((2, 3))], 1)
        b = s.body(torch.cat([st["body"], s.slot_emb.weight[None].expand(m, -1, -1), bg], -1)).sum(1)
        h = s.trunk(torch.cat([s.cnorm(r.float()), s.bnorm(b), st["face"]], -1))
        psi = torch.where(isw[:, None], s.gworld(torch.cat([tok, s.vpos[cell]], -1)), s.gbody(torch.cat([tok, s.slot_emb(slot)], -1)))
        out = s.head(torch.cat([h, psi], -1))[:, 0] + s.bias
        if FORM == "prop":
            v = s.carried(st, cell, tok).clamp(1e-4 if PRIOR == "none" else 1e-9, 1 - 1e-4)
            out = torch.where(isw, torch.log(v) - torch.log1p(-v), out)
        return out


def beside_score(net, st, z):
    """The closeness of an imagined state to "this token beside the agent": the nearest of its four goals. -> logits (m,)."""
    m = len(z)
    one = torch.ones(m, dtype=torch.long, device=dev)
    return torch.stack([net(st, one, 0 * one, NB4[c] * one, z) for c in range(4)], 1).amax(1)


# ---------------------------------------------------------------------------------------------------------- training

def draw_goals(D, t, g):
    """Card 202.2's draw, as built there: a goal's token comes from the next state, from later in the episode
    (hindsight) or from any recorded step; of CANDS candidates one is kept, rarer tokens more often, and never one that
    already holds or whose token no code names (card 208.3's rule for targets). -> typ (0 body, 1 world), slot, cell, token."""
    m, n = len(t), D["n"]
    tt = t[:, None].expand(-1, CANDS).reshape(-1)
    M_ = len(tt)
    r = torch.rand(M_, device=dev, generator=g)
    k = torch.empty(M_, device=dev).geometric_(1 - GAMMA, generator=g).long()
    last = D["lastidx_t"][tt]
    u = torch.where(r < P_NEXT, torch.minimum(tt + 1, last), torch.where(r < P_NEXT + P_FUT, torch.minimum(tt + k, last), torch.randint(0, n, (M_,), device=dev, generator=g)))
    typ = torch.randint(0, 2, (M_,), device=dev, generator=g)
    slot = D["used_idx"][torch.randint(0, len(D["used_idx"]), (M_,), device=dev, generator=g)]
    cell = torch.multinomial(CELLW, M_, replacement=True, generator=g)
    tok = torch.where((typ == 0)[:, None], D["zbs"][u, slot].float(), D["zw"][u * 62 + cell].float())
    now = goal_holds(D, tt, typ, slot, cell, tok)
    same_w = (tok @ tok.T > TH) & (typ[:, None] == 1) & (typ[None] == 1)
    same_b = (torch.cdist(tok, tok, p=float("inf")) < THB) & (slot[:, None] == slot[None]) & (typ[:, None] == 0) & (typ[None] == 0)
    w = 1.0 / (same_w | same_b).sum(1).float().clamp(min=1)
    nocode = (typ == 1) & ((tok @ CW.T).amax(-1) <= TH)             # a world token no code names (the dark) is no goal
    w = torch.where(now | nocode, w * 1e-6, w)
    if HIND == "located":                                         # hindsight tells how to reach what the state holds, not how soon the unseen turns up
        rel = D["pos0"][u] - D["pos0"][tt] + OFFT[cell]           # where the token later met stands now, in this step's frame
        mi = mapi(rel[:, 0].clamp(-W, W), rel[:, 1].clamp(-W, W))
        win = D["win"]
        e = (win[tt.to(win.device), 0].to(dev) if win.device.type == "cpu" else win[tt, 0]).long().gather(1, mi[:, None])[:, 0]
        held = (rel.abs() <= W).all(1) & (e >= 0) & ((D["zw"][e.clamp(min=0)].float() * tok).sum(-1) > TH)
        drop = (r < P_NEXT + P_FUT) & (typ == 1) & ~held
        w = torch.where(drop, w * 1e-6, w)
        draw_goals.dropped = float(drop.float().mean())
    pick = torch.multinomial(w.view(m, CANDS), 1, generator=g)[:, 0] + torch.arange(m, device=dev) * CANDS
    return typ[pick], slot[pick], cell[pick], tok[pick]


def positions(D):
    """Each step's position within its episode, from the recorded shifts (differences are used within an episode only)."""
    sh = D["shift"].clone()
    sh[~D["nxt"]] = 0
    D["pos0"] = torch.zeros_like(sh)
    D["pos0"][1:] = torch.cumsum(sh, 0)[:-1]


def td_loss(net, tnet, M, D, t, g):
    typ, slot, cell, tok = draw_goals(D, t, g)
    with torch.no_grad():
        st0 = imagine(M, M.encode(D, t), D["act"][t])
        hold = goal_holds(D, t + 1, typ, slot, cell, tok)
        S1 = M.encode(D, t + 1)
        ended = (t + 1 >= D["lastidx_t"][t]) & D["died_t"][t]      # nothing follows the last state of a life
        if BOOT == "data":                                        # no imagined action the data did not take enters the target
            has = D["nxt"][t + 1]                                 # the data took an action at t + 1
            c1 = torch.sigmoid(tnet(imagine(M, S1, D["act"][t + 1].clamp(0, NA - 1)), typ, slot, cell, tok))
            use = (hold | ended | has).float()
        else:
            c1 = torch.stack([torch.sigmoid(tnet(imagine(M, S1, torch.full_like(t, a)), typ, slot, cell, tok)) for a in range(NA)], 1).amax(1)
        target = torch.where(hold, torch.ones_like(c1), torch.where(ended, torch.zeros_like(c1), GAMMA * c1))
    lg = net(st0, typ, slot, cell, tok)
    if BOOT == "data":                                            # an upper expectile over what the data did next: a target above the estimate weighs XT, one below 1 - XT
        wt = torch.where(target > torch.sigmoid(lg.detach()), XT, 1 - XT) * use
        loss = (F.binary_cross_entropy_with_logits(lg, target, reduction="none") * wt).sum() / wt.sum().clamp(min=1e-6)
    else:
        loss = F.binary_cross_entropy_with_logits(lg, target)
    return loss, dict(dropped=getattr(draw_goals, "dropped", 0.0), hold=float(hold.float().mean()), target=float(target.mean()), c=float(torch.sigmoid(lg).mean()),
                                                               hold_c=float(torch.sigmoid(lg)[hold].mean()) if hold.any() else 0.0)


def truth(D, t, kind):
    """Card 202.1's truth (scoring, and arm sup): the nearest bank entry of a kind -> its distance in cells, which of the
    four moves bring it nearer, its token, whether a nearest entry is in the current view, whether any entry of the kind is."""
    win = D["win"]
    e = (win[t.to(win.device), 0].to(dev) if win.device.type == "cpu" else win[t, 0]).long()
    ok = e >= 0
    ec = e.clamp(min=0)
    isk = ok & (D["clsflat"][ec // 62, ec % 62] == K.ID[kind])
    dist = (DX.abs() + DY.abs()).float()
    big = torch.full((len(t), SIDE * SIDE), 1e9, device=dev)
    dk = torch.where(isk, dist[None], big)
    dmin, arg_ = dk.min(1)
    dm = torch.stack([torch.where(isk, ((DX - MOVES[a, 0]).abs() + (DY - MOVES[a, 1]).abs()).float()[None], big).amin(1) for a in range(4)], 1)
    now = ok & (ec // 62 == t[:, None])
    z = D["zw"][ec.gather(1, arg_[:, None])[:, 0]].float()
    return dmin, dm < dmin[:, None], z, (isk & now & (dk == dmin[:, None])).any(1), (isk & now).any(1)


def sup_loss(net, M, D, t, g):
    ki = int(torch.randint(0, 4, (1,), device=dev, generator=g))
    dmin, lowers, z, _, _ = truth(D, t, KINDS4[ki])
    ok = (dmin >= 2) & (dmin <= 12)
    if ok.sum() < 8:
        return None, {}
    t, lowers, z = t[ok], lowers[ok], z[ok]
    with torch.no_grad():
        St = M.encode(D, t)
        sts = [imagine(M, St, torch.full_like(t, a)) for a in range(1, 5)]
    lg = torch.stack([beside_score(net, st, z) for st in sts], 1)
    return F.binary_cross_entropy_with_logits(lg, lowers.float()), dict(rows=int(ok.sum()), acc=float(((lg > 0) == lowers).float().mean()))


def train(net, M, D):
    tnet = copy.deepcopy(net).eval()
    for p_ in tnet.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    g = torch.Generator(device=dev).manual_seed(SEED)
    valid = torch.nonzero(D["nxt"] & ~D["dark"] if ARM == "sup" else D["nxt"])[:, 0]
    bs = B // 4 if ARM == "sup" else B
    own = valid[torch.as_tensor(D["src"] >= 30, device=dev)[valid]] if OWNSHARE > 0 else None
    t0, it, log = time.time(), 0, []
    while it < ITERS and time.time() - t0 < SECS:
        for pg in opt.param_groups:
            pg["lr"] = 5e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * it / ITERS)) * 0.95 + 0.05)
        t = valid[torch.randint(0, len(valid), (bs,), device=dev, generator=g)]
        if own is not None:
            k = int(bs * OWNSHARE)
            t = torch.cat([own[torch.randint(0, len(own), (k,), device=dev, generator=g)], t[k:]])
        loss, parts = sup_loss(net, M, D, t, g) if ARM == "sup" else td_loss(net, tnet, M, D, t, g)
        if loss is None:
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pt, pn in zip(tnet.parameters(), net.parameters()):
                pt.lerp_(pn, EMA)
        if it % 200 == 0:
            log.append(dict(it=it, secs=round(time.time() - t0, 1), loss=float(loss.detach()), **parts))
            print(" ".join(f"{k} {v:.4g}" for k, v in log[-1].items()), flush=True)
        it += 1
    return it, log


# ------------------------------------------------------------------------------------------------------------ scoring

@torch.no_grad()
def offline(net, M, E, how="model"):
    """Card 202.1's offline measure on its held-out steps: does the preferred move bring a remembered token nearer?
    how: "model" (the closeness of each move's imagined state); "holds" (baseline: 1 where the imagined state shows the
    token beside the agent, else 0: the one-step model with no closeness)."""
    net.eval()
    idx = torch.nonzero(torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"] & ~E["sleepb"])[:, 0]
    gen = torch.Generator(device=dev).manual_seed(0)
    rows = {k: [] for k in ("kind", "dmin", "chance", "hit", "hit_clear", "close", "inview", "anyview", "ep", "over")}
    one = lambda n: torch.ones(n, dtype=torch.long, device=dev)
    for ki, kind in enumerate(KINDS4):
        for i in range(0, len(idx), 768):
            t = idx[i:i + 768]
            dmin, lowers, z, niv, anyv = truth(E, t, kind)
            m = (dmin >= 2) & (dmin <= 12)
            if not m.any():
                continue
            t, lowers, z = t[m], lowers[m], z[m]
            res = []
            for clear in (False, True):
                S.VIEW_ONLY = clear
                St = M.encode(E, t)
                sc = []
                for a in range(1, 5):
                    st = imagine(M, St, torch.full_like(t, a))
                    if how == "holds":
                        sc.append(torch.stack([holds_imagined(st, one(len(t)), 0 * one(len(t)), NB4[c] * one(len(t)), z) for c in range(4)], 1).any(1).float())
                    else:
                        sc.append(torch.sigmoid(beside_score(net, st, z)))
                res.append(torch.stack(sc, 1))
            S.VIEW_ONLY = False
            tie = 1e-6 * torch.rand(res[0].shape, device=dev, generator=gen)
            pref, prefc = (res[0] + tie).argmax(1), (res[1] + tie).argmax(1)
            best = res[0].amax(1)
            rows["kind"].append(np.full(len(t), ki)); rows["dmin"].append(dmin[m].cpu().numpy())
            rows["chance"].append(lowers.float().mean(1).cpu().numpy())
            rows["hit"].append(lowers.gather(1, pref[:, None])[:, 0].cpu().numpy())
            rows["hit_clear"].append(lowers.gather(1, prefc[:, None])[:, 0].cpu().numpy())
            rows["close"].append(best.cpu().numpy())
            rows["over"].append((best > 1.1 * GAMMA ** (dmin[m] - 2)).cpu().numpy())
            rows["inview"].append(niv[m].cpu().numpy()); rows["anyview"].append(anyv[m].cpu().numpy())
            rows["ep"].append(E["ep"][t.cpu().numpy()])
    R = {k: np.concatenate(v) for k, v in rows.items()}

    def part(m):
        if m.sum() == 0:
            return None
        hm = R["hit"][m]
        return dict(steps=int(m.sum()), prefers_lowering_move=float(hm.mean()), ci=X.boot_ci(lambda ii: float(hm[ii].mean()), R["ep"][m], n_boot=300),
                    bank_cleared=float(R["hit_clear"][m].mean()), chance=float(R["chance"][m].mean()), over_estimate=float(R["over"][m].mean()),
                    rank_corr=float(np.mean([X.spearman(-R["close"][m & (R["kind"] == k)], R["dmin"][m & (R["kind"] == k)]) for k in range(4) if (m & (R["kind"] == k)).sum() > 30])),
                    mean_closeness_by_distance={str(d): float(R["close"][m & (R["dmin"] == d)].mean()) for d in (2, 3, 4, 6, 8, 12) if (m & (R["dmin"] == d)).any()},
                    by_kind={KINDS4[k]: [float(R["hit"][m & (R["kind"] == k)].mean()), int((m & (R["kind"] == k)).sum())] for k in range(4) if (m & (R["kind"] == k)).any()},
                    by_distance={f"{lo}-{hi}": [float(R["hit"][m & (R["dmin"] >= lo) & (R["dmin"] <= hi)].mean()), int((m & (R["dmin"] >= lo) & (R["dmin"] <= hi)).sum())]
                                 for lo, hi in ((2, 2), (3, 3), (4, 6), (7, 12)) if (m & (R["dmin"] >= lo) & (R["dmin"] <= hi)).any()})
    inv, bank = R["inview"], ~R["anyview"]
    return dict(in_view=part(inv), bank_only=part(bank), all=part(np.ones(len(inv), bool)))


@torch.no_grad()
def datacheck(M, E):
    """On held-out daylight steps, for goals drawn as in training: does the goal hold in the imagined next state where it
    is observed in the recorded one?"""
    g = torch.Generator(device=dev).manual_seed(0)
    te = torch.nonzero(E["nxt"] & torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"])[:, 0]
    te = te[torch.randperm(len(te), device=dev, generator=g)[:40000]]
    acc = {k: [] for k in ("typ", "real", "imag", "p_next")}
    global P_NEXT, P_FUT
    for pn, pf in ((P_NEXT, P_FUT), (1.0, 0.0)):
        keep = P_NEXT, P_FUT
        P_NEXT, P_FUT = pn, pf
        for i in range(0, len(te), 512):
            t = te[i:i + 512]
            typ, slot, cell, tok = draw_goals(E, t, g)
            st = imagine(M, M.encode(E, t), E["act"][t])
            acc["typ"].append(typ); acc["real"].append(goal_holds(E, t + 1, typ, slot, cell, tok)); acc["imag"].append(holds_imagined(st, typ, slot, cell, tok))
            acc["p_next"].append(torch.full_like(typ, int(pn == 1.0)))
        P_NEXT, P_FUT = keep
    R = {k: torch.cat(v).cpu().numpy().astype(bool if k != "typ" else int) for k, v in acc.items()}
    out = {}
    for pn, lab in ((False, "drawn_as_in_training"), (True, "drawn_from_the_next_state")):
        for ty, nm in ((1, "world"), (0, "body")):
            m = (R["p_next"] == pn) & (R["typ"] == ty)
            r, im = R["real"][m], R["imag"][m]
            out[f"{lab}/{nm}"] = dict(goals=int(m.sum()), holds_next=float(r.mean()), imagined_holds_where_it_does=float(im[r].mean()) if r.any() else None,
                                      imagined_holds_where_it_does_not=float(im[~r].mean()), agree=float((im == r).mean()))
    return out


def load_model():
    ck = torch.load(P.ROOT / "runs" / f"{MODEL}.pt")
    M = S.Net().to(dev).eval()
    M.load_state_dict(ck["net"])
    for p_ in M.parameters():
        p_.requires_grad_(False)
    return M, ck


def load_close(name, out=None):
    global GOAL, GAMMA, READ, FORM, KIT, PRIOR
    ck = torch.load((out or OUT) / f"{name}.pt")
    GOAL, GAMMA, FORM, KIT, PRIOR = ck["goal"], ck["gamma"], ck.get("form", "read"), ck.get("kiter", KIT), ck.get("prior", "none")
    if "--mapread" not in sys.argv:                                  # a fit is read as it was fitted, unless the call says otherwise (a check)
        READ = ck.get("read", "all")
    net = Close().to(dev)
    net.load_state_dict(ck["net"])
    if PRIOR == "reader":
        global READER
        sys.path.insert(0, str(ROOT / "tools" / "card211"))
        from reader import Reader
        READER = Reader(CW.shape[0], W, SIDE, ck["reader_radius"], body=False).to(dev)
        READER.load_state_dict(ck["reader"]); READER.eval()
    return net.eval(), ck


if __name__ == "__main__":
    t00 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.44)))
    torch.manual_seed(SEED); np.random.seed(SEED)
    M, mck = load_model()
    if "--datacheck" in sys.argv or "--baseline" in sys.argv:
        E = P.load("eval", SEED); PL.prepare(E, mck["stats"]); S.attach(E)
        if "--datacheck" in sys.argv:
            res = datacheck(M, E)
            json.dump(res, open(OUT / f"datacheck_s{SEED}.json", "w"), indent=1)
        else:                                                     # the one-step model with no closeness: a move is preferred only if it shows the token beside the agent
            res = dict(offline=offline(Close().to(dev), M, E, "holds"))
            json.dump(res, open(OUT / f"baseline_holds_s{SEED}.json", "w"), indent=1)
        print(json.dumps(res))
        sys.exit()
    L = prep2.load(arg("--data", "learn2").split(","), SEED)
    PL.prepare(L, mck["stats"]); S.attach(L); positions(L)
    net = Close().to(dev)
    iters, log = train(net, M, L)
    nL = L["n"]
    del L
    torch.cuda.empty_cache()
    torch.save(dict(net=net.state_dict(), stats=mck["stats"], seed=SEED, arm=ARM, goal=GOAL, gamma=GAMMA, model=MODEL, data=arg("--data", "learn2"), ownshare=OWNSHARE, read=READ, boot=BOOT, expectile=XT, hind=HIND, form=FORM, kiter=KIT), OUT / f"{NAME}.pt")
    E = P.load("eval", SEED); PL.prepare(E, mck["stats"]); S.attach(E)
    res = dict(name=NAME, arm=ARM, goal=GOAL, read=READ, boot=BOOT, expectile=XT, hind=HIND, form=FORM, kiter=KIT, seed=SEED, gamma=GAMMA, model=MODEL, iters=iters, iters_asked=ITERS, batch=B, train_steps=nL,
               train_seconds=log[-1]["secs"] if log else None, params=sum(p.numel() for p in net.parameters()), log=log)
    res["offline"] = offline(net, M, E)
    res["seconds"] = time.time() - t00
    res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(res, open(OUT / f"{NAME}.json", "w"), indent=1)
    print(f"\n{NAME}: {iters} iterations on {nL} steps, {res['seconds']:.0f} s, RAM {res['peak_ram_gb']:.1f} GB, GPU {res['peak_gpu_gb']:.1f} GB")
    print("offline:", json.dumps(res["offline"]))
