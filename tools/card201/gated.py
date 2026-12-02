"""Card 201: sparsely-gated condition slots over an episodic token memory, trained by one of two objectives.

The backbone (the same for every arm):
  bank     the episodic memory of world tokens (p, z, t), kept by position (prep.py): per position, the latest look and
           the last look of the visit before.
  read     a learned, additive read of the bank around a query position: every entry within 4 positions, with its
           offset from the query, its age and its token, through one small network, summed. The read at the agent's own
           position covers the current view (entries of age 0) and what is remembered around it.
  state    K condition slots c_t. Each step, x_t = [read at the agent, the body tokens, the facing, their change from the step before, the previous action]
           and c_{t-1} give a gate g_t in [0, 1]^K and a candidate; c_t = c_{t-1} + g_t (candidate - c_{t-1}).
           g = max(0, tanh(s + noise)), the noise falling to 0 over the first 80% of training; a gate that is exactly 0 leaves its slot untouched. Openings are penalised
           (L0, straight-through; GateL0RD, Gumbsch et al. 2021). One change from the paper: a shut gate passes gradient
           with slope 1, so the prediction loss can reopen it; with the paper's zero slope every gate shut for good.
  heads    predictions of future tokens read (c_t, the memory, the action), as the card writes them, and never the body
           tokens: a body token from (c_t, the bank's read at the agent, the facing, its slot, the horizon, the action);
           a world token at a position from (c_t, the bank's read there, the position's offset, the facing, the horizon,
           the action). So c_t is the only way the body's state reaches a prediction.

Arms:
  A   event-jump + change-weighted consequence: (1) tokens at the next step, distance error, weighted by how much the
      token changes; (2) the size of that change; (3) at the next gate opening: the body tokens, the state itself and
      the time until it; (4) whether the episode ends here.
  B   multi-horizon contrastive: the tokens k steps on (k = 1, 2, 4, 8, 16 or 32), each told apart from the other
      targets in the batch (InfoNCE); every token weighs the same. Nothing else.
  ub  the upper bound: the gate is trained on the true event boundaries and the state on true conditions (labels).
  --lam 0 with A or B is the ungated baseline.

  bash tools/card181/run.sh 400 python tools/card201/gated.py --arm A --lam 0.03 --seed 0 [--secs 100] [--val] [--tag x]
      -> runs/201/<arm>_lam<lam>[_val][_tag]_s<seed>.json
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
import datacheck as DC  # noqa: E402
import prep as P  # noqa: E402
import score as S  # noqa: E402
from prep import K, OFF, W  # noqa: E402

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
ARM, LAM, SEED = arg("--arm", "A"), float(arg("--lam", 0.03)), int(arg("--seed", 0))
SECS, VAL, TAG = float(arg("--secs", 100)), "--val" in sys.argv, arg("--tag", "")
NK, ND, HID = int(arg("--slots", 8)), int(arg("--slotdim", 16)), 256
BATCH, LEN, QW, NB = int(arg("--batch", 96)), int(arg("--len", 64)), 4096, 1024
NOISE, TEMP, R = float(arg("--noise", 0.1)), 0.1, 4
WARM = float(arg("--warm", 0.25))    # every gate is held open for this share of training (the candidate has to mean something
#                                     before a gate can be worth opening); the L0 weight then rises from 0 over the same share
HORIZONS = (1, 2, 4, 8, 16, 32)
JUMP = len(HORIZONS)                                    # the horizon index that means "at the next gate opening"
DT_BINS = torch.tensor([1, 2, 4, 8, 16, 32])            # time to the next opening: bins 1, 2, 3-4, 5-8, 9-16, 17-32, over 32
dev = "cuda"
OUT = P.ROOT / "runs" / "201"
NAME = f"{ARM}_lam{LAM:g}{'_val' if VAL else ''}{TAG}_s{SEED}"
PROBES = ("wood", "stone", "wood_pickaxe", "stone_pickaxe", "table_in_view", "food_empty", "drink_empty", "energy_empty",
          "health_low", "threat_near")


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def fourier(x, freqs):
    return torch.cat([torch.sin(math.pi * x[..., None] * freqs), torch.cos(math.pi * x[..., None] * freqs)], -1)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        dx, dy = torch.meshgrid(torch.arange(-R, R + 1), torch.arange(-R, R + 1), indexing="ij")
        s.register_buffer("dx", dx.reshape(-1)); s.register_buffer("dy", dy.reshape(-1))
        f = torch.tensor([0.5, 1.0, 2.0])
        xy = torch.stack([s.dx, s.dy], -1).float() / R
        s.register_buffer("posfeat", torch.cat([xy, fourier(xy, f).flatten(-2)], -1))               # (81, 14)
        s.register_buffer("agef", torch.tensor([1.0, 2.0, 4.0]))
        s.register_buffer("posf", f)
        s.entry = mlp(64 + 14 + 8 + 1, 128, 129)
        s.zlin = nn.Linear(64, 128, bias=False)
        s.rnorm = nn.LayerNorm(128)
        s.slot_emb = nn.Embedding(18, 32)
        s.body = mlp(64 + 32, 128, 128)
        s.bnorm = nn.LayerNorm(128)
        s.act_emb = nn.Embedding(17, 16)
        s.hor_emb = nn.Embedding(len(HORIZONS) + 1, 16)
        s.cell = nn.Sequential(nn.Linear(2 * (128 + 128 + 2) + 16 + NK * ND, HID), nn.ReLU(), nn.Linear(HID, HID), nn.ReLU())
        s.gate = nn.Linear(HID, NK)
        s.cand = nn.Linear(HID, NK * ND)
        nn.init.constant_(s.gate.bias, 0.5)             # gates start open
        s.c0 = nn.Parameter(torch.zeros(NK * ND))
        s.hbody = mlp(NK * ND + 32 + 16 + 16 + 130, HID, 65)
        s.hworld = mlp(NK * ND + 128 + 16 + 16 + 14 + 2, HID, 65)
        s.hterm = mlp(NK * ND, 128, 1)
        s.hjump = mlp(NK * ND, HID, NK * ND + len(DT_BINS) + 1)
        s.hcond = nn.Linear(NK * ND, len(PROBES) + 16)  # the upper bound's supervised conditions

    def read(s, D, steps, qx, qy):
        """The bank as it stands after frame `steps`, read around the positions (qx, qy) from the agent. -> (m, 128)"""
        lin = (qx[:, None] + W + s.dx[None]) * (2 * W + 1) + (qy[:, None] + W + s.dy[None])          # (m, 81)
        e = torch.gather(D["win"][steps], 2, lin[:, None].expand(-1, 2, -1)).long()                  # (m, 2, 81)
        mask = e >= 0
        ec = e.clamp(min=0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = D["zw"][ec]
            a = torch.log1p((steps[:, None, None] - ec // 62).float()) / math.log(1000.0)
            agefeat = torch.cat([a[..., None], (a == 0)[..., None].float(), fourier(a, s.agef)], -1)
            rank = torch.zeros_like(a); rank[:, 1] = 1
            feat = torch.cat([z, s.posfeat[None, None].expand(len(steps), 2, -1, -1), agefeat, rank[..., None]], -1)
            o = s.entry(feat)
            u = (o[..., 1:] + s.zlin(z)) * (torch.sigmoid(o[..., :1]) * mask[..., None])
            r = u.sum((1, 2))
        return s.rnorm(r.float())

    def inputs(s, D, steps):
        """x_t without the previous action: the read at the agent, the body tokens, the facing. -> (m, 258)"""
        zero = torch.zeros_like(steps)
        b = s.body(torch.cat([D["zbs"][steps].float(), s.slot_emb.weight[None].expand(len(steps), -1, -1)], -1)).sum(1)
        return torch.cat([s.read(D, steps, zero, zero), s.bnorm(b), D["face"][steps]], -1)

    @staticmethod
    def with_change(x, first):
        """x: (m, 258) for consecutive steps; first: (m,) bool, an episode's or a window's first step.
        -> (m, 516): the input and its change from the step before (0 at a first step)."""
        d = torch.zeros_like(x)
        d[1:] = x[1:] - x[:-1]
        d[first] = 0
        return torch.cat([x, d], -1)

    def step(s, x, c, noise):
        h = s.cell(torch.cat([x, c.detach()], -1))        # the state reaches the gate and the candidate as a value only: its
        sg = s.gate(h)                                    # gradient flows back along the carry c_t = c_{t-1} + g (...), not
        #                                                   through 64 nested gates (which gave non-finite gradients)
        if ARM == "ub":
            sg = sg[:, :1].expand(-1, NK)                 # the upper bound has one gate for all slots: it is told the boundary
        if noise:
            sg = sg + noise * torch.randn_like(sg)
        gl = torch.tanh(sg)
        sur = torch.where(sg > 0, gl, sg.clamp(min=-5))  # backward: tanh's slope when open; 1 when shut, so a shut gate
        g = sur + (torch.relu(gl) - sur).detach()        # still hears what opening would gain. Forward: max(0, tanh)
        return sg, g, torch.tanh(s.cand(h)).view(-1, NK, ND)

    def roll(s, x, noise=0.0, forced=False):
        """x: (B, L, 532) -> states (B, L, K*D), gate pre-activations and gates (B, L, K). The first step loads the state."""
        B, L = x.shape[:2]
        c = s.c0[None].expand(B, -1)
        C, SG, G = [], [], []
        for t in range(L):
            sg, g, cand = s.step(x[:, t], c, noise)
            if t == 0 or forced:
                g = torch.ones_like(g)
            c = (c.view(B, NK, ND) + g[..., None] * (cand - c.view(B, NK, ND))).reshape(B, -1)
            C.append(c); SG.append(sg); G.append(g)
        return torch.stack(C, 1), torch.stack(SG, 1), torch.stack(G, 1)

    def body_head(s, c, ctx, hor, act):
        """c: (m, K*D); ctx: (m, 130), the bank's read at the agent and the facing (no body token); hor, act: (m,)
        -> the 18 body tokens (m, 18, 64) and the predicted size of their change (m, 18)."""
        m = len(c)
        i = torch.cat([c[:, None].expand(-1, 18, -1), s.slot_emb.weight[None].expand(m, -1, -1), ctx[:, None].expand(-1, 18, -1),
                       s.hor_emb(hor)[:, None].expand(-1, 18, -1), s.act_emb(act)[:, None].expand(-1, 18, -1)], -1)
        o = s.hbody(i)
        return o[..., :64], o[..., 64]

    def world_head(s, c, r, q, face, hor, act):
        """r: the bank's read at the position q (its offset from the agent, (m, 2)); face: the agent's facing."""
        qn = q.float() / (W - R)
        o = s.hworld(torch.cat([c, r, qn, fourier(qn, s.posf).flatten(-2), face, s.hor_emb(hor), s.act_emb(act)], -1))
        return o[..., :64], o[..., 64]


def prepare(D, stats=None):
    """Tensors the model reads. Body tokens are centred and scaled per slot by one number, the mean size of the slot's
    own changes over the learning recordings, so that one unit is a typical change of that slot: a digit's change is a
    hundredth of the token's norm and would otherwise vanish in any loss. (Scaling by the slot's spread instead made a
    rarely held item's token 14 units long and its squared error swamped the rest.) A slot that never changes is left out."""
    zb = D["zb"].float()
    if stats is None:
        mu = zb.mean(0, keepdim=True)
        same = torch.as_tensor(D["ep"][1:] == D["ep"][:-1], device=dev)
        d = (zb[1:] - zb[:-1]).norm(dim=-1) * same[:, None]
        ch = d > 1e-4
        sd = (d.sum(0) / ch.sum(0).clamp(min=1))[None, :, None]
        stats = (mu, sd)
    mu, sd = stats
    D["zbs"] = torch.where(sd > 1e-4, (zb - mu) / sd.clamp(min=1e-4), torch.zeros_like(zb)).half()
    D["slot_used"] = (sd > 1e-4).reshape(-1)
    D["pos_t"] = torch.as_tensor(D["pos"].astype(np.int64), device=dev)
    D["ep_t"] = torch.as_tensor(D["ep"].astype(np.int64), device=dev)
    D["act"] = torch.as_tensor(D["act"].astype(np.int64), device=dev)
    D["face"] = torch.as_tensor(D["face"], device=dev).float()
    D["death_t"] = torch.as_tensor(D["ev_death"], device=dev).float()
    D["n"] = len(D["ep"])
    prev_same = torch.cat([torch.zeros(1, dtype=torch.bool, device=dev), D["ep_t"][1:] == D["ep_t"][:-1]])
    D["pact"] = torch.where(prev_same, torch.roll(D["act"], 1), torch.zeros_like(D["act"]))        # the action before frame t
    inv = D["inv"]
    cls = D["cls"]
    threat = np.isin(cls[:, :, 1:8], [K.ID["zombie"], K.ID["skeleton"], K.ID["arrow"]]).any((1, 2))
    y = np.stack([inv[:, K.ITEMS.index("wood")] > 0, inv[:, K.ITEMS.index("stone")] > 0, inv[:, K.ITEMS.index("wood_pickaxe")] > 0,
                  inv[:, K.ITEMS.index("stone_pickaxe")] > 0, (cls == K.ID["table"]).any((1, 2)), inv[:, 1] == 0, inv[:, 2] == 0,
                  inv[:, 3] == 0, inv[:, 0] <= 4, threat], 1)
    D["cond"] = torch.as_tensor(y, device=dev).float()
    D["invf"] = torch.as_tensor(inv, device=dev).float() / 9
    listed = np.zeros(D["n"], bool)
    for k in P.EVENTS:
        listed |= D[f"ev_{k}"]
    D["listed"] = torch.as_tensor(listed, device=dev).float()
    return stats


def weighted(err, d):
    """Change-weighted mean of a per-token error: half of the weight is spread evenly, half follows the change d."""
    w = 1 + d / d.mean().clamp(min=1e-6)
    return (w * err).sum() / w.sum()


def losses(net, D, start, ramp=1.0, ramp2=0.0):
    """One batch of windows starting at the steps `start`. -> dict of loss terms, and the share of gates open."""
    B = len(start)
    idx = start[:, None] + torch.arange(LEN, device=dev)[None]                                       # (B, L) absolute steps
    flat = idx.reshape(-1)
    wfirst = torch.zeros(B, LEN, dtype=torch.bool, device=dev); wfirst[:, 0] = True
    x0 = net.inputs(D, flat)
    ctx = torch.cat([x0[:, :128], x0[:, 256:]], -1)                                                  # the read at the agent, the facing
    face = D["face"][flat]
    x = torch.cat([net.with_change(x0, wfirst.reshape(-1)), net.act_emb(D["pact"][flat])], -1).view(B, LEN, -1)
    C, SG, G = net.roll(x, NOISE * (1 - ramp2), forced=ramp < 0)
    Cf = C.reshape(B * LEN, -1)
    out = {}
    opened = (SG[:, 1:] > 0).float()
    if ARM == "ub":                                     # the gate is told where the listed events are
        y = D["listed"][idx[:, 1:]][..., None].expand(-1, -1, NK)
        pw = ((1 - y.mean()) / y.mean().clamp(min=1e-4)).sqrt()
        out["gate_supervised"] = F.binary_cross_entropy_with_logits(4 * SG[:, 1:], y, pos_weight=pw)
    elif LAM > 0 and ramp > 0:
        # the count of open gates, straight-through with slope 1 (GateL0RD), for every gate above -5
        sc = SG[:, 1:].clamp(min=-5)
        out["l0"] = LAM * ramp * (opened + sc - sc.detach()).sum(-1).mean()
    n = D["n"]
    same = lambda u, t: (u < n) & (D["ep_t"][u.clamp(max=n - 1)] == D["ep_t"][t])
    act = D["act"][flat]
    used = D["slot_used"]

    def world_queries(k):
        """QW random (step, view cell) pairs: the token at view cell j of frame step+k, asked from the bank at `step`."""
        qi = torch.randint(0, B * LEN, (QW,), device=dev)
        t = flat[qi]
        u = t + k[qi] if torch.is_tensor(k) else t + k
        ok = same(u, t)
        u = u.clamp(max=n - 1)
        j = torch.randint(0, 62, (QW,), device=dev)
        off = torch.as_tensor(OFF, device=dev)[j]
        q = D["pos_t"][u] - D["pos_t"][t] + off
        ok &= (q.abs() <= W - R).all(-1)
        q = q.clamp(-(W - R), W - R)
        return qi, t, u, j, q, ok

    if ARM in ("A", "ub"):
        one = torch.zeros(B * LEN, dtype=torch.long, device=dev)                                     # horizon index 0: one step
        nxt = (flat + 1).clamp(max=n - 1)
        ok = same(flat + 1, flat)
        qi, t, u, j, q, okw = world_queries(1)
        zhat, dhat = net.world_head(Cf[qi], net.read(D, t, q[:, 0], q[:, 1]), q, face[qi], one[qi], act[qi])
        tgt = D["zw"][u * 62 + j].float()
        lin = (q[:, 0] + W) * (2 * W + 1) + q[:, 1] + W
        e0 = D["win"][t, 0, lin].long()
        norm = lambda v: (v.pow(2).sum(-1) + 1e-6).sqrt()                                          # errors and changes are
        dw = torch.where(e0 >= 0, norm(tgt - D["zw"][e0.clamp(min=0)].float()), torch.zeros(QW, device=dev))   # distances, not squares
        errw = norm(zhat - tgt)
        if ARM == "A":
            bhat, bd = net.body_head(Cf, ctx, one, act)
            btgt = D["zbs"][nxt].float()
            db = norm(btgt - D["zbs"][flat].float())                                                 # (BL, 18)
            errb = norm(bhat - btgt)
            m = ok[:, None] & used[None]
            out["next_tokens"] = (18 * weighted(errb[m], db[m]) + 62 * weighted(errw[okw], dw[okw])) / 80
            out["_body"], out["_world"] = errb[m].mean().detach(), errw[okw].mean().detach()
            out["change_size"] = (18 * F.mse_loss(bd[m], torch.log1p(db[m])) + 62 * F.mse_loss(dhat[okw], torch.log1p(dw[okw]))) / 80
            # the next gate opening inside the window
            op = (SG.detach() > 0).any(-1); op[:, 0] = False
            ar = torch.arange(LEN, device=dev)[None].expand(B, -1)
            first_after = torch.flip(torch.cummin(torch.flip(torch.where(op, ar, torch.full_like(ar, LEN)), [1]), 1).values, [1])
            tau = torch.cat([first_after[:, 1:], torch.full((B, 1), LEN, device=dev)], 1)            # first opening after t
            has = (tau < LEN).reshape(-1)
            if has.any():
                tauc = tau.clamp(max=LEN - 1)
                jump = torch.full_like(one, JUMP)
                jhat, _ = net.body_head(Cf[has], ctx[has], jump[has], act[has])
                jtgt = D["zbs"][torch.gather(idx, 1, tauc).reshape(-1)[has]].float()
                dj = norm(jtgt - D["zbs"][flat[has]].float())
                out["jump_tokens"] = weighted(norm(jhat - jtgt)[:, used], dj[:, used])
                jo = net.hjump(Cf[has])
                ctgt = torch.gather(C.detach(), 1, tauc[..., None].expand(-1, -1, NK * ND)).reshape(B * LEN, -1)[has]
                out["jump_state"] = F.mse_loss(jo[:, :NK * ND], ctgt)
                dt = (tau - ar).reshape(-1)[has]
                out["jump_time"] = F.cross_entropy(jo[:, NK * ND:], torch.bucketize(dt, DT_BINS.to(dev)))
            y = D["death_t"][flat]
            pw = (1 - D["death_rate"]) / D["death_rate"]
            w = 1 + (pw - 1) * y
            out["episode_end"] = (w * F.binary_cross_entropy_with_logits(net.hterm(Cf)[:, 0], y, reduction="none")).sum() / w.sum()
        else:
            out["world_tokens"] = errw[okw].mean()
            co = net.hcond(Cf[ok])
            np_ = len(PROBES)
            out["conditions"] = F.binary_cross_entropy_with_logits(co[:, :np_], D["cond"][nxt[ok]]) + F.mse_loss(co[:, np_:], D["invf"][nxt[ok]])
    else:                                               # B: tokens k steps on, told apart from the batch's other targets
        hk = torch.randint(0, len(HORIZONS), (B * LEN,), device=dev)
        k = torch.tensor(HORIZONS, device=dev)[hk]
        qi, t, u, j, q, okw = world_queries(k)
        zhat, _ = net.world_head(Cf[qi], net.read(D, t, q[:, 0], q[:, 1]), q, face[qi], hk[qi], act[qi])
        tgt = D["zw"][u * 62 + j].float()
        logit = F.normalize(zhat[okw], dim=-1) @ tgt[okw].T / TEMP
        lw = F.cross_entropy(logit, torch.arange(len(logit), device=dev))
        bi = torch.randint(0, B * LEN, (NB,), device=dev)
        ub_ = flat[bi] + k[bi]
        okb = same(ub_, flat[bi])
        bi, ub_ = bi[okb], ub_[okb]
        bhat, _ = net.body_head(Cf[bi], ctx[bi], hk[bi], act[bi])
        btgt = D["zbs"][ub_].float()
        d2 = (bhat[:, used].pow(2).sum(-1)[:, None] + btgt[:, used].pow(2).sum(-1)[None] - 2 * torch.einsum("isd,jsd->ijs", bhat[:, used], btgt[:, used]))
        lb = F.cross_entropy((-d2 / (2 * TEMP)).permute(0, 2, 1).reshape(-1, len(bi)),
                             torch.arange(len(bi), device=dev)[:, None].expand(-1, int(used.sum())).reshape(-1))
        out["contrastive"] = (18 * lb + 62 * lw) / 80
        out["_body"], out["_world"] = lb.detach(), lw.detach()
    return out, float(opened.mean()), float(opened.any(-1).float().mean())


def train(net, D, starts):
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    t0, it, log, bad = time.time(), 0, [], 0
    g = torch.Generator(device=dev).manual_seed(SEED)
    while True:
        el = time.time() - t0
        if el > SECS:
            break
        for pg in opt.param_groups:
            pg["lr"] = 1e-3 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * el / SECS)) * 0.95 + 0.05)
        st = starts[torch.randint(0, len(starts), (BATCH,), device=dev, generator=g)]
        out, slot_rate, any_rate = losses(net, D, st, min(1.0, el / (WARM * SECS) - 1), min(1.0, el / (0.8 * SECS)))
        loss = sum(v for k, v in out.items() if not k.startswith("_"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(gn)):
            bad += 1
            if bad <= 3:
                print("non-finite at", it, {k: float(v.detach()) for k, v in out.items()}, "grad norm", float(gn), flush=True)
            opt.zero_grad(set_to_none=True)
            it += 1
            continue
        opt.step()
        if it % 100 == 0:
            rec = dict(it=it, secs=round(el, 1), slot_rate=slot_rate, any_rate=any_rate, **{k: float(v.detach()) for k, v in out.items()})
            log.append(rec)
            print(" ".join(f"{k} {v:.4g}" for k, v in rec.items()), flush=True)
        it += 1
    if bad:
        print(f"{bad} batches skipped as non-finite", flush=True)
    return log, it


@torch.no_grad()
def run_all(net, D):
    """The state and the gates for every step of D, each episode run from its start. -> C (n, K*D), G (n, K)"""
    n = D["n"]
    X = torch.cat([net.inputs(D, torch.arange(i, min(i + 4096, n), device=dev)) for i in range(0, n, 4096)])
    X = torch.cat([net.with_change(X, torch.as_tensor(D["tin"] == 0, device=dev)), net.act_emb(D["pact"])], -1)
    first = np.flatnonzero(D["tin"] == 0)
    lens = np.diff(np.r_[first, n])
    T = int(lens.max())
    f = torch.as_tensor(first, device=dev)
    ln = torch.as_tensor(lens, device=dev)
    C, G = torch.zeros(n, NK * ND, device=dev), torch.zeros(n, NK, device=dev)
    c = net.c0[None].expand(len(first), -1)
    for t in range(T):
        act = ln > t
        ix = (f + t)[act]
        _, g, cand = net.step(X[ix], c[act], False)
        if t == 0:
            g = torch.ones_like(g)
        cn = (c[act].view(-1, NK, ND) + g[..., None] * (cand - c[act].view(-1, NK, ND))).reshape(len(ix), -1)
        c = c.clone(); c[act] = cn
        C[ix], G[ix] = cn, g
    return C, G


@torch.no_grad()
def query(net, D, C, steps, q):
    """The token the model expects one step on at the positions q (from the agent at `steps`). -> (m, 64)"""
    out = []
    one = torch.zeros(4096, dtype=torch.long, device=dev)
    for i in range(0, len(steps), 4096):
        s_, q_ = steps[i:i + 4096], q[i:i + 4096]
        z, _ = net.world_head(C[s_], net.read(D, s_, q_[:, 0], q_[:, 1]), q_, D["face"][s_], one[:len(s_)], D["act"][s_])
        out.append(z)
    return torch.cat(out)


def fit_probes(Ca, ya, Cb, yb):
    """Linear read-outs of the frozen state for each condition (labels: scoring only). -> AUROC per condition on b."""
    mu, sd = Ca.mean(0, keepdim=True), Ca.std(0, keepdim=True) + 1e-4
    lin = nn.Linear(Ca.shape[1], ya.shape[1]).to(dev)
    opt = torch.optim.Adam(lin.parameters(), 1e-2)
    pw = ((1 - ya.mean(0)) / ya.mean(0).clamp(min=1e-4)).clamp(max=100)
    Xa = (Ca - mu) / sd
    for _ in range(500):
        loss = F.binary_cross_entropy_with_logits(lin(Xa), ya, pos_weight=pw)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        sc = lin((Cb - mu) / sd)
    return {p: S.auroc_fast(sc[:, i], yb[:, i]) for i, p in enumerate(PROBES) if 30 <= int(yb[:, i].sum()) <= len(yb) - 30}


def evaluate(net, Lr, Ev, fit_sel, ev_sel, memory=True):
    """Lr: the set the probes are fitted on (steps fit_sel); Ev: the set scored (steps ev_sel for boundaries and probes)."""
    res = {}
    net.eval()
    CL, GL = run_all(net, Lr)
    CE, GE = (CL, GL) if Ev is Lr else run_all(net, Ev)
    opened = (GE > 0).cpu().numpy()
    sub = {k: Ev[k][ev_sel] for k in ["ep", "tin"] + [f"ev_{e}" for e in P.EVENTS + ("other_body",)]}
    res["boundaries"] = S.boundary_scores(opened.any(1)[ev_sel], sub, sub["tin"] == 0)
    res["slot_rates"] = [float(x) for x in opened[ev_sel][sub["tin"] > 0].mean(0)]
    res["mean_slot_rate"] = float(np.mean(res["slot_rates"]))
    res["slot_recall"] = {e: [float((sub[f"ev_{e}"] & S.near(opened[ev_sel][:, k], sub["ep"])).sum() / max(sub[f"ev_{e}"].sum(), 1))
                              for k in range(NK)] for e in P.EVENTS}
    fs, es = torch.as_tensor(fit_sel, device=dev), torch.as_tensor(ev_sel, device=dev)
    res["probes"] = fit_probes(CL[fs], Lr["cond"][fs], CE[es], Ev["cond"][es])
    res["probe_mean_auroc"] = float(np.mean(list(res["probes"].values())))
    if not memory:
        return res
    ro = DC.readout(Lr)
    TABLE = K.ID["table"]
    static = [K.ID[k] for k in K.STATIC]
    R_ = S.returns(Ev, 50)
    t, j = R_["t"], R_["j"]
    q = torch.as_tensor(Ev["pos"][t].astype(np.int64) - Ev["pos"][t - 1].astype(np.int64) + OFF[j], device=dev)
    lp = ro(query(net, Ev, CE, torch.as_tensor(t - 1, device=dev), q))
    lp0 = ro(Ev["zw"][torch.as_tensor(R_["e"], device=dev)])
    mem = {}
    for name, m in (("all", np.ones(len(t), bool)), ("across_dark", R_["dark"])):
        y = torch.as_tensor(R_["now"][m] == TABLE)
        mt = torch.as_tensor(m, device=dev)
        mem[f"table_auroc|{name}"] = dict(model=S.auroc_fast(lp[mt, TABLE].cpu(), y), last_seen=S.auroc_fast(lp0[mt, TABLE].cpu(), y),
                                          tables=int(y.sum()), returns=int(m.sum()))
    for name, m in (("51-150", (R_["gap"] > 50) & (R_["gap"] <= 150)), ("51-150_across_dark", (R_["gap"] > 50) & (R_["gap"] <= 150) & R_["dark"]),
                    ("over_150", R_["gap"] > 150)):
        m = m & np.isin(R_["last"], static)
        now = torch.as_tensor(R_["now"][m], device=dev)
        mt = torch.as_tensor(m, device=dev)
        mem[f"static_accuracy|{name}"] = dict(model=float((lp[mt].argmax(1) == now).float().mean()),
                                              last_seen=float((lp0[mt].argmax(1) == now).float().mean()), returns=int(m.sum()))
    Gs = S.sightings(Ev, [K.ID[m] for m in K.MOBS])
    ns = len(Gs["t0"])
    dxy = torch.stack([net.dx, net.dy], -1)                                                          # (81, 2)
    qq = torch.as_tensor(np.stack([Gs["qx"], Gs["qy"]], 1), device=dev)[:, None] + dxy[None]         # (ns, 81, 2)
    okq = (qq.abs() <= W - R).all(-1)
    st = torch.as_tensor(Gs["t1"] - 1, device=dev)[:, None].expand(-1, 81)
    qc = qq.clamp(-(W - R), W - R)
    lpq = ro(query(net, Ev, CE, st.reshape(-1), qc.reshape(-1, 2))).view(ns, 81, -1)
    e0 = Ev["win"][st.reshape(-1), 0, ((qc[..., 0] + W) * (2 * W + 1) + qc[..., 1] + W).reshape(-1)].long()
    lpn = ro(Ev["zw"][e0.clamp(min=0)]).view(ns, 81, -1)
    okn = okq & (e0 >= 0).view(ns, 81)
    ci = torch.as_tensor(Gs["cls"], device=dev)[:, None, None].expand(-1, 81, 1)
    bel = torch.gather(lpq, 2, ci)[..., 0].masked_fill(~okq, -1e9).max(1).values.cpu().numpy()
    naive = torch.gather(lpn, 2, ci)[..., 0].masked_fill(~okn, -1e9).max(1).values.cpu().numpy()
    mem["creature_within_4"] = dict(model=S.auroc(bel, Gs["y"]), last_seen=S.auroc(naive, Gs["y"]), recency=S.auroc(-Gs["dt"].astype(float), Gs["y"]),
                                    sightings=ns, seen_again=float(Gs["y"].mean()))
    res["memory"] = mem
    # the cost of one step of the state at a batch of one: the read at the agent, the body tokens, the gate
    steps = torch.arange(1000, 1300, device=dev)
    c = net.c0[None]
    with torch.no_grad():
        for rep in range(2):
            torch.cuda.synchronize(); t0 = time.time()
            xp = net.inputs(Ev, steps[:1])
            for i in range(len(steps)):
                xi = net.inputs(Ev, steps[i:i + 1])
                x = torch.cat([xi, xi - xp, net.act_emb(Ev["pact"][steps[i:i + 1]])], -1)
                xp = xi
                _, g, cand = net.step(x, c, False)
                c = (c.view(1, NK, ND) + g[..., None] * (cand - c.view(1, NK, ND))).reshape(1, -1)
            torch.cuda.synchronize()
            res["ms_per_step"] = (time.time() - t0) / len(steps) * 1000
    return res


if __name__ == "__main__":
    t00 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.5)))
    torch.manual_seed(SEED); np.random.seed(SEED)
    L = P.load("learn", SEED)
    stats = prepare(L)
    L["death_rate"] = float(L["ev_death"].mean())
    nL = L["n"]
    epL = L["ep"]
    val_ep = (epL % 7) == 3                             # held-out learning episodes, for choosing settings (--val)
    last = np.flatnonzero(np.r_[epL[1:] != epL[:-1], True])
    rem = last[np.searchsorted(last, np.arange(nL))] - np.arange(nL) + 1
    ok = rem >= LEN
    if VAL:
        ok &= ~val_ep
    starts = torch.as_tensor(np.flatnonzero(ok), device=dev)
    net = Net().to(dev)
    log, iters = train(net, L, starts)
    res = dict(arm=ARM, lam=LAM, seed=SEED, val=VAL, secs=SECS, iters=iters, slots=NK, slot_dim=ND, log=log,
               params=sum(p.numel() for p in net.parameters()))
    if VAL:
        res.update(evaluate(net, L, L, ~val_ep, val_ep, memory=False))
    else:
        E = P.load("eval", SEED)
        prepare(E, stats)
        res.update(evaluate(net, L, E, np.ones(nL, bool), E["src"] < 2))
    res["seconds"] = time.time() - t00
    res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    b = res["boundaries"]
    print(f"\n{NAME}: {iters} iterations; a gate opens on {b['rate']:.3f} of steps (mean slot {res['mean_slot_rate']:.3f})")
    for mode in ("strict", "lenient"):
        print(f"  {mode}: precision {b[mode]['precision']:.3f} macro F1 {b[mode]['macro_f1']:.3f} three groups {b[mode]['macro_f1_groups3']:.3f}"
              f" recall {json.dumps({k: round(v, 2) for k, v in b[mode]['recall'].items()})}")
    print(f"  other body changes found {b['recall_other_body']:.2f}; probes mean AUROC {res['probe_mean_auroc']:.3f}",
          json.dumps({k: round(v, 3) for k, v in res["probes"].items()}))
    if "memory" in res:
        print("  memory", json.dumps(res["memory"]), f"| {res['ms_per_step']:.2f} ms a step")
    print(f"  {res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.1f} GB, GPU {res['peak_gpu_gb']:.1f} GB", flush=True)
    json.dump(res, open(OUT / f"{NAME}.json", "w"), indent=1)
    torch.save(net.state_dict(), OUT / f"{NAME}.pt")
