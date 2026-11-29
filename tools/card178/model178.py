"""Card 178: card 171's model, with one addition: a slot's prediction reads only the slots on its kept edges.

  training   each other slot's message is left out of a slot's context with probability DROP (per example, slot, call);
             the same mask covers the cube's "in view after" head, the one other place a slot reads the others.
  edges      edge a<-b is kept if, on held-out episodes, leaving b out raises the loss of a's predictions by more than
             Z_KEEP standard errors of the paired difference (CDL's test by exclusion; no penalty weight).
  use        from step SWITCH of training, and in the search, only kept edges are read: a closed edge makes a's
             prediction exactly blind to b.
Card 171's training loop is used as it is (tools/card171/model171.py); the switch happens at one of its reports.
"""
import numpy as np
import torch
import torch.nn.functional as F
import model171 as M1

M = M1.M
DEV = M.DEV
DROP, Z_KEEP, SWITCH = 0.5, 3.0, 2800


class SceneWNet178(M1.SceneWNet171):
    def __init__(self, n_slots=5, mov_si=1, **kw):
        super().__init__(n_slots=n_slots, mov_si=mov_si, **kw)
        self.register_buffer("edge", torch.ones(n_slots, n_slots))      # edge[a, b] = 1: a's prediction reads b
        self.drop = DROP
        self.override = None                                             # [S, S], the exclusion test only

    def mask(self, B, dev):
        S = self.n_slots
        m = (self.edge if self.override is None else self.override)[None].expand(B, S, S)
        if self.override is None and self.training and torch.is_grad_enabled() and self.drop > 0:
            m = m * (torch.rand(B, S, S, device=dev) >= self.drop).float()
        return m * (1.0 - torch.eye(S, device=dev))[None]

    def forward_transition(self, h, vis_logit, aim, u_act):
        B, S, D = h.shape
        mk = self.mask(B, h.device)
        val = self.slot_val(h)
        p_vis_mov = torch.sigmoid(vis_logit)
        p_vis = torch.ones(B, S, 1, device=h.device, dtype=h.dtype)
        p_vis[:, self.mov_si, 0] = p_vis_mov
        u_slot = torch.zeros(B, S, 3, device=h.device, dtype=h.dtype)
        u_slot[:, self.mov_si] = aim
        se = self.slot_emb(torch.arange(S, device=h.device))[None].expand(B, S, -1)
        m = self.ctx_tok(torch.cat([se, h, val.unsqueeze(-1), p_vis, u_slot], dim=-1))
        c_other = torch.einsum("bas,bsd->bad", mk, m)                    # only the slots on a's edges
        ae = self.act_enc(u_act)[:, None].expand(B, S, -1)
        tr_h = self.trans_mlp(torch.cat([se, h, val.unsqueeze(-1), p_vis, u_slot, ae, c_other], dim=-1))
        chg_logit = self.chg_head(tr_h).squeeze(-1)
        p_chg = torch.sigmoid(chg_logit).unsqueeze(-1)
        h_next = F.normalize(h + p_chg * self.dh_head(tr_h), dim=-1)
        val_next = self.slot_val(h_next)
        q = F.softplus(self.q_head(tr_h))
        q_lo, q_hi = val_next.detach() - q[..., 0], val_next.detach() + q[..., 1]
        mov_h, mov_tr = h_next[:, self.mov_si], tr_h[:, self.mov_si]
        seen = mk[:, self.mov_si].clone(); seen[:, self.mov_si] = 1.0     # the cube's head reads its own value always
        vis_next_logit = self.next_vis_head(torch.cat([mov_h, mov_tr, val_next * seen, aim, p_vis_mov[:, None]], dim=-1)).squeeze(-1)
        aim_next = aim + p_chg[:, self.mov_si] * self.next_aim_head(torch.cat([mov_h, mov_tr, aim], dim=-1))
        return dict(chg_logit=chg_logit, p_chg=p_chg.squeeze(-1), h_next=h_next, val_next=val_next,
                    vis_next_logit=vis_next_logit, aim_next=aim_next, ctx_m=m, q_lo=q_lo, q_hi=q_hi)


def load(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    cls = SceneWNet178 if "card178" in ck["meta"] else M1.SceneWNet171 if "card171" in ck["meta"] else M.SceneWNet
    net = cls(n_slots=ck["n_slots"], mov_si=ck["mov_si"]).to(DEV)
    net.load_state_dict(ck["state_dict"]); net.eval()
    if cls is SceneWNet178:
        net.drop = 0.0
    return net, ck


@torch.no_grad()
def read_all(net, Z):
    out = dict(h=[], val=[], vis_logit=[], aim=[])
    for i in range(0, len(Z), 256):
        eo = net.encode(torch.from_numpy(Z[i:i + 256]).to(DEV))
        for k in out:
            out[k].append(eo[k])
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def edge_test(net, Z, tc, ep, meta):
    """Edges by exclusion on held-out episodes. No simulator truth: "after" is the encoder's reading of the next frame.
    -> keep [S, S] (bool), z [S, S], rise [S, S] (mean rise in loss with b left out)."""
    was = net.training
    net.eval()
    S, mov, kinds = net.n_slots, net.mov_si, meta["slot_kind"]
    r = read_all(net, Z)
    s = torch.as_tensor(np.where(ep[:-1] == ep[1:])[0], dtype=torch.long, device=DEV)
    u = torch.from_numpy(M.make_u_act(tc, meta)).to(DEV)[s]
    v0, v1 = r["val"][s], r["val"][s + 1]
    in0, in1 = r["vis_logit"][s] >= 0, r["vis_logit"][s + 1] >= 0
    moved = (r["aim"][s + 1] - r["aim"][s]).norm(dim=-1) * 0.1 > 0.02

    def losses():
        t = net.forward_transition(r["h"][s], r["vis_logit"][s], r["aim"][s], u)
        L = torch.zeros(len(s), S, device=DEV)
        for k in range(S):
            if kinds[k] == "lock":
                c = (v1[:, k] > 0) != (v0[:, k] > 0)
                L[:, k] = F.binary_cross_entropy_with_logits(t["val_next"][:, k], (v1[:, k] > 0).float(), reduction="none")
            elif kinds[k] == "slide":
                c = (v1[:, k] - v0[:, k]).abs() > 0.18
                L[:, k] = (t["val_next"][:, k] - v1[:, k]).abs()
            elif k == mov:
                c = (in0 != in1) | (in0 & in1 & moved)
                L[:, k] = F.binary_cross_entropy_with_logits(t["vis_next_logit"], in1.float(), reduction="none") \
                    + ((t["aim_next"] - r["aim"][s + 1]).norm(dim=-1) * in1.float())
            else:
                continue
            L[:, k] = L[:, k] + F.binary_cross_entropy_with_logits(t["chg_logit"][:, k], c.float(), reduction="none")
        return L

    ones = torch.ones(S, S, device=DEV)
    net.override = ones
    full = losses()
    keep, z, rise = np.zeros((S, S), bool), np.zeros((S, S)), np.zeros((S, S))
    for a in range(S):
        for b in range(S):
            if a == b or kinds[a] == "other":
                continue
            o = ones.clone(); o[a, b] = 0.0
            net.override = o
            d = (losses()[:, a] - full[:, a]).double()
            rise[a, b] = float(d.mean())
            z[a, b] = float(d.mean() / (d.std() / len(d) ** 0.5 + 1e-12))
            keep[a, b] = bool(rise[a, b] > 0 and z[a, b] > Z_KEEP)
    net.override = None
    net.train(was)
    return keep, z, rise


def hand_edges(meta, S):
    """The gate's upper bound only: the scene's true dependences, written by hand."""
    e = np.zeros((S, S), bool)
    for slide, lock in meta["cause_of"].items():
        e[int(slide), int(lock)] = True
    if meta["cont_si"] is not None:
        e[meta["mov_si"], meta["cont_si"]] = True
    return e


def train_model(Z, tc, ep, seed=0, steps=3500, edges=None, hand=False, holdout=None, log=print):
    """Card 171's training (chains and range) with random leaving-out until SWITCH, then the kept edges only.
    edges: a fixed [S, S] array; hand: the hand-set ones; else found by exclusion on holdout = (Z, tc, ep)."""
    box = {}

    class Net(SceneWNet178):
        def __init__(self, **kw):
            super().__init__(**kw)
            box["net"] = self

    disc = M.discover_slots

    def rec(*a):
        out = disc(*a)
        box["meta"] = out[0]
        return out

    def hook(msg):
        log(msg)
        if f"step={SWITCH}/" in msg:
            net, meta = box["net"], box["meta"]
            if edges is not None:
                e, info = np.asarray(edges, bool), dict(how="given")
            elif hand:
                e, info = hand_edges(meta, net.n_slots), dict(how="hand")
            else:
                e, z, rise = edge_test(net, *holdout, meta)
                info = dict(how="exclusion", z=np.round(z, 1).tolist(), rise=np.round(rise, 4).tolist(), holdout_transitions=int((holdout[2][:-1] == holdout[2][1:]).sum()))
            net.edge.copy_(torch.from_numpy(e.astype(np.float32)).to(DEV))
            net.drop = 0.0
            box["info"] = dict(info, edges=e.astype(int).tolist(), drop=DROP, z_keep=Z_KEEP, switch=SWITCH)
            log(f"edges at step {SWITCH} ({info['how']}): {e.astype(int).tolist()}" + (f" z {info['z']}" if "z" in info else ""))

    keep_cls = M1.SceneWNet171
    M1.SceneWNet171, M.discover_slots = Net, rec
    try:
        net, meta = M1.train_model(Z, tc, ep, seed=seed, steps=steps, chains=True, rng_head=True, log=hook)
    finally:
        M1.SceneWNet171, M.discover_slots = keep_cls, disc
    net.__class__ = SceneWNet178
    meta["card178"] = box["info"]
    return net, meta
