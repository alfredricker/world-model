"""Card 202 (revised): a learned System 1 from recorded play, with no map and no rule of Crafter.

One network over card 203's state (the body tokens, the facing, an additive read of the token bank; plus the action
just taken):
  policy   pi(a | s, g): the recorded action, given a goal that did follow (one token, as card 203; hindsight) or no
           goal. With no goal it is the behaviour of the recordings.
  critic   f(s, a, g) = -d(phi(s, a), psi(g)), MRN, trained as TMD's contrastive critic (card 203's loss with the action
           added). g may be "the episode has ended": then f is the log of how soon the recordings ended after (s, a).
The bank is cleared, or cut to its newest entries, at random in training, so that memory varies apart from the world
(card 203: with 424 worlds a bank's contents named the episode).

  bash tools/card181/run.sh 580 python tools/card202/policy.py --seed 0 [--secs 300] [--bank full|frame] [--tag x]
      -> runs/202/pol_<bank>[_tag]_s<seed>.{json,pt}      (offline scores on held-out recordings)
  bash tools/card181/run.sh 580 python tools/card202/policy.py --live pol_full_s0 [--episodes 50] [--steps 600]
      [--temp 0.5] [--beta 0] [--clear] [--val]      -> runs/202/live_<...>.json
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card203"))
import data as X  # noqa: E402
import prep2  # noqa: E402
from data import K, OFF, P, W  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card201"))
import gated as G201  # noqa: E402

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
BANK, SEED, SECS, TAG = arg("--bank", "full"), int(arg("--seed", 0)), float(arg("--secs", 300)), arg("--tag", "")
GAMMA, B, LAT, MG, RW, HID = float(arg("--gamma", 0.98)), int(arg("--bs", 384)), 256, 8, 256, 512
P_CLEAR, P_CUT, P_NOACT, P_NOGOAL = 0.1, 0.2, 0.5, 0.5
NOCRITIC = "--no-critic" in sys.argv
READ, CW = arg("--read", "sum"), 64          # "conv": the bank's window as a 25 x 25 map of tokens through 8 convolutions
NEAR, NEARON, BAL = int(arg("--near", 2)), "--no-near" not in sys.argv, float(arg("--bal", 0.5))
dev = "cuda"
OUT = P.ROOT / "runs" / "202"
NAME = f"pol_{BANK}{TAG}_s{SEED}"
PF = 2 + 4 * 5
NA = 17


def posfeat(xy):
    q = xy.float() / W
    f = torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0], device=xy.device)
    return torch.cat([q, G201.fourier(q, f).flatten(-2)], -1)


def mrn(x, y):
    d = torch.relu(x - y)
    return d.view(*d.shape[:-1], LAT // MG, MG).amax(-1).mean(-1)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        lin = torch.arange((2 * W + 1) ** 2)
        s.register_buffer("wpos", posfeat(torch.stack([lin // (2 * W + 1) - W, lin % (2 * W + 1) - W], -1)))
        s.register_buffer("vpos", posfeat(torch.as_tensor(OFF)))
        s.register_buffer("agef", torch.tensor([1.0, 2.0, 4.0]))
        s.entry = G201.mlp(64 + PF + 8 + 1, 128, RW + 1)
        near = torch.nonzero(((lin // (2 * W + 1) - W).abs() <= NEAR) & ((lin % (2 * W + 1) - W).abs() <= NEAR))[:, 0]
        s.register_buffer("near", near)                     # the window's cells within NEAR of the agent
        s.nentry = G201.mlp(64 + PF + 2, 256, RW)
        s.nnorm = nn.LayerNorm(RW)
        s.zlin = nn.Linear(64, RW, bias=False)
        s.rnorm = nn.LayerNorm(RW)
        s.slot_emb = nn.Embedding(18, 32)
        s.body = G201.mlp(64 + 32, 128, 128)
        s.bnorm = nn.LayerNorm(128)
        s.act_emb = nn.Embedding(NA + 1, 32)                # index NA: the action before is not given
        if READ == "conv":
            s.zp = nn.Linear(64, 40, bias=False)
            s.cin = nn.Conv2d(2 * 43, CW, 1)
            s.cblocks = nn.ModuleList([nn.Sequential(nn.Conv2d(CW, CW, 3, padding=1), nn.ReLU(), nn.Conv2d(CW, CW, 3, padding=1)) for _ in range(4)])
            s.cnorm = nn.LayerNorm(10 * CW)
        s.trunk = G201.mlp((10 * CW if READ == "conv" else RW + (RW if NEARON else 0)) + 128 + 2 + 32, HID, HID)
        s.gbody = G201.mlp(64 + 32, 256, LAT)
        s.gworld = G201.mlp(64 + PF, 256, LAT)
        s.gend = nn.Parameter(torch.zeros(LAT))
        s.gnull = nn.Parameter(torch.zeros(LAT))
        s.pi = G201.mlp(HID + LAT, HID, NA)
        s.qsa = G201.mlp(HID + 32, HID, LAT)

    def read(s, D, steps, keep_age=None):
        """keep_age: (m,) the oldest entry read, in steps (0 = the current view only); None reads everything."""
        win = D["win"]
        e = (win[steps.to(win.device)].to(dev) if win.device.type == "cpu" else win[steps]).long()
        mask = e >= 0
        ec = e.clamp(min=0)
        age_steps = steps[:, None, None] - ec // 62
        if BANK == "frame":
            mask = mask & (age_steps == 0)
        elif keep_age is not None:
            mask = mask & (age_steps <= keep_age[:, None, None])
        if READ == "conv":
            # the window as a map: per position the two looks' tokens with their ages; convolutions carry what lies where
            # to the agent's cell (the read at the centre) and what there is at all (the largest value anywhere)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = D["zw"][ec]
                a = torch.log1p(age_steps.float()) / math.log(1000.0)
                mf = mask[..., None].float()
                f = torch.cat([s.zp(z) * mf, a[..., None] * mf, ((age_steps == 0)[..., None] & mask[..., None]).float(), mf], -1)   # (m, 2, 625, 43)
                x = f.permute(0, 1, 3, 2).reshape(len(steps), 2 * 43, 2 * W + 1, 2 * W + 1)
                x = s.cin(x)
                for blk in s.cblocks:
                    x = torch.relu(x + blk(x))
                r = torch.cat([x[:, :, W - 1:W + 2, W - 1:W + 2].flatten(1), x.amax((2, 3))], 1)
            return s.cnorm(r.float())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = D["zw"][ec]
            a = torch.log1p(age_steps.float()) / math.log(1000.0)
            agefeat = torch.cat([a[..., None], (a == 0)[..., None].float(), G201.fourier(a, s.agef)], -1)
            rank = torch.zeros_like(a); rank[:, 1] = 1
            feat = torch.cat([z, s.wpos[None, None].expand(len(steps), 2, -1, -1), agefeat, rank[..., None]], -1)
            o = s.entry(feat)
            u = (o[..., 1:] + s.zlin(z)) * (torch.sigmoid(o[..., :1]) * mask[..., None])
            r = u.sum((1, 2))
            if NEARON:                                      # the same entries close by, read apart: what is next to the agent
                zn, an, mn = z[:, 0, s.near], a[:, 0, s.near], mask[:, 0, s.near]                 # must not drown in the sum
                fn = torch.cat([zn, s.wpos[s.near][None].expand(len(steps), -1, -1), an[..., None], (an == 0)[..., None].float()], -1)
                rn = (s.nentry(fn) * mn[..., None]).sum(1)
        r = s.rnorm(r.float())
        return torch.cat([r, s.nnorm(rn.float())], -1) if NEARON else r

    def state(s, D, steps, pact, keep_age=None):
        b = s.body(torch.cat([D["zbs"][steps].float(), s.slot_emb.weight[None].expand(len(steps), -1, -1)], -1)).sum(1)
        return s.trunk(torch.cat([s.read(D, steps, keep_age), s.bnorm(b), D["face"][steps], s.act_emb(pact)], -1))

    def psi_body(s, tok, slot):
        return s.gbody(torch.cat([tok.float(), s.slot_emb(slot)], -1))

    def psi_world(s, tok, cell):
        return s.gworld(torch.cat([tok.float(), s.vpos[cell]], -1))

    def policy(s, h, g):
        return s.pi(torch.cat([h, g], -1))

    def q(s, h, a):
        return s.qsa(torch.cat([h, s.act_emb(a)], -1))


def prepare(D, stats=None):
    """Tensors the model reads and what sampling needs. The body tokens are centred and scaled per slot by the mean size
    of the slot's own changes (card 201's rule), computed in pieces to fit the GPU."""
    zb, ep, n = D["zb"], D["ep"], len(D["ep"])
    CH = 32768
    if stats is None:
        mu = torch.zeros(1, 18, 64, device=dev)
        dsum, dcnt = torch.zeros(18, device=dev), torch.zeros(18, device=dev)
        same = torch.as_tensor(ep[1:] == ep[:-1], device=dev)
        for i in range(0, n, CH):
            x = zb[i:i + CH + 1].float()
            mu += x[:CH].sum(0, keepdim=True)
            d = (x[1:] - x[:-1]).norm(dim=-1) * same[i:i + len(x) - 1, None]
            dsum += d.sum(0); dcnt += (d > 1e-4).sum(0)
        stats = (mu / n, (dsum / dcnt.clamp(min=1))[None, :, None])
    mu, sd = stats
    D["zbs"] = torch.empty_like(zb)
    for i in range(0, n, CH):
        x = zb[i:i + CH].float()
        D["zbs"][i:i + CH] = torch.where(sd > 1e-4, (x - mu) / sd.clamp(min=1e-4), torch.zeros_like(x)).half()
    del D["zb"]
    D["slot_used"] = (sd > 1e-4).reshape(-1)
    D["used_idx"] = torch.nonzero(D["slot_used"])[:, 0]
    D["act"] = torch.as_tensor(D["act"].astype(np.int64), device=dev)
    D["face"] = torch.as_tensor(D["face"], device=dev).float()
    D["n"] = n
    D["lab"] = torch.as_tensor(D["lab"].astype(np.int64), device=dev).clamp(min=0) if "lab" in D else D["act"]
    D["lab_ok"] = torch.as_tensor(D["lab_ok"], device=dev).float() if "lab_ok" in D else torch.ones(n, device=dev)
    cnt = torch.bincount(D["lab"][D["lab_ok"] > 0], minlength=NA).float()
    D["act_w"] = torch.where(cnt > 0, (cnt.sum() / (NA * cnt.clamp(min=1))) ** BAL, torch.ones_like(cnt))   # rare actions weigh more
    prev_same = torch.cat([torch.zeros(1, dtype=torch.bool, device=dev), torch.as_tensor(ep[1:] == ep[:-1], device=dev)])
    D["pact"] = torch.where(prev_same, torch.roll(D["act"], 1), torch.full_like(D["act"], NA))    # the action before frame t
    last = np.flatnonzero(np.r_[ep[1:] != ep[:-1], True])
    lastidx = last[np.searchsorted(last, np.arange(n))]
    D["lastidx_t"] = torch.as_tensor(lastidx, device=dev)
    D["died_t"] = torch.as_tensor(D["ev_death"][lastidx], device=dev)
    return stats


def sample_goals(net, D, t, g):
    """For states t: a goal that followed each (k steps on, k geometric) -> psi (m, LAT), kind (0 body, 1 world, 2 end),
    a mask of pairs of equal goals, and which samples are valid (the recording did not just stop before k)."""
    m = len(t)
    k = torch.empty(m, device=dev).geometric_(1 - GAMMA, generator=g).long()
    u = t + k
    past = u > D["lastidx_t"][t]
    isend = past & D["died_t"][t]
    valid = ~past | isend
    u = torch.minimum(u, D["lastidx_t"][t])
    typ = torch.where(isend, 2, torch.randint(0, 2, (m,), device=dev, generator=g))
    slot = D["used_idx"][torch.randint(0, len(D["used_idx"]), (m,), device=dev, generator=g)]
    cell = torch.randint(0, 62, (m,), device=dev, generator=g)
    gb, gw = D["zbs"][u, slot].float(), D["zw"][u * 62 + cell].float()
    y = torch.where((typ == 0)[:, None], net.psi_body(gb, slot),
                    torch.where((typ == 1)[:, None], net.psi_world(gw, cell), net.gend[None].expand(m, -1)))
    same_b = (slot[:, None] == slot[None]) & ((gb[:, None] - gb[None]).abs().amax(-1) < 1e-3)
    same_w = (cell[:, None] == cell[None]) & ((gw[:, None] - gw[None]).abs().amax(-1) < 1e-3)
    ty = typ[:, None]
    dup = (ty == typ[None]) & torch.where(ty == 0, same_b, torch.where(ty == 1, same_w, torch.ones_like(same_b)))
    return y, typ, dup & ~torch.eye(m, dtype=torch.bool, device=dev), valid


def losses(net, D, g):
    n = D["n"]
    t = torch.randint(0, n, (B,), device=dev, generator=g)
    r = torch.rand(B, device=dev, generator=g)
    cut = torch.exp(torch.rand(B, device=dev, generator=g) * math.log(1000.0)).long()
    keep_age = torch.where(r < P_CLEAR, 0, torch.where(r < P_CLEAR + P_CUT, cut, 10 ** 6))
    pact = torch.where(torch.rand(B, device=dev, generator=g) < P_NOACT, NA, D["pact"][t])
    h = net.state(D, t, pact, keep_age)
    y, typ, dup, valid = sample_goals(net, D, t, g)
    act = D["act"][t]
    nogoal = (torch.rand(B, device=dev, generator=g) < P_NOGOAL) | (typ == 2) | ~valid
    gin = torch.where(nogoal[:, None], net.gnull[None].expand(B, -1), y)
    lab = D["lab"][t]
    ce = F.cross_entropy(net.policy(h, gin), lab, reduction="none")
    wa = D["act_w"][lab] * D["lab_ok"][t]
    out = dict(bc=(wa * ce).sum() / wa.sum(), _bc_nogoal=ce[nogoal].mean().detach(), _bc_goal=ce[~nogoal].mean().detach())
    if not NOCRITIC:
        v = torch.nonzero(valid)[:, 0]
        x = net.q(h[v], act[v])
        logit = -mrn(x[None, :, :], y[v][:, None, :])                                                # [goal i, state-action j]
        nce = F.cross_entropy(logit.masked_fill(dup[v][:, v], -1e9), torch.arange(len(v), device=dev), reduction="none")
        out["nce"] = nce.mean()
        if (typ[v] == 2).any():
            out["_nce_end"] = nce[typ[v] == 2].mean().detach()
    return out


def train(net, D):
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
        if it % 200 == 0:
            rec = dict(it=it, secs=round(el, 1), **{k: float(v.detach()) for k, v in out.items()})
            log.append(rec)
            print(" ".join(f"{k} {v:.4g}" for k, v in rec.items()), flush=True)
        it += 1
    return log, it


KIND = np.array([0] + [1] * 4 + [2, 3] + [4] * 4 + [5] * 6)      # noop, move, do, sleep, place, make
KINDS = ("noop", "move", "do", "sleep", "place", "make")


@torch.no_grad()
def offline(net, E, held):
    """Held-out recordings: how often the policy with no goal picks the script's action (steps the script chose)."""
    net.eval()
    n = E["n"]
    res = {}
    for name, keep in (("bank", None), ("bank_cleared", 0)):
        pred, pr = [], []
        for i in range(0, n, 1024):
            t = torch.arange(i, min(i + 1024, n), device=dev)
            ka = None if keep is None else torch.zeros(len(t), dtype=torch.long, device=dev)
            lg = net.policy(net.state(E, t, E["pact"][t], ka), net.gnull[None].expand(len(t), -1))
            pred.append(lg.argmax(1)); pr.append(torch.softmax(lg, 1).gather(1, E["act"][t][:, None])[:, 0])
        pred, pr = torch.cat(pred).cpu().numpy(), torch.cat(pr).cpu().numpy()
        act = E["act"].cpu().numpy()
        m = held & E["scripted"]
        r = dict(accuracy=float((pred[m] == act[m]).mean()), mean_prob=float(pr[m].mean()),
                 by_kind={KINDS[k]: [float((pred[m & (KIND[act] == k)] == act[m & (KIND[act] == k)]).mean()), int((m & (KIND[act] == k)).sum())] for k in range(6)})
        dark = m & (E["light"] < 0.5) & ~E["sleep"]
        r["dark_awake"] = [float((pred[dark] == act[dark]).mean()), int(dark.sum())]
        res[name] = r
    return res


@torch.no_grad()
def live(net, stats, n_ep, steps, temp, beta, clear, val, enc_seed, noact=False):
    """Unmodified Crafter: the policy with no goal. beta > 0 adds the critic: among the actions the policy gives at least
    5%, log pi + beta * d(phi(s, a), "ended") (the further from the end the better)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import live as LV
    net.eval()
    seeds = LV.SEED0 + 500 * val + np.arange(n_ep)
    Wd = LV.Worlds(seeds, steps, enc_seed=enc_seed, stats=stats)
    D = Wd.D
    D["pact"] = torch.full((D["n"],), NA, dtype=torch.long, device=dev)
    g = torch.Generator(device=dev).manual_seed(0)
    prev = torch.full((n_ep,), NA, dtype=torch.long, device=dev)
    all_a = torch.arange(NA, device=dev)
    t0 = time.time()
    for t in range(steps):
        Wd.observe()
        lv = np.flatnonzero(Wd.alive)
        if len(lv) == 0:
            break
        idx = torch.as_tensor(Wd.index(lv), device=dev)
        lvt = torch.as_tensor(lv, device=dev)
        pa = torch.full_like(prev[lvt], NA) if noact else prev[lvt]
        h = net.state(D, idx, pa, torch.zeros(len(lv), dtype=torch.long, device=dev) if clear else None)
        lg = torch.log_softmax(net.policy(h, net.gnull[None].expand(len(lv), -1)), 1)
        if beta > 0:
            x = net.q(h[:, None].expand(-1, NA, -1), all_a[None].expand(len(lv), -1))
            dend = mrn(x, net.gend[None, None])
            lg = (lg + beta * (dend - dend.mean(1, keepdim=True))).masked_fill(lg < math.log(0.05), -1e9)
        a = lg.argmax(1) if temp <= 0 else torch.multinomial(torch.softmax(lg / temp, 1), 1, generator=g)[:, 0]
        prev[lvt] = a
        Wd.step({int(i): int(x_) for i, x_ in zip(lv, a.cpu().numpy())})
    res = Wd.summary()
    res["seconds"] = time.time() - t0
    acts = Wd.log["act"]
    res["action_share"] = {KINDS[k]: float((KIND[acts[acts >= 0]] == k).mean()) for k in range(6)}
    return res


if __name__ == "__main__":
    t00 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.6)))
    torch.manual_seed(SEED); np.random.seed(SEED)
    LIVE = arg("--live", None)
    if LIVE:
        ck = torch.load(OUT / f"{LIVE}.pt")
        BANK, NEARON, READ = ck["bank"], ck.get("near", False), ck.get("read", "sum")
        net = Net().to(dev)
        net.load_state_dict(ck["net"])
        temp, beta = float(arg("--temp", 0.5)), float(arg("--beta", 0))
        nep, steps = int(arg("--episodes", 50)), int(arg("--steps", 600))
        res = live(net, ck["stats"], nep, steps, temp, beta, "--clear" in sys.argv, "--val" in sys.argv, ck["seed"], "--noact" in sys.argv)
        nm = f"live_{LIVE}_t{temp:g}_b{beta:g}{'_clear' if '--clear' in sys.argv else ''}{'_noact' if '--noact' in sys.argv else ''}{'_val' if '--val' in sys.argv else ''}_{nep}x{steps}"
        json.dump(res, open(OUT / f"{nm}.json", "w"), indent=1)
        print(nm, json.dumps({k: v for k, v in res.items() if k not in ("death_step",)}))
        sys.exit()
    INIT = arg("--init", None)
    ck0 = torch.load(OUT / f"{INIT}.pt") if INIT else None
    L = prep2.load(arg("--data", "learn2").split(","), SEED)
    stats = prepare(L, ck0["stats"] if ck0 else None)
    if ck0:
        READ, NEARON = ck0.get("read", "sum"), ck0.get("near", False)
    net = Net().to(dev)
    if ck0:
        net.load_state_dict(ck0["net"])
    log, iters = train(net, L)
    torch.save(dict(net=net.state_dict(), stats=stats, bank=BANK, seed=SEED, near=NEARON, read=READ), OUT / f"{NAME}.pt")
    nL, nepL = L["n"], int(L["ep"].max()) + 1
    del L
    torch.cuda.empty_cache()
    E = P.load("eval", SEED)
    prepare(E, stats)
    res = dict(bank=BANK, seed=SEED, secs=SECS, iters=iters, batch=B, log=log, learn_steps=nL, learn_episodes=nepL,
               params=sum(p.numel() for p in net.parameters()))
    res["offline"] = offline(net, E, E["src"] < 2)
    res["seconds"] = time.time() - t00
    res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    json.dump(res, open(OUT / f"{NAME}.json", "w"), indent=1)
    print(f"\n{NAME}: {iters} iterations on {nL} steps of {nepL} episodes, {res['seconds']:.0f} s, RAM {res['peak_ram_gb']:.1f} GB, GPU {res['peak_gpu_gb']:.1f} GB")
    print("offline:", json.dumps(res["offline"]))
