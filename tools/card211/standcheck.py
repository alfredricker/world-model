"""Card 211, data check: the condition of "standing at p shows a token of code k that memory does not hold".

A try: at step t the memory is the map; at a later step u of the same life (1 to 40 steps on) the agent stands at p.
It succeeds for code k if a token of code k is in view at u at a position the map did not know at t. The reader is
given the map at t around p (each position's token, or "not known", or "outside the map") and nothing from u. So it is
fitted at positions the agent has not stood on yet, with whatever is unknown around them. Kinds are named from the
simulator's labels for scoring only. Ends with the time the reader takes at the positions where the event can happen.

  MEMMAX=24G bash tools/card181/run.sh 590 python tools/card211/standcheck.py --seed 0 [--its 3000]
"""
import importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "211"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev, arg = C.S, C.PL, C.P, C.K, C.dev, C.arg
t00 = time.time()
torch.cuda.set_per_process_memory_fraction(0.44)
torch.manual_seed(C.SEED)
C.OUT.mkdir(parents=True, exist_ok=True)
ITS, BS, KMAX, R_ = int(arg("--its", 3000)), 128, 40, int(arg("--radius", 6))
NC, W, SIDE = C.CW.shape[0], C.W, C.SIDE
M, mck = C.load_model()
ar = torch.arange(-R_, R_ + 1, device=dev)
OFFI = torch.stack(torch.meshgrid(ar, ar, indexing="ij"), -1).view(-1, 2)        # the offsets from p the reader is given
OFFV = C.OFFT.to(dev)                                                             # the offsets in view from where the agent stands


def at(rel, off):
    """Map index of position rel + off in t's map, and whether it is inside the map."""
    x, y = rel[:, :1] + off[None, :, 0], rel[:, 1:] + off[None, :, 1]
    return (x.clamp(-W, W) + W) * SIDE + y.clamp(-W, W) + W, (x.abs() <= W) & (y.abs() <= W)


def tries(D, t, g, lag=None):
    k = torch.randint(1, KMAX + 1, t.shape, device=dev, generator=g) if lag is None else torch.full_like(t, lag)
    u = torch.minimum(t + k, D["lastidx_t"][t])
    St, Su = M.encode(D, t), M.encode(D, u)
    ct, kt = (St["z0"] @ C.CW.T).argmax(-1), St["m0"]
    cu = (Su["z0"] @ C.CW.T).argmax(-1)[:, C.VCELL]
    rel = D["pos0"][u] - D["pos0"][t]
    ii, inside = at(rel, OFFI)
    iv, vin = at(rel, OFFV)
    new = vin & ~kt.gather(1, iv)                                  # in view from p, inside the map, not known at t
    tgt = torch.zeros(len(t), NC, device=dev)
    tgt.scatter_reduce_(1, cu, new.float(), "amax")
    rowok = (u > t) & ~D["dark"][u] & (rel.abs().amax(1) <= W - 4)
    return ct.gather(1, ii), kt.gather(1, ii) & inside, inside, tgt, new.sum(1), rel.abs().sum(1), rowok


class Reader(nn.Module):
    """Reads the set of tokens around a position: each token's vector, where it is from the position, and whether the
    position is known, unknown or outside the map. No grid is assumed: a token attends to the others."""
    def __init__(s, width=128):
        super().__init__()
        s.tok = nn.Linear(64 + 2, width)
        s.pos = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, width))
        s.q = nn.Parameter(torch.zeros(1, 1, width))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 256, dropout=0.0, batch_first=True, norm_first=True), 2)
        s.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, NC))

    def forward(s, code, known, inside):
        x = s.tok(torch.cat([C.CW[code] * known[..., None], known[..., None].float(), inside[..., None].float()], -1)) + s.pos(OFFI.float() / R_)[None]
        x = torch.cat([s.q.expand(len(x), -1, -1), x], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = s.enc(x)
        return s.out(x[:, 0].float())


def steps(D):
    C.positions(D)
    return torch.nonzero(D["nxt"] & ~D["dark"])[:, 0]


L = C.prep2.load(["learn2"], C.SEED); PL.prepare(L, mck["stats"]); S.attach(L)
tL = steps(L)
net = Reader().to(dev); opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
g = torch.Generator(device=dev).manual_seed(C.SEED)
freq, nfreq = torch.zeros(NC, device=dev), 0
for it in range(ITS):
    t = tL[torch.randint(0, len(tL), (BS,), device=dev, generator=g)]
    with torch.no_grad():
        code, known, inside, tgt, nn_, dist, ok = tries(L, t, g)
        freq += tgt[ok].sum(0); nfreq += int(ok.sum())
    for pg in opt.param_groups:
        pg["lr"] = 5e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * it / ITS)) * 0.95 + 0.05)
    loss = F.binary_cross_entropy_with_logits(net(code, known, inside)[ok], tgt[ok], reduction="none").sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 500 == 0: print(it, float(loss.detach()), f"{time.time() - t00:.0f} s", flush=True)
nL = int(len(tL)); L = None; torch.cuda.empty_cache()
base = ((freq + 1) / (nfreq + 2)).clamp(1e-6, 1 - 1e-6)
fit_s = time.time() - t00

E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
tE = steps(E)
with torch.no_grad():
    day = torch.nonzero(~E["dark"])[:, 0][:20000]
    cz = (E["zw"].view(-1, 62, 64)[day].float() @ C.CW.T).argmax(-1).flatten(); cl = E["clsflat"][day].flatten().long()
    tab = torch.zeros(NC, 64, device=dev); tab.index_put_((cz, cl), torch.ones(len(cz), device=dev), accumulate=True)
    kind_of = tab.argmax(1)
ge = torch.Generator(device=dev).manual_seed(1)
keys = ("new", "dist", "nats_base", "nats_reader", "tree", "water", "tree_reader", "water_reader", "unk_near")
net.eval()


def measure(lag):
    rows = {k: [] for k in keys}
    with torch.no_grad():
        for b in range(60):
            t = tE[torch.randint(0, len(tE), (BS,), device=dev, generator=ge)]
            code, known, inside, tgt, nn_, dist, ok = tries(E, t, ge, lag)
            p = torch.sigmoid(net(code, known, inside))
            near = (OFFI.abs().amax(1) <= 2)[None] & inside & ~known           # unknown positions within two cells of p: never so where the agent stands
            for k, v in (("new", nn_), ("dist", dist), ("unk_near", near.sum(1)),
                         ("nats_base", F.binary_cross_entropy(base[None].expand(BS, -1), tgt, reduction="none").sum(1)),
                         ("nats_reader", F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), tgt, reduction="none").sum(1))):
                rows[k].append(v[ok].float().cpu().numpy())
            for kind in ("tree", "water"):
                ck = (kind_of == K.ID[kind]).float()
                rows[kind].append((tgt * ck[None]).amax(1)[ok].cpu().numpy()); rows[f"{kind}_reader"].append((1 - torch.prod(1 - p * ck[None], 1))[ok].cpu().numpy())
    return {k: np.concatenate(v) for k, v in rows.items()}


def auroc(score, lab):
    if lab.sum() == 0 or lab.sum() == len(lab): return None
    r = np.argsort(np.argsort(score, kind="stable")) + 1.0
    return float((r[lab > 0].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum())))


def part(R, m):
    if m.sum() < 50: return dict(n=int(m.sum()))
    return dict(n=int(m.sum()), nats_base=float(R["nats_base"][m].mean()), nats_reader=float(R["nats_reader"][m].mean()),
                tree=dict(rate=float(R["tree"][m].mean()), auroc=auroc(R["tree_reader"][m], R["tree"][m])),
                water=dict(rate=float(R["water"][m].mean()), auroc=auroc(R["water_reader"][m], R["water"][m])))


R, R1 = measure(None), measure(1)
one = np.ones(len(R["new"]), bool)
res = dict(train_steps=nL, iters=ITS, fit_seconds=fit_s, all_lags=part(R, one), nothing_new=part(R, R["new"] == 0), something_new=part(R, R["new"] > 0),
           p_1_to_3_cells_off=part(R, R["dist"] <= 3), p_4_to_8_cells_off=part(R, (R["dist"] > 3) & (R["dist"] <= 8)), p_farther=part(R, R["dist"] > 8),
           unknown_within_two_cells_of_p=part(R, R["unk_near"] > 0), share_unknown_within_two=float((R["unk_near"] > 0).mean()),
           next_step_only=part(R1, np.ones(len(R1["new"]), bool)))

# ------------------------------------------------------------------ the time of the "where" read on held-out states
with torch.no_grad():
    t = tE[torch.randint(0, len(tE), (64,), device=dev, generator=ge)]
    St = M.encode(E, t); ct, kt = (St["z0"] @ C.CW.T).argmax(-1), St["m0"]
    kern = torch.zeros(1, 1, 9, 9, device=dev)
    kern[0, 0, OFFV[:, 0] + 4, OFFV[:, 1] + 4] = 1; kern[0, 0, 4, 4] = 1
    unk = F.conv2d((~kt).float().view(-1, 1, SIDE, SIDE), kern.flip(2, 3), padding=4)[:, 0] > 0      # an unknown position would be in view from here
    cand = kt.view(-1, SIDE, SIDE) & unk
    cand[:, :4] = False; cand[:, -4:] = False; cand[:, :, :4] = False; cand[:, :, -4:] = False
    b, x, y = torch.nonzero(cand, as_tuple=True)
    rel = torch.stack([x - W, y - W], 1)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(3):
        out = []
        for i in range(0, len(b), 2048):
            ii, inside = at(rel[i:i + 2048], OFFI)
            out.append(torch.sigmoid(net(ct[b[i:i + 2048]].gather(1, ii), kt[b[i:i + 2048]].gather(1, ii) & inside, inside)))
        torch.cuda.synchronize()
    dt = (time.time() - t0) / 3
res["where_read"] = dict(states=64, positions_per_state=float(len(b) / 64), known_positions_per_state=float(kt.float().sum(1).mean()), ms_per_state=1000 * dt / 64, positions_per_second=len(b) / dt)
res["seconds"] = time.time() - t00
json.dump(res, open(C.OUT / f"standcheck_s{C.SEED}.json", "w"), indent=1)
f = lambda v: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()} if isinstance(v, dict) else v
for k, v in res.items():
    print(k, {a: f(b) for a, b in v.items()} if isinstance(v, dict) else v)
