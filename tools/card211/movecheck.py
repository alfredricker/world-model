"""Card 211, data check: the condition of "a move brings a token of code k into view", read from the view or from memory.

A try is a recorded daytime step on which the agent's position changed. It succeeds for code k if, at the next step, the
map knows a token of code k at a position it did not know before the move. Two readers of the same form are fitted on
the same tries, by success against failure: one is given only the tokens in view, the other the remembered map (every
known position's token and which positions are unknown), both with the move's direction. Read at the agent's position.
Kinds are named from the simulator's labels for scoring only.

  MEMMAX=24G bash tools/card181/run.sh 590 python tools/card211/movecheck.py --seed 0 [--its 1200]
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
ITS, BS = int(arg("--its", 1200)), 128
NC, W, SIDE = C.CW.shape[0], C.W, C.SIDE
M, mck = C.load_model()


def tries(D, t):
    """-> codes and known flags of the map at t, the move as one of four, which codes are newly known after it, how many positions are."""
    u = t + 1
    St, Su = M.encode(D, t), M.encode(D, u)
    ct, kt = (St["z0"] @ C.CW.T).argmax(-1), St["m0"]
    cu, ku = (Su["z0"] @ C.CW.T).argmax(-1), Su["m0"]
    rel = D["pos0"][u] - D["pos0"][t]
    x, y = C.DX[None] - rel[:, :1], C.DY[None] - rel[:, 1:]
    ok = (x.abs() <= W) & (y.abs() <= W)
    src = (x.clamp(-W, W) + W) * SIDE + y.clamp(-W, W) + W
    new = ~kt & ku.gather(1, src) & ok
    tgt = torch.zeros(len(t), NC, device=dev)
    tgt.scatter_reduce_(1, cu.gather(1, src), new.float(), "amax")
    d = (rel[:, 0] * 2 + rel[:, 1] + 2).clamp(0, 4)               # (-1,0) 0, (0,-1) 1, (0,1) 3, (1,0) 4
    return ct, kt, d, tgt, new.sum(1)


R_ = int(arg("--radius", 6))
_dx, _dy = C.DX.view(SIDE, SIDE), C.DY.view(SIDE, SIDE)
NEAR = torch.nonzero(((_dx.abs() <= R_) & (_dy.abs() <= R_)).flatten())[:, 0]          # the map positions within R_ of the agent
OFFS = torch.stack([_dx.flatten()[NEAR], _dy.flatten()[NEAR]], 1).float() / R_


class Reader(nn.Module):
    """Reads the set of tokens around a position: each token's vector, where it is from the position, and whether the
    position is unknown. No grid is assumed: a token attends to the others, and the set is pooled."""
    def __init__(s, width=128):
        super().__init__()
        s.tok = nn.Linear(64 + 1, width)
        s.pos = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, width))
        s.act = nn.Embedding(5, width)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 256, dropout=0.0, batch_first=True, norm_first=True), 2)
        s.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, NC))

    def forward(s, code, known, d):
        code, known = code[:, NEAR], known[:, NEAR]
        x = s.tok(torch.cat([C.CW[code] * known[..., None], known[..., None].float()], -1)) + s.pos(OFFS)[None]
        x = torch.cat([s.act(d)[:, None], x], 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = s.enc(x)
        return s.out(x[:, 0].float())


def steps(D):
    C.positions(D)
    t = torch.nonzero(D["nxt"] & ~D["dark"])[:, 0]
    t = t[~D["dark"][t + 1]]
    return t[(D["pos0"][t + 1] - D["pos0"][t]).abs().sum(1) == 1]


L = C.prep2.load(["learn2"], C.SEED); PL.prepare(L, mck["stats"]); S.attach(L)
tL = steps(L)
nets = {"view": Reader().to(dev), "memory": Reader().to(dev)}
opts = {k: torch.optim.AdamW(n.parameters(), 5e-4, weight_decay=1e-4) for k, n in nets.items()}
g = torch.Generator(device=dev).manual_seed(C.SEED)
freq, nfreq = torch.zeros(NC, device=dev), 0
for it in range(ITS):
    t = tL[torch.randint(0, len(tL), (BS,), device=dev, generator=g)]
    with torch.no_grad():
        ct, kt, d, tgt, nn_ = tries(L, t)
        freq += tgt.sum(0); nfreq += len(t)
    for k, net in nets.items():
        for pg in opts[k].param_groups:
            pg["lr"] = 5e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * it / ITS)) * 0.95 + 0.05)
        loss = F.binary_cross_entropy_with_logits(net(ct, kt & C.VIEW[None] if k == "view" else kt, d), tgt, reduction="none").sum(1).mean()
        opts[k].zero_grad(); loss.backward(); opts[k].step()
    if it % 200 == 0: print(it, k, float(loss.detach()), f"{time.time() - t00:.0f} s", flush=True)
nL = int(len(tL)); L = None; torch.cuda.empty_cache()
base = ((freq + 1) / (nfreq + 2)).clamp(1e-6, 1 - 1e-6)

E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
tE = steps(E)
with torch.no_grad():
    day = torch.nonzero(~E["dark"])[:, 0][:20000]
    cz = (E["zw"].view(-1, 62, 64)[day].float() @ C.CW.T).argmax(-1).flatten(); cl = E["clsflat"][day].flatten().long()
    tab = torch.zeros(NC, 64, device=dev); tab.index_put_((cz, cl), torch.ones(len(cz), device=dev), accumulate=True)
    kind_of = tab.argmax(1)
ge = torch.Generator(device=dev).manual_seed(1)
rows = {k: [] for k in ("new", "nats_base", "nats_view", "nats_memory", "tree", "water", "tree_base", "tree_view", "tree_memory", "water_base", "water_view", "water_memory")}
for n in nets.values(): n.eval()
with torch.no_grad():
    for b in range(60):
        t = tE[torch.randint(0, len(tE), (BS,), device=dev, generator=ge)]
        ct, kt, d, tgt, nn_ = tries(E, t)
        pr = {"base": base[None].expand(BS, -1), "view": torch.sigmoid(nets["view"](ct, kt & C.VIEW[None], d)), "memory": torch.sigmoid(nets["memory"](ct, kt, d))}
        rows["new"].append(nn_.cpu().numpy())
        for kind in ("tree", "water"):
            ck = (kind_of == K.ID[kind]).float()
            rows[kind].append((tgt * ck[None]).amax(1).cpu().numpy())
            for k, p in pr.items(): rows[f"{kind}_{k}"].append((1 - torch.prod(1 - p * ck[None], 1)).cpu().numpy())
        for k, p in pr.items():
            rows[f"nats_{k}"].append(F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), tgt, reduction="none").sum(1).cpu().numpy())
R = {k: np.concatenate(v) for k, v in rows.items()}


def auroc(score, lab):
    if lab.sum() == 0 or lab.sum() == len(lab): return None
    r = np.argsort(np.argsort(score, kind="stable")) + 1.0
    return float((r[lab > 0].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum())))


def part(m):
    o = dict(n=int(m.sum()), nats={k: float(R[f"nats_{k}"][m].mean()) for k in ("base", "view", "memory")})
    for kind in ("tree", "water"):
        o[kind] = dict(rate=float(R[kind][m].mean()), **{k: auroc(R[f"{kind}_{k}"][m], R[kind][m]) for k in ("view", "memory")})
    return o


res = dict(train_tries=nL, heldout_tries=int(len(tE)), iters=ITS, all=part(np.ones(len(R["new"]), bool)), nothing_new=part(R["new"] == 0), something_new=part(R["new"] > 0),
           share_nothing_new=float((R["new"] == 0).mean()), seconds=time.time() - t00)
json.dump(res, open(C.OUT / f"movecheck_s{C.SEED}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
