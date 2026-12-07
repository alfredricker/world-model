"""Card 211, statement A: "standing at p shows a token of code k that memory does not hold", its condition read from
the memory around p.

A try: at step t the memory is the map; 1 to 40 steps later in the same life the agent stands at p. It succeeds for
code k if a token of code k is in view from p at a position the map did not know at t. The reader gets the map at t
around p and nothing later. Scored on held-out worlds beside the base rate and the best condition of card 183's form
(a token with a linear property within one cell of p, or within two). The fit is saved with card 210.2's closeness
as runs/211/cl_td_before_pr_s<seed>.pt, where trial.py reads it as the closeness's sources.

  MEMMAX=24G bash tools/card181/run.sh 590 python tools/card211/standfit.py --seed 0 [--its 6000]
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
sys.path.insert(0, str(Path(__file__).parent))
from reader import Reader  # noqa: E402
S, PL, P, K, dev, arg = C.S, C.PL, C.P, C.K, C.dev, C.arg
t00 = time.time()
torch.cuda.set_per_process_memory_fraction(0.44)
torch.manual_seed(C.SEED)
C.OUT.mkdir(parents=True, exist_ok=True)
ITS, BS, KMAX, RAD = int(arg("--its", 6000)), 128, 40, int(arg("--radius", 6))
RTAG = arg("--rtag", "")
NC, W, SIDE = C.CW.shape[0], C.W, C.SIDE
M, mck = C.load_model()
net = Reader(NC, W, SIDE, RAD, body=False).to(dev)
OFFV = C.OFFT.to(dev)
ctr = net.off.abs().amax(1)


def tries(D, t, g, lag=None):
    k = torch.randint(1, KMAX + 1, t.shape, device=dev, generator=g) if lag is None else torch.full_like(t, lag)
    u = torch.minimum(t + k, D["lastidx_t"][t])
    St, Su = M.encode(D, t), M.encode(D, u)
    ct, kt = (St["z0"] @ C.CW.T).argmax(-1), St["m0"]
    cu = (Su["z0"] @ C.CW.T).argmax(-1)[:, C.VCELL]
    rel = D["pos0"][u] - D["pos0"][t]
    x, y = rel[:, :1] + OFFV[None, :, 0], rel[:, 1:] + OFFV[None, :, 1]
    vin = (x.abs() <= W) & (y.abs() <= W)
    new = vin & ~kt.gather(1, (x.clamp(-W, W) + W) * SIDE + y.clamp(-W, W) + W)     # in view from p, inside the map, not known at t
    tgt = torch.zeros(len(t), NC, device=dev)
    tgt.scatter_reduce_(1, cu, new.float(), "amax")
    vec, known, inside = net.around(C.CW[ct], kt, rel)
    rowok = (u > t) & ~D["dark"][u] & (rel.abs().amax(1) <= W - 4)
    return vec, known, inside, tgt, new.sum(1), rel.abs().sum(1), rowok


def steps(D):
    C.positions(D)
    return torch.nonzero(D["nxt"] & ~D["dark"])[:, 0]


L = C.prep2.load(["learn2"], C.SEED); PL.prepare(L, mck["stats"]); S.attach(L)
tL = steps(L)
opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
one = {r: (nn.Linear(64, NC).to(dev), nn.Parameter(torch.tensor([1.0, -2.0], device=dev)[:, None].repeat(1, NC))) for r in (1, 2)}    # card 183's form, one scorer a code
oopt = torch.optim.Adam([q for w_, ab in one.values() for q in list(w_.parameters()) + [ab]], 3e-3)


def one_score(r, vec, known):
    w_, ab = one[r]
    q = w_(vec).masked_fill(~(known & (ctr <= r)[None])[..., None], -1e4).amax(1).clamp(min=-50)
    return ab[0] * q + ab[1]


g = torch.Generator(device=dev).manual_seed(C.SEED)
freq, nfreq, log = torch.zeros(NC, device=dev), 0, []
for it in range(ITS):
    t = tL[torch.randint(0, len(tL), (BS,), device=dev, generator=g)]
    with torch.no_grad():
        vec, known, inside, tgt, nn_, dist, ok = tries(L, t, g)
        freq += tgt[ok].sum(0); nfreq += int(ok.sum())
    for pg in opt.param_groups:
        pg["lr"] = 5e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * it / ITS)) * 0.95 + 0.05)
    loss = F.binary_cross_entropy_with_logits(net(vec, known, inside)[ok], tgt[ok], reduction="none").sum(1).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    lo = sum(F.binary_cross_entropy_with_logits(one_score(r, vec, known)[ok], tgt[ok], reduction="none").sum(1).mean() for r in one)
    oopt.zero_grad(); lo.backward(); oopt.step()
    if it % 500 == 0:
        log.append(dict(it=it, loss=float(loss.detach()), one=float(lo.detach()), secs=round(time.time() - t00))); print(log[-1], flush=True)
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
net.eval()
rows = {}
with torch.no_grad():
    for b in range(80):
        t = tE[torch.randint(0, len(tE), (BS,), device=dev, generator=ge)]
        vec, known, inside, tgt, nn_, dist, ok = tries(E, t, ge)
        pr = dict(reader=torch.sigmoid(net(vec, known, inside)), one1=torch.sigmoid(one_score(1, vec, known)), one2=torch.sigmoid(one_score(2, vec, known)), base=base[None].expand(BS, -1))
        near = ((ctr <= 2)[None] & inside & ~known).sum(1)
        put = dict(new=nn_, dist=dist, unk_near=near)
        for k_, p in pr.items():
            put[f"nats_{k_}"] = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), tgt, reduction="none").sum(1)
            for kind in ("tree", "water"):
                ck = (kind_of == K.ID[kind]).float()
                put[f"{kind}_{k_}"] = 1 - torch.prod(1 - p * ck[None], 1)
        for kind in ("tree", "water"):
            put[kind] = (tgt * (kind_of == K.ID[kind]).float()[None]).amax(1)
        for k_, v in put.items():
            rows.setdefault(k_, []).append(v[ok].float().cpu().numpy())
R = {k_: np.concatenate(v) for k_, v in rows.items()}


def auroc(score, lab):
    if lab.sum() == 0 or lab.sum() == len(lab): return None
    r = np.argsort(np.argsort(score, kind="stable")) + 1.0
    return float((r[lab > 0].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum())))


def part(m):
    o = dict(n=int(m.sum()), nats={k_: float(R[f"nats_{k_}"][m].mean()) for k_ in ("base", "one1", "one2", "reader")})
    for kind in ("tree", "water"):
        o[kind] = dict(rate=float(R[kind][m].mean()), **{k_: auroc(R[f"{kind}_{k_}"][m], R[kind][m]) for k_ in ("one1", "one2", "reader")})
    return o


all_ = np.ones(len(R["new"]), bool)
res = dict(seed=C.SEED, radius=RAD, train_steps=nL, iters=ITS, fit_seconds=fit_s, all=part(all_), nothing_new=part(R["new"] == 0), something_new=part(R["new"] > 0),
           unknown_within_two_cells_of_p=part(R["unk_near"] > 0), p_9_or_more_cells_off=part(R["dist"] >= 9), log=log)
src = arg("--from", f"cl_td_before_pm_s{C.SEED}")
ck = torch.load(ROOT / "runs" / "210.2" / f"{src}.pt")
torch.save(dict(ck, prior="reader", reader=net.state_dict(), reader_radius=RAD, source=src), C.OUT / f"cl_td_before_pr{RTAG}_s{C.SEED}.pt")
res["seconds"] = time.time() - t00
json.dump(res, open(C.OUT / f"standfit{RTAG}_s{C.SEED}.json", "w"), indent=1)
for k_ in ("all", "nothing_new", "something_new", "unknown_within_two_cells_of_p", "p_9_or_more_cells_off"):
    v = res[k_]
    print(k_, v["n"], {a: round(b, 3) for a, b in v["nats"].items()}, "tree", {a: (round(b, 3) if b is not None else None) for a, b in v["tree"].items()}, "water", {a: (round(b, 3) if b is not None else None) for a, b in v["water"].items()})
print(f"fit {fit_s:.0f} s, all {res['seconds']:.0f} s")
