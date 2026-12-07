"""Card 210.3: what a map position nothing is known about holds, learned from what the agent later found there.

For a recorded daytime step t and a later step u of the same life, every position the map did not know at t and knows at
u gives one example: the known map at t -> the code of the token found there. `--prior net` fits a small convolutional
network on these (close.Prior); `--prior flat` only counts how often each code is found (every unknown position alike).
The result is card 210.2's closeness fit with the prior added; nothing else changes.

  MEMMAX=24G bash tools/card181/run.sh 590 python tools/card210_3/priorfit.py --seed 0 --prior net [--its 3000 --secs 300]
  -> runs/210.3/cl_td_before_pn_s0.pt (net) or cl_td_before_pf_s0.pt (flat), and .json with held-out measures
"""
import importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "210.3"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev, arg = C.S, C.PL, C.P, C.K, C.dev, C.arg
t00 = time.time()
torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.44)))
torch.manual_seed(C.SEED)
C.OUT.mkdir(parents=True, exist_ok=True)
KIND = arg("--prior", "net")
ITS, SECS, BS, KMAX = int(arg("--its", 3000)), float(arg("--secs", 300)), 128, 40
SRC = arg("--from", f"cl_td_before_pm_s{C.SEED}")
NAME = f"cl_td_before_{'pn' if KIND == 'net' else 'pf'}_s{C.SEED}"
M, mck = C.load_model()
net0, ck = C.load_close(SRC, ROOT / "runs" / "210.2")
C.PRIOR = KIND
net = C.Close().to(dev)
print("loaded:", net.load_state_dict(net0.state_dict(), strict=False))
NC, W, SIDE = C.CW.shape[0], C.W, C.SIDE


def pairs(D, t, g):
    """For steps t and later steps u of the same life: the map at t, and the code found at each position unknown at t and known at u."""
    k = torch.randint(1, KMAX + 1, t.shape, device=dev, generator=g)
    u = torch.minimum(t + k, D["lastidx_t"][t])
    rowok = (u > t) & ~D["dark"][u]
    St, Su = M.encode(D, t), M.encode(D, u)
    ct, kt = (St["z0"] @ C.CW.T).argmax(-1), St["m0"]
    cu, ku = (Su["z0"] @ C.CW.T).argmax(-1), Su["m0"]
    rel = D["pos0"][u] - D["pos0"][t]
    x, y = C.DX[None] - rel[:, :1], C.DY[None] - rel[:, 1:]       # a position of t's map stands here in u's
    ok = (x.abs() <= W) & (y.abs() <= W)
    src = (x.clamp(-W, W) + W) * SIDE + y.clamp(-W, W) + W
    cu_t, ku_t = cu.gather(1, src), ku.gather(1, src) & ok
    both = kt & ku_t & rowok[:, None]
    return ct, kt, cu_t, ~kt & ku_t & rowok[:, None], (float((ct == cu_t)[both].float().mean()) if both.any() else float("nan"))


L = C.prep2.load(["learn2"], C.SEED); PL.prepare(L, mck["stats"]); S.attach(L); C.positions(L)
valid = torch.nonzero(L["nxt"] & ~L["dark"])[:, 0]
g = torch.Generator(device=dev).manual_seed(C.SEED)
counts = torch.zeros(NC, device=dev)
log, same = [], []
if KIND == "net":
    opt = torch.optim.AdamW(net.prior.parameters(), 1e-3, weight_decay=1e-4)
it = 0
while it < (ITS if KIND == "net" else 300) and time.time() - t00 < SECS + 60:
    t = valid[torch.randint(0, len(valid), (BS,), device=dev, generator=g)]
    with torch.no_grad():
        ct, kt, tgt, tm, sm = pairs(L, t, g)
        counts.index_add_(0, tgt[tm], torch.ones(int(tm.sum()), device=dev)); same.append(sm)
    if KIND == "net":
        for pg in opt.param_groups:
            pg["lr"] = 1e-3 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * it / ITS)) * 0.95 + 0.05)
        loss = F.cross_entropy(net.prior(ct, kt)[tm], tgt[tm])
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 200 == 0:
            log.append(dict(it=it, secs=round(time.time() - t00, 1), loss=float(loss.detach()), targets=int(tm.sum()))); print(log[-1], flush=True)
    it += 1
flat = (counts + 1) / (counts + 1).sum()
if KIND == "flat":
    net.prior_flat.copy_(flat)
nL = L["n"]
del L
torch.cuda.empty_cache()
net.eval()
torch.save(dict(ck, net=net.state_dict(), prior=KIND, source=SRC), C.OUT / f"{NAME}.pt")

# ------------------------------------------------------------------------------------------ held-out measures
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E); C.positions(E)
with torch.no_grad():                                             # scoring only: each code's kind, from the simulator's labels
    day = torch.nonzero(~E["dark"])[:, 0][:40000]
    cz = (E["zw"].view(-1, 62, 64)[day].float() @ C.CW.T).argmax(-1).flatten()
    cl = E["clsflat"][day].flatten().long()
    tab = torch.zeros(NC, 64, device=dev); tab.index_put_((cz, cl), torch.ones(len(cz), device=dev), accumulate=True)
    kind_of = tab.argmax(1)
ev = torch.nonzero(E["nxt"] & ~E["dark"])[:, 0]
ge = torch.Generator(device=dev).manual_seed(1)
rows = {k: [] for k in ("p_true", "flat_true", "top1", "flat_top1", "dist", "tree", "water", "p_tree", "p_water", "map")}
edge = lambda kt: F.max_pool2d(kt.view(-1, 1, SIDE, SIDE).float(), 3, 1, 1)
with torch.no_grad():
    for b in range(40):
        t = ev[torch.randint(0, len(ev), (BS,), device=dev, generator=ge)]
        ct, kt, tgt, tm, sm = pairs(E, t, ge)
        pu = torch.softmax(net.prior(ct, kt), -1) if KIND == "net" else flat[None, None].expand(BS, SIDE * SIDE, -1)
        d1 = edge(kt); d3 = edge(edge(edge(kt.view(-1, SIDE * SIDE))).flatten(1))   # within 1 and within 3 cells of a known position
        dist = torch.where(d1.flatten(1) > 0, 1, torch.where(d3.flatten(1) > 0, 3, 9))
        kd = kind_of[tgt]
        ptree = (pu * (kind_of == K.ID["tree"]).float()[None, None]).sum(-1); pwat = (pu * (kind_of == K.ID["water"]).float()[None, None]).sum(-1)
        mi = (torch.arange(BS, device=dev)[:, None] + b * BS).expand(-1, SIDE * SIDE)
        for k_, v in (("p_true", pu.gather(2, tgt[..., None])[..., 0]), ("flat_true", flat[tgt]), ("top1", pu.argmax(-1) == tgt), ("flat_top1", tgt == flat.argmax()), ("dist", dist),
                      ("tree", kd == K.ID["tree"]), ("water", kd == K.ID["water"]), ("p_tree", ptree), ("p_water", pwat), ("map", mi)):
            rows[k_].append(v[tm].float().cpu().numpy())
R = {k: np.concatenate(v) for k, v in rows.items()}


def auroc(score, lab):
    if lab.sum() == 0 or lab.sum() == len(lab): return None
    r = np.argsort(np.argsort(score, kind="stable")) + 1.0
    return float((r[lab > 0].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum())))


def part(m):
    return dict(n=int(m.sum()), nats=float(-np.log(R["p_true"][m] + 1e-12).mean()), flat_nats=float(-np.log(R["flat_true"][m]).mean()),
                top1=float(R["top1"][m].mean()), flat_top1=float(R["flat_top1"][m].mean()),
                tree=dict(share=float(R["tree"][m].mean()), auroc=auroc(R["p_tree"][m], R["tree"][m])), water=dict(share=float(R["water"][m].mean()), auroc=auroc(R["p_water"][m], R["water"][m])))


res = dict(name=NAME, source=SRC, seed=C.SEED, prior=KIND, iters=it, train_steps=nL, kmax=KMAX, same_code_where_both_known=float(np.nanmean(same)), log=log,
           heldout=dict(all=part(np.ones(len(R["dist"]), bool)), within_1=part(R["dist"] == 1), within_3=part(R["dist"] == 3), beyond_3=part(R["dist"] == 9)))
res["seconds"] = time.time() - t00
json.dump(res, open(C.OUT / f"{NAME}.json", "w"), indent=1)
print(f"\n{NAME}: {it} iterations, {res['seconds']:.0f} s; same code where both known {res['same_code_where_both_known']:.3f}")
print("heldout:", json.dumps(res["heldout"]))
