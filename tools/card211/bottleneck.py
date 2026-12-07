"""Card 211, data check: how small can a summary of the surroundings be and still say what will turn up?

For a recorded daytime step, the input is the set of tokens in view (each token's vector and its place relative to the
agent); the target is, for every world code not in view now, whether a token of that code comes into view within the
next H steps of the same life. A set network reads the tokens, squeezes them through d numbers and predicts the target.
d = 0 is the base rate (no input), "full" has no squeeze (the upper bound). Kinds are named from the simulator's labels
for scoring only.

  MEMMAX=24G bash tools/card181/run.sh 590 python tools/card211/bottleneck.py --seed 0 [--h 10 --its 2000]
"""
import importlib.util, json, sys, time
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
H, ITS, BS = int(arg("--h", 10)), int(arg("--its", 2000)), 512
DIR = "--dir" in sys.argv                                         # the decoder is also told where the agent went over the H steps (what follows from what it does)
NC = C.CW.shape[0]
M, mck = C.load_model()
POS = PL.posfeat(torch.as_tensor(C.OFF)).to(dev).float()          # (62, PF): where each view token stands relative to the agent


def prepare(D):
    """-> the steps to use, each step's codes in view (N, NC) and the codes that arrive within H steps (N, NC)."""
    zw = D["zw"].view(-1, 62, 64)
    N = len(zw)
    present = torch.zeros(N, NC, dtype=torch.bool, device=dev)
    for i in range(0, N, 2000):
        sim = zw[i:i + 2000].float() @ C.CW.T
        code, named = sim.argmax(-1), sim.amax(-1) > C.TH
        present[i:i + 2000].scatter_(1, code, named)
    t = torch.nonzero(D["nxt"] & ~D["dark"])[:, 0]
    arrive = torch.zeros(len(t), NC, dtype=torch.bool, device=dev)
    for k in range(1, H + 1):
        u = t + k
        arrive |= present[u.clamp(max=N - 1)] & (u <= D["lastidx_t"][t])[:, None]
    C.positions(D)
    u = torch.minimum(t + H, D["lastidx_t"][t])
    return t, present, arrive & ~present[t], (D["pos0"][u] - D["pos0"][t]).float() / H


class Ctx(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.d = d
        s.phi = nn.Sequential(nn.Linear(64 + POS.shape[1], 256), nn.ReLU(), nn.Linear(256, 256))
        s.rho = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, d if isinstance(d, int) and d > 0 else 256))
        s.dec = nn.Sequential(nn.Linear((d if isinstance(d, int) and d > 0 else 256) + 2, 256), nn.ReLU(), nn.Linear(256, NC))

    def z(s, tok):
        e = s.phi(torch.cat([tok, POS[None].expand(len(tok), -1, -1)], -1))
        return s.rho(torch.cat([e.mean(1), e.amax(1)], -1))

    def forward(s, tok, go):
        z = s.z(tok)
        return s.dec(torch.cat([z * (0.0 if s.d == 0 else 1.0), go * (1.0 if DIR else 0.0)], -1))


L = C.prep2.load(["learn2"], C.SEED); PL.prepare(L, mck["stats"]); S.attach(L)
tL, pL, aL, gL = prepare(L)
zwL = L["zw"].view(-1, 62, 64)
L = None
torch.cuda.empty_cache()
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
tE, pE, aE, gE = prepare(E)
zwE = E["zw"].view(-1, 62, 64)
with torch.no_grad():                                             # scoring only: each code's kind
    cz = (zwE[tE[:20000]].float() @ C.CW.T).argmax(-1).flatten(); cl = E["clsflat"][tE[:20000]].flatten().long()
    tab = torch.zeros(NC, 64, device=dev); tab.index_put_((cz, cl), torch.ones(len(cz), device=dev), accumulate=True)
    kind_of = tab.argmax(1)
ever = aL.any(0)                                                  # codes that ever arrive in training
print(f"train steps {len(tL)}, held-out steps {len(tE)}, codes that arrive {int(ever.sum())}, mean arrivals a step {float(aL.float().sum(1).mean()):.2f}, {time.time() - t00:.0f} s", flush=True)


def auroc(score, lab):
    if lab.sum() == 0 or lab.sum() == len(lab): return None
    r = np.argsort(np.argsort(score, kind="stable")) + 1.0
    return float((r[lab > 0].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum())))


res = {"h": H, "iters": ITS, "train_steps": int(len(tL)), "heldout_steps": int(len(tE)), "fits": {}}
g = torch.Generator(device=dev).manual_seed(C.SEED)
for d in ((0, 2, 8, "full") if DIR else (0, 1, 2, 3, 4, 8, 32, "full")):
    net = Ctx(d).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for it in range(ITS):
        for pg in opt.param_groups:
            pg["lr"] = 1e-3 * min(1, (it + 1) / 100) * (0.5 * (1 + np.cos(np.pi * it / ITS)) * 0.95 + 0.05)
        i = torch.randint(0, len(tL), (BS,), device=dev, generator=g)
        lo = net(zwL[tL[i]].float(), gL[i])
        w = (~pL[tL[i]]).float()                                  # a code in view now cannot arrive: not scored
        loss = (F.binary_cross_entropy_with_logits(lo, aL[i].float(), reduction="none") * w).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        nats, sc, zs = [], [], []
        for i in range(0, len(tE), 4096):
            tok = zwE[tE[i:i + 4096]].float()
            lo = net(tok, gE[i:i + 4096])
            w = (~pE[tE[i:i + 4096]]).float()
            nats.append((F.binary_cross_entropy_with_logits(lo, aE[i:i + 4096].float(), reduction="none") * w).sum(1))
            sc.append(torch.sigmoid(lo)); zs.append(net.z(tok) if d not in (0, "full") else torch.zeros(len(tok), 1, device=dev))
        nats, sc, zs = torch.cat(nats), torch.cat(sc), torch.cat(zs)
        r = {"heldout_nats_per_step": float(nats.mean())}
        for kind in ("tree", "water", "stone", "coal", "sand"):
            ck = kind_of == K.ID[kind]
            lab = (aE & ck[None]).any(1); m = ~(pE[tE] & ck[None]).any(1)   # the kind is not in view now
            s_ = 1 - torch.prod(1 - sc * ck[None].float(), 1)
            r[kind] = {"auroc": auroc(s_[m].cpu().numpy(), lab[m].float().cpu().numpy()), "rate": float(lab[m].float().mean()), "n": int(m.sum())}
        if d not in (0, "full"):
            torch.save(dict(z=zs.cpu(), t=tE.cpu()), C.OUT / f"z_d{d}{'_dir' if DIR else ''}_s{C.SEED}.pt")
    res["fits"][str(d)] = r
    print(d, json.dumps(r), f"{time.time() - t00:.0f} s", flush=True)
b, f = res["fits"]["0"]["heldout_nats_per_step"], res["fits"]["full"]["heldout_nats_per_step"]
for d, r in res["fits"].items():
    r["share_of_gap"] = (b - r["heldout_nats_per_step"]) / (b - f)
res["seconds"] = time.time() - t00
json.dump(res, open(C.OUT / f"bottleneck_h{H}{'_dir' if DIR else ''}_s{C.SEED}.json", "w"), indent=1)
print("share of the gap from base rate to full:", {d: round(r["share_of_gap"], 3) for d, r in res["fits"].items()})
