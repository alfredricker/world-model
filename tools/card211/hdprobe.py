"""Card 211, data check (an upper-bound probe): can the tokens say that the agent will be hurt within 10 steps, and how
small a summary of them does it take? The target is the simulator's health-drop event, used here only to ask whether
the information is in the tokens at all; the card's own targets are label-free. Day and night steps.

Compared: the base rate; one visible token ("a zombie is in view", from labels); the simulator's night and shelter
flags with the zombie flag (a logistic fit: what a person would name); a set network over the view and body tokens with
a squeeze of d numbers, and with none.

  MEMMAX=24G bash tools/card181/run.sh 590 python tools/card211/hdprobe.py --seed 0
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
H, ITS, BS = 10, int(arg("--its", 3000)), 512
POS = PL.posfeat(torch.as_tensor(C.OFF)).to(dev).float()


def prepare(D):
    T = lambda k: torch.as_tensor(D[k]).to(dev)
    hd, ep, cls, light = T("ev_hdrop").bool(), T("ep").long(), T("cls").long(), T("light").float()
    N = len(ep)
    fut = torch.zeros(N, dtype=torch.bool, device=dev)
    for k in range(1, H + 1):
        fut[:-k] |= hd[k:] & (ep[k:] == ep[:-k])
    ids = lambda names: torch.tensor([K.ID[n] for n in names], device=dev)
    nb = torch.stack([cls[:, 2, 4], cls[:, 4, 4], cls[:, 3, 3], cls[:, 3, 5]], 1)
    solid = (nb[..., None] == ids(["stone", "tree", "water", "table", "furnace", "coal", "iron", "diamond"])).any(-1).float().sum(1)
    zomb = (cls.flatten(1) == K.ID["zombie"]).any(1).float()
    named = torch.stack([zomb, (light < 0.5).float(), solid / 4, (light < 0.5).float() * (1 - solid / 4), zomb * (light < 0.5).float()], 1)
    t = torch.nonzero(~T("done").bool())[:, 0]
    return t, fut, named, D["zw"].view(-1, 62, 64), torch.as_tensor(D["zb"]).to(dev)


class Ctx(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.phi = nn.Sequential(nn.Linear(64 + POS.shape[1], 256), nn.ReLU(), nn.Linear(256, 256))
        s.slot = nn.Embedding(18, 32)
        s.phib = nn.Sequential(nn.Linear(64 + 32, 256), nn.ReLU(), nn.Linear(256, 256))
        k = d if d else 256
        s.rho = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, k))
        s.dec = nn.Sequential(nn.Linear(k, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(s, zw, zb):
        e = s.phi(torch.cat([zw, POS[None].expand(len(zw), -1, -1)], -1))
        b = s.phib(torch.cat([zb, s.slot.weight[None].expand(len(zb), -1, -1)], -1))
        return s.dec(s.rho(torch.cat([e.mean(1), e.amax(1), b.sum(1)], -1)))[:, 0]


def auroc(score, lab):
    r = np.argsort(np.argsort(score, kind="stable")) + 1.0
    return float((r[lab > 0].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum())))


M, mck = C.load_model()
L = C.prep2.load(["learn2"], C.SEED)
tL, fL, nL, zwL, zbL = prepare(L); L = None; torch.cuda.empty_cache()
E = P.load("eval", C.SEED)
tE, fE, nE, zwE, zbE = prepare(E)
yE = fE[tE].float().cpu().numpy()
res = {"h": H, "train_steps": int(len(tL)), "heldout_steps": int(len(tE)), "rate": float(fE[tE].float().mean()), "auroc": {}}
res["auroc"]["a zombie in view (one visible token)"] = auroc(nE[tE, 0].cpu().numpy(), yE)
lr = nn.Linear(5, 1).to(dev); o = torch.optim.Adam(lr.parameters(), 0.05)
for _ in range(500):
    l = F.binary_cross_entropy_with_logits(lr(nL[tL])[:, 0], fL[tL].float()); o.zero_grad(); l.backward(); o.step()
res["auroc"]["named flags: zombie, night, shelter and their products"] = auroc(lr(nE[tE])[:, 0].detach().cpu().numpy(), yE)
g = torch.Generator(device=dev).manual_seed(C.SEED)
for d in (1, 2, 4, 8, 0):
    net = Ctx(d).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    for it in range(ITS):
        for pg in opt.param_groups:
            pg["lr"] = 1e-3 * min(1, (it + 1) / 100) * (0.5 * (1 + np.cos(np.pi * it / ITS)) * 0.95 + 0.05)
        i = tL[torch.randint(0, len(tL), (BS,), device=dev, generator=g)]
        loss = F.binary_cross_entropy_with_logits(net(zwL[i].float(), zbL[i].float()), fL[i].float())
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        sc = torch.cat([net(zwE[tE[i:i + 4096]].float(), zbE[tE[i:i + 4096]].float()) for i in range(0, len(tE), 4096)])
    res["auroc"][f"set network, {'no squeeze' if d == 0 else f'{d} numbers'}"] = auroc(sc.cpu().numpy(), yE)
    print(d, res["auroc"], f"{time.time() - t00:.0f} s", flush=True)
res["seconds"] = time.time() - t00
json.dump(res, open(C.OUT / f"hdprobe_s{C.SEED}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
