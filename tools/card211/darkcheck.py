"""Card 211, data check: what the remembered map holds around the agent in the dark.

For held-out steps by day and in the dark: at each of the 62 positions in view, is the map's token named by a code
(card 208.2's tolerance), and does that code's kind agree with the simulator's label there (scoring only; a code's kind
is its commonest label by day)? Also for the steps at which a sleep starts.

  MEMMAX=24G bash tools/card181/run.sh 300 python tools/card211/darkcheck.py --seed 0
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "211"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev = C.S, C.PL, C.P, C.K, C.dev
torch.cuda.set_per_process_memory_fraction(0.44)
torch.manual_seed(0)
M, mck = C.load_model()
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E); C.positions(E)
NC = C.CW.shape[0]
with torch.no_grad():
    day = torch.nonzero(~E["dark"])[:, 0][:20000]
    cz = (E["zw"].view(-1, 62, 64)[day].float() @ C.CW.T).argmax(-1).flatten(); cl = E["clsflat"][day].flatten().long()
    tab = torch.zeros(NC, 64, device=dev); tab.index_put_((cz, cl), torch.ones(len(cz), device=dev), accumulate=True)
    kind_of = tab.argmax(1)
MAT = torch.tensor([K.ID[n] for n in ("water", "grass", "stone", "path", "sand", "tree", "coal", "iron", "table", "furnace")], device=dev)
SOLID = torch.tensor([K.ID[n] for n in ("water", "stone", "tree", "coal", "iron", "table", "furnace")], device=dev)
near = (torch.as_tensor(C.OFF).abs().sum(1) <= 2).to(dev)                       # view cells within two steps of the agent
sl = torch.as_tensor(E["sleep"]).to(dev).bool()
ok = torch.zeros_like(sl); ok[1:] = True
onset = torch.nonzero(sl & ok & ~torch.roll(sl, 1))[:, 0] - 1
light = torch.as_tensor(E["light"]).to(dev).float()


def score(t):
    out = dict(steps=int(len(t)))
    rows = {k: [] for k in ("named", "agree", "solid_agree", "n", "named_near", "agree_near", "n_near")}
    with torch.no_grad():
        for i in range(0, len(t), 256):
            tt = t[i:i + 256]
            St = M.encode(E, tt)
            sim = St["z0"][:, C.VCELL] @ C.CW.T
            code, named, known = sim.argmax(-1), sim.amax(-1) > C.TH, St["m0"][:, C.VCELL]
            lab = E["clsflat"][tt].long()
            mat = (lab[..., None] == MAT).any(-1) & known
            agree = named & (kind_of[code] == lab)
            sol = (lab[..., None] == SOLID).any(-1); psol = (kind_of[code][..., None] == SOLID).any(-1)
            for k, v in (("named", (named & mat).sum()), ("agree", (agree & mat).sum()), ("solid_agree", ((sol == psol) & named & mat).sum()), ("n", mat.sum()),
                         ("named_near", (named & mat & near[None]).sum()), ("agree_near", (agree & mat & near[None]).sum()), ("n_near", (mat & near[None]).sum())):
                rows[k].append(float(v))
    R = {k: sum(v) for k, v in rows.items()}
    out.update(named=R["named"] / R["n"], kind_agrees=R["agree"] / R["n"], solid_or_not_agrees_among_named=R["solid_agree"] / max(R["named"], 1),
               within_two_cells=dict(named=R["named_near"] / R["n_near"], kind_agrees=R["agree_near"] / R["n_near"]))
    return out


g = torch.Generator(device=dev).manual_seed(0)
pick = lambda m, n=4000: (lambda i: i[torch.randperm(len(i), device=dev, generator=g)[:n]])(torch.nonzero(m)[:, 0])
res = {"day": score(pick(~E["dark"])), "dark": score(pick(E["dark"] & ~sl)), "dark, first 20 steps of it": None,
       "sleep starts by day": score(onset[light[onset] >= 0.5]), "sleep starts in the dark": score(onset[light[onset] < 0.5])}
d = E["dark"]; run = torch.zeros(len(d), device=dev)
for k in range(1, 21): run += torch.roll(d, k).float()
res["dark, first 20 steps of it"] = score(pick(d & (run < 20) & ~sl))
res["dark for 20 steps or more"] = score(pick(d & (run >= 20) & ~sl))
print(json.dumps(res, indent=1))
json.dump(res, open(C.OUT / f"darkcheck_s{C.SEED}.json", "w"), indent=1)
