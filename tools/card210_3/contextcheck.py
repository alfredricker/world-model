"""Card 210.3, data check: does what is in view say how soon a kind that is not in view will come into view?

Held-out daytime recordings. For a kind with no token in view at step t: does one come into view within the next 10
steps of the same life, by what the view at t holds. Kinds are named from the simulator's labels (scoring only).

  MEMMAX=20G GPU_FRAC=0.3 bash tools/card181/run.sh 300 python tools/card210_3/contextcheck.py --seed 0
"""
import importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "210.3"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev = C.S, C.PL, C.P, C.K, C.dev
torch.cuda.set_per_process_memory_fraction(0.3)
M, mck = C.load_model()
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
cls, N = E["clsflat"].long(), len(E["clsflat"])
t = torch.nonzero(E["nxt"] & ~E["dark"])[:, 0]
H = 10
share = lambda names: torch.stack([(cls == K.ID[n]) for n in names]).any(0).float().mean(1)
ctx = {"mostly grass (70%+ of the view)": share(["grass"]) >= 0.7,
       "some grass (20-70%)": (share(["grass"]) >= 0.2) & (share(["grass"]) < 0.7),
       "mostly stone, path, ore (70%+)": share(["stone", "path", "coal", "iron", "diamond"]) >= 0.7,
       "sand in view": share(["sand"]) > 0,
       "water in view": share(["water"]) > 0,
       "tree in view": share(["tree"]) > 0,
       "stone in view": share(["stone"]) > 0}
out = {"steps": int(len(t)), "horizon": H, "goals": {}}
for goal in ("tree", "water", "stone", "coal"):
    has = (cls == K.ID[goal]).any(1)
    fut = torch.zeros(len(t), dtype=torch.bool, device=dev)
    for k in range(1, H + 1):
        u = t + k
        fut |= has[u.clamp(max=N - 1)] & (u <= E["lastidx_t"][t])
    m0 = ~has[t]
    r = {"none in view": int(m0.sum()), "comes into view within 10 steps": round(float(fut[m0].float().mean()), 3), "by what the view holds": {}}
    for name, c in ctx.items():
        if name.startswith(goal): continue
        m = m0 & c[t]
        if m.sum() >= 200:
            r["by what the view holds"][name] = [round(float(fut[m].float().mean()), 3), int(m.sum())]
    out["goals"][goal] = r
print(json.dumps(out, indent=1))
json.dump(out, open(C.OUT / f"contextcheck_s{C.SEED}.json", "w"), indent=1)
