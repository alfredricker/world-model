"""Card 211, data check: which conditions that are not one visible token change what happens in Crafter?

Held-out recordings, all steps (day and night). The event: the agent's health drops within the next 10 steps of the same
episode. Its rate is read under conditions named from the simulator (scoring only): night, shelter (all four
neighbouring cells cannot be walked onto), asleep, the kind of place, and, for comparison, a visible token (a zombie).

  MEMMAX=20G bash tools/card181/run.sh 200 python tools/card211/eventcheck.py --seed 0
"""
import importlib.util, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "211"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
K = C.K
torch.cuda.set_per_process_memory_fraction(0.3)
C.OUT.mkdir(parents=True, exist_ok=True)
E = C.P.load("eval", C.SEED)
T = lambda k: torch.as_tensor(E[k]).cpu()
cls, light, sleep, ep, hd = T("cls").long(), T("light").float(), T("sleep").bool(), T("ep").long(), T("ev_hdrop").bool()
N, H = len(ep), 10
fut = torch.zeros(N, dtype=torch.bool)
for k in range(1, H + 1):
    fut[:-k] |= hd[k:] & (ep[k:] == ep[:-k])
ids = lambda names: torch.tensor([K.ID[n] for n in names])
isin = lambda x, names: (x[..., None] == ids(names)).any(-1)
nb = torch.stack([cls[:, 2, 4], cls[:, 4, 4], cls[:, 3, 3], cls[:, 3, 5]], 1)
solid = isin(nb, ["stone", "tree", "water", "table", "furnace", "coal", "iron", "diamond"])
flat = cls.flatten(1)
cond = {"all steps": torch.ones(N, dtype=torch.bool),
        "day": light >= 0.5, "night": light < 0.5,
        "sheltered (4 of 4 neighbours solid)": solid.all(1), "3 of 4 solid": solid.sum(1) == 3, "open (0 to 2 solid)": solid.sum(1) <= 2,
        "night, sheltered": (light < 0.5) & solid.all(1), "night, open": (light < 0.5) & (solid.sum(1) <= 2),
        "night, open, asleep": (light < 0.5) & (solid.sum(1) <= 2) & sleep, "night, sheltered, asleep": (light < 0.5) & solid.all(1) & sleep,
        "zombie in view": isin(flat, ["zombie"]).any(1), "no zombie in view": ~isin(flat, ["zombie"]).any(1),
        "night, open, no zombie in view": (light < 0.5) & (solid.sum(1) <= 2) & ~isin(flat, ["zombie"]).any(1),
        "day, open, no zombie in view": (light >= 0.5) & (solid.sum(1) <= 2) & ~isin(flat, ["zombie"]).any(1),
        "mostly grass": isin(flat, ["grass"]).float().mean(1) >= 0.7, "mostly stone, path, ore": isin(flat, ["stone", "path", "coal", "iron", "diamond"]).float().mean(1) >= 0.7}
out = {"steps": N, "horizon": H, "health_drops_within_10_steps": {k: [round(float(fut[m].float().mean()), 3), int(m.sum())] for k, m in cond.items() if m.sum() >= 100}}
print(json.dumps(out, indent=1))
json.dump(out, open(C.OUT / f"eventcheck_s{C.SEED}.json", "w"), indent=1)
