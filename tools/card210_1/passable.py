"""Card 210.1 (scoring only): what the fitted closeness learned a step can be taken onto, by the kind of token.
Each code's kind is the kind most view tokens with that code show in held-out recordings (read from the simulator's labels).

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 300 python tools/card210_1/passable.py --seed 0 --ck cl_td_before_p_s0
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "210.1"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev, arg = C.S, C.PL, C.P, C.K, C.dev, C.arg
torch.cuda.set_per_process_memory_fraction(0.3)
M, mck = C.load_model()
CKN = arg("--ck", "cl_td_before_p_s0")
net, ck = C.load_close(CKN, C.OUT)
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
with torch.no_grad():
    pw = torch.sigmoid(net.passable(net.zp(C.CW))[:, 0] + 2.0).cpu().numpy()
    day = torch.nonzero(~E["dark"])[:, 0][:60000]
    z = E["zw"].view(-1, 62, 64)[day].float()
    sim = z @ C.CW.T
    code = sim.argmax(-1).cpu().numpy().ravel(); named = (sim.amax(-1) > C.TH).cpu().numpy().ravel()
    cls = E["clsflat"][day].cpu().numpy().ravel()
names = list(K.NAMES) + [f"object {i}" for i in range(40)]
out = {"unknown_position": float(torch.sigmoid(net.pass_unknown))}
for k in np.unique(cls):
    m = (cls == k) & named
    if m.sum() < 200: continue
    out[names[k] if k < len(names) else str(k)] = [round(float(pw[code[m]].mean()), 3), int(m.sum())]
print(json.dumps(out))
json.dump(out, open(C.OUT / f"passable_{CKN}.json", "w"), indent=1)
