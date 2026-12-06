"""Card 210, after the gate (a diagnosis, no fit): is the value the closeness gives an unlocated goal the value of following
the recording? For "a token of the kind beside me", on every held-out step: v = the best, over the rest of the episode,
of 0.9 ** (steps the recording takes until a token of the kind is in the map) * 0.9 ** (its path from there - 2), the
closeness of walking the recording's own way and turning to the token once the map shows it. Reported where none of the
kind is in the map (awake, daylight), beside how soon the recording itself stands beside one.

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 300 python tools/card210/scriptvalue.py --seed 0   -> runs/210/scriptvalue_s0.json
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "210"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev = C.S, C.PL, C.P, C.K, C.dev
M, mck = C.load_model()
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
n = E["n"]; ep = np.asarray(E["ep"])
day = (torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"] & ~E["sleepb"] & E["nxt"]).cpu().numpy()
out = {}
for kind in ("tree", "water"):
    d = np.concatenate([C.truth(E, torch.arange(i, min(i + 4096, n), device=dev), kind)[0].cpu().numpy() for i in range(0, n, 4096)])
    here = np.where(d < 1e8, 0.9 ** np.clip(d - 2, 0, None), 0.0)         # the closeness of a token the map shows, by its path
    v = here.copy(); wait = np.where(d < 1e8, 0, 10 ** 6)
    for t in range(n - 2, -1, -1):
        if ep[t + 1] == ep[t]:
            if 0.9 * v[t + 1] > v[t]: v[t] = 0.9 * v[t + 1]
            if d[t] >= 1e8: wait[t] = min(wait[t + 1] + 1, 10 ** 6)
    m = day & (d >= 1e8)
    w = wait[m]
    out[kind] = dict(steps=int(m.sum()), value_of_following_the_recording=float(v[m].mean()), steps_until_one_is_in_the_map_median=float(np.median(w[w < 10 ** 6])) if (w < 10 ** 6).any() else None,
                     never_in_the_episode=float((w >= 10 ** 6).mean()), within_5=float((w <= 5).mean()), within_10=float((w <= 10).mean()), within_20=float((w <= 20).mean()))
    print(kind, json.dumps(out[kind]))
json.dump(out, open(C.OUT / f"scriptvalue_s{C.SEED}.json", "w"), indent=1)
