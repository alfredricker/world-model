"""Card 210.2, data check: can the remembered map ask the one-step model whether a step can be taken?

On held-out daytime recordings, for each state and each of the four moves, the one-step model says whether the agent's
position changes. This script asks how far that answer is fixed by the token standing where the move leads (its code),
which is what lets the answer be used at every map position, and how it compares with what the recordings show for the
move that was taken. Kinds come from the simulator's labels, for scoring only.

  MEMMAX=24G GPU_FRAC=0.3 bash tools/card181/run.sh 400 python tools/card210_2/passcheck.py --seed 0
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "210.2"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev, arg = C.S, C.PL, C.P, C.K, C.dev, C.arg
torch.cuda.set_per_process_memory_fraction(0.3)
C.OUT.mkdir(parents=True, exist_ok=True)
M, mck = C.load_model()
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
N, BS = int(arg("--n", 20000)), 500
g = torch.Generator(device=dev).manual_seed(0)
valid = torch.nonzero(E["nxt"] & ~E["dark"])[:, 0]
idx = valid[torch.randperm(len(valid), device=dev, generator=g)[:N]]
MOVES = C.MOVES
vj = [int(torch.nonzero((C.OFFT == MOVES[a]).all(1))[0, 0]) for a in range(4)]       # the view cell a move leads to
mj = [int(C.mapi(MOVES[a, 0], MOVES[a, 1])) for a in range(4)]                       # the same, as a map position
R = {k: [] for k in ("code", "kind", "tmove", "taken", "real", "named")}
with torch.no_grad():
    for i in range(0, len(idx), BS):
        t = idx[i:i + BS]
        St = M.encode(E, t)
        sim = St["z0"] @ C.CW.T
        act, shr = E["act"][t], E["shift"][t]
        for a in range(4):
            sh = C.imagine(M, St, torch.full((len(t),), a + 1, device=dev))["shift"]
            R["tmove"].append((sh == MOVES[a]).all(1).cpu())
            R["code"].append(sim[:, mj[a]].argmax(-1).cpu()); R["named"].append((sim[:, mj[a]].amax(-1) > C.TH).cpu())
            R["kind"].append(E["clsflat"][t][:, vj[a]].cpu())
            R["taken"].append((act == a + 1).cpu()); R["real"].append((shr == MOVES[a]).all(1).cpu())
R = {k: torch.cat(v).numpy() for k, v in R.items()}
n = len(R["code"]); half = np.arange(n) % 2 == 0
NC = C.CW.shape[0]
def table(m):
    cnt = np.bincount(R["code"][m], minlength=NC).astype(float)
    return np.bincount(R["code"][m], weights=R["tmove"][m].astype(float), minlength=NC) / np.maximum(cnt, 1), cnt
tab, cnt = table(half)
base = float(R["tmove"].mean())
pred = np.where(cnt[R["code"]] > 0, tab[R["code"]], base) > 0.5
tk = R["taken"]
names = list(K.NAMES) + [f"object {i}" for i in range(40)]
out = dict(steps=int(n // 4), queries=int(n),
           model_says_move=base,
           by_code_agrees_with_model=[float((pred == R["tmove"])[~half].mean()), int((~half).sum())],
           taken_moves=int(tk.sum()),
           model_right_on_taken=float((R["tmove"] == R["real"])[tk].mean()),
           by_code_right_on_taken=float((pred == R["real"])[tk & ~half].mean()),
           recorded_move_succeeds=float(R["real"][tk].mean()),
           codes_seen=int((cnt > 0).sum()), codes_mixed=int(((tab > 0.1) & (tab < 0.9) & (cnt >= 20)).sum()),
           queries_on_mixed_codes=float(((tab[R["code"]] > 0.1) & (tab[R["code"]] < 0.9)).mean()),
           by_kind={})
for k in np.unique(R["kind"]):
    m = R["kind"] == k
    if m.sum() < 30: continue
    out["by_kind"][names[k] if k < len(names) else str(k)] = dict(
        n=int(m.sum()), model_says_move=round(float(R["tmove"][m].mean()), 3), by_code_says_move=round(float(pred[m].mean()), 3),
        recorded=[round(float(R["real"][m & tk].mean()), 3) if (m & tk).any() else None, int((m & tk).sum())])
full, cntf = table(np.ones(n, bool))
torch.save(dict(passable=torch.as_tensor(np.where(cntf > 0, full, base)).float(), count=torch.as_tensor(cntf), base=base), C.OUT / f"pass_code_s{C.SEED}.pt")
print(json.dumps(out))
json.dump(out, open(C.OUT / f"passcheck_s{C.SEED}.json", "w"), indent=1)
