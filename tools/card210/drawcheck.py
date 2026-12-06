"""Card 210, data check (no fit): what do the closeness's training goals teach about a token the state does not locate?

On held-out recordings (awake, daylight), world goals are drawn by each of training's three sources: the next state, a
later state of the same episode (hindsight), any recorded step. For each goal: whether a token with its code is in the
current view, only in the bank, or nowhere in the 25 x 25 map; for a hindsight goal, whether the very token later met
was already in the bank; how soon the recording meets the goal (0.9 ** (steps - 1), 0 if not within 100 steps); and the
closeness a fit gives. Then, for "a tree / water token beside me" with none of the kind anywhere in the map: the fitted
closeness of the best action, and how soon the recording stands beside one.

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 400 python tools/card210/drawcheck.py --seed 0 --ck cl_td_before_r_s0 --cdir 209.2
      -> runs/210/drawcheck_<ck>.json
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "210"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, K, dev, arg = C.S, C.PL, C.P, C.K, C.dev, C.arg
torch.cuda.set_per_process_memory_fraction(0.44)
C.OUT.mkdir(parents=True, exist_ok=True)
M, mck = C.load_model()
CKN = arg("--ck", f"cl_td_before_r_s{C.SEED}")
net, ck = C.load_close(CKN, ROOT / "runs" / arg("--cdir", "209.2"))
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
n, W, SIDE, G = E["n"], C.W, C.SIDE, 0.9
ep = torch.as_tensor(np.asarray(E["ep"]), device=dev)
pos = torch.zeros(n, 2, dtype=torch.long, device=dev)            # position within the episode, from the recorded shifts
sh = E["shift"].clone(); sh[~E["nxt"]] = 0
pos[1:] = torch.cumsum(sh, 0)[:-1]
g = torch.Generator(device=dev).manual_seed(0)
idx = torch.nonzero(torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"] & ~E["sleepb"] & E["nxt"])[:, 0]
idx = idx[torch.randperm(len(idx), device=dev, generator=g)[:16000]]
HOR = 100


@torch.no_grad()
def met(t, cell, tok):
    """Steps until the recording meets the goal (1..HOR), HOR + 1 if it does not within HOR steps of the episode."""
    k_ = torch.full_like(t, HOR + 1)
    one = torch.ones_like(t)
    for k in range(HOR, 0, -1):
        u = (t + k).clamp(max=n - 1)
        ok = (t + k < n) & (ep[u] == ep[t]) & C.goal_holds(E, u, one, 0 * one, cell, tok)
        k_ = torch.where(ok, torch.full_like(t, k), k_)
    return k_


out = {"ck": CKN, "sources": {}, "kind_beside": {}}
with torch.no_grad():
    for source in ("next", "future", "random"):
        rows = {k: [] for k in ("cat", "path", "inst", "val", "fit")}
        for i in range(0, len(idx), 512):
            t = idx[i:i + 512]
            m = len(t)
            last = E["lastidx_t"][t]
            kk = torch.empty(m, device=dev).geometric_(1 - G, generator=g).long()
            u = {"next": torch.minimum(t + 1, last), "future": torch.minimum(t + kk, last), "random": torch.randint(0, n, (m,), device=dev, generator=g)}[source]
            cell = torch.multinomial(C.CELLW, m, replacement=True, generator=g)
            tok = E["zw"][u * 62 + cell].float()
            one = torch.ones_like(t)
            keep = ~C.goal_holds(E, t, one, 0 * one, cell, tok) & ((tok @ C.CW.T).amax(-1) > C.TH)
            t, u, cell, tok, one = t[keep], u[keep], cell[keep], tok[keep], one[keep]
            St = M.encode(E, t)
            cur = (St["z0"] @ C.CW.T).argmax(-1)
            mt = ((tok @ C.CW.T) > C.TH).gather(1, cur) & St["m0"]                  # map positions whose token has the goal's code
            cat = torch.where((mt & C.VIEW[None]).any(1), 0, torch.where(mt.any(1), 1, 2))   # 0 in view, 1 bank only, 2 nowhere in the map
            o = C.OFFT[cell]
            d = (C.DX[None] - o[:, :1]).abs() + (C.DY[None] - o[:, 1:]).abs()        # moves that bring a map position's token to the goal's cell
            path = torch.where(mt, d, torch.full_like(d, 999)).amin(1)
            rel = pos[u] - pos[t] + o                                                # where the token later met stands now, in this step's frame
            inmap = (rel.abs() <= W).all(1) & (ep[u] == ep[t])
            mi = ((rel[:, 0].clamp(-W, W) + W) * SIDE + rel[:, 1].clamp(-W, W) + W)
            inst = inmap & mt.gather(1, mi[:, None])[:, 0]
            k_ = met(t, cell, tok)
            val = torch.where(k_ <= HOR, G ** (k_.float() - 1), torch.zeros(len(t), device=dev))
            fit = torch.sigmoid(net(C.imagine(M, St, E["act"][t]), one, 0 * one, cell, tok))
            for k, v in zip(rows, (cat, path, inst, val, fit)):
                rows[k].append(v.float())
        R = {k: torch.cat(v).cpu().numpy() for k, v in rows.items()}
        res = dict(goals=int(len(R["cat"])))
        for c, nm in enumerate(("code in view", "code in the bank only", "code nowhere in the map")):
            mk = R["cat"] == c
            res[nm] = dict(share=float(mk.mean()), met_value=float(R["val"][mk].mean()), fitted=float(R["fit"][mk].mean()), never_within_100=float((R["val"][mk] == 0).mean()),
                           the_token_met_was_in_the_bank=float(R["inst"][mk].mean()) if source != "random" else None)
            if c == 1:
                for lo, hi in ((1, 3), (4, 6), (7, 9), (10, 14), (15, 30)):
                    mb = mk & (R["path"] >= lo) & (R["path"] <= hi)
                    if mb.sum() >= 30:
                        res[nm][f"path {lo}-{hi}"] = dict(n=int(mb.sum()), met_value=float(R["val"][mb].mean()), fitted=float(R["fit"][mb].mean()), by_the_path=float((G ** (R["path"][mb] - 1)).mean()),
                                                         the_token_met_was_in_the_bank=float(R["inst"][mb].mean()) if source != "random" else None)
        out["sources"][source] = res
        print(source, json.dumps(res))
    for kind in ("tree", "water"):                                # the trials' goal, with none of the kind anywhere in the map
        bes = (E["clsflat"][:, C.NB4] == K.ID[kind]).any(1)
        zk = E["zw"].view(-1, 62, 64)[torch.nonzero(bes)[0, 0], C.NB4].float()
        zk = zk[(E["clsflat"][torch.nonzero(bes)[0, 0], C.NB4] == K.ID[kind]).nonzero()[0, 0]]   # a token of the kind
        acc = {k: [] for k in ("top", "noop", "bestmove", "val")}
        for i in range(0, len(idx), 384):
            t = idx[i:i + 384]
            dmin = C.truth(E, t, kind)[0]
            t = t[dmin > 1e8]
            if len(t) == 0: continue
            St = M.encode(E, t)
            z = zk[None].expand(len(t), -1)
            sc = torch.stack([torch.sigmoid(C.beside_score(net, C.imagine(M, St, torch.full_like(t, a)), z)) for a in range(17)], 1)
            k_ = torch.full_like(t, HOR + 1)
            for k in range(HOR, 0, -1):
                u = (t + k).clamp(max=n - 1)
                k_ = torch.where((t + k < n) & (ep[u] == ep[t]) & bes[u], torch.full_like(t, k), k_)
            acc["top"].append(sc.amax(1)); acc["noop"].append(sc[:, 0]); acc["bestmove"].append(sc[:, 1:5].amax(1)); acc["val"].append(torch.where(k_ <= HOR, G ** (k_.float() - 1), torch.zeros(len(t), device=dev)))
        A = {k: torch.cat(v).cpu().numpy() for k, v in acc.items()}
        out["kind_beside"][kind] = dict(steps_with_none_in_the_map=int(len(A["top"])), fitted_best_action=float(A["top"].mean()), fitted_best_move=float(A["bestmove"].mean()), fitted_doing_nothing=float(A["noop"].mean()),
                                        met_value_in_the_recording=float(A["val"].mean()), never_within_100=float((A["val"] == 0).mean()))
        print(kind, json.dumps(out["kind_beside"][kind]))
json.dump(out, open(C.OUT / f"drawcheck_{CKN}.json", "w"), indent=1)
