"""Card 179, data check. No training; truth scores; the 300 test episodes are not read.

  premise9.py -> runs/179/premise.json
On the 400 training episodes, for card 177's eight checkpoints and og5:
  cut     the two slide cells of card 141's pairs with the model's own cut (consecutive frames), with this card's cut
          (pairs between touches of the part) and with the best cut found with truth
  steady  a label-free measure of a fit: card 177's "changed" cut of each slide, the carried value's noise in standard deviations
  shut    this card's targets from each of the six fits: "shut" against truth, and the cube's in-view target
"""
import json, os, resource
import numpy as np
import torch
import common as C141
import model as M
import fslots9 as F9
import cut9
from premise2 import best_cut

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
OUT = M.ROOT / "runs/179"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = C141.truth(C141.LEARN)
    Z, tc, ep = M.load_split(C141.LEARN)
    a, b = C141.pairs(t, seed=0)
    res = dict(cut={}, steady={}, shut={})
    names = ["runs/168/scene_wnet_0.pt"] + [f"runs/177/wnet_k12_s{i}h_0.pt" for i in range(6)] + ["runs/177/wnet_k12_s5h_1.pt", "runs/177/wnet_k12_s5h_2.pt"]
    for nm in names:
        ck = torch.load(M.ROOT / nm, map_location=M.DEV, weights_only=False)
        net = M.SceneWNet(n_slots=ck["n_slots"], mov_si=ck["mov_si"]).to(M.DEV); net.load_state_dict(ck["state_dict"]); net.eval()
        Val = M.encode_all(net, Z)[1]
        meta, vm = ck["meta"], ck["var_map"]
        new = cut9.new_cuts(Val, meta, tc, ep)
        r = {}
        for v in ("drawer", "window"):
            k = vm[v]
            if meta["slot_kind"][k] != "slide":
                r[v] = None; continue
            d = np.abs(Val[a, k] - Val[b, k]); g = np.abs(t[v][a] - t[v][b])
            kk = (g < 0.01) | (g >= 0.04)
            bc = best_cut(d[kk], (g >= 0.04)[kk])
            sc = lambda cut: [x["bal"] for c, x in C141.score_pairs(t, a, b, {v: d > cut}).items() if "1-4" not in c]
            r[v] = dict(own_cut=round(meta["slot_cuts"][k], 3), new_cut=round(new[k], 3), best_cut=round(bc, 3), cells_own=sc(meta["slot_cuts"][k]), cells_new=sc(new[k]), cells_best=sc(bc),
                        same_pairs_called_different_pct=[round(100 * float((d[g < 0.01] > c).mean()), 1) for c in (meta["slot_cuts"][k], new[k], bc)])
        res["cut"][nm] = r
        if "chg_cut" in meta:
            res["steady"][nm] = {v: meta["chg_cut"].get(vm[v], meta["chg_cut"].get(str(vm[v]))) for v in ("drawer", "window")}
        print(nm, json.dumps(r), res["steady"].get(nm), flush=True)
    same = ep[:-1] == ep[1:]
    for i in range(6):
        F9.FIT = f"k12_s{i}h"
        meta, tgt = F9.factor_slots(Z, tc, ep)
        ci = meta["cont_si"]
        if ci is None:
            res["shut"][F9.FIT] = None; print(F9.FIT, "no container", meta["slot_kind"], flush=True); continue
        m, s, sc = tgt["val_m"][:, ci], tgt["val_y"][:, ci], meta["shut_cut"]
        shut = (s > sc["cut"]) == sc["shut_is_above"]
        ins = t["where"] != "table"
        vmk, vy = tgt["vis_m"], tgt["vis_y"] > 0.5
        res["shut"][F9.FIT] = dict(kinds=meta["slot_kind"], shut_bal=C141.bal(shut[m], (t["drawer"] < 0.03)[m]), called_shut_pct=round(100 * float(shut[m].mean()), 1),
                                   noise=meta["chg_cut"], in_view_target=dict(bal_all=C141.bal(vy[vmk], (t["where"] != "hidden")[vmk]),
                                   cube_in_drawer_with_target_pct=round(100 * float((vmk & ins).sum() / ins.sum()), 1), cube_in_drawer_bal=C141.bal(vy[vmk & ins], (t["where"] == "open")[vmk & ins])))
        print(F9.FIT, json.dumps(res["shut"][F9.FIT]), flush=True)
    json.dump(res, open(OUT / "premise.json", "w"), indent=1, default=float)
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
