"""Card 178, data check: how far a touch's predicted effect moves when a slot it has nothing to do with is put in its other
state. Recorded touches of the 400 training episodes; no simulator truth read (names of slots from the checkpoint's bookkeeping).

  cross.py                         card 168's and card 171's weights -> runs/178/cross.json
  cross.py <tag> name=path ...     other checkpoints (paths from the repository root) -> runs/178/cross_<tag>.json
For each touch on slot a and each other fixture slot b: b's vector is replaced by the recalled vector of b's other state
(a lock's value with its sign turned; a slide's value at the far end of its range), or of the same state (control).
Measured on a's own prediction: how often "changes / does nothing" flips, and how far the predicted end value moves, in
units of the slot's threshold for "the same reading".
"""
import json, os, resource, sys
import numpy as np
import torch
import model171 as M1
import effects171 as E
import model178 as M8

M = M1.M
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
OUT = M.ROOT / "runs/178"
OUT.mkdir(parents=True, exist_ok=True)
Z, tc, ep = M.load_split(E.LEARN)
res = {}
TAG = sys.argv[1] if len(sys.argv) > 1 else None
PAIRS = [(a.split("=")[0], M.ROOT / a.split("=")[1]) for a in sys.argv[2:]] if TAG else [("card168", M.ROOT / "runs/168/scene_wnet_0.pt"), ("card171", E.OUT / "scene_wnet_0.pt")]
for name, path in PAIRS:
    net, ck = M8.load(path)
    meta, vm = ck["meta"], ck["var_map"]
    mov, S = meta["mov_si"], net.n_slots
    nm = {vm["drawer"]: "drawer", vm["window"]: "window", vm["lock0"]: "drawer's lock", vm["lock1"]: "window's lock"}
    cuts = {int(k): float(v) for k, v in meta["slot_cuts"].items()}
    H, Val, V, A = M.encode_all(net, Z)
    bank_h, bank_val = torch.from_numpy(H).to(M.DEV), torch.from_numpy(Val).to(M.DEV)
    u = torch.from_numpy(M.make_u_act(tc, meta)).to(M.DEV)
    Zt = torch.from_numpy(Z).to(M.DEV)
    s = np.where(ep[:-1] == ep[1:])[0]
    grp = meta["group"][np.linalg.norm(tc[:, None, :3] - meta["cen"][None], axis=-1).argmin(1)]
    own = np.array([meta["slots"].index(g) if g in meta["slots"] else -1 for g in grp[s]])
    disp = np.linalg.norm(tc[s, 3:6] - tc[s, :3], axis=1)
    ends = {k: (float(np.quantile(Val[:, k], 0.05)), float(np.quantile(Val[:, k], 0.95))) for k in nm if meta["slot_kind"][k] == "slide"}
    out = {}
    for a in nm:
        rows = np.where((own == a) & ((disp > 0.10) if meta["slot_kind"][a] == "slide" else True))[0]
        b_idx = torch.as_tensor(s[rows], dtype=torch.long, device=M.DEV)
        with torch.no_grad():
            eo = net.encode(Zt[b_idx])
            t0 = net.forward_transition(eo["h"], eo["vis_logit"], eo["aim"], u[b_idx])
            p0, v0, vis0 = t0["p_chg"][:, a].cpu().numpy(), t0["val_next"][:, a].cpu().numpy(), t0["vis_next_logit"].cpu().numpy()
            for b in nm:
                if b == a:
                    continue
                val_b = eo["val"][:, b]
                if meta["slot_kind"][b] == "lock":
                    other = -val_b
                else:
                    lo, hi = ends[b]
                    other = torch.where((val_b - lo).abs() < (val_b - hi).abs(), torch.full_like(val_b, hi), torch.full_like(val_b, lo))
                r = {}
                for tag, tv in (("same state", val_b), ("other state", other)):
                    h2 = eo["h"].clone()
                    h2[:, b] = M1.recall_h(bank_h, bank_val, b, tv)
                    t1 = net.forward_transition(h2, eo["vis_logit"], eo["aim"], u[b_idx])
                    p1, v1, vis1 = t1["p_chg"][:, a].cpu().numpy(), t1["val_next"][:, a].cpu().numpy(), t1["vis_next_logit"].cpu().numpy()
                    works = p0 >= 0.5
                    d = np.abs(v1 - v0)[works & (p1 >= 0.5)]
                    r[tag] = dict(flips_pct=round(100 * float(((p1 >= 0.5) != works).mean()), 1),
                                  works_then_blocked_pct=round(100 * float((works & (p1 < 0.5)).sum() / max(works.sum(), 1)), 1))
                    if meta["slot_kind"][a] == "slide" and len(d):
                        r[tag].update(end_moves_median_thresholds=round(float(np.median(d) / cuts[a]), 2), end_moves_over_one_threshold_pct=round(100 * float((d > cuts[a]).mean()), 1))
                    if a == vm["drawer"]:
                        r[tag]["cube_in_view_after_flips_pct"] = round(100 * float(((vis1 >= 0) != (vis0 >= 0)).mean()), 1)
                out[f"touch on {nm[a]} | {nm[b]} swapped"] = dict(n=int(len(rows)), **r)
    res[name] = out
    print(name); [print("  ", k, json.dumps(v)) for k, v in out.items()]
json.dump(res, open(OUT / (f"cross_{TAG}.json" if TAG else "cross.json"), "w"), indent=1)
print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)
