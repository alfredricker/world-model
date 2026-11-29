"""Card 177: card 168's gate and test with factor_slots in place of discover_slots. Nothing else of card 168 changes.

  ev177.py slots                      factor_slots on the 320 gate episodes, no fit: kinds, ties, contrasts, targets against truth
  ev177.py gate                       fit seed 0 on 320 training episodes, score on the other 80 -> runs/177/gate.json
  ev177.py fit <seed>                 fit on the 400 training episodes -> runs/177/wnet_<FACTOR_FIT>_<seed>.pt
  ev177.py eval <tag> <ckpt> ...      card 168's test on the 300 test episodes -> runs/177/eval_<tag>.json
FACTOR_FIT (environment) names the frozen label-free fit; default k12_s5h.
"""
import json, os, resource, sys, time
import numpy as np
import torch
import common as C141
import model as M
import ev as E
import fslots as FS

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
M.discover_slots = FS.factor_slots
ROOT, OUT = M.ROOT, M.ROOT / "runs/177"
NAMES = ["cube", "drawer", "window", "lock0", "lock1"]


def peak():
    return (f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB")


def split():
    Z, tc, ep = M.load_split(E.LEARN_SETS)
    t = C141.truth(E.LEARN_SETS)
    tr, va = (ep % 100) < 80, (ep % 100) >= 80
    out = (Z[tr], tc[tr], ep[tr], E.subset_truth(t, tr)), (Z[va], tc[va], ep[va], E.subset_truth(t, va))
    del Z
    return out


def targets_vs_truth(meta, tgt, tc, ep, t):
    """Scoring only: how the label-free targets sit against truth on the frames they were made from."""
    same = ep[:-1] == ep[1:]
    g = meta["group"][np.linalg.norm(tc[:, None, :3] - meta["cen"][None], axis=-1).argmin(1)]
    tr_chg = dict(drawer=np.abs(t["drawer"][1:] - t["drawer"][:-1]) > 0.01, window=np.abs(t["window"][1:] - t["window"][:-1]) > 0.01,
                  lock0=t["locks"][1:, 0] != t["locks"][:-1, 0], lock1=t["locks"][1:, 1] != t["locks"][:-1, 1])
    out = {}
    for si, kd in enumerate(meta["slot_kind"]):
        if kd not in ("slide", "lock"):
            continue
        hc = tgt["slot_has_chg"][:, si] & same
        name = max(tr_chg, key=lambda v: C141.bal(tgt["slot_chg"][hc, si] > 0.5, tr_chg[v][hc]) or 0.0)
        r = dict(kind=kd, variable=name, changed_bal=C141.bal(tgt["slot_chg"][hc, si] > 0.5, tr_chg[name][hc]), frames_with_target_pct=round(100 * float(tgt["val_m"][:, si].mean()), 1))
        m = tgt["val_m"][:, si]
        if kd == "slide":
            r["value_corr_with_truth"] = round(float(abs(np.corrcoef(tgt["val_y"][m, si], t[name][m])[0, 1])), 3)
        else:
            j = int(name[-1])
            a = float(((tgt["val_y"][m, si] > 0.5) == (t["locks"][m, j] == 1)).mean())
            r["state_agrees_with_truth_pct"] = round(100 * max(a, 1 - a), 1)
        out[str(si)] = r
    return out


def describe(meta):
    return dict(slots=meta["slots"], slot_kind=meta["slot_kind"], cause_of={str(k): int(v) for k, v in meta["cause_of"].items()}, cont_si=meta["cont_si"],
                tie={str(k): v for k, v in meta["tie"].items()}, tie_rel={str(k): v for k, v in meta["tie_rel"].items()},
                chg_cut={str(k): v for k, v in meta["chg_cut"].items()}, contrast=meta["contrast"], factors=meta["factors"], factor_fit=meta["factor_fit"])


def run_slots():
    (Z, tc, ep, t), _ = split()
    t0 = time.time()
    meta, tgt = FS.factor_slots(Z, tc, ep)
    d = describe(meta)
    d["targets_vs_truth"] = targets_vs_truth(meta, tgt, tc, ep, t)
    d["sec"] = round(time.time() - t0, 1)
    print(json.dumps(d, indent=1), flush=True)
    print(peak(), flush=True)


def run_gate():
    OUT.mkdir(parents=True, exist_ok=True)
    (Z, tc, ep, t), (Zv, tcv, epv, tv) = split()
    t0 = time.time()
    net, meta = M.train_model(Z, tc, ep, seed=0, steps=3500)
    fit_sec = round(time.time() - t0, 1)
    var_map = E.bookkeeping_map(net, meta, Z, t)
    rep = E.score_representation(net, meta, var_map, Zv, tv)
    con = E.score_consequences(net, meta, var_map, Zv, tcv, epv, tv)
    res = dict(fit_sec=fit_sec, var_map=var_map, slots=describe(meta), slot_cuts=meta["slot_cuts"], representation=rep, consequences=con, peak=peak())
    json.dump(res, open(OUT / f"gate_{FS.FIT}.json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


def run_fit(seed):
    OUT.mkdir(parents=True, exist_ok=True)
    Z, tc, ep = M.load_split(E.LEARN_SETS)
    t = C141.truth(E.LEARN_SETS)
    t0 = time.time()
    net, meta = M.train_model(Z, tc, ep, seed=seed, steps=3500)
    fit_sec = round(time.time() - t0, 1)
    var_map = E.bookkeeping_map(net, meta, Z, t)
    torch.save(dict(seed=seed, fit_sec=fit_sec, n_slots=net.n_slots, mov_si=net.mov_si, state_dict=net.state_dict(), meta=meta, var_map=var_map),
               OUT / f"wnet_{FS.FIT}_{seed}.pt")
    print(f"saved runs/177/wnet_{FS.FIT}_{seed}.pt in {fit_sec}s | kinds {meta['slot_kind']} cause_of {meta['cause_of']} var_map {var_map} | {peak()}", flush=True)


def run_eval(tag, names):
    Z, tc, ep = M.load_split(E.TEST_SETS)
    t = C141.truth(E.TEST_SETS)
    per = {}
    for nm in names:
        p = ROOT / nm if nm.startswith("runs/") else OUT / f"{nm}.pt"
        ck = torch.load(p, map_location=M.DEV, weights_only=False)
        net = M.SceneWNet(n_slots=ck["n_slots"], mov_si=ck["mov_si"]).to(M.DEV)
        net.load_state_dict(ck["state_dict"]); net.eval()
        rep = E.score_representation(net, ck["meta"], ck["var_map"], Z, t)
        con = E.score_consequences(net, ck["meta"], ck["var_map"], Z, tc, ep, t)
        per[nm] = dict(slot_kind=ck["meta"]["slot_kind"], var_map=ck["var_map"], pairs={k: v["bal"] for k, v in rep["pairs"].items()},
                       mean_non14_bal=rep["mean_non14_bal"], cube_median_cm={w: rep["cube_value"][w]["median_cm"] for w in ("table", "open")}, consequences=con)
        print(nm, "| pairs", per[nm]["pairs"], "| nine-cell", rep["mean_non14_bal"], "| pulls", con["pull_bal"], con["drawer_pull_bal"], con["window_pull_bal"],
              "| swap", con["counterfactual_lock_flip_pct"], "press", con["counterfactual_imagined_press_flip_pct"], "| hide", con["drawer_touch_hides_cube_bal"], flush=True)
    cells = list(next(iter(per.values()))["pairs"])
    mean = dict(pairs={c: round(float(np.mean([per[n]["pairs"][c] for n in names])), 2) for c in cells},
                mean_non14_bal=round(float(np.mean([per[n]["mean_non14_bal"] for n in names])), 2),
                consequences={k: round(float(np.mean([per[n]["consequences"][k] for n in names])), 2)
                              for k in ("pull_bal", "drawer_pull_bal", "window_pull_bal", "counterfactual_lock_flip_pct", "counterfactual_imagined_press_flip_pct",
                                        "drawer_hides_cube_bal", "drawer_touch_hides_cube_bal")})
    json.dump(dict(names=names, mean=mean, per=per), open(OUT / f"eval_{tag}.json", "w"), indent=1)
    print("MEAN", json.dumps(mean), flush=True)
    print(peak(), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    run_slots() if c == "slots" else run_gate() if c == "gate" else run_fit(int(sys.argv[2])) if c == "fit" else run_eval(sys.argv[2], sys.argv[3:])
