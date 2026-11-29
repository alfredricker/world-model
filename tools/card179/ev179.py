"""Card 179: card 168's gate and test with card 177's factor_slots, two rules changed (fslots9.py, cut9.py).

  ev179.py gate                    fit seed 0 on 320 training episodes, score on the other 80 -> runs/179/gate_<FACTOR_FIT>.json
  ev179.py fit <seed>              fit on the 400 training episodes -> runs/179/wnet_<FACTOR_FIT>_<seed>.pt
  ev179.py eval <tag> <ckpt> ...   card 168's test on the 300 test episodes -> runs/179/eval_<tag>.json
FACTOR_FIT (environment) names the frozen label-free fit.
"""
import copy, json, sys, time
import numpy as np
import torch
import common as C141
import model as M
import ev as E
import ev177 as E7
import fslots9 as F9
import cut9

M.discover_slots = F9.factor_slots
OUT = M.ROOT / "runs/179"
E7.OUT = OUT


def fit(Z, tc, ep, seed):
    t0 = time.time()
    net, meta = M.train_model(Z, tc, ep, seed=seed, steps=3500)
    cut9.recut(net, meta, Z, tc, ep)
    return net, meta, round(time.time() - t0, 1)


def run_gate():
    OUT.mkdir(parents=True, exist_ok=True)
    (Z, tc, ep, t), (Zv, tcv, epv, tv) = E7.split()
    net, meta, sec = fit(Z, tc, ep, 0)
    var_map = E.bookkeeping_map(net, meta, Z, t)
    rep = E.score_representation(net, meta, var_map, Zv, tv)
    con = E.score_consequences(net, meta, var_map, Zv, tcv, epv, tv)
    old = copy.copy(meta); old["slot_cuts"] = {**meta["slot_cuts"], **meta["slot_cuts_consecutive"]}
    rep_old = E.score_representation(net, old, var_map, Zv, tv)
    d = E7.describe(meta)
    res = dict(fit_sec=sec, var_map=var_map, slots=d, shut_cut=meta["shut_cut"], slot_cuts=meta["slot_cuts"], slot_cuts_consecutive=meta["slot_cuts_consecutive"],
               representation=rep, representation_with_consecutive_cut=rep_old, consequences=con, peak=E7.peak())
    json.dump(res, open(OUT / f"gate_{F9.FIT}.json", "w"), indent=1, default=float)
    cells = lambda r: {k: v["bal"] for k, v in r["pairs"].items()}
    print("kinds", meta["slot_kind"], "cause_of", meta["cause_of"], "contrast", meta["contrast"], "var_map", var_map, flush=True)
    print("cuts new", meta["slot_cuts"], "consecutive", meta["slot_cuts_consecutive"], "shut", meta["shut_cut"], flush=True)
    print("pairs new cut", cells(rep), "nine-cell", rep["mean_non14_bal"], flush=True)
    print("pairs consecutive cut", cells(rep_old), "nine-cell", rep_old["mean_non14_bal"], flush=True)
    print("consequences", {k: v for k, v in con.items() if not isinstance(v, (dict, list))}, flush=True)
    print(f"fit {sec}s", E7.peak(), flush=True)


def run_fit(seed):
    OUT.mkdir(parents=True, exist_ok=True)
    Z, tc, ep = M.load_split(E.LEARN_SETS)
    t = C141.truth(E.LEARN_SETS)
    net, meta, sec = fit(Z, tc, ep, seed)
    var_map = E.bookkeeping_map(net, meta, Z, t)
    torch.save(dict(seed=seed, fit_sec=sec, n_slots=net.n_slots, mov_si=net.mov_si, state_dict=net.state_dict(), meta=meta, var_map=var_map), OUT / f"wnet_{F9.FIT}_{seed}.pt")
    print(f"saved runs/179/wnet_{F9.FIT}_{seed}.pt in {sec}s | kinds {meta['slot_kind']} cause_of {meta['cause_of']} var_map {var_map} cuts {meta['slot_cuts']} | {E7.peak()}", flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    run_gate() if c == "gate" else run_fit(int(sys.argv[2])) if c == "fit" else E7.run_eval(sys.argv[2], sys.argv[3:])
