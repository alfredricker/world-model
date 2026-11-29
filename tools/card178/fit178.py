"""Card 178: fits.
  fit178.py smoke                    1,400 steps on 64 episodes, switch at 700: does it run, and what does it use
  fit178.py gate kept|hand           fit on 320 training episodes (edges by exclusion on the other 80, or by hand)
                                     -> runs/178/gate_<arm>.pt, gate_<arm>.json (card 171's measures on the 80 held out)
  fit178.py fit <seed> <from>        all 400 episodes, edges taken from runs/178/<from>.pt -> runs/178/wnet_<seed>.pt
"""
import json, os, resource, sys, time
import numpy as np
import torch
import model178 as M8
import effects171 as E1

M = M8.M
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
OUT = M.ROOT / "runs/178"
peak = lambda: f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB"


def save(net, meta, Z, name, fit_sec, seed):
    import ev as EV168
    import common as C141
    t = C141.truth(E1.LEARN)
    if len(Z) != len(t["ep"]):                                     # the gate's 320 episodes
        _, _, ep_all = None, None, np.concatenate([si * 1000 + np.load(M.ROOT / f"runs/132/ev_{n}.npz")["episode"].astype(np.int64) for si, n in enumerate(E1.LEARN)])
        t = EV168.subset_truth(t, (ep_all % 100) < 80)
    var_map = EV168.bookkeeping_map(net, meta, Z, t)               # bookkeeping for truth-scored reports only
    torch.save(dict(seed=seed, fit_sec=fit_sec, n_slots=net.n_slots, mov_si=net.mov_si, state_dict=net.state_dict(), meta=meta, var_map=var_map), OUT / f"{name}.pt")
    print(f"saved runs/178/{name}.pt in {fit_sec}s kinds={meta['slot_kind']} cause_of={meta['cause_of']} var_map={var_map} edges={meta['card178']['edges']} | {peak()}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1]
    Z, tc, ep = M.load_split(E1.LEARN)
    if cmd == "smoke":
        tr, ho = (ep % 100) < 16, ((ep % 100) >= 80)
        M8.SWITCH = 700
        M8.M1.CHAIN_FROM, M8.M1.CHAIN_FULL = 60, 100
        t0 = time.time()
        net, meta = M8.train_model(Z[tr], tc[tr], ep[tr], seed=0, steps=1400, holdout=(Z[ho], tc[ho], ep[ho]))
        print("smoke ok", round(time.time() - t0, 1), "s", json.dumps(meta["card178"]), peak(), flush=True)
    elif cmd == "gate":
        arm = sys.argv[2]
        tr = (ep % 100) < 80
        hold = (Z[~tr], tc[~tr], ep[~tr])
        Ztr = Z[tr]; del Z
        t0 = time.time()
        net, meta = M8.train_model(Ztr, tc[tr], ep[tr], seed=0, holdout=hold, hand=(arm == "hand"))
        fit_sec = round(time.time() - t0, 1)
        res = dict(arm=arm, fit_sec=fit_sec, slot_kind=meta["slot_kind"], card178=meta["card178"])
        res.update(E1.score(net, meta, Ztr, tc[tr], ep[tr], *hold, use_rng=True))
        json.dump(res, open(OUT / f"gate_{arm}.json", "w"), indent=1, default=float)
        E1.brief(arm, res)
        save(net, meta, Ztr, f"gate_{arm}", fit_sec, 0)
    else:
        seed, src = int(sys.argv[2]), sys.argv[3]
        edges = torch.load(OUT / f"{src}.pt", map_location="cpu", weights_only=False)["meta"]["card178"]["edges"]
        t0 = time.time()
        net, meta = M8.train_model(Z, tc, ep, seed=seed, edges=edges)
        meta["card178"]["edges_from"] = src
        save(net, meta, Z, f"wnet_{seed}", round(time.time() - t0, 1), seed)


if __name__ == "__main__":
    main()
