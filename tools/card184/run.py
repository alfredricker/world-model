"""Card 184: the four task families, one arm at a time.

  OMP_NUM_THREADS=1 bash tools/card181/run.sh 580 python tools/card184/run.py --arm full --seed 0 [--episodes 50] [--families 1,2,3,4]
      -> runs/184/<arm>_s<seed>.json

Arms: full | memoryless (only the current view) | nodrift (every remembered token believed) | backonly (no forward
check: neither resources nor spoilers) | oracle (true classes and counts as tokens, statements learned on them).
Episodes use the same Crafter seeds in every arm.
"""
import json
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card181"))
import common as K                                      # noqa: E402
import agent as A                                       # noqa: E402

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
ARM, SEED, NEP = arg("--arm", "full"), int(arg("--seed", 0)), int(arg("--episodes", 50))
FAMS = [int(x) for x in arg("--families", "1,2,3,4").split(",")]
WORKERS, TAG, REVISE = int(arg("--workers", 8)), arg("--tag", ""), arg("--revise", "block")
DAMAGE = "--damage" in sys.argv     # card 184.1's gate: the oracle's stone-pickaxe statement loses its body conditions
OUT = K.ROOT / "runs" / "184"
MV = lambda s: A.RIGHT if s > 0 else A.LEFT


def clear(env, hw, hh):
    """A grass field around the player with nothing alive in the world and nothing spawning."""
    w, p = env._world, env._player
    env._balance_object = lambda *a, **k: None
    for o in list(w.objects):
        if o is not p:
            w.remove(o)
    cx, cy = int(np.clip(p.pos[0], hw + 6, 57 - hw)), int(np.clip(p.pos[1], hh + 6, 57 - hh))
    for x in range(cx - hw, cx + hw + 1):
        for y in range(cy - hh, cy + hh + 1):
            w[x, y] = "grass"
    if (cx, cy) != tuple(int(v) for v in p.pos):
        w.move(p, np.array([cx, cy]))
    return cx, cy


def episode(job):
    import crafter
    from crafter import constants as C, objects
    fam, ep = job
    R = RES
    ITEMS = list(C.items)
    env = crafter.Env(seed=184000 + 1000 * fam + ep, length=10000)
    obs = env.reset()
    rng = np.random.default_rng(184000 + 1000 * fam + ep)
    p, w = env._player, env._world
    side = 1 if rng.random() < 0.5 else -1
    prelude, item, extra = [], "wood_pickaxe", {}
    if fam == 1:                                        # a table seen earlier, now out of view; one wood: a new table cannot be afforded
        cx, cy = clear(env, 12, 4)
        w[cx + side * 8, cy] = "table"
        p.inventory["wood"] = 1
        first = 1 if rng.random() < 0.5 else -1
        prelude = [MV(first)] * 5 + [MV(-first)] * 10 + [MV(first)] * 5
        budget = 14
    elif fam == 2:                                      # an ordinary world from its start
        item = "wood_pickaxe" if ep % 2 == 0 else "stone_pickaxe"
        budget = 150 if ep % 2 == 0 else 350
    elif fam == 3:                                      # two wood: enough for a table or a pickaxe, not both; the only tree is far
        d = int(rng.integers(10, 14))
        cx, cy = clear(env, 16, 4)
        w[cx + side * d, cy] = "tree"
        p.inventory["wood"] = 2
        prelude = [MV(side)] * (d - 3) + [MV(-side)] * (d - 3)
        budget, extra = d + 6, dict(d=d)
    else:                                               # two trees: the near one is reached only under a skeleton's line of fire
        cx, cy = clear(env, 12, 5)
        T = (cx + side * 5, cy)
        w[T] = "tree"
        for q in ((T[0], cy - 1), (T[0] + side, cy), (T[0], cy + 1)):
            w[q] = "stone"
        sk = (cx + side * 4, cy + 3)
        w[sk] = "path"
        w.add(objects.Skeleton(w, np.array(sk), p))
        w[cx - side * 7, cy] = "tree"
        prelude = [MV(side)] * 2 + [MV(-side)] * 2 + [MV(-side)] * 4 + [MV(side)] * 4
        item, budget = "wood", 16
    if prelude:
        obs = env.render()
    mem = A.Mem(R["d"], R["tau"], R["boil"], R["head"])
    ag = A.Agent(env, R["percept"], mem, R["stm"], "full" if ARM == "oracle" else ARM, None, rng, REVISE, R["support"])
    for a in prelude:
        ag.watch(obs)
        obs, _, done, _ = env.step(a)
    _, Zb, _ = R["percept"](env, obs)
    slot = ITEMS.index(item)
    protos = R["stm"]["protos"][slot]
    ag.goal = (slot, protos[np.linalg.norm(protos - Zb[slot], axis=1) >= 0.02])
    have0, h0, pos0 = p.inventory[item], p.health, np.array(p.pos)
    ok, hurt, first_dir, steps = False, False, None, 0
    for steps in range(1, budget + 1):
        a = ag.act(obs)
        if first_dir is None and a in (A.LEFT, A.RIGHT):
            first_dir = 1 if a == A.RIGHT else -1
        obs, _, done, _ = env.step(a)
        hurt |= p.health < h0
        if p.inventory[item] > have0:
            ok = True
            break
        if done:
            break
    if fam == 4:
        extra.update(got_wood=bool(ok), went_near_side=bool(np.sign(p.pos[0] - pos0[0]) == side))
        ok = ok and not hurt
    return dict(fam=fam, ep=ep, item=item, success=bool(ok), steps=steps, hurt=bool(hurt), first_dir_right=(first_dir == side) if first_dir is not None else None,
                plan_ms_mean=float(np.mean(ag.plan_ms)) if ag.plan_ms else 0.0, plan_ms_max=float(np.max(ag.plan_ms)) if ag.plan_ms else 0.0,
                kinds={k: ag.kinds.count(k) for k in set(ag.kinds)}, revisions=ag.revisions, **extra)


def resources():
    from crafter import constants as C
    oracle = ARM == "oracle"
    stm = torch.load(K.ROOT / "runs" / "183" / (f"statements_truth_s0.pt" if oracle else f"statements_z_s{SEED}.pt"), weights_only=False)
    sp = K.ROOT / "runs" / "184" / (f"support_truth{'_damaged' if DAMAGE else ''}_s0.pt" if oracle else f"support_z_s{SEED}.pt")
    support = torch.load(sp, weights_only=False) if REVISE != "block" else None
    if DAMAGE:
        for S in stm["statements"]:
            if S["name"] == "make_stone_pickaxe":
                S["conds"] = [c for c in S["conds"] if c["kind"] != "body"]
    head, tau, boil = A.load_head(K.ROOT / "runs" / "182" / f"head_b_s{SEED}.pt")
    return dict(support=support, percept=A.Percept(SEED, oracle, list(C.items)), stm=stm, head=None if oracle else head, tau=0.6 if oracle else tau, boil=boil,
                d=20 if oracle else 64)


if __name__ == "__main__":
    t0 = time.time()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    RES = resources()
    jobs = [(f, e) for f in FAMS for e in range(NEP)]
    with get_context("fork").Pool(WORKERS) as pool:
        rows = pool.map(episode, jobs, chunksize=1)
    res = dict(arm=ARM, seed=SEED, episodes=NEP, revise=REVISE, damaged=DAMAGE, families={}, rows=rows)
    from crafter import constants as C
    need = {f"make_{k}": set(v["uses"]) for k, v in C.make.items()} | {f"place_{k}": set(v["uses"]) for k, v in C.place.items()} | \
           {f"collect_{it}": set(v["require"]) for v in C.collect.values() for it in v["receive"]}
    rv = [(nm, list(C.items)[k] if k < 16 else str(k)) for x in rows for nm, k in x["revisions"]]
    res["revisions"] = dict(n=len(rv), true_requirement=sum(it in need.get(nm, ()) for nm, it in rv), episodes_with=sum(bool(x["revisions"]) for x in rows),
                            by={f"{nm}: {it}": rv.count((nm, it)) for nm, it in sorted(set(rv), key=str)})
    print("conditions added live:", res["revisions"], flush=True)
    for f in FAMS:
        r = [x for x in rows if x["fam"] == f]
        fam = dict(n=len(r), success=float(np.mean([x["success"] for x in r])), steps=float(np.mean([x["steps"] for x in r])))
        if f == 1:
            d = [x["first_dir_right"] for x in r if x["first_dir_right"] is not None]
            fam["first_move_toward_table"] = float(np.mean(d)) if d else None
        if f == 2:
            for it in ("wood_pickaxe", "stone_pickaxe"):
                fam[it] = float(np.mean([x["success"] for x in r if x["item"] == it]))
            ok_st = [x["steps"] for x in r if x["item"] == "stone_pickaxe" and x["success"]]
            fam["stone_steps_when_made"] = float(np.mean(ok_st)) if ok_st else None
        if f == 4:
            fam.update(got_wood=float(np.mean([x["got_wood"] for x in r])), hurt=float(np.mean([x["hurt"] for x in r])),
                       went_near_side=float(np.mean([x["went_near_side"] for x in r])))
        res["families"][str(f)] = fam
        print(f"family {f}:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fam.items()}, flush=True)
    ms = [x["plan_ms_mean"] for x in rows]
    res["plan_ms"] = dict(mean=float(np.mean(ms)), worst=float(np.max([x["plan_ms_max"] for x in rows])))
    res["seconds"] = time.time() - t0
    res["peak_ram_gb"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1e6
    print(f"planning {res['plan_ms']['mean']:.2f} ms a decision (worst {res['plan_ms']['worst']:.1f}); {res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB (parent + largest child)")
    json.dump(res, open(OUT / f"{ARM}{'' if REVISE == 'block' else '_' + REVISE}{'_damaged' if DAMAGE else ''}{TAG}_s{SEED}.json", "w"), indent=1)
