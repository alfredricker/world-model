"""Card 202.1, live trials in unmodified Crafter: is a seen token reached, and does the goal decide?

A trial: the recording script (no random actions) plays a world for 20 to 140 steps. The evaluator then picks a target
from the agent's own bank: a tree, stone, water or table token it has seen, 4 to 12 cells away, with none of that kind
nearer than 4 cells, and gives that token as the goal ("this token beside me": the token at the four cells next to the
agent). The policy under test acts until a token of that kind is beside the agent (success), or three times the
shortest path on the true map plus 10 steps have passed, or the agent dies. The simulator is read only to pick targets
and to score.

  --mode any    any such target                      (criterion 1)
  --mode oov    the kind is nowhere in the current view (criterion 3; with --clear the bank is emptied at every step)
  --mode pair   two kinds qualify, one is named; which is beside the agent first? (criterion 2)
  --who  close  softmax(-closeness / tau) over the actions the support head gives 2% or more
         random uniform over the four moves          c1: card 202's cloned policy given the same goal
         script the recording script walking there (upper bound: it reads the true map)

  bash tools/card181/run.sh 400 python tools/card202_1/trial.py --ckpt cl_B_conv_g_s0 [--who close] [--mode any]
      [--tau 0.1] [--clear] [--val] [--worlds 50] [--passes 3]      -> runs/202.1/trial_<...>.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.argv += ["--arm", "A"] if "--arm" not in sys.argv else []
sys.path.insert(0, str(Path(__file__).resolve().parent))
import close as C  # noqa: E402
from close import KINDS4, NA, OFF, P, PL, W, arg, dev  # noqa: E402

sys.path.insert(0, str(P.ROOT / "tools" / "card202"))
sys.path.insert(0, str(P.ROOT / "tools" / "card181"))
import live as LV  # noqa: E402
import record as R  # noqa: E402

CK, WHO, MODE = arg("--ckpt", "cl_B_conv_g_s0"), arg("--who", "close"), arg("--mode", "any")
TAU, CLEAR, VAL = float(arg("--tau", 0.1)), "--clear" in sys.argv, "--val" in sys.argv
NW, PASSES, TMAX = int(arg("--worlds", 50)), int(arg("--passes", 3)), 215
D4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def pick(Wd, i, ex, seen, rng):
    """The evaluator's choice of target for world i now, or None. -> dict(kind, z index, L, d, in_view[, other])."""
    e = Wd.envs[i]; p = e._player
    px, py = int(p.pos[0]), int(p.pos[1])
    mat = e._world._mat_map
    ids = e._world._mat_ids
    win = Wd.last0[i, px + 8:px + 8 + 2 * W + 1, py + 8:py + 8 + 2 * W + 1]
    cand = []
    now = i * Wd.tmax + Wd.t
    for kind in KINDS4:
        k = ids[kind]
        best = None
        for a, b in np.argwhere(win >= 0):
            x, y = px + a - W, py + b - W
            if 0 <= x < 64 and 0 <= y < 64 and seen[i][x, y] == k and mat[x, y] == k:
                d = abs(a - W) + abs(b - W)
                if best is None or d < best[0]:
                    best = (d, int(win[a, b]))
        if best is None or not 4 <= best[0] <= 12:
            continue
        near = False                                              # a token of the kind nearer than 4 cells, seen or not
        for dx in range(-3, 4):
            for dy in range(-3 + abs(dx), 4 - abs(dx)):
                x, y = px + dx, py + dy
                if 0 <= x < 64 and 0 <= y < 64 and mat[x, y] == k:
                    near = True
        if near:
            continue
        r = ex.path(ex.beside(kind))
        if r is None or not 3 <= r[2] <= 20:
            continue
        inview = any(0 <= px + dx < 64 and 0 <= py + dy < 64 and mat[px + dx, py + dy] == k for dx, dy in OFF)
        if MODE == "oov" and inview:
            continue
        cand.append(dict(kind=kind, zi=best[1], L=int(r[2]), d=int(best[0]), in_view=bool(best[1] // 62 == now), kind_in_view=bool(inview)))
    if not cand or (MODE == "pair" and len(cand) < 2):
        return None
    order = rng.permutation(len(cand))
    tr = cand[order[0]]
    if MODE == "pair":
        tr["other"] = cand[order[1]]["kind"]
    return tr


def beside(e, kind):
    p = e._player
    k = e._world._mat_ids[kind]
    for dx, dy in D4:
        x, y = int(p.pos[0]) + dx, int(p.pos[1]) + dy
        if 0 <= x < 64 and 0 <= y < 64 and e._world._mat_map[x, y] == k:
            return True
    return False


@torch.no_grad()
def run_pass(net, ck, ps, val, rng, c1=None):
    seeds = LV.SEED0 + 500 * val + np.arange(NW)
    Wd = LV.Worlds(seeds, TMAX, enc_seed=ck["seed"], stats=(c1[1] if c1 else ck)["stats"])
    D = Wd.D
    R.EPS = 0.0
    ex = [R.Explorer(e, np.random.default_rng(int(sd) * 10 + ps)) for e, sd in zip(Wd.envs, seeds)]
    T0 = rng.integers(20, 141, NW)
    phase = np.zeros(NW, int)
    seen = [np.full((64, 64), -1, np.int16) for _ in range(NW)]
    tr = [None] * NW
    prev = torch.full((NW,), NA, dtype=torch.long, device=dev)
    zg = torch.zeros(NW, 64, device=dev)
    c1cell = torch.as_tensor(C.NB4[rng.integers(0, 4, NW)], device=dev)
    g = torch.Generator(device=dev).manual_seed(ps)
    rng_act = np.random.default_rng(7 + ps)                       # apart from the evaluator's draws: the same trials for every policy
    out = []
    for t in range(TMAX):
        Wd.observe()
        lv = np.flatnonzero(Wd.alive)
        if len(lv) == 0:
            break
        for i in lv:
            e = Wd.envs[i]; p = e._player
            x, y = int(p.pos[0]) + OFF[:, 0], int(p.pos[1]) + OFF[:, 1]
            ok = (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
            seen[i][x[ok], y[ok]] = e._world._mat_map[x[ok], y[ok]]
            if phase[i] == 0 and t >= T0[i]:
                if t > 140:
                    phase[i] = 2; Wd.alive[i] = False
                    continue
                c = pick(Wd, i, ex[i], seen, rng)
                if c is not None:
                    c.update(world=int(i), t0=t, budget=3 * c["L"] + 10)
                    tr[i], phase[i] = c, 1
                    zg[i] = D["zw"][c["zi"]].float()
        acts = {}
        tri = np.array([i for i in lv if phase[i] == 1], int)
        if len(tri) and WHO in ("close", "c1"):
            idx = torch.as_tensor(Wd.index(tri), device=dev); it = torch.as_tensor(tri, device=dev)
            ka = torch.zeros(len(tri), dtype=torch.long, device=dev) if CLEAR else None
            if WHO == "close":
                h = net.state(D, idx, prev[it], ka)
                dcl = net.closeness(h, net.goal_set(zg[it]))
                p0 = torch.softmax(net.policy(h, net.gnull[None].expand(len(tri), -1)), 1)
                ok = (p0 >= 0.02) | (p0 == p0.amax(1, keepdim=True))
                lg = (-dcl).masked_fill(~ok, -1e9)
                a = lg.argmax(1) if TAU <= 0 else torch.multinomial(torch.softmax(lg / TAU, 1), 1, generator=g)[:, 0]
            else:
                h = c1[0].state(D, idx, prev[it], ka)
                a = c1[0].policy(h, c1[0].psi_world(zg[it], c1cell[it])).argmax(1)
            acts.update({int(i): int(v) for i, v in zip(tri, a.cpu().numpy())})
        for i in lv:
            if phase[i] == 0:
                acts[int(i)] = int(ex[i].act()[0])
            elif phase[i] == 1 and WHO == "random":
                acts[int(i)] = int(rng_act.integers(1, 5))
            elif phase[i] == 1 and WHO == "script":
                a = ex[i].at(ex[i].beside(tr[i]["kind"]), R.NOOP)
                acts[int(i)] = int(R.NOOP if a is None else a)
        for i, a in acts.items():
            prev[i] = a
        Wd.step(acts)
        for i in tri:
            c = tr[i]
            used = Wd.t - c["t0"]
            end = None
            if not Wd.alive[i]:
                end = "died"
            elif beside(Wd.envs[i], c["kind"]):
                end = "reached"
            elif "other" in c and beside(Wd.envs[i], c["other"]):
                end = "other"
            elif used >= c["budget"]:
                end = "timeout"
            if end:
                c.update(end=end, steps=int(used), ps=ps)
                c.pop("zi")
                out.append(c)
                phase[i] = 2; Wd.alive[i] = False
    return out, int((np.array([x is None for x in tr])).sum())


def summarise(T):
    def rate(rows, end="reached"):
        return [round(float(np.mean([r["end"] == end for r in rows])), 3), len(rows)] if rows else [None, 0]
    ok = [r for r in T if r["end"] == "reached"]
    s = dict(trials=len(T), reached=rate(T), died=rate(T, "died"), timeout=rate(T, "timeout"),
             path_ratio_median=float(np.median([r["steps"] / r["L"] for r in ok])) if ok else None,
             target_in_view=rate([r for r in T if r["in_view"]]), kind_out_of_view=rate([r for r in T if not r["kind_in_view"]]),
             by_kind={k: rate([r for r in T if r["kind"] == k]) for k in KINDS4},
             by_path={f"{lo}-{hi}": rate([r for r in T if lo <= r["L"] <= hi]) for lo, hi in ((3, 5), (6, 9), (10, 20))})
    if MODE == "pair":
        s["other_first"] = rate(T, "other")
    p = s["reached"][0] or 0.0
    s["ci95"] = [round(p - 1.96 * (p * (1 - p) / max(len(T), 1)) ** 0.5, 3), round(p + 1.96 * (p * (1 - p) / max(len(T), 1)) ** 0.5, 3)]
    return s


if __name__ == "__main__":
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.3)))
    net, ck = C.load_net(CK)
    c1 = None
    if WHO == "c1":
        ck1 = torch.load(P.ROOT / "runs" / "202" / "pol_full_c1_s0.pt")
        PL.READ, PL.NEARON, PL.BANK = ck1["read"], ck1.get("near", False), ck1["bank"]
        n1 = PL.Net().to(dev); n1.load_state_dict(ck1["net"])
        c1 = (n1.eval(), ck1)
    rng = np.random.default_rng(1000 + (500 if VAL else 0))
    T, none = [], 0
    for ps in range(PASSES):
        a, b = run_pass(net, ck, ps, VAL, rng, c1)
        T += a; none += b
    res = dict(ckpt=CK, who=WHO, mode=MODE, tau=TAU, clear=CLEAR, val=VAL, worlds=NW, passes=PASSES, no_target=none, **summarise(T), seconds=time.time() - t0, rows=T)
    nm = f"trial_{CK}_{WHO}_{MODE}{'_clear' if CLEAR else ''}_tau{TAU:g}{'_val' if VAL else ''}{arg('--tag', '')}"
    json.dump(res, open(C.OUT / f"{nm}.json", "w"), indent=1)
    print(nm, json.dumps({k: v for k, v in res.items() if k != "rows"}))
