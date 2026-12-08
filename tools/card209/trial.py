"""Card 209, live trials in unmodified Crafter: card 202.1's trials (its evaluator, targets, budgets and scoring), with
the action chosen by the closeness of each action's imagined next state.

  --who  close   the action whose imagined next state is closest to "this token beside me" (ties at random); with
                 --tau > 0, drawn in proportion to closeness ** (1 / tau)
         c1 | random | script   card 202.1's baselines and bound, unchanged
  --mode any | oov | pair       card 202.1's (criteria 1, 3, 2); --clear: the bank is emptied at every step
  --kinds tree,water            the kinds the evaluator picks targets from (default card 202.1's four)
  --moves                       a diagnosis: the choice is among the four moves only (tag the output with --tag _moves)
  --oracle                      card 209.3, a diagnosis and upper bound: each action's next state is the real one, from a copy of
                                the simulator stepped with that action and read as the bank would hold it (tag the output with --tag _oracle)
Each trial also counts the moves the model said would shift the agent and that did not (the watched item of card 209).

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 600 python tools/card209/trial.py --seed 0 --ckpt cl_td_before_s0
      [--who close] [--mode any] [--tau 0] [--clear] [--val] [--worlds 50] [--passes 3]   -> runs/209/trial_<...>.json
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import copy

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.argv += [] if "--tau" in sys.argv else ["--tau", "0"]
sys.path.insert(0, str(HERE.parent / "card202_1"))
import trial as T1  # noqa: E402  (card 202.1's evaluator; it loads card 202.1's own `close`)
_spec = importlib.util.spec_from_file_location("close209", HERE / "close.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
from trial import CLEAR, D4, LV, MODE, NW, PASSES, R, TAU, TMAX, VAL, WHO  # noqa: E402

S, PL, P, NA, OFF, dev, arg = C.S, C.PL, C.P, C.NA, C.OFF, C.dev, C.arg
CK = arg("--ckpt", f"cl_td_before_s{C.SEED}")
MOVES = "--moves" in sys.argv
ORACLE = "--oracle" in sys.argv
THROUGH = "--through" in sys.argv                               # card 211: pair mode, the trial goes on past the other kind
SINCE, BX = "--since" in sys.argv, int(C.arg("--bx", 3))        # card 210.3: forget what was seen before the trial; the step budget is BX x the shortest path + 10
ORC = dict(checked=0, code_same=0.0, known_same=0.0, body_same=0.0)   # the oracle's state for the action taken against the bank's state a step later
NEAR = (C.DX.abs() <= 1) & (C.DY.abs() <= 1)                      # the agent's cell and the eight around it
if "--kinds" in sys.argv:                                         # the evaluator's kinds (card 209: tree,water cannot be placed by the agent)
    T1.KINDS4 = tuple(arg("--kinds", "").split(","))


@torch.no_grad()
def real_next(Wd, tri, St):
    """Card 209.3: for each world and each of the 17 actions, the state a copy of the simulator is in after that action, in
    the form `imagine` gives: the encoder's token of the real next frame at the 62 view positions, the bank's code
    elsewhere, the real body tokens, facing and shift. The copy carries the simulator's random state, so it also knows the
    world's own next changes: an upper bound for any one-step model. -> a list of 17 states."""
    n = len(tri)
    obs, sh, face = np.zeros((n, NA, 64, 64, 3), np.uint8), np.zeros((n, NA, 2), np.int64), np.zeros((n, NA, 2), np.float32)
    for k, i in enumerate(tri):
        e = Wd.envs[i]
        p0 = np.array(e._player.pos)
        for a in range(NA):
            c = copy.deepcopy(e)
            LV.steady(c)                                          # the patched spawner must point at the copy's own world
            obs[k, a] = c.step(a)[0]
            sh[k, a], face[k, a] = np.array(c._player.pos) - p0, c._player.facing
    w, h = LV.K.tiles(obs.reshape(n * NA, 64, 64, 3))
    tok = np.concatenate([w[:, LV.P.M62].reshape(n * NA, 62, 147), h.reshape(n * NA, 18, 147)], 1)
    z = torch.nn.functional.normalize(Wd.enc(torch.as_tensor(tok, device=dev).float() / 255), dim=-1).view(n, NA, 80, 64)
    mu, sd = Wd.stats
    zb = torch.where(sd[0] > 1e-4, (z[:, :, 62:] - mu[0]) / sd[0].clamp(min=1e-4), torch.zeros_like(z[:, :, 62:])).half().float()
    cur = (St["z0"] @ C.CW.T).argmax(-1)
    sh, face = torch.as_tensor(sh, device=dev), torch.as_tensor(face, device=dev)
    out = []
    for a in range(NA):
        x, y = C.DX[None] + sh[:, a, :1], C.DY[None] + sh[:, a, 1:]
        ok = (x.abs() <= C.W) & (y.abs() <= C.W)
        src = (x.clamp(-C.W, C.W) + C.W) * C.SIDE + y.clamp(-C.W, C.W) + C.W
        code = cur.gather(1, src)
        code[:, C.VCELL] = (z[:, a, :62].half().float() @ C.CW.T).argmax(-1)
        body = C.CB[torch.cdist(zb[:, a].reshape(-1, 64), C.CB).argmin(-1)].view(n, 18, 64)
        out.append(dict(code=code, known=(St["m0"].gather(1, src) & ok) | C.VIEW[None], body=body, face=face[:, a], shift=sh[:, a]))
    return out


@torch.no_grad()
def choose(net, M, D, idx, z, g, Wd=None, tri=None):
    """-> the action for each world, and the shift the model imagines for it."""
    S.VIEW_ONLY = CLEAR
    if SINCE:                                                     # card 210.3: what was seen before the trial began is forgotten; the map builds from the trial's first step
        S.SINCE = torch.as_tensor([Wd.since[int(i)] for i in tri], device=dev)
    St = M.encode(D, idx)
    S.VIEW_ONLY, S.SINCE = False, None
    if C.PRIOR == "reader":                                       # card 211: where standing may show the goal's token, read once from the memory as it is
        St["rfield"] = C.reader_field(St, z)
    if ORACLE:
        cur, bodyq = (St["z0"] @ C.CW.T).argmax(-1), C.CB[torch.cdist(St["zbs"].reshape(-1, 64), C.CB).argmin(-1)].view(len(idx), 18, 64)
        for k, i in enumerate(tri):                               # a check of the oracle: what it said the action taken leads to, against the bank now
            if Wd.oracle_last.get(int(i), (None,))[0] == Wd.t - 1:
                _, c0, k0, b0 = Wd.oracle_last[int(i)]
                both = k0 & St["m0"][k]
                ORC["checked"] += 1; ORC["code_same"] += float((c0 == cur[k])[both].float().mean()); ORC["known_same"] += float((k0 == St["m0"][k]).float().mean())
                ORC["body_same"] += float(((b0 - bodyq[k]).abs().amax(-1) < 1e-6).float().mean())
        real = real_next(Wd, tri, St)
    sc, sh, sts = [], [], []
    for a in range(NA):
        st = real[a] if ORACLE else C.imagine(M, St, torch.full_like(idx, a))
        sc.append(torch.sigmoid(C.beside_score(net, st, z))); sh.append(st["shift"]); sts.append(st)
    sc, sh = torch.stack(sc, 1), torch.stack(sh, 1)
    if MOVES:                                                     # a diagnosis, not the card's agent: only the four moves may be chosen
        sc[:, [0] + list(range(5, NA))] = -1
    if TAU <= 0:
        a = (sc + 1e-6 * torch.rand(sc.shape, device=dev, generator=g)).argmax(1)
    else:
        a = torch.multinomial(torch.softmax(torch.log(sc.clamp(min=1e-9)) / TAU, 1), 1, generator=g)[:, 0]
    ar = torch.arange(len(a), device=dev)                         # what the chosen action's imagined state shows that doing nothing does not
    code, known, body = (torch.stack([st[k] for st in sts], 1) for k in ("code", "known", "body"))
    dm = (code[ar, a] != code[:, 0]) & known[ar, a] & known[:, 0]
    diff = torch.stack([dm.any(1), (dm & NEAR[None]).any(1), (body[ar, a] - body[:, 0]).abs().amax((1, 2)) > 1e-6, sc[ar, a] - sc[:, 1:5].amax(1) > 0.02, (sc[ar, a] - sc[:, 0]).abs() < 1e-4], 1)
    if ORACLE:
        for k, i in enumerate(tri):
            Wd.oracle_last[int(i)] = (Wd.t, code[k, a[k]], known[k, a[k]], body[k, a[k]])
    return a, sh[ar, a], diff


def world_snap(env, cell=None):
    """From the simulator, for scoring: asleep, the faced cell, its material, the items held (vitals left out)."""
    p = env._player
    cell = cell or (int(p.pos[0] + p.facing[0]), int(p.pos[1] + p.facing[1]))
    ok = 0 <= cell[0] < 64 and 0 <= cell[1] < 64
    mat = int(env._world._mat_map[cell]) if ok else -1
    return bool(p.sleeping), cell, mat, tuple(v for k, v in sorted(p.inventory.items()) if k not in ("health", "food", "drink", "energy"))


def run_pass(net, M, ck, ps, val, rng, c1=None):
    seeds = LV.SEED0 + 500 * val + np.arange(NW)
    Wd = LV.Worlds(seeds, TMAX, enc_seed=ck["seed"], stats=(c1[1] if c1 else ck)["stats"])
    D = Wd.D
    D["pact"] = torch.full((D["n"],), NA, dtype=torch.long, device=dev)
    Wd.oracle_last = {}
    Wd.since = {}
    R.EPS = 0.0
    ex = [R.Explorer(e, np.random.default_rng(int(sd) * 10 + ps)) for e, sd in zip(Wd.envs, seeds)]
    T0 = rng.integers(20, 141, NW)
    phase = np.zeros(NW, int)
    seen = [np.full((64, 64), -1, np.int16) for _ in range(NW)]
    tr = [None] * NW
    prev = torch.full((NW,), NA, dtype=torch.long, device=dev)
    zg = torch.zeros(NW, 64, device=dev)
    c1cell = torch.as_tensor(T1.C.NB4[rng.integers(0, 4, NW)], device=dev)
    g = torch.Generator(device=dev).manual_seed(ps)
    rng_act = np.random.default_rng(7 + ps)
    out, secs, nact = [], 0.0, 0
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
                c = T1.pick(Wd, i, ex[i], seen, rng)
                if c is not None:
                    Wd.since[int(i)] = int(i) * Wd.tmax + Wd.t
                    c.update(world=int(i), t0=t, budget=min(BX * c["L"] + 10, TMAX - t - 1), budget3=3 * c["L"] + 10, moves=0, unseen_blocks=0, acts=[0] * NA, nonmove=[0] * 5, asleep=0, acts_awake=[0] * NA, nonmove_awake=[0, 0], fell_asleep=0, nm_by_act=[[0] * 6 for _ in range(NA)])
                    tr[i], phase[i] = c, 1
                    zg[i] = D["zw"][c["zi"]].float()
        acts, said = {}, {}
        tri = np.array([i for i in lv if phase[i] == 1], int)
        if len(tri) and WHO in ("close", "c1"):
            idx = torch.as_tensor(Wd.index(tri), device=dev); it = torch.as_tensor(tri, device=dev)
            D["pact"][idx] = prev[it]
            if WHO == "close":
                torch.cuda.synchronize(); ta = time.time()
                a, sh, diff = choose(net, M, D, idx, zg[it], g, Wd, tri)
                torch.cuda.synchronize(); secs += time.time() - ta; nact += 1
                for i, v, d in zip(tri, a.cpu().numpy(), diff.cpu().numpy()):
                    if not 1 <= v <= 4:                           # a non-move was chosen: [count, its imagined map differs, differs beside the agent, body differs, closer by 0.02 than any move]
                        tr[i]["nonmove"] = [x + y for x, y in zip(tr[i]["nonmove"], [1] + [int(q) for q in d[:4]])]
                        if not Wd.envs[i]._player.sleeping:       # awake (scoring only), by action: [count, map differs, beside, body differs, closer than any move, scored as doing nothing]
                            tr[i]["nm_by_act"][int(v)] = [x + y for x, y in zip(tr[i]["nm_by_act"][int(v)], [1] + [int(q) for q in d])]
                said = {int(i): bool(v) for i, v in zip(tri, (sh != 0).any(1).cpu().numpy())}
            else:
                ka = torch.zeros(len(tri), dtype=torch.long, device=dev) if CLEAR else None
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
        before = {int(i): tuple(int(v) for v in Wd.envs[i]._player.pos) for i in tri}
        snap = {int(i): world_snap(Wd.envs[i]) for i in tri}      # scoring only: was the agent asleep, did its action change anything
        Wd.step(acts)
        for i in tri:
            c = tr[i]
            c["acts"][acts[int(i)]] += 1
            asleep, cell, mat, inv = snap[int(i)]
            if asleep:
                c["asleep"] += 1
            else:
                c["acts_awake"][acts[int(i)]] += 1
                p = Wd.envs[i]._player
                if not 1 <= acts[int(i)] <= 4:
                    same = (not p.sleeping) and world_snap(Wd.envs[i], cell)[2:] == (mat, inv)
                    c["nonmove_awake"][0] += 1; c["nonmove_awake"][1] += int(same)
                    c["fell_asleep"] += int(p.sleeping)
            if 1 <= acts[int(i)] <= 4:
                c["moves"] += 1
                if said.get(int(i), False) and tuple(int(v) for v in Wd.envs[i]._player.pos) == before[int(i)]:
                    c["unseen_blocks"] += 1
            used = Wd.t - c["t0"]
            end = None
            if not Wd.alive[i]:
                end = "died"
            elif T1.beside(Wd.envs[i], c["kind"]):
                end = "reached"
            elif "other" in c and T1.beside(Wd.envs[i], c["other"]):
                if THROUGH:                       # card 211: standing beside the other kind does not end the trial; it is counted
                    c["beside_other"] = c.get("beside_other", 0) + 1
                    if used >= c["budget"]:
                        end = "timeout"
                else:
                    end = "other"
            elif used >= c["budget"]:
                end = "timeout"
            if end:
                c.update(end=end, steps=int(used), ps=ps, last_act=int(acts[int(i)]))
                c.pop("zi")
                out.append(c)
                phase[i] = 2; Wd.alive[i] = False
    return out, int((np.array([x is None for x in tr])).sum()), secs, nact


def blocks(T):
    """The watched item: moves the model said would shift the agent and that did not, over all trials and in those that timed out."""
    def part(rows):
        mv = sum(r["moves"] for r in rows)
        return dict(trials=len(rows), moves=mv, unseen_blocks=sum(r["unseen_blocks"] for r in rows), share=(sum(r["unseen_blocks"] for r in rows) / mv) if mv else None,
                    trials_with_3_or_more=int(sum(r["unseen_blocks"] >= 3 for r in rows)))
    return dict(all=part(T), reached=part([r for r in T if r["end"] == "reached"]), timeout=part([r for r in T if r["end"] == "timeout"]))


if __name__ == "__main__":
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.3)))
    M, mck = C.load_model()
    net, ck = C.load_close(CK, P.ROOT / "runs" / arg("--cdir", C.OUT.name))      # --cdir: the run folder the closeness fit is in, when it is not --out
    c1 = None
    if WHO == "c1":
        ck1 = torch.load(P.ROOT / "runs" / "202" / "pol_full_c1_s0.pt")
        PL.READ, PL.NEARON, PL.BANK = ck1["read"], ck1.get("near", False), ck1["bank"]
        n1 = PL.Net().to(dev); n1.load_state_dict(ck1["net"])
        c1 = (n1.eval(), ck1)
    rng = np.random.default_rng(1000 + (500 if VAL else 0))
    T, none, secs, nact = [], 0, 0.0, 0
    for ps in range(PASSES):
        a, b, c, d = run_pass(net, M, ck, ps, VAL, rng, c1)
        T += a; none += b; secs += c; nact += d
    res = dict(ckpt=CK, read=C.READ, model=C.MODEL, who=WHO, mode=MODE, tau=TAU, clear=CLEAR, since=SINCE, bx=BX, prior=C.PRIOR, val=VAL, worlds=NW, passes=PASSES, no_target=none, **T1.summarise(T),
               reached_by_placing=int(sum(r["end"] == "reached" and 7 <= r["last_act"] <= 10 for r in T)), kinds=list(T1.KINDS4),
               blocks=blocks(T) if WHO == "close" else None, oracle=({k: (v / max(ORC["checked"], 1) if k != "checked" else v) for k, v in ORC.items()} if ORACLE else None), ms_per_acting_batch=(1000 * secs / nact) if nact else None, seconds=time.time() - t0, rows=T)
    nm = f"trial_{CK}_{WHO}_{MODE}{'_clear' if CLEAR else ''}{'_since' if SINCE else ''}{'_through' if THROUGH else ''}{f'_bx{BX}' if BX != 3 else ''}_tau{TAU:g}{'_val' if VAL else ''}{'_' + '-'.join(T1.KINDS4) if '--kinds' in sys.argv else ''}{arg('--tag', '')}"
    json.dump(res, open(C.OUT / f"{nm}.json", "w"), indent=1)
    print(nm, json.dumps({k: v for k, v in res.items() if k != "rows"}))
