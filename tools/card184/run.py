"""Card 184: the four task families, one arm at a time.

  OMP_NUM_THREADS=1 bash tools/card181/run.sh 580 python tools/card184/run.py --arm full --seed 0 [--episodes 50] [--families 1,2,3,4]
      -> runs/184/<arm>_s<seed>.json

Arms: full | memoryless (only the current view) | nodrift (every remembered token believed) | backonly (no forward
check: neither resources nor spoilers) | oracle (true classes and counts as tokens, statements learned on them).
Episodes use the same Crafter seeds in every arm.

Card 185 adds families 5 (a zombie's yard seen 6-14 steps ago; three wood without being hurt) and 6 (the same, half the
episodes with the zombie seen 150-200 steps ago and gone since), and the flags
  --region learned|nodrift|truth   sightings of moving tokens with the region head's belief | believed for ever | true zombies
  --theta 0.3                      a place with danger at or above this is a last resort
  --val                            validation episodes (other Crafter seeds), for choosing theta
  --out 185                        runs/<out>/

Card 186 adds --revise world (suspects among body slots and world regions, kept across episodes once a retry works),
  --damage-world     R1: the two pickaxe statements lose their world conditions
  --rule sword       R3: the world changes, a stone pickaxe now also needs a stone sword
  --bank FILE        start from conditions confirmed earlier (saved by family 9's first sequence as bank<tag>_s<seed>.pt)
and families 8 (R2) and 9 (R3): chains of 5 fresh worlds, goal a stone pickaxe, the bank carried along the chain.

Card 187 adds the hazard field with
  --s1 log|on        log the hazard at the agent's cell | interrupt the plan and retreat when it reaches --ti, until it is at most --tr
  --ti 0.5 --tr 0.1 --lam 4    thresholds, and the steps a unit of hazard is worth on a path
  --haz-truth        the upper bound: every zombie's true position is added to the field
and families 10 (5a: an ordinary world, a zombie 5-7 cells away in view, goal a wood pickaxe unhurt) and 11 (5b: one tree
behind a zombie's yard that the short path crosses; the way round is 6 steps longer; one wood unhurt).

--cr3 sets cr3's flags: --revise world --region learned --s1 on --ti 0.5 --tr 0.15 --lam 10.
--cr4 adds to them card 188's and card 189's: --qb on --tb 0.05 --ts 0.17 --clear approach --pain --kc 30
  (--qb off, --clear off, --no-pain switch one off).
--cr5 adds to them card 191's: --stm 191 (with --arm oracle: --sleep-truth).

Card 189 adds --clear approach|wait (System 1 fires the learned statement that removes a flagged token in front),
  --kc 30            retreat steps, of the last 2 kc, after which it clears; --pain: also once hurt
  --clear-truth      the upper bound: the strike target is the nearest true zombie
and families 12 (5a's worlds, the added zombie never removed), 13 (the same start, a stone pickaxe in 350 steps, full day
and the body held, no zombie removed or added).

Card 188 adds --qb on|truth (body slots whose token comes before unexplained pain are restored first; truth = the upper
bound on true counts), --tb 0.05 --ts 0.17 (risk within 30 steps that starts it, within 150 steps that ends it),
and families 18 (400 steps by day, energy held), 15 (120 steps, food or drink starts at 2), 16 (energy starts at 2),
17 (400 steps, nothing held).

Card 190 adds family 19 (400 steps, night falls, energy held) and, with --cr4, --arm oracle as the upper bound (true classes,
true zombie positions, true vital counts). Card 191 adds --stm 191 (append the learned statements with a delayed effect),
--sleep-truth (the upper bound's sleep statement) and families 20 (600 steps by day, nothing else held), 21 (energy starts at 2,
300 steps by day). Card 192 adds family 22 (unmodified Crafter until death or 1,000 steps, no goal given: the agent wants the
effect of a statement it has not yet brought about; Crafter's score in the summary); its mode A is family 17.
Card 194 adds --urg 0.02 (body maintenance turns to the slot with the highest 30-step risk; the margin keeps the current one)
Card 195 adds --fc toklag|pix|clock (a forecast of hazard; sets --c193 with the idle trigger off and the new leave rule), --fc-level, --no-fill, --leave2.
Card 193 adds --dpath, --shelter (or --c193 for both), --sx 10 --sr 20 --srb 12 --smulti 2 --spains 2.
and family 23 (6d: food 2 and drink 1, or energy 2 and drink 2, at the start; 300 steps by day; a stone pickaxe).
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
REGION, THETA, VAL = arg("--region", None), arg("--theta", None), "--val" in sys.argv
THETA = float(THETA) if THETA is not None else None
DW, RULE, BANK = "--damage-world" in sys.argv, arg("--rule", None), arg("--bank", None)
CHAIN = 5
S1, TI, TR, LAM, HTRUTH = arg("--s1", None), float(arg("--ti", 0.5)), float(arg("--tr", 0.1)), float(arg("--lam", 0)), "--haz-truth" in sys.argv
if "--cr3" in sys.argv:             # cr3 = cr2 + card 186's revision + card 187's hazard field, retreat and paths, at the adopted settings
    REVISE, REGION, S1 = arg("--revise", "world"), arg("--region", "learned"), arg("--s1", "on")
    TR, LAM = float(arg("--tr", 0.15)), float(arg("--lam", 10))
CLEAR, KC, CTRUTH = arg("--clear", None), int(arg("--kc", 20)), "--clear-truth" in sys.argv       # card 189
QB, TB, TS = arg("--qb", None), float(arg("--tb", 0.1)), float(arg("--ts", 0.2))        # card 188: on | truth
PAIN = "--pain" in sys.argv
if "--cr4" in sys.argv or "--cr5" in sys.argv:             # cr4 = cr3 + card 188's body maintenance + card 189's clearing, at the adopted settings
    REVISE, REGION, S1 = arg("--revise", "world"), arg("--region", "learned"), arg("--s1", "on")
    TR, LAM = float(arg("--tr", 0.15)), float(arg("--lam", 10))
    QB, TB, TS = arg("--qb", "on"), float(arg("--tb", 0.05)), float(arg("--ts", 0.17))
    CLEAR, KC, PAIN = arg("--clear", "approach"), int(arg("--kc", 30)), "--no-pain" not in sys.argv
    QB, CLEAR = (None if QB == "off" else QB), (None if CLEAR == "off" else CLEAR)
    if ARM == "oracle":             # the upper bound: true classes and counts as tokens, true zombie positions, true vital counts
        REGION, HTRUTH, CTRUTH, QB = "truth", True, True, ("truth" if QB else None)
VIT = {1: "food", 2: "drink", 3: "energy"}
CR5 = "--cr5" in sys.argv           # cr5 = cr4 + card 191's statement with a delayed effect (the upper bound: a sleep statement over true counts)
STM, SLEEPT = arg("--stm", "191" if CR5 and ARM != "oracle" else None), "--sleep-truth" in sys.argv or (CR5 and ARM == "oracle")     # card 191: statements with a delayed effect from runs/<STM>/; the upper bound's sleep statement
URG = arg("--urg", None)            # card 194: the margin for turning to a more urgent body slot (the upper bound counts in units of one count)
# card 193: --dpath (a hazard reaches a cell only along walkable cells), --shelter (close a room with the learned statements), or --c193 for both
DPATH, SHELTER = "--dpath" in sys.argv or "--c193" in sys.argv, "--shelter" in sys.argv or "--c193" in sys.argv
SX, SR, SRB, SMULTI, SPAINS = int(arg("--sx", 10)), int(arg("--sr", 20)), int(arg("--srb", 12)), int(arg("--smulti", 2)), int(arg("--spains", 2))
# card 195: --fc toklag|pix|clock (the forecast; with --arm oracle the clock), --fc-level modes|p95, --no-fill, --leave2 (the leave rule alone)
FC, FCL, FILL = arg("--fc", None), arg("--fc-level", "modes"), "--no-fill" not in sys.argv
if FC:
    DPATH = SHELTER = True
    FC = "clock" if ARM == "oracle" else FC
LEAVE2 = "--leave2" in sys.argv or bool(FC)
SREST = "--no-srest" not in sys.argv and not FC
PRE = "--pre" in sys.argv           # card 194: before a statement that takes control away, the other slots it changes are made safe
BODYF = (14, 15, 16, 17, 18, 19, 20, 21, 22, 23)      # families where the body runs and the agent rests after the goal
TRACE = "--trace" in sys.argv
U196, NOWORLD = "--u196" in sys.argv, "--no-world-events" in sys.argv     # card 196: one planner ranked by belief; no "asleep" flag
if U196:
    REVISE, REGION, S1, QB, CLEAR, STM = "world", "learned", "u196", None, None, "196"
U197 = "--u197" in sys.argv         # card 197: one event table, System 2 over condition-change events with no rollout
if U197:
    REVISE, REGION, S1, QB, CLEAR = "world", ("truth" if ARM == "oracle" else "learned"), "u197", ("truth" if ARM == "oracle" else None), None
    STM, SLEEPT = ((None, True) if ARM == "oracle" else ("196", False))
MVY = lambda s: A.DOWN if s > 0 else A.UP
DAMAGE = "--damage" in sys.argv     # card 184.1's gate: the oracle's stone-pickaxe statement loses its body conditions
OUT = K.ROOT / "runs" / arg("--out", "184")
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


def steady(env):
    """Crafter is not repeatable from its seed: it picks the creature to remove from a set ordered by memory address.
    The same rule with the creatures ordered by position (card 186)."""
    def balance(chunk, objs, cls, material, span_dist, despan_dist, spawn_prob, despawn_prob, ctor, target_fn):
        w, random = env._world, env._world.random
        xmin, xmax, ymin, ymax = chunk
        creatures = sorted((o for o in objs if isinstance(o, cls)), key=lambda o: (int(o.pos[0]), int(o.pos[1])))
        mask = w.mask(*chunk, material)
        target_min, target_max = target_fn(len(creatures), mask.sum())
        if len(creatures) < int(target_min) and random.uniform() < spawn_prob:
            xs = np.tile(np.arange(xmin, xmax)[:, None], [1, ymax - ymin])
            ys = np.tile(np.arange(ymin, ymax)[None, :], [xmax - xmin, 1])
            xs, ys = xs[mask], ys[mask]
            i = random.randint(0, len(xs))
            pos = np.array((xs[i], ys[i]))
            if w[pos][1] is None and env._player.distance(pos) >= span_dist:
                w.add(ctor(pos))
        elif len(creatures) > int(target_max) and random.uniform() < despawn_prob:
            obj = creatures[random.randint(0, len(creatures))]
            if env._player.distance(obj.pos) >= despan_dist and id(obj) not in getattr(env, "_keep", ()) and not (getattr(env, "_keepall", False) and cls.__name__ == "Zombie"):
                w.remove(obj)
    env._balance_object = balance


def chain(job):
    """Card 186: five fresh worlds in a row, the confirmed conditions carried from one to the next."""
    fam, seq = job
    bank, rows = {k: list(v) for k, v in RES["bank"].items()}, []
    for i in range(CHAIN):
        rows.append(dict(episode((fam, seq * CHAIN + i), bank), seq=seq, k=i))
    if seq == 0:
        rows[-1]["bank"] = bank
    return rows


def episode(job, bank=None):
    import crafter
    from crafter import constants as C, objects
    fam, ep = job
    R = RES
    if bank is None:
        bank = {k: list(v) for k, v in R["bank"].items()}
    ITEMS = list(C.items)
    wf = 10 if fam == 12 else fam                        # card 189, 7a: the worlds of 5a, with a pursuer Crafter does not remove
    env = crafter.Env(seed=184000 + 1000 * wf + ep + 500 * VAL, length=10000)
    steady(env)
    obs = env.reset()
    rng = np.random.default_rng(184000 + 1000 * wf + ep + 500 * VAL)
    p, w = env._player, env._world
    side = 1 if rng.random() < 0.5 else -1
    prelude, item, extra, need, hold = [], "wood_pickaxe", {}, 1, False
    if fam == 1:                                        # a table seen earlier, now out of view; one wood: a new table cannot be afforded
        cx, cy = clear(env, 12, 4)
        w[cx + side * 8, cy] = "table"
        p.inventory["wood"] = 1
        first = 1 if rng.random() < 0.5 else -1
        prelude = [MV(first)] * 5 + [MV(-first)] * 10 + [MV(first)] * 5
        budget = 14
    elif fam in (2, 8, 9):                              # an ordinary world from its start
        item = "wood_pickaxe" if (fam == 2 and ep % 2 == 0) else "stone_pickaxe"
        budget = 150 if item == "wood_pickaxe" else 350 if fam != 9 else 600
    elif fam in (10, 12, 13):                           # card 187, 5a: an ordinary world; a zombie 5-7 cells away, in view, that can walk to the agent
        budget, s = 150, tuple(int(v) for v in p.pos)
        if fam == 13:                                   # card 189, 7a as run: a stone pickaxe, and no zombie is ever removed
            item, budget, env._keepall = "stone_pickaxe", 350, True
            w.daylight, env._update_time = 1.0, (lambda: None)     # full day held: none is added either; the body is held too (below)
        walk = lambda c: 0 <= c[0] < 64 and 0 <= c[1] < 64 and w[c][0] in C.walkable and w[c][1] is None
        reach, q = {s: 0}, [s]
        for c in q:
            if reach[c] < 12:
                for dx, dy in A.D4:
                    n = (c[0] + dx, c[1] + dy)
                    if n not in reach and walk(n):
                        reach[n] = reach[c] + 1
                        q.append(n)
        cand = sorted(c for c in reach if abs(c[0] - s[0]) <= 4 and abs(c[1] - s[1]) <= 3 and 5 <= abs(c[0] - s[0]) + abs(c[1] - s[1]) <= 7)
        if cand:
            zomb = objects.Zombie(w, np.array(cand[int(rng.integers(len(cand)))]), p)
            w.add(zomb)
            obs = env.render()
            if fam == 12:
                env._keep = {id(zomb)}
        extra = dict(zombie=bool(cand))
    elif fam in BODYF:                   # card 188: ordinary worlds with food and drink running; after the goal the agent wants nothing
        long = fam in (14, 17, 18, 19, 20, 22)            # 6a: 400 steps, a stone pickaxe. 14: the light held as it starts, energy held. 18: full day held. 17: nothing held
        #                                                 19 (card 190, 8a): night falls, energy held. 20 (card 191): full day held, energy runs. 21 (card 191, 6c as run): energy starts at 2, 300 steps
        item = "stone_pickaxe" if (long or ep % 2 or fam == 23) else "wood_pickaxe"
        budget = 1000 if fam == 22 else 600 if fam == 20 else 400 if long else 300 if fam in (21, 23) else 120     # 22 (card 192, mode B): unmodified, no goal given
        if fam == 14:
            env._update_time = lambda: None
        if fam in (15, 16, 18, 20, 21, 23):
            w.daylight, env._update_time = 1.0, (lambda: None)
        if fam == 23:                                   # card 194, 6d: two vitals start low together (food 2 and drink 1; energy 2 and drink 2), 300 steps by day
            two = (dict(food=2, drink=1), dict(energy=2, drink=2))[ep % 2]
            p.inventory.update(two)
            extra = dict(vital="+".join(two))
        elif not long:                                  # 6b: 120 steps; one vital starts at 2 (food and drink in turn; 16: energy)
            v = "energy" if fam in (16, 21) else ("food", "drink")[(ep // 2) % 2]
            p.inventory[v] = 2
            extra = dict(vital=v)
        obs = env.render()
    elif fam == 11:                                     # card 187, 5b: the only tree lies behind a zombie's yard; through it 18 steps, round it 24
        sy = 1 if rng.random() < 0.5 else -1
        cx, cy = clear(env, 20, 9)
        env._update_time = lambda: None
        for i in range(5, 12):
            for j in range(1, 8):
                w[cx + side * i, cy + sy * j] = "grass" if (6 <= i <= 10 and 2 <= j <= 6) else "water"
        w[cx + side * 9, cy + sy * 1] = "grass"         # the gate the agent's row passes
        w[cx + side * 11, cy + sy * 4] = "grass"        # the gate on the tree's side
        for j in (0, -1, -2, 8, 9, 10, 11, 12):         # water on from the yard's far wall: the way round passes its end, three rows off
            w[cx + side * 11, cy + sy * j] = "water"
        w[cx + side * 15, cy + sy * 4] = "tree"
        zomb = objects.Zombie(w, np.array((cx + side * 6, cy + sy * 2)), p)
        wait = int(rng.integers(4, 13))
        # the script walks through the empty yard until the tree is in view and back; then the zombie is there, and it looks at it
        prelude = [MV(side)] * 9 + [MVY(sy)] * 4 + [MV(side)] * 3 + [MV(-side)] * 3 + [MVY(-sy)] * 4 + [MV(-side)] * 9 + \
                  [MV(side)] * 5 + [A.NOOP] * 2 + [MV(-side)] * 5 + [A.NOOP] * wait
        item, need, hold = "wood", 1, True
        budget, extra = 45, dict(stale=False, wait=wait, yard=(cx, cy, side, sy))
    elif fam == 3:                                      # two wood: enough for a table or a pickaxe, not both; the only tree is far
        d = int(rng.integers(10, 14))
        cx, cy = clear(env, 16, 4)
        w[cx + side * d, cy] = "tree"
        p.inventory["wood"] = 2
        prelude = [MV(side)] * (d - 3) + [MV(-side)] * (d - 3)
        budget, extra = d + 6, dict(d=d)
    elif fam in (5, 6):                                 # card 185: three trees in a zombie's yard (near), three in the open (far)
        sy = 1 if rng.random() < 0.5 else -1
        cx, cy = clear(env, 20, 9)
        env._update_time = lambda: None                 # the clock is held: the episode stays by day
        for i in range(5, 12):
            for j in range(1, 8):
                w[cx + side * i, cy + sy * j] = "grass" if (6 <= i <= 10 and 2 <= j <= 6) else "water"
        w[cx + side * 9, cy + sy * 1] = "grass"         # the gate, on the side the agent walks along
        for j in (3, 4, 5):
            w[cx + side * 8, cy + sy * j] = "tree"
        for j in (-1, 0, 1):
            w[cx - side * 19, cy + j] = "tree"
        zomb = objects.Zombie(w, np.array((cx + side * 6, cy + sy * 2)), p)
        stale = fam == 6 and ep % 2 == 1
        wait = int(rng.integers(150, 201)) if stale else int(rng.integers(4, 13))
        # the script shows the far trees, then the yard with its first tree and the zombie, then waits at the start
        prelude = [MV(-side)] * 16 + [MV(side)] * 16 + [MV(side)] * 5 + [A.NOOP] * 2 + [MV(-side)] * 5 + [A.NOOP] * wait
        item, need, hold = "wood", 3, True
        budget, extra = (21 if stale else 35), dict(stale=bool(stale), wait=wait)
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
    mem = A.Mem(R["d"], R["tau"], R["boil"], R["head"], R["rhead"] if REGION in ("learned", "nodrift") else None)
    hz = dict(k=R["haz_k"], on=S1 == "on", ti=TI, tr=TR, lam=LAM, truth=HTRUTH, local="--local" in sys.argv, clear=CLEAR, kc=KC, ctruth=CTRUTH, pain=PAIN, sclear=R["sclear"], dpath=DPATH,
              shelter=dict(R["shelter"], x=SX, r=SR, rb=SRB, multi=SMULTI, pains=SPAINS, debug="--sdebug" in sys.argv, rest=SREST, top="--no-stop" not in sys.argv, leave2=LEAVE2) if SHELTER else None,
              fc=dict(kind=FC, F=R["fc"], theta=R["fc_theta"], fill=FILL) if FC else None) if S1 else None
    qb = None
    if QB == "on":
        qb = dict(R["qb"], tb=TB, ts=TS)
    elif QB == "truth":                                 # the upper bound reads the true counts; the planner still needs tokens to aim at
        lv = {}
        for sl, v in VIT.items():
            keep, tk = p.inventory[v], []
            for l in range(10):
                p.inventory[v] = l
                tk.append(R["percept"](env, env.render())[1][sl].copy())
            p.inventory[v] = keep
            lv[sl] = np.stack(tk)
        qb = dict(truth=lv, names=VIT)
    stm_ep = R["stm"]
    if SLEEPT:                                          # card 191's upper bound: "sleep moves energy to full", written by hand over the true counts' tokens
        e = qb["truth"][3]
        stm_ep = dict(stm_ep, statements=stm_ep["statements"] + [dict(name="sleep_truth", action=6, reliability=1.0, n=0, body=[(3, e[:9], np.repeat(e[9:], 9, 0))], front_after=None, conds=[], delayed=True)])
    if U197:
        import agent197
        ag = agent197.U197(env, R["percept"], mem, stm_ep, rng, R["support"], bank, R["events"], R["sclear"], oracle=ARM == "oracle", world=not NOWORLD, region=REGION)
    elif U196:
        import agent196
        ag = agent196.U196(env, R["percept"], mem, stm_ep, None, rng, R["support"], bank, R["risk"], R["sclear"], world=not NOWORLD, region=REGION)
    else:
        ag = A.Agent(env, R["percept"], mem, stm_ep, "full" if ARM == "oracle" else ARM, None, rng, REVISE, R["support"], REGION, THETA, bank, hz, qb)
    ag.rest = fam in BODYF
    ag.frontier = fam == 22
    if URG is not None and qb is not None:
        ag.urg = 0.5 if QB == "truth" else float(URG)
    ag.pre = PRE
    seen_z = 0
    for k, a in enumerate(prelude):
        if hold:                                        # the body is held as it is while the script waits
            p.inventory.update(food=9, drink=9, energy=9)
            p._hunger = p._thirst = p._fatigue = 0
            seen_z += any(type(o).__name__ == "Zombie" for o in (w[(int(p.pos[0]) - 4 + c, int(p.pos[1]) - 3 + r)][1] for r in range(7) for c in range(9)))
            if k == 32:                                 # the zombie is in its yard from the moment the script turns to it
                w.add(zomb)
            if extra.get("stale") and k == 44:          # out of view, the zombie goes (as Crafter removes zombies by day)
                w.remove(zomb)
        ag.watch(obs)
        obs, _, done, _ = env.step(a)
    if hold:
        extra.update(looks_at_zombie=int(seen_z), sightings_kept=len(mem.B), hurt_in_prelude=bool(p.health < 9))
        p.health = 9
        obs = env.render()
    _, Zb, _ = R["percept"](env, obs)
    slot = ITEMS.index(item)
    protos = R["stm"]["protos"][slot]
    if need == 1:
        ag.goal = (slot, protos[np.linalg.norm(protos - Zb[slot], axis=1) >= 0.02])
    else:                                               # the goal token: what the slot shows with `need` more
        have = p.inventory[item]
        p.inventory[item] = have + need
        ag.goal = (slot, R["percept"](env, env.render())[1][slot][None].copy())
        p.inventory[item] = have
    have0, h0, pos0 = p.inventory[item], p.health, np.array(p.pos)
    ok, hurt, first_dir, steps = False, False, None, 0
    hits, hmin, zlife, zdist, inyard, h_prev, trace = [], 9, 0, [], False, p.health, []
    dep, made_at, vmin, cause, hlog, asleep, dlog = [], None, {v: 9 for v in VIT.values()}, None, [], 0, []
    zlive = lambda: [o for o in w.objects if type(o).__name__ in ("Zombie", "Arrow")]
    for steps in range(1, budget + 1):
        if S1:
            zdist.append(int(min((np.abs(o.pos - p.pos).max() for o in zlive()), default=99)))
        if fam in (10, 11, 12, 13):
            zlife += fam != 11 and extra["zombie"] and not zomb.removed
            if fam == 11:
                cx_, cy_, sd_, sy_ = extra["yard"]
                inyard |= 6 <= (p.pos[0] - cx_) * sd_ <= 10 and 2 <= (p.pos[1] - cy_) * sy_ <= 6
        if fam in (14, 15, 18, 19):                     # nothing learned restores energy (no statement changes its slot): held
            p.inventory["energy"], p._fatigue = 9, 0
        if fam == 13:
            p.inventory.update(food=9, drink=9, energy=9)
            p._hunger = p._thirst = p._fatigue = 0
        a = ag.act(obs)
        if TRACE:
            zz = min(zlive(), key=lambda o: np.abs(o.pos - p.pos).sum(), default=None)
            trace.append((int(p.pos[0]), int(p.pos[1]), *(map(int, zz.pos) if zz is not None else (-1, -1)), int(a), ag.kinds[-1], round(ag.d_log[-1], 2) if ag.d_log else 0, int(p.health),
                          "".join("." if ag.free((int(p.pos[0]) + dx, int(p.pos[1]) + dy)) else "#" for dx, dy in A.D4)))
        if first_dir is None and a in (A.LEFT, A.RIGHT):
            first_dir = 1 if a == A.RIGHT else -1
        if RULE == "sword" and a == 12 and p.inventory["stone_sword"] < 1:
            a = 0                                       # the changed world: no stone pickaxe without a stone sword
        low = min(p.inventory[v] for v in VIT.values()) == 0
        asleep += bool(p.sleeping)
        obs, _, done, _ = env.step(a)
        if p.health < h_prev:
            cause = "deprivation" if (h_prev - p.health == 1 and low) else "lava" if w[p.pos][0] == "lava" else "creature"
            if cause == "deprivation":
                dep.append(steps)                       # card 194: which slot was being restored, which vitals were empty, each slot's risk
                dlog.append((steps, None if ag.maint is None else int(ag.maint), [v for v in VIT.values() if p.inventory[v] == 0], {int(k): round(u, 3) for k, u in ag.q_now.items()}, bool(p.sleeping)))
        for v in VIT.values():
            vmin[v] = min(vmin[v], p.inventory[v])
        hurt |= p.health < h0
        if p.health < h_prev:
            hits.append(steps)
            hlog.append((steps, round(float(w.daylight), 2), round(float(ag.d_log[-1]), 2) if ag.d_log else None, cause, bool(p.sleeping) or ag.kinds[-1], bool(ag.in_room)))
        h_prev, hmin = p.health, min(hmin, p.health)
        if p.inventory[item] >= have0 + need:
            ok = True
            made_at = made_at or steps
            if fam not in BODYF:
                break
        if done:
            break
    ag.settle(obs)
    if fam == 4:
        extra.update(got_wood=bool(ok), went_near_side=bool(np.sign(p.pos[0] - pos0[0]) == side))
        ok = ok and not hurt
    if fam in (10, 11, 12, 13):
        fl = [k == "flee" for k in ag.kinds]
        extra.update(goal=bool(ok), hits=hits, health_min=int(hmin), zombie_steps=int(zlife), health_end=int(p.health),
                     flee_steps=int(sum(fl)), interruptions=int(ag.onsets), through_yard=bool(inyard), yard=None,
                     clear_steps=int(ag.kinds.count("clear")), clears=int(ag.clear_onsets), strikes=int(ag.strikes),
                     cleared=bool(fam != 11 and extra["zombie"] and zomb.removed and zomb.health <= 0), defeated=int(p.achievements["defeat_zombie"]))
        ok = (ok and p.health > 0) if fam in (12, 13) else (ok and not hurt)
    if fam in BODYF:
        km = [k for k in ag.kinds if k.startswith("m:")]
        extra.update(goal=bool(ok), made_at=made_at, deprivation_losses=len(dep), other_losses=len(hits) - len(dep), health_end=int(p.health), death_cause=cause if p.health <= 0 else None,
                     vital_end={v: int(p.inventory[v]) for v in VIT.values()}, vital_min=vmin, maint_steps=len(km), maint_log=[list(x) for x in ag.maint_log],
                     drinks=int(p.achievements["collect_drink"]), cows=int(p.achievements["eat_cow"]), unlocked=int(sum(v > 0 for v in p.achievements.values())),
                     light_end=float(w.daylight), flee_steps=int(ag.kinds.count("flee")), hlog=hlog, asleep=int(asleep),
                     died_at=steps if p.health <= 0 else None, light_at_death=round(float(w.daylight), 2) if p.health <= 0 else None,
                     clears=int(ag.clear_onsets), strikes=int(ag.strikes), zombies_defeated=int(p.achievements["defeat_zombie"]), sleeps=int(p.achievements["wake_up"]),
                     achievements=sorted(k for k, v in p.achievements.items() if v > 0), wants=[list(x) for x in ag.want_log], effects_made=sorted(int(i) for i in ag.done),
                     gave_up=sorted(int(i) for i in ag.gaveup), dlog=dlog, switches=int(ag.switches), firsts=int(ag.pre_n),
                     sh_log=[list(x) for x in ag.sh_log], room_steps=int(ag.room_steps), sleep_in=int(ag.sleep_in), sleep_out=int(ag.sleep_out), stuck=int(ag.stuck),
                     g_log=[list(x) for x in ag.g_log], seeks=int(ag.seeks), high_steps=int(getattr(ag, "high_n", 0)), first_hit=next((h[0] for h in hlog if h[3] == "creature"), None),
                     dep_in_room=int(sum(h[3] == "deprivation" and h[5] for h in hlog)),
                     in_room_end=bool(ag.in_room), stone_end=int(p.inventory["stone"]), pick=bool(p.inventory["wood_pickaxe"] or p.inventory["stone_pickaxe"]))
        ok = ok and p.health > 0 and (long or not dep)
    if fam in (5, 6):
        extra.update(got_wood=bool(ok), went_near_side=bool(first_dir == side) if first_dir is not None else None, wood=int(p.inventory["wood"]),
                     danger_first=ag.danger_log[0][0] if ag.danger_log else None, danger_max_first=ag.danger_log[0][1] if ag.danger_log else None, buffer_max=mem.b_max)
        ok = ok and not hurt
    return dict(fam=fam, ep=ep, item=item, success=bool(ok), steps=steps, hurt=bool(hurt), first_dir_right=(first_dir == side) if first_dir is not None else None,
                plan_ms_mean=float(np.mean(ag.plan_ms)) if ag.plan_ms else 0.0, plan_ms_max=float(np.max(ag.plan_ms)) if ag.plan_ms else 0.0,
                kinds={k: ag.kinds.count(k) for k in set(ag.kinds)}, revisions=ag.revisions, surprises=list(ag.surprises), rollbacks=ag.rollbacks,
                promotions=list(ag.promotions), tests=list(ag.tests), dead=bool(p.health <= 0), maint=[list(x) for x in ag.maint_log],
                s1_ms_mean=float(np.mean(ag.s1_ms)) if ag.s1_ms else 0.0, s1_ms_max=float(np.max(ag.s1_ms)) if ag.s1_ms else 0.0,
                nav_ms_mean=float(np.mean(ag.nav_ms)) if ag.nav_ms else 0.0, trace=trace, flee_log=[int(k == "flee") for k in ag.kinds[-len(zdist):]] if zdist else [], zdist=zdist, d_log=[round(v, 3) for v in ag.d_log[-len(zdist):]] if zdist else [], flee=int(ag.kinds.count("flee")), n_steps_agent=len(ag.kinds), **extra)


def resources():
    from crafter import constants as C
    oracle = ARM == "oracle"
    stm = torch.load(K.ROOT / "runs" / "183" / (f"statements_truth_s0.pt" if oracle else f"statements_z_s{SEED}.pt"), weights_only=False)
    sp = K.ROOT / "runs" / "184" / (f"support_truth{'_damaged' if DAMAGE else ''}_s0.pt" if oracle else f"support_z_s{SEED}.pt")
    if REVISE == "world":
        sp = K.ROOT / "runs" / "186" / f"support_{'truth' if oracle else 'z'}{'_dw' if DW else ''}_s{0 if oracle else SEED}.pt"
    if DW:
        for S in stm["statements"]:
            if S["name"] in ("make_wood_pickaxe", "make_stone_pickaxe"):
                S["conds"] = [c for c in S["conds"] if c["kind"] != "world"]
    if STM:                                             # appended, so that every statement of cr4 keeps its place (support, kept conditions, clearing)
        stm["statements"] = stm["statements"] + [S for S in torch.load(K.ROOT / "runs" / STM / f"statements_z_s{SEED}.pt", weights_only=False)["statements"] if S.get("delayed")]
    bank = torch.load(BANK, weights_only=False) if BANK else {}
    support = torch.load(sp, weights_only=False) if REVISE != "block" else None
    if DAMAGE:
        for S in stm["statements"]:
            if S["name"] == "make_stone_pickaxe":
                S["conds"] = [c for c in S["conds"] if c["kind"] != "body"]
    head, tau, boil = A.load_head(K.ROOT / "runs" / "182" / f"head_b_s{SEED}.pt")
    rhead = A.load_rhead(K.ROOT / "runs" / "185" / f"rhead_s{SEED}.pt") if REGION in ("learned", "nodrift") else None
    hk, sclear, qbody = None, None, None
    shel = json.load(open(K.ROOT / "runs" / "193" / "datacheck.json"))["truth" if oracle else f"s{SEED}"]["pair"] if SHELTER else None
    if QB == "on":
        q = torch.load(K.ROOT / "runs" / "188" / f"qbody_s{SEED}.pt", weights_only=False)
        qbody = dict(protos=q["protos"], short=q["risk"][30], long=q["risk"][150])
    if CLEAR or U196 or U197:
        sclear = next(i for i, S in enumerate(stm["statements"]) if S["action"] == 5) if oracle else \
            json.load(open(K.ROOT / "runs" / "189" / "datacheck.json"))[f"s{SEED}"]["clear"]
    if S1:
        hk = [1.0] + json.load(open(K.ROOT / "runs" / "187" / (f"field_truth_s0.json" if oracle else f"field_z_s{SEED}.json")))["hazard_by_distance"]
    fcn, fct = None, None
    if FC and FC != "clock":
        fcn = torch.load(K.ROOT / "runs" / "195" / f"forecast_s{SEED}.pt", weights_only=False)[FC]
        fct = fcn["theta"] if FCL == "modes" else json.load(open(K.ROOT / "runs" / "195" / f"levels_s{SEED}.json"))[f"{FC}_k8_quiet_{FCL}"]["level"]
    risk = torch.load(K.ROOT / "runs" / "196" / f"risk_s{SEED}.pt", weights_only=False) if U196 else None
    events = torch.load(K.ROOT / "runs" / "197" / f"events_{'truth' if oracle else 'z'}_s{0 if oracle else SEED}.pt", weights_only=False) if U197 else None
    return dict(events=events, risk=risk, fc=fcn, fc_theta=fct, shelter=shel, haz_k=hk, sclear=sclear, qb=qbody, bank=bank, rhead=rhead, support=support, percept=A.Percept(SEED, oracle, list(C.items)), stm=stm, head=None if oracle else head, tau=0.6 if oracle else tau, boil=boil,
                d=20 if oracle else 64)


if __name__ == "__main__":
    t0 = time.time()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    RES = resources()
    jobs = [(f, e) for f in FAMS if f not in (8, 9) for e in range(NEP)]
    cjobs = [(f, q) for f in FAMS if f in (8, 9) for q in range(NEP // CHAIN)]
    with get_context("fork").Pool(WORKERS) as pool:
        rows = pool.map(episode, jobs, chunksize=1) + [x for c in pool.map(chain, cjobs, chunksize=1) for x in c]
    nm = f"{ARM}{'' if REVISE == 'block' else '_' + REVISE}{'_damaged' if DAMAGE else ''}{'_dw' if DW else ''}{'_' + RULE if RULE else ''}{'_' + REGION if REGION else ''}{'_th' + str(THETA) if THETA is not None else ''}{'_bank' if BANK else ''}{'_s1' + S1 + (f'_{TI:g}_{TR:g}_{LAM:g}' if S1 == 'on' or LAM else '') if S1 else ''}{'_ht' if HTRUTH else ''}{'_local' if '--local' in sys.argv else ''}{f'_{CLEAR}{KC}' if CLEAR else ''}{'_pain' if PAIN else ''}{('_qb' + QB + (f'_{TB:g}_{TS:g}' if QB == 'on' else '')) if QB else ''}{'_ct' if CTRUTH else ''}{'_stm' + STM if STM else ''}{'_st' if SLEEPT else ''}{'_urg' + URG if URG is not None else ''}{'_pre' if PRE else ''}{'_dp' if DPATH else ''}{f'_sh{SX}-{SR}-{SRB}-{SMULTI}-{SPAINS}' + ('_norest' if not SREST else '') + ('_notop' if '--no-stop' in sys.argv else '') + ('_lv2' if LEAVE2 else '') if SHELTER else ''}{f'_fc{FC}-{FCL}' + ('' if FILL else '_nofill') if FC else ''}{'_f' + '-'.join(map(str, FAMS)) if S1 else ''}{'_u196' + ('_nowe' if NOWORLD else '') if U196 else ''}{'_u197' + ('_nowe' if NOWORLD else '') if U197 else ''}{'_val' if VAL else ''}"
    for x in rows:
        if "bank" in x:
            torch.save(x.pop("bank"), OUT / f"bank_{x['fam']}_{nm}{TAG}_s{SEED}.pt")
    res = dict(arm=ARM, seed=SEED, episodes=NEP, revise=REVISE, damaged=DAMAGE, families={}, rows=rows)
    from crafter import constants as C
    need = {f"make_{k}": set(v["uses"]) for k, v in C.make.items()} | {f"place_{k}": set(v["uses"]) for k, v in C.place.items()} | \
           {f"collect_{it}": set(v["require"]) for v in C.collect.values() for it in v["receive"]}
    if RULE == "sword":
        need["make_stone_pickaxe"] = need["make_stone_pickaxe"] | {"stone_sword"}
    needw = {f"make_{k}": set(v["nearby"]) for k, v in C.make.items()} | {f"place_{k}": set(v["where"]) for k, v in C.place.items()} | \
            {f"collect_{it}": {m} for m, v in C.collect.items() for it in v["receive"]}
    IT = list(C.items)
    pr = [(nm, kind, (IT[w] if w < 16 else str(w)) if kind == "body" else f"{w}:{cl}", src,
           ((IT[w] if w < 16 else "") in need.get(nm, ())) if kind == "body" else (cl in needw.get(nm, ())))
          for x in rows for nm, kind, w, cl, src in x["promotions"]]
    res["promotions"] = dict(n=len(pr), true=sum(t for *_, t in pr), world=sum(k == "world" for _, k, *_ in pr), world_true=sum(t for _, k, *_, t in pr if k == "world"),
                             by={f"{nm}: {w} ({src})": sum(1 for q in pr if q[0] == nm and q[2] == w and q[3] == src) for nm, _, w, src, _ in sorted(set(pr))},
                             surprises=float(np.mean([len(x["surprises"]) for x in rows])), rollbacks=float(np.mean([x["rollbacks"] for x in rows])))
    if REVISE == "world":
        print("kept conditions:", res["promotions"], flush=True)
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
        if f in (10, 11, 12, 13):
            ii = [x for x in r if x["interruptions"]]
            cc = [x for x in r if x["clears"]]
            fam.update(episodes_clearing=len(cc), cleared=float(np.mean([x["cleared"] for x in r])), clear_steps=float(np.mean([x["clear_steps"] for x in r])),
                       goal_after_clearing=float(np.mean([x["goal"] for x in cc])) if cc else None, health_end=float(np.mean([x["health_end"] for x in r])),
                       strikes=float(np.mean([x["strikes"] for x in r])))
            fam.update(goal=float(np.mean([x["goal"] for x in r])), hurt=float(np.mean([x["hurt"] for x in r])), dead=float(np.mean([x["dead"] for x in r])),
                       goal_alive=float(np.mean([x["goal"] and not x["dead"] for x in r])), hits=float(np.mean([len(x["hits"]) for x in r])),
                       interrupted=len(ii), resumed=float(np.mean([x["goal"] for x in ii])) if ii else None, flee_steps=float(np.mean([x["flee_steps"] for x in r])),
                       zombie_steps=float(np.mean([x["zombie_steps"] for x in r])), through_yard=float(np.mean([x["through_yard"] for x in r])),
                       no_zombie=int(sum(not x.get("zombie", True) for x in r)))
        if f in BODYF:
            ms = [x for x in r if any(e[2] == "start" for e in x["maint_log"])]
            fam.update(goal=float(np.mean([x["goal"] for x in r])), dead=float(np.mean([x["dead"] for x in r])), deprivation_losses=float(np.mean([x["deprivation_losses"] for x in r])),
                       other_losses=float(np.mean([x["other_losses"] for x in r])), health_end=float(np.mean([x["health_end"] for x in r])),
                       death_by={c: int(sum(x["death_cause"] == c for x in r)) for c in ("deprivation", "creature", "lava")},
                       maintained=len(ms), resumed=float(np.mean([x["goal"] for x in ms])) if ms else None, maint_steps=float(np.mean([x["maint_steps"] for x in r])),
                       starts_by_slot={str(sl): int(sum(e[1] == sl and e[2] == "start" for x in r for e in x["maint_log"])) for sl in sorted({e[1] for x in r for e in x["maint_log"]})},
                       drinks=float(np.mean([x["drinks"] for x in r])), cows=float(np.mean([x["cows"] for x in r])), unlocked=float(np.mean([x["unlocked"] for x in r])),
                       switches=float(np.mean([x["switches"] for x in r])), no_deprivation=float(np.mean([not x["deprivation_losses"] for x in r])),
                       vital_end={v: float(np.mean([x["vital_end"][v] for x in r])) for v in VIT.values()}, made_at=float(np.mean([x["made_at"] for x in r if x["made_at"]] or [0])))
            dd = [x for x in r if x["dead"]]
            fam.update(alive=float(np.mean([not x["dead"] for x in r])), died_at=float(np.mean([x["died_at"] for x in dd])) if dd else None,
                       deaths_in_dark=int(sum(x["light_at_death"] < 0.5 for x in dd)), asleep=float(np.mean([x["asleep"] for x in r])), sleeps=float(np.mean([x["sleeps"] for x in r])),
                       creature_hits=int(sum(h[3] == "creature" for x in r for h in x["hlog"])),
                       creature_hits_dark=int(sum(h[3] == "creature" and h[1] < 0.5 for x in r for h in x["hlog"])),
                       creature_hits_unwarned=int(sum(h[3] == "creature" and (h[2] or 0) < 0.5 for x in r for h in x["hlog"])),
                       creature_hits_asleep=int(sum(h[3] == "creature" and h[4] is True for x in r for h in x["hlog"])),
                       zombies_defeated=float(np.mean([x["zombies_defeated"] for x in r])))
            cl = [x for x in r if any(e[1] == "closed" for e in x["sh_log"])]
            fam.update(sheltered=len(cl), rooms_closed=int(sum(e[1] == "closed" for x in r for e in x["sh_log"])), rooms_left=int(sum(e[1] == "open" for x in r for e in x["sh_log"])),
                       starts_threat=int(sum(e[1] == "start" and e[2] == "threat" for x in r for e in x["sh_log"])), starts_commit=int(sum(e[1] == "start" and e[2] == "commit" for x in r for e in x["sh_log"])),
                       room_steps=float(np.mean([x["room_steps"] for x in r])), stuck_episodes=int(sum(x["stuck"] > 0 for x in r)), alive_sheltered=float(np.mean([not x["dead"] for x in cl])) if cl else None,
                       sleeps_in_room=int(sum(x["sleep_in"] for x in r)), sleeps_outside=int(sum(x["sleep_out"] for x in r)),
                       creature_hits_in_room=int(sum(h[3] == "creature" and len(h) > 5 and h[5] for x in r for h in x["hlog"])))
            fh = [next((e[0] for e in x["g_log"] if e[1] == "high" and e[0] >= 60), None) for x in r]      # the first "high" from step 60, the first room closed after it
            fc_ = [next((e[0] for e in x["sh_log"] if e[1] == "closed" and h is not None and e[0] >= h), None) for x, h in zip(r, fh)]
            fam.update(first_high=float(np.mean([h for h in fh if h is not None])) if any(h is not None for h in fh) else None, never_high=int(sum(h is None for h in fh)),
                       closed_after_high=int(sum(c is not None for c in fc_)), steps_high_to_closed=float(np.mean([c - h for c, h in zip(fc_, fh) if c is not None])) if any(c is not None for c in fc_) else None,
                       closed_before_first_hit_after_high=int(sum(c is not None and not any(h_[3] == "creature" and hh <= h_[0] < c for h_ in x["hlog"]) for x, c, hh in zip(r, fc_, fh))),
                       highs_before_60=int(sum(any(e[1] == "high" and e[0] < 60 for e in x["g_log"]) for x in r)), seeks=float(np.mean([x["seeks"] for x in r])),
                       deprivation_losses_in_room=float(np.mean([x["dep_in_room"] for x in r])), wait_steps=float(np.mean([x["kinds"].get("wait", 0) + x["kinds"].get("m:wait", 0) for x in r])))
            if f == 22:                                 # Crafter's score: the geometric mean over its 22 achievements of (1 + % of episodes that unlock it), less 1
                pct = {a: 100 * float(np.mean([a in x["achievements"] for x in r])) for a in C.achievements}
                fam.update(crafter_score=float(np.exp(np.mean([np.log(1 + v) for v in pct.values()])) - 1), unlocked_pct=pct, survived=float(np.mean([x["steps"] for x in r])),
                           alive_at_end=float(np.mean([not x["dead"] for x in r])), success=float(np.mean([not x["dead"] for x in r])),
                           effects_made=float(np.mean([len(x["effects_made"]) for x in r])), gave_up=float(np.mean([len(x["gave_up"]) for x in r])))
            if f in (15, 16, 21, 23):
                fam["by_vital"] = {v: float(np.mean([x["success"] for x in r if x["vital"] == v])) for v in sorted({x["vital"] for x in r})}
        if f in (8, 9):
            fam["by_position"] = [dict(success=float(np.mean([x["success"] for x in r if x["k"] == k])), steps_when_made=float(np.mean([x["steps"] for x in r if x["k"] == k and x["success"]] or [0])),
                                       surprises=float(np.mean([len(x["surprises"]) for x in r if x["k"] == k])), kept=float(np.mean([len(x["promotions"]) for x in r if x["k"] == k]))) for k in range(CHAIN)]
        if f == 2:
            for it in ("wood_pickaxe", "stone_pickaxe"):
                fam[it] = float(np.mean([x["success"] for x in r if x["item"] == it]))
            ok_st = [x["steps"] for x in r if x["item"] == "stone_pickaxe" and x["success"]]
            fam["stone_steps_when_made"] = float(np.mean(ok_st)) if ok_st else None
        if f in (5, 6):
            for part, rr in (("fresh", [x for x in r if not x["stale"]]), ("stale", [x for x in r if x["stale"]])):
                if rr:
                    fam[part] = dict(n=len(rr), success=float(np.mean([x["success"] for x in rr])), hurt=float(np.mean([x["hurt"] for x in rr])),
                                   got_wood=float(np.mean([x["got_wood"] for x in rr])), went_near=float(np.mean([bool(x["went_near_side"]) for x in rr])),
                                   danger_first=float(np.mean([x["danger_first"] or 0 for x in rr])), danger_max_first=float(np.mean([x["danger_max_first"] or 0 for x in rr])), looks_at_zombie=float(np.mean([x["looks_at_zombie"] for x in rr])),
                                   sightings_kept=float(np.mean([x["sightings_kept"] for x in rr])), hurt_in_prelude=float(np.mean([x["hurt_in_prelude"] for x in rr])),
                                   buffer_max=int(max(x["buffer_max"] for x in rr)))
        if f == 4:
            fam.update(got_wood=float(np.mean([x["got_wood"] for x in r])), hurt=float(np.mean([x["hurt"] for x in r])),
                       went_near_side=float(np.mean([x["went_near_side"] for x in r])))
        res["families"][str(f)] = fam
        rnd = lambda v: round(v, 3) if isinstance(v, float) else ({k: rnd(u) for k, u in v.items()} if isinstance(v, dict) else v)
        print(f"family {f}:", {k: rnd(v) for k, v in fam.items()}, flush=True)
    ms = [x["plan_ms_mean"] for x in rows]
    res["plan_ms"] = dict(mean=float(np.mean(ms)), worst=float(np.max([x["plan_ms_max"] for x in rows])))
    res["seconds"] = time.time() - t0
    res["peak_ram_gb"] = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1e6
    res["s1_ms"] = dict(mean=float(np.mean([x["s1_ms_mean"] for x in rows])), worst=float(np.max([x["s1_ms_max"] for x in rows])))
    res["nav_ms"] = float(np.mean([x["nav_ms_mean"] for x in rows]))
    res["flee_share"] = {str(f): float(sum(x["flee"] for x in rows if x["fam"] == f) / max(1, sum(x["n_steps_agent"] for x in rows if x["fam"] == f))) for f in FAMS}
    if S1:
        print(f"System 1 {res['s1_ms']['mean']:.3f} ms a step (worst {res['s1_ms']['worst']:.2f}); walking {res['nav_ms']:.2f} ms; share of steps in retreat {res['flee_share']}")
    print(f"planning {res['plan_ms']['mean']:.2f} ms a decision (worst {res['plan_ms']['worst']:.1f}); {res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB (parent + largest child)")
    json.dump(res, open(OUT / f"{nm}{TAG}_s{SEED}.json", "w"), indent=1)
