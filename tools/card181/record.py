"""Card 181: play in Crafter by a script that knows the map (declared, C3) mixed with random actions, and the truth
for scoring only.

  bash tools/card181/run.sh 300 python tools/card181/record.py --episodes 140 --steps 600 --name play
      -> runs/181/<name>.npz

The learner's inputs are obs (64 x 64 frame), act, pos and face. Everything else is truth for the scorer.
Per step t: obs[t] is the frame the action act[t] is taken in; pos, face, light, mat, obj, inv, ach describe that frame.
View cell (r, c), r < 7, c < 9, is world tile (pos_x - 4 + c, pos_y - 3 + r) and frame pixels [7r:7r+7, 7c:7c+7].
"""
import sys
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "181"
arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
T, N, SEED0 = int(arg("--steps", 600)), int(arg("--episodes", 140)), int(arg("--seed0", 181000))
EPS, WORKERS, NAME = float(arg("--eps", 0.15)), int(arg("--workers", 8)), arg("--name", "play")
POKE = int(arg("--poke", 0))        # card 183: per episode, this many `do` on stone before a wood pickaxe is held (half as many on coal, and on iron before a stone pickaxe)
NEGLECT = float(arg("--neglect", 0))   # card 188: chance, per episode and per vital, that the script lets food, drink or energy run out and restores it only after 10-80 steps at nothing
TRYSLEEP = float(arg("--trysleep", 0))   # card 211: by day, once energy is down to a level drawn per try (4-7), the chance a step of starting a try of sleep: where it stands, behind one or two stones it places, or in a room dug into stone, left open or walled
TRYPAIR = "--trypair" in sys.argv     # card 211.1, the gate's upper bound: every try digs two cells into stone and sleeps there twice, open and sealed (order drawn)
RETRY = int(arg("--retry", 0))        # card 211.1: after a try's sleep, up to this many repeats in the same place, each after one change of a neighbouring token drawn at random
TRYMODES = ("here", "front1", "front2", "room1", "room2a", "room2b", "room2seal")
REVISIT = float(arg("--revisit", 0))   # card 185: chance a step of leaving for 6-260 steps and walking back (five times less with no creature in view)
NOOP, LEFT, RIGHT, UP, DOWN, DO, SLEEP, P_STONE, P_TABLE, P_FURN, P_PLANT = range(11)
MAKE = dict(wood_pickaxe=11, stone_pickaxe=12, iron_pickaxe=13, wood_sword=14, stone_sword=15, iron_sword=16)
MOVE = {(-1, 0): LEFT, (1, 0): RIGHT, (0, -1): UP, (0, 1): DOWN}
D4 = list(MOVE)
OBJ = dict(Player=1, Cow=2, Zombie=3, Skeleton=4, Arrow=5, Plant=6, Fence=7)


class Explorer:
    """Priorities each step: fight an adjacent zombie; at night dig two cells into stone, wall the way in and sleep
    there; drink; eat; sleep; a held walk to a remembered place; else the next step of
    wood -> table -> wood tools -> stone -> stone tools -> furnace -> coal, iron -> iron pickaxe -> diamond."""

    def __init__(self, env, rng):
        self.poke = dict(stone=POKE, coal=POKE // 2, iron=POKE // 2)
        self.rev = None
        from crafter import constants as C
        self.e, self.rng, self.C = env, rng, C
        self.w, self.p = env._world, env._player
        self.ids = self.w._mat_ids
        self.walk = [self.ids[m] for m in C.walkable]
        self.cost_table = C.place["table"]["uses"]["wood"]
        self.cost_furn = C.place["furnace"]["uses"]["stone"]
        self.marks = [tuple(self.p.pos)]
        self.walk_to, self.walk_left = None, 0
        self.drinking = self.eating = self.wood_run = self.stone_run = False
        self.last_inv = dict(self.p.inventory)
        self.night, self.shel, self.shel_left = False, None, 0
        self.dusk = float(rng.choice([0.5, 0.5, 0.5, 0.35, 0.2]))    # the light below which this episode's script takes shelter
        V3 = ("drink", "food", "energy")
        self.ng = {k: bool(rng.random() < NEGLECT) for k in V3} if NEGLECT else {}
        self.ng_wait = {k: int(rng.integers(10, 80)) for k in V3} if NEGLECT else {}
        self.ng_fill = {k: int(rng.integers(2, 10)) for k in V3} if NEGLECT else {}
        self.zero = dict.fromkeys(V3, 0)
        self.trs, self.try_at, self.trymode = None, int(rng.integers(4, 8)), 0
        if TRYPAIR or RETRY:
            self.try_at = 8                                       # card 211.1: short sleeps (energy 8 to 9), so several fit in one day

    # ---- the night ----
    def blocked(self, c):
        return not (0 <= c[0] < 64 and 0 <= c[1] < 64) or self.w._mat_map[c] not in self.walk

    def sealed(self):
        s = tuple(int(v) for v in self.p.pos)
        seen, q = {s}, [s]
        while q:
            c = q.pop()
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if n not in seen and 0 <= n[0] < 64 and 0 <= n[1] < 64 and self.w._mat_map[n] in self.walk:
                    seen.add(n)
                    q.append(n)
                    if len(seen) > 4:
                        return False
        return True

    def site(self, c):
        """goal(cell): two stone cells straight ahead whose other neighbours cannot be walked; gives the direction."""
        st = self.ids["stone"]
        for dx, dy in D4:
            b, a = (c[0] + dx, c[1] + dy), (c[0] + 2 * dx, c[1] + 2 * dy)
            if not (0 <= a[0] < 64 and 0 <= a[1] < 64):
                continue
            if self.w._mat_map[b] != st or self.w._mat_map[a] != st:
                continue
            px, py = dy, dx
            rest = [(a[0] + dx, a[1] + dy), (a[0] + px, a[1] + py), (a[0] - px, a[1] - py),
                    (b[0] + px, b[1] + py), (b[0] - px, b[1] - py)]
            if all(self.blocked(x) for x in rest):
                return (dx, dy)
        return None

    def shelter(self):
        p, inv = self.p, self.p.inventory
        me, face = tuple(int(v) for v in p.pos), tuple(int(v) for v in p.facing)
        if self.sealed():
            return SLEEP if inv["energy"] < 9 and not self.ng.get("energy") else NOOP
        if not inv["wood_pickaxe"]:
            return None
        if self.shel is None or self.shel_left <= 0:
            self.shel, self.shel_left = self.find_site(), 90
            if self.shel is None:
                return None
        self.shel_left -= 1
        o, d = self.shel
        b, a = (o[0] + d[0], o[1] + d[1]), (o[0] + 2 * d[0], o[1] + 2 * d[1])
        back = (-d[0], -d[1])
        st = self.ids["stone"]
        if me == o:
            if self.w._mat_map[b] == st:
                return DO if face == d else MOVE[d]
            return MOVE[d]
        if me == b:
            if self.w._mat_map[a] == st:
                return DO if face == d else MOVE[d]
            if face == back:
                return P_STONE if inv["stone"] > 0 else None
            return MOVE[d]
        if me == a:
            return MOVE[back]
        r = self.path(lambda c: c == o or None)
        if r is None or r[0] is None:
            self.shel = None
            return None
        return MOVE[r[0]]

    def trysleep(self, light):
        """Card 211: one try of sleep by day, in a place the script would not choose. None when no try is under way."""
        p, inv, rng = self.p, self.p.inventory, self.rng
        me, face = tuple(int(v) for v in p.pos), tuple(int(v) for v in p.facing)
        T = self.trs
        if T is None:
            self.try_cool = getattr(self, "try_cool", 0) - 1
            if self.night or light < 0.6 or inv["energy"] > self.try_at or rng.random() > TRYSLEEP or self.try_cool > 0:
                return None
            if (TRYPAIR or RETRY) and min(inv["food"], inv["drink"]) <= 5:      # card 211.1: a try waits in place, so it starts fed and watered
                return None
            if TRYPAIR:
                T = self.trs = dict(mode="pair", left=330, stage=0, naps=0)
            elif RETRY:                                           # card 211's places without the sealed room
                T = self.trs = dict(mode=str(rng.choice(TRYMODES[:6], p=[0.25, 0.1875, 0.125, 0.1875, 0.125, 0.125])), left=100, stage=0, more=int(rng.integers(1, RETRY + 1)))
            else:
                T = self.trs = dict(mode=str(rng.choice(TRYMODES, p=[0.2, 0.15, 0.1, 0.15, 0.1, 0.1, 0.2])), left=100, stage=0)
        T["left"] -= 1
        if T.get("slept"):                                        # awake again
            if T["mode"] == "pair" and T["naps"] < 6:             # the same room again, with the stone on its opening changed
                T["slept"], T["w"] = False, 0
            elif T.get("more", 0) > 0:                            # card 211.1: one change, then sleep here again
                T["more"] -= 1
                T["mode"], T["slept"], T["left"], T["home"], T["plan"], T["w"] = "again", False, 160, me, None, 0
            else:
                self.trs, self.try_at = None, (8 if TRYPAIR or RETRY else int(rng.integers(4, 8)))
                return None
        if light < 0.6 or T["left"] <= 0 or ((TRYPAIR or RETRY) and min(inv["food"], inv["drink"]) <= 3):   # a try starts by day or not at all
            self.trs = None
            return None

        def sleep(code=None):
            T["slept"] = True
            self.trymode = code or 1 + TRYMODES.index(T["mode"])
            return SLEEP
        mode = T["mode"]
        if mode == "again":
            return self.again(T, me, face, sleep)
        if (mode.startswith("room") or mode == "pair") and "site" not in T:
            T["site"] = self.find_site() if inv["wood_pickaxe"] else None
            if T["site"] is None and mode == "pair":
                self.trs, self.try_cool = None, 40
                return None
            if T["site"] is None:
                mode = T["mode"] = "here"
        if mode == "here":
            return sleep()
        if mode in ("front1", "front2"):
            if T["stage"] == 0:
                T["stage"] = 1
                if inv["stone"] > 0 and self.free((me[0] + face[0], me[1] + face[1])):
                    return P_STONE
            if mode == "front1" or T["stage"] >= 4:
                return sleep()
            if T["stage"] == 1:                                   # a second stone on a side: step off the other side and back, to face it
                qs = [q for q in ((face[1], face[0]), (-face[1], -face[0]))
                      if self.free((me[0] - q[0], me[1] - q[1])) and self.free((me[0] + q[0], me[1] + q[1]))]
                if not qs or inv["stone"] < 1:
                    return sleep()
                T["q"], T["home"], T["stage"] = qs[rng.integers(len(qs))], me, 2
                return MOVE[(-T["q"][0], -T["q"][1])]
            if T["stage"] == 2:
                T["stage"] = 3
                return MOVE[T["q"]]
            T["stage"] = 4
            if me == T["home"] and face == T["q"] and self.free((me[0] + face[0], me[1] + face[1])):
                return P_STONE
            return sleep()
        o, d = T["site"]
        b, a = (o[0] + d[0], o[1] + d[1]), (o[0] + 2 * d[0], o[1] + 2 * d[1])
        back, st = (-d[0], -d[1]), self.ids["stone"]
        if me == o:
            return (DO if face == d else MOVE[d]) if self.w._mat_map[b] == st else MOVE[d]
        if me == b:
            if mode == "room1":
                return sleep()                                    # one cell in, open behind
            if self.w._mat_map[a] == st:
                return DO if face == d else MOVE[d]
            if mode == "room2b":
                return sleep()                                    # two cells dug, open behind
            if mode == "room2a":
                return MOVE[d]
            if mode == "pair":
                if face != back:
                    return MOVE[d]                                # to the far cell; coming back the agent faces the opening
                shut = self.w._mat_map[o] == st
                if T["naps"] == 0:
                    if "first_shut" not in T:
                        T["first_shut"] = bool(rng.random() < 0.5)
                    if T["first_shut"] and not shut:
                        if inv["stone"] > 0 and self.free(o):
                            return P_STONE
                        T["first_shut"] = False
                    T["naps"], T["was_shut"] = 1, shut
                    return sleep(10 if shut else 8)               # 8 open first, 10 sealed first
                T["w"] = T.get("w", 0) + 1
                if inv["energy"] > 8 or T["w"] < 15:
                    return NOOP                                   # wait until sleep is possible again, and at least 15 steps
                if shut == T["was_shut"]:                         # the one change: the stone on the opening
                    if shut:
                        return DO
                    return P_STONE if inv["stone"] > 0 and self.free(o) else NOOP
                T["naps"], T["was_shut"] = T["naps"] + 1, shut
                return sleep(9 if shut else 11)                   # 9 sealed after open, 11 open after sealed
            if T.get("walled"):
                return sleep()
            if face == back:
                T["walled"] = True
                return P_STONE if inv["stone"] > 0 and self.free(o) else sleep()
            return MOVE[d]
        if me == a:
            return sleep() if mode == "room2a" else MOVE[back]
        r = self.path(lambda c: c == o or None)
        if r is None or r[0] is None:
            T["mode"] = "here"
            return sleep()
        return MOVE[r[0]]

    def again(self, T, me, face, sleep):
        """Card 211.1: change one token beside the place just slept in, by an effect the agent knows, and sleep there again.
        The change is drawn at random from those that can be made from this cell: dig a stone neighbour; put a stone on a
        free neighbour (which the agent can face only by stepping off the opposite side and back); or none."""
        inv, rng, st = self.p.inventory, self.rng, self.ids["stone"]
        T["w"] = T.get("w", 0) + 1
        if (inv["energy"] > 8 or T["w"] < 15) and T["plan"] is None:
            return NOOP if me == T["home"] else self.quit_try()
        if T["plan"] is None:
            if me != T["home"]:
                self.trs = None
                return None
            opts = [("none", None)]
            for q in D4:
                x, y = (me[0] + q[0], me[1] + q[1]), (me[0] - q[0], me[1] - q[1])
                if not (0 <= x[0] < 64 and 0 <= x[1] < 64):
                    continue
                if self.w._mat_map[x] == st and inv["wood_pickaxe"]:
                    opts.append(("dig", q))
                elif self.free(x) and self.free(y) and inv["stone"] > 0:
                    opts.append(("place", q))
            kind, q = opts[rng.integers(len(opts))]
            T["kind"], T["q"] = kind, q
            T["plan"] = [] if kind == "none" else ["turn", "do"] if kind == "dig" else ["off", "back", "put"]
        if not T["plan"]:
            return sleep(dict(none=12, place=13, dig=14)[T["kind"]])     # 12 no change, 13 after a placed stone, 14 after a dug stone
        q, step = T["q"], T["plan"][0]
        if step == "turn":
            T["plan"].pop(0)
            if face != q:
                return MOVE[q]
            step = T["plan"][0]
        if step == "do":
            T["plan"].pop(0)
            return DO if me == T["home"] and face == q else self.quit_try()
        if step == "off":
            T["plan"].pop(0)
            return MOVE[(-q[0], -q[1])] if self.free((me[0] - q[0], me[1] - q[1])) else self.quit_try()
        if step == "back":
            T["plan"].pop(0)
            return MOVE[q] if me == (T["home"][0] - q[0], T["home"][1] - q[1]) and self.free(T["home"]) else self.quit_try()
        T["plan"].pop(0)
        if me == T["home"] and face == q and self.free((me[0] + q[0], me[1] + q[1])) and inv["stone"] > 0:
            return P_STONE
        return self.quit_try()

    def quit_try(self):
        self.trs = None
        return None

    def find_site(self):
        s = tuple(int(v) for v in self.p.pos)
        seen, q = {s}, deque([(s, 0)])
        while q:
            c, dist = q.popleft()
            d = self.site(c)
            if d:
                return c, d
            if dist >= 45:
                continue
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if n not in seen and self.free(n):
                    seen.add(n)
                    q.append((n, dist + 1))
        return None

    def way_out(self):
        """By day inside a walled cell: dig the stone in front, or turn to a stone neighbour."""
        me, face = tuple(int(v) for v in self.p.pos), tuple(int(v) for v in self.p.facing)
        st = self.ids["stone"]
        opts = [d for d in D4 if 0 <= me[0] + d[0] < 64 and 0 <= me[1] + d[1] < 64 and self.w._mat_map[(me[0] + d[0], me[1] + d[1])] == st]
        if not opts:
            return None
        return DO if face in opts else MOVE[opts[0]]

    # ---- the map (truth) ----
    def free(self, c):
        return 0 <= c[0] < 64 and 0 <= c[1] < 64 and self.w._mat_map[c] in self.walk and self.w._obj_map[c] == 0

    def path(self, goal, maxd=45):
        """Breadth-first over free cells from the player to the nearest cell where goal(cell) is true: the first move."""
        s = tuple(int(v) for v in self.p.pos)
        prev, q = {s: None}, deque([(s, 0)])
        while q:
            c, d = q.popleft()
            g = goal(c)
            if g:
                while prev[c] is not None and prev[c] != s:
                    c = prev[c]
                return (None if c == s else (c[0] - s[0], c[1] - s[1])), g, d
            if d >= maxd:
                continue
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if n not in prev and self.free(n):
                    prev[n] = c
                    q.append((n, d + 1))
        return None

    def beside(self, mat=None, kind=None):
        """goal(cell): a 4-neighbour holds the material or the object kind; gives the direction to face."""
        mid = self.ids[mat] if mat else None

        def goal(c):
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < 64 and 0 <= n[1] < 64):
                    continue
                if mid is not None and self.w._mat_map[n] == mid and self.w._obj_map[n] == 0:
                    return (dx, dy)
                if kind is not None and type(self.w[n][1]).__name__ == kind:
                    return (dx, dy)
            return None
        return goal

    def around(self, *mats):
        """goal(cell): every named material lies in the 3 x 3 block round the cell (what `make` needs)."""
        mids = [self.ids[m] for m in mats]

        def goal(c):
            blk = self.w._mat_map[max(c[0] - 1, 0):c[0] + 2, max(c[1] - 1, 0):c[1] + 2]
            return all((blk == m).any() for m in mids)
        return goal

    def use(self, mat=None, kind=None):
        """Walk beside the nearest one and press do, facing it."""
        r = self.path(self.beside(mat, kind))
        if r is None:
            return None
        step, face, _ = r
        if step is not None:
            return MOVE[step]
        if tuple(self.p.facing) != face:
            return MOVE[face]                              # the target cell is not free, so this only turns
        return DO

    def at(self, goal, action):
        r = self.path(goal)
        if r is None:
            return None
        return MOVE[r[0]] if r[0] is not None else action

    def place(self, action, near=None):
        """Place into the faced cell if it takes the block; otherwise step somewhere to face another cell."""
        if near is not None:
            r = self.path(self.around(near))
            if r is None:
                return None
            if r[0] is not None:
                return MOVE[r[0]]
        f = (int(self.p.pos[0] + self.p.facing[0]), int(self.p.pos[1] + self.p.facing[1]))
        if self.free(f):
            return action
        ok = [d for d in D4 if self.free((int(self.p.pos[0]) + d[0], int(self.p.pos[1]) + d[1]))]
        return MOVE[ok[self.rng.integers(len(ok))]] if ok else None

    def seen_near(self, mat, r=22):
        x, y = int(self.p.pos[0]), int(self.p.pos[1])
        return (self.w._mat_map[max(x - r, 0):x + r, max(y - r, 0):y + r] == self.ids[mat]).any()

    def stroll(self, lo=6, hi=18):
        """A reachable cell some way off, to walk to."""
        s = tuple(int(v) for v in self.p.pos)
        seen, q, pool = {s}, deque([(s, 0)]), []
        while q:
            c, d = q.popleft()
            if lo <= d <= hi:
                pool.append(c)
            if d >= hi:
                continue
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if n not in seen and self.free(n):
                    seen.add(n)
                    q.append((n, d + 1))
        return pool[self.rng.integers(len(pool))] if pool else None

    # ---- one decision ----
    def act(self):
        p, inv, rng = self.p, self.p.inventory, self.rng
        if any(inv[k] > self.last_inv[k] for k in inv if k not in ("health", "food", "drink", "energy")):
            self.marks.append(tuple(int(v) for v in p.pos))        # a place where something was gained
            if rng.random() < 0.45 and len(self.marks) > 1:
                self.walk_to, self.walk_left = self.marks[rng.integers(len(self.marks) - 1)], 70
        self.last_inv = dict(inv)
        for k in self.zero:
            self.zero[k] = self.zero[k] + 1 if inv[k] == 0 else 0
        if p.sleeping:
            return NOOP, True
        for d in D4:                                               # an adjacent zombie: face it and hit
            if type(self.w[(int(p.pos[0]) + d[0], int(p.pos[1]) + d[1])][1]).__name__ == "Zombie":
                return (DO if tuple(p.facing) == d else MOVE[d]), True
        light = self.w.daylight
        zombie_near = any(type(o).__name__ == "Zombie" and abs(o.pos - p.pos).sum() <= 5 for o in self.w.objects)
        out_at = 0.8 if zombie_near else max(self.dusk, 0.5) + 0.06
        self.night = light < self.dusk or (self.night and light < out_at)
        if TRYSLEEP:
            a = self.trysleep(light)
            if a is not None:
                return a, True
        if self.night:
            a = self.shelter()
            if a is not None:
                return a, True
        else:
            self.shel = None
            if self.sealed():
                a = self.way_out()
                if a is not None:
                    return a, True
        if rng.random() < EPS:
            a = int(rng.choice([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]))
            if a in (LEFT, RIGHT, UP, DOWN):
                d = D4[a - 1]
                n = (int(p.pos[0]) + d[0], int(p.pos[1]) + d[1])
                if 0 <= n[0] < 64 and 0 <= n[1] < 64 and self.w._mat_map[n] == self.ids["lava"]:
                    a = NOOP
            return a, False
        a = self.plan()
        if a is None:
            c = self.stroll()
            if c is not None:
                self.walk_to, self.walk_left = c, 40
            a = int(rng.integers(1, 5))
        return a, True

    def plan(self):
        p, inv, rng = self.p, self.p.inventory, self.rng
        prep = 100 <= self.e._step % 300 < 150                        # before dusk: fill up
        self.drinking = inv["drink"] <= (6 if prep else 3) or (self.drinking and inv["drink"] < 9)
        if self.ng.get("drink"):
            self.drinking = self.zero["drink"] >= self.ng_wait["drink"] or (self.drinking and inv["drink"] < self.ng_fill["drink"])
        if self.drinking:
            a = self.use(mat="water")
            if a is not None:
                return a
        self.eating = inv["food"] <= (6 if prep else 4) or (self.eating and inv["food"] < 8)
        if self.ng.get("food"):
            self.eating = self.zero["food"] >= self.ng_wait["food"] or (self.eating and inv["food"] < self.ng_fill["food"])
        if self.eating:
            a = self.use(kind="Cow")
            if a is not None:
                return a
        if (self.zero["energy"] >= self.ng_wait["energy"]) if self.ng.get("energy") else inv["energy"] <= 1:
            return SLEEP
        for mat, tool in (("stone", "wood_pickaxe"), ("coal", "wood_pickaxe"), ("iron", "stone_pickaxe")):
            if self.poke[mat] > 0 and not inv[tool]:       # card 183: tries the script would never make
                a = self.use(mat=mat)
                if a is not None:
                    self.poke[mat] -= a == DO
                    return a
        if REVISIT and self.walk_to is None:                # card 185: leave a place and come back to it
            if self.rev is not None and self.e._step >= self.rev[1]:
                self.walk_to, self.walk_left, self.rev = self.rev[0], 90, None
            elif self.rev is None and rng.random() < REVISIT * (1 if (local(self.e)[1] >= 2).any() else 0.2):
                c = self.stroll(5, 14)
                if c is not None:
                    self.rev = (tuple(int(v) for v in p.pos), self.e._step + int(np.exp(rng.uniform(np.log(6), np.log(260)))) // 2)
                    self.walk_to, self.walk_left = c, 40
        if self.walk_to is not None:
            self.walk_left -= 1
            tgt = self.walk_to
            r = self.path(lambda c: c == tgt or None, maxd=60)
            if r is None or r[0] is None or self.walk_left <= 0:
                self.walk_to = None
            else:
                return MOVE[r[0]]
        table, furn = self.seen_near("table"), self.seen_near("furnace")
        self.wood_run = inv["wood"] < 1 or (self.wood_run and inv["wood"] < 6)
        self.stone_run = inv["stone"] < 1 or (self.stone_run and inv["stone"] < min(self.cost_furn + 2, 9))
        if not table:
            if inv["wood"] < min(self.cost_table + 3, 9):
                return self.use(mat="tree")
            return self.place(P_TABLE)
        if self.wood_run:
            a = self.use(mat="tree")
            if a is not None or inv["wood"] < 1:
                return a
        for tool in ("wood_pickaxe", "wood_sword"):
            if not inv[tool]:
                return self.at(self.around("table"), MAKE[tool])
        if self.stone_run or inv["stone"] < 1:
            a = self.use(mat="stone")
            if a is not None or inv["stone"] < 1:
                return a
        for tool in ("stone_pickaxe", "stone_sword"):
            if not inv[tool]:
                return self.at(self.around("table"), MAKE[tool])
        if not furn:
            if inv["stone"] < self.cost_furn:
                return self.use(mat="stone")
            return self.place(P_FURN, near="table")
        if not inv["iron_pickaxe"]:
            if inv["coal"] < 1:
                return self.use(mat="coal")
            if inv["iron"] < 1:
                return self.use(mat="iron")
            return self.at(self.around("table", "furnace"), MAKE["iron_pickaxe"])
        if inv["diamond"] < 1:
            a = self.use(mat="diamond")
            if a is not None:
                return a
        if len(self.marks) > 1:                                    # all made: walk between remembered places
            self.walk_to, self.walk_left = self.marks[rng.integers(len(self.marks))], 70
        return None


def local(env):
    w, p = env._world, env._player
    mat, obj = np.zeros((7, 9), np.int8), np.zeros((7, 9), np.int8)
    for r in range(7):
        for c in range(9):
            x, y = int(p.pos[0]) - 4 + c, int(p.pos[1]) - 3 + r
            if 0 <= x < 64 and 0 <= y < 64:
                mat[r, c] = w._mat_map[x, y]
                o = w[(x, y)][1]
                if o is not None:
                    obj[r, c] = OBJ.get(type(o).__name__, 8)
    return mat, obj


def job(args):
    import crafter
    from crafter import constants as C
    w, eps = args
    ITEMS, ACH = list(C.items), list(C.achievements)
    out = {k: [] for k in "obs act scripted pos face light sleep mat obj inv ach ep done trymode".split()}
    for ep in eps:
        env = crafter.Env(seed=SEED0 + ep, length=T)
        rng = np.random.default_rng(SEED0 + ep)
        obs = env.reset()
        ex = Explorer(env, rng)
        for t in range(T):
            p = env._player
            m, o = local(env)
            ex.trymode = 0
            a, scripted = ex.act()
            for k, v in (("obs", obs), ("act", a), ("scripted", scripted), ("pos", np.array(p.pos, np.int16)),
                         ("face", np.array(p.facing, np.int8)), ("light", env._world.daylight), ("sleep", p.sleeping),
                         ("mat", m), ("obj", o), ("inv", np.array([p.inventory[k] for k in ITEMS], np.int8)),
                         ("ach", np.array([p.achievements[k] for k in ACH], np.int16)), ("ep", ep), ("trymode", np.int8(ex.trymode))):
                out[k].append(v)
            obs, _, done, _ = env.step(a)
            out["done"].append(done or t == T - 1)
            if done:
                break
    return {k: np.asarray(v) for k, v in out.items()}


if __name__ == "__main__":
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = [(w, list(range(w, N, WORKERS))) for w in range(WORKERS)]
    with get_context("fork").Pool(WORKERS) as pool:
        parts = pool.map(job, chunks)
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(D["ep"], kind="stable")
    D = {k: v[order] for k, v in D.items()}
    D["obs"] = D["obs"].astype(np.uint8); D["act"] = D["act"].astype(np.int8); D["light"] = D["light"].astype(np.float32)
    np.savez_compressed(OUT / f"{NAME}.npz", **D)
    lens = np.bincount(D["ep"])[np.unique(D["ep"])]
    import resource
    print(f"steps {len(D['act'])} episodes {len(lens)} length mean {lens.mean():.0f} min {lens.min()} full {int((lens == T).sum())}"
          f" | night share (light < 0.3) {float((D['light'] < 0.3).mean()):.3f} asleep {float(D['sleep'].mean()):.3f}"
          f" scripted {float(D['scripted'].mean()):.2f} | {time.time() - t0:.0f} s,"
          f" peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB (parent)", flush=True)
    from crafter import constants as C
    last = np.r_[np.flatnonzero(np.diff(D["ep"]) != 0), len(D["ep"]) - 1]
    tot = D["ach"][last]
    print("episodes with each achievement:", {k: int((tot[:, i] > 0).sum()) for i, k in enumerate(C.achievements) if (tot[:, i] > 0).any()})
