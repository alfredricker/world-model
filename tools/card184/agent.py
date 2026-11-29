"""Card 184: an agent that chains backward over card 183's statements, reads card 182's token memory for the places it
needs, and checks the chain forward one statement at a time before acting.

The planner sees only tokens: the 62 world tokens of the view and the 18 body tokens (card 181's encoder), the memory's
tokens with the head's belief that each is still there (card 182.1), and the statements (card 183). Declared, not
learned: the pose with its facing, and walking to a chosen cell (path-finding on the true map, as card 181's recorder).
"""
from collections import deque

import numpy as np
import torch

import common as K

M62 = np.ones((7, 9), bool); M62[3, 4] = False
RC = np.argwhere(M62)
IDX62 = -np.ones((7, 9), int); IDX62[M62] = np.arange(62)
NEAR1 = [IDX62[r, c] for r in range(2, 5) for c in range(3, 6) if (r, c) != (3, 4)]
NEAR2 = [IDX62[r, c] for r in range(1, 6) for c in range(2, 7) if (r, c) != (3, 4)]
NOOP, LEFT, RIGHT, UP, DOWN, DO = range(6)
MOVE = {(-1, 0): LEFT, (1, 0): RIGHT, (0, -1): UP, (0, 1): DOWN}
D4 = list(MOVE)
OBJ = dict(Player=1, Cow=2, Zombie=3, Skeleton=4, Arrow=5, Plant=6, Fence=7)
NEG = -10 ** 6


class Percept:
    """Frame -> 62 world tokens, 18 body tokens, and the world tiles' pixels (for the memory's calm test)."""

    def __init__(self, seed, oracle, items):
        self.oracle, self.items = oracle, items
        if not oracle:
            sd = torch.load(K.RUNS / f"enc_b_s{seed}.pt", map_location="cpu")
            self.W = [(sd[f"net.{i}.weight"].numpy().T.copy(), sd[f"net.{i}.bias"].numpy()) for i in (0, 2, 4)]

    def __call__(self, env, obs):
        w, h = K.tiles(obs[None])
        px = w[0][M62].reshape(62, 147)
        if self.oracle:                                 # the gate's upper bound: true classes and counts
            p, wd = env._player, env._world
            cls = np.zeros(62, int)
            for i, (r, c) in enumerate(RC):
                x, y = int(p.pos[0]) - 4 + c, int(p.pos[1]) - 3 + r
                if 0 <= x < 64 and 0 <= y < 64:
                    o = wd[(x, y)][1]
                    cls[i] = 12 + OBJ.get(type(o).__name__, 8) if o is not None else wd._mat_map[x, y]
            Zb = np.zeros((18, 10), np.float32)
            Zb[np.arange(16), np.clip([p.inventory[k] for k in self.items], 0, 9)] = 1
            return np.eye(20, dtype=np.float32)[cls], Zb, px
        x = np.concatenate([px, h[0].reshape(18, 147)]).astype(np.float32) / 255
        for i, (W, b) in enumerate(self.W):
            x = x @ W + b
            if i < 2:
                x = np.maximum(x, 0)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        return x[:62], x[62:], px


class Mem:
    """Card 182's memory, one step at a time: per world cell the last calm token and the last token of any clarity,
    each written when two looks in a row agree."""

    def __init__(self, d, tau, boil, head):
        self.tau, self.boil, self.head = tau, boil, head
        self.tl = np.full((2, 64, 64), NEG, np.int64)
        self.zl = np.zeros((2, 64, 64, d), np.float32)
        self.tp = np.full((64, 64), NEG, np.int64)
        self.zp = np.zeros((64, 64, d), np.float32)
        self.px = np.zeros((64, 64, 147), np.int16)
        self.view = None

    def update(self, pos, Z, px, t, asleep):
        x, y = int(pos[0]) - 4 + RC[:, 1], int(pos[1]) - 3 + RC[:, 0]
        inb = (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
        xs, ys, z, p = x[inb], y[inb], Z[inb], px[inb].astype(np.int16)
        self.view = (xs, ys, z)
        if asleep:
            return
        prev = self.tp[xs, ys] == t - 1
        ok = prev & (np.linalg.norm(z - self.zp[xs, ys], axis=-1) < self.tau)
        okc = ok & (np.abs(p - self.px[xs, ys]).mean(-1) < self.boil)
        self.zl[0, xs[okc], ys[okc]] = z[okc]; self.tl[0, xs[okc], ys[okc]] = t
        self.zl[1, xs[ok], ys[ok]] = z[ok]; self.tl[1, xs[ok], ys[ok]] = t
        self.zp[xs, ys] = z; self.tp[xs, ys] = t; self.px[xs, ys] = p

    def tokens(self, t, mode):
        """Every token the planner may use: cells (m, 2), tokens (m, d), belief that each is still there (m,)."""
        xs, ys, z = self.view
        cells, Z, P = [np.stack([xs, ys], 1)], [z], [np.ones(len(xs), np.float32)]
        if mode != "memoryless":
            has = self.tl[1] > NEG // 2
            has[xs, ys] = False                         # what is in view now is read from the view
            hc = self.tl[0] > NEG // 2
            mx, my = np.nonzero(has)
            if len(mx):
                c = hc[mx, my]
                zr = np.where(c[:, None], self.zl[0, mx, my], self.zl[1, mx, my])
                dt = t - np.where(c, self.tl[0, mx, my], self.tl[1, mx, my])
                p = np.ones(len(mx), np.float32) if (self.head is None or mode == "nodrift") else self.head(zr, dt, c)
                cells.append(np.stack([mx, my], 1)); Z.append(zr); P.append(p)
        return np.concatenate(cells), np.concatenate(Z), np.concatenate(P)


def load_head(path):
    ck = torch.load(path, map_location="cpu")
    sd = ck["head"]
    L = [(sd[k + ".weight"].numpy().T.copy(), sd[k + ".bias"].numpy()) for k in ("body.0", "body.2", "same")]

    def head(z, dt, calm):
        l = np.log1p(np.maximum(dt, 1).astype(np.float32))[:, None]
        x = np.concatenate([z, l / 6, np.sin(l), np.cos(l), calm[:, None].astype(np.float32)], -1)
        x = np.maximum(x @ L[0][0] + L[0][1], 0)
        x = np.maximum(x @ L[1][0] + L[1][1], 0)
        return (1 / (1 + np.exp(-(x @ L[2][0] + L[2][1]))))[:, 0].astype(np.float32)
    return head, ck["tau"], ck["boil"]


class Agent:
    def __init__(self, env, percept, mem, stm, mode, goal, rng, revise="block", support=None):
        self.env, self.w, self.p = env, env._world, env._player
        self.percept, self.mem, self.mode, self.goal, self.rng = percept, mem, mode, goal, rng
        self.S = [dict(S, conds=list(S["conds"]), sup=(support[i] if support else None)) for i, S in enumerate(stm["statements"])]
        self.sp, self.revise, self.revisions = stm.get("spoiler"), revise, []
        from crafter import constants as C
        self.walk = [self.w._mat_ids[m] for m in C.walkable]
        self.t, self.skip, self.block, self.fails = 0, set(), {}, {}
        self.wander, self.wleft, self.last, self.last_Zb = None, 0, None, None
        self.plan_ms, self.kinds = [], []

    # ---- declared System 1: walking on the true map
    def free(self, c):
        return 0 <= c[0] < 64 and 0 <= c[1] < 64 and self.w._mat_map[c] in self.walk and self.w._obj_map[c] == 0

    def path(self, goal, maxd=60):
        s = tuple(int(v) for v in self.p.pos)
        prev, q = {s: None}, deque([(s, 0)])
        while q:
            c, d = q.popleft()
            if goal(c):
                if c == s:
                    return "here"
                while prev[c] != s:
                    c = prev[c]
                return (c[0] - s[0], c[1] - s[1])
            if d >= maxd:
                continue
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if n not in prev and self.free(n):
                    prev[n] = c
                    q.append((n, d + 1))
        return None

    def nav(self, tgt, region):
        def ok(c):
            dx, dy = abs(tgt[0] - c[0]), abs(tgt[1] - c[1])
            if region == "front":
                return dx + dy == 1
            if region == "view":
                return dx <= 4 and dy <= 3 and c != tgt
            return max(dx, dy) <= (1 if region == "near1" else 2) and c != tgt
        r = self.path(ok)
        if r is None:
            return None
        if r == "here":
            d = (int(np.sign(tgt[0] - self.p.pos[0])), int(np.sign(tgt[1] - self.p.pos[1])))
            return MOVE[d] if region == "front" and d in MOVE and tuple(self.p.facing) != d else NOOP
        return MOVE[r]

    def explore(self):
        s = tuple(int(v) for v in self.p.pos)
        if self.wander is None or self.wleft <= 0 or self.wander == s:
            for _ in range(30):
                c = (s[0] + int(self.rng.integers(-14, 15)), s[1] + int(self.rng.integers(-14, 15)))
                if abs(c[0] - s[0]) + abs(c[1] - s[1]) >= 6 and self.free(c):
                    self.wander, self.wleft = c, 25
                    break
        self.wleft -= 1
        tgt = self.wander
        r = self.path(lambda c: c == tgt) if tgt else None
        if r is None or r == "here":
            self.wander = None
            return MOVE[D4[int(self.rng.integers(4))]]
        return MOVE[r]

    # ---- statements
    @staticmethod
    def hb(c, tok):
        if "support" in c:                              # a condition added live: the slot shows a token seen at the successes
            d = np.linalg.norm(np.atleast_2d(tok)[:, None] - c["support"][None], axis=-1).min(1) < 0.02
            return d if np.ndim(tok) > 1 else bool(d[0])
        return tok @ c["w"] + c["b"] >= c["thr"]

    def now(self, c, Zw):
        f = self.p.facing
        idx = [IDX62[3 + f[1], 4 + f[0]]] if c["where"] == "front" else NEAR1 if c["where"] == "near1" else NEAR2 if c["where"] == "near2" else list(range(62))
        return bool(self.hb(c, Zw[idx]).any())

    @staticmethod
    def apply(S, Zb):
        Zb = Zb.copy()
        for slot, bef, aft in S["body"]:
            d = np.linalg.norm(bef - Zb[slot], axis=1)
            if d.min() < 0.02:
                Zb[slot] = aft[int(d.argmin())]
        return Zb

    def producers_body(self, c):
        out = [S for S in self.S if any(slot == c["where"] and (~self.hb(c, bef) & self.hb(c, aft)).any() for slot, bef, aft in S["body"])]
        return sorted(out, key=lambda S: -(S["reliability"] or 0))

    def producers_goal(self):
        slot, G = self.goal
        isg = lambda T: (np.linalg.norm(T[:, None] - G[None], axis=-1) < 0.02).any(1)
        out = [S for S in self.S if any(s == slot and (~isg(bef) & isg(aft)).any() for s, bef, aft in S["body"])]
        return sorted(out, key=lambda S: -(S["reliability"] or 0))

    def producers_world(self, c):
        out = [S for S in self.S if S["front_after"] is not None and self.hb(c, S["front_after"])]
        return sorted(out, key=lambda S: -(S["reliability"] or 0))

    def goal_met(self, Zb):
        slot, G = self.goal
        return bool(np.linalg.norm(G - Zb[slot], axis=1).min() < 0.02)

    def target(self, c, toks):
        cells, Z, P = toks
        pos = np.array(self.p.pos, int)
        ok = self.hb(c, Z) & ~((cells == pos).all(1))
        if self.skip:
            ok &= np.array([tuple(x) not in self.skip for x in cells])
        if not ok.any():
            return None
        cand = cells[ok]
        val = P[ok] / (1 + np.abs(cand - pos).sum(1))
        if self.sp is not None and self.mode not in ("backonly",):         # forward check for spoilers near the place
            hz = Z @ self.sp["w"] + self.sp["b"] >= 0
            if hz.any():
                near = np.abs(cand[:, None] - cells[hz][None]).max(-1) <= 3
                val = val * (1 - (near * P[hz][None]).max(1))
        return tuple(int(v) for v in cand[int(val.argmax())])

    def fire(self, S, Zb, Zw, toks, stack, depth):
        """What to do now so that statement S can fire: the first unmet condition decides."""
        if depth > 6 or any(S is x for x in stack) or self.block.get(id(S), -1) > self.t:
            return None
        stack = stack + [S]
        for c in S["conds"]:
            if c["kind"] == "body" and not self.hb(c, Zb[c["where"]]):
                for Pn in self.producers_body(c):
                    r = self.fire(Pn, Zb, Zw, toks, stack, depth + 1)
                    if r is not None:
                        return r
                return None
        for c in S["conds"]:
            if c["kind"] != "world" or self.now(c, Zw):
                continue
            tgt = self.target(c, toks)
            if tgt is not None:
                return ("nav", tgt, c["where"], stack)
            for Pn in self.producers_world(c):
                r = self.fire(Pn, Zb, Zw, toks, stack, depth + 1)
                if r is not None:
                    return r
            return ("explore", None, None, stack)
        return ("act", S["action"], None, stack)

    def forward(self, stack, Zb):
        """Run the chain forward on the body tokens, one statement at a time: the first body condition a later
        statement will lack once the earlier ones have fired."""
        sim = Zb.copy()
        for X in reversed(stack):
            for c in X["conds"]:
                if c["kind"] == "body" and not self.hb(c, sim[c["where"]]):
                    return c
            sim = self.apply(X, sim)
        return None

    def plan(self, Zb, Zw, toks):
        for G in self.producers_goal():
            r = self.fire(G, Zb, Zw, toks, [], 0)
            if r is None:
                continue
            if self.mode != "backonly":                                   # whatever the next move is, the chain is checked forward first
                c = self.forward(r[3], Zb)
                if c is not None:
                    for Pn in self.producers_body(c):
                        r2 = self.fire(Pn, Zb, Zw, toks, [], 0)
                        if r2 is not None:
                            return r2
            return r
        return ("explore", None, None, [])

    def act(self, obs):
        import time
        Zw, Zb, px = self.percept(self.env, obs)
        self.mem.update(self.p.pos, Zw, px, self.t, self.p.sleeping)
        toks = self.mem.tokens(self.t, self.mode)
        if self.last is not None and self.last[0] == "act":               # surprise: the statement fired and nothing changed
            S = self.last[3][-1]
            if np.abs(Zb - self.last_Zb).max() < 1e-4 and S["body"]:
                self.fails[id(S)] = self.fails.get(id(S), 0) + 1
                if self.fails[id(S)] >= 2:
                    self.fails[id(S)] = 0
                    if not self.revise_statement(S, self.last_Zb):
                        self.block[id(S)] = self.t + 15
            else:
                self.fails[id(S)] = 0
        t0 = time.perf_counter()
        r = self.plan(Zb, Zw, toks)
        self.plan_ms.append(1000 * (time.perf_counter() - t0))
        if r[0] == "act":
            a = r[1]
        elif r[0] == "nav":
            a = self.nav(r[1], r[2])
            if a is None:
                self.skip.add(r[1])
                a = self.explore()
        else:
            a = self.explore()
        self.kinds.append(r[0])
        self.last, self.last_Zb = r, Zb
        self.t += 1
        return int(a)

    def revise_statement(self, S, Zb):
        """Card 184.1. The statement fired with every stated condition met and nothing changed. Suspect each body slot
        whose token now was never seen at the statement's recorded successes and which some statement can change into
        one that was; take the slot that most of the statement's unexplained recorded failures also had outside those
        tokens, and add "the slot shows a token seen at the successes" as a condition. The next try tests it."""
        if self.revise == "block" or S["sup"] is None:
            return False
        sup, used = S["sup"], {c["where"] for c in S["conds"] if c["kind"] == "body"}
        cands = []
        for k in range(len(Zb)):
            if k in used or not len(sup["support"][k]):
                continue
            c = dict(kind="body", where=k, support=sup["support"][k], live=True)
            if not self.hb(c, Zb[k]) and self.producers_body(c):
                cands.append((sup["lack"][k], c))
        if not cands:
            return False
        if self.revise == "random":
            c = cands[int(self.rng.integers(len(cands)))][1]
        else:
            c = max(cands, key=lambda x: x[0])[1]
        S["conds"].append(c)
        self.revisions.append((S["name"], int(c["where"])))
        return True

    def watch(self, obs):
        """A scripted step before control is handed over: perceive and remember, do not plan."""
        Zw, Zb, px = self.percept(self.env, obs)
        self.mem.update(self.p.pos, Zw, px, self.t, self.p.sleeping)
        self.t += 1
