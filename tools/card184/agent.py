"""Card 184: an agent that chains backward over card 183's statements, reads card 182's token memory for the places it
needs, and checks the chain forward one statement at a time before acting.

The planner sees only tokens: the 62 world tokens of the view and the 18 body tokens (card 181's encoder), the memory's
tokens with the head's belief that each is still there (card 182.1), and the statements (card 183). Declared, not
learned: the pose with its facing, and walking to a chosen cell (path-finding on the true map, as card 181's recorder).
"""
import heapq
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


def ring_tables(H=3):
    """Card 185. A sighting at p says a like token is within 0, 2 or 4 cells of p. For a place at offset (dx, dy) from p:
    the share of each ring's cells (the cell itself, 1-2 away, 3-4 away) that lie within H of the place."""
    g = np.arange(-4, 5)
    a, b = np.meshgrid(g, g, indexing="ij")
    ch = np.maximum(np.abs(a), np.abs(b))
    T = np.zeros((3, 17, 17), np.float32)
    for dx in range(-8, 9):
        for dy in range(-8, 9):
            within = np.maximum(np.abs(a - dx), np.abs(b - dy)) <= H
            T[:, dx + 8, dy + 8] = [within[ch == 0].mean(), within[(ch >= 1) & (ch <= 2)].mean(), within[ch >= 3].mean()]
    return T


RING = ring_tables()


def hazard_tables(k):
    """Card 187. k[d]: how much a flagged token hurts at Chebyshev distance d = 0..4 (measured from recorded play).
    KT: that kernel around a token seen now. RK: the same for a sighting, whose token is believed within 0, 1-2 or 3-4
    cells of where it was seen: for a place at offset (dx, dy), the kernel averaged over each ring's cells."""
    k = np.asarray(k, np.float32)
    g = np.arange(-4, 5)
    a, b = np.meshgrid(g, g, indexing="ij")
    ch = np.maximum(np.abs(a), np.abs(b))
    KT = k[ch]
    RK = np.zeros((3, 17, 17), np.float32)
    for dx in range(-8, 9):
        for dy in range(-8, 9):
            d = np.maximum(np.abs(a - dx), np.abs(b - dy))
            v = np.where(d <= 4, k[np.minimum(d, 4)], 0.0)
            RK[:, dx + 8, dy + 8] = [v[ch == 0].mean(), v[(ch >= 1) & (ch <= 2)].mean(), v[ch >= 3].mean()]
    return KT, RK


def load_rhead(path):
    """Card 185's region head: (tokens, steps since the sighting) -> belief that a like token is within 0, 2, 4 cells."""
    sd = torch.load(path, map_location="cpu")["head"]
    L = [(sd[k + ".weight"].numpy().T.copy(), sd[k + ".bias"].numpy()) for k in ("body.0", "body.2", "out")]

    def rhead(z, dt):
        l = np.log1p(np.maximum(dt, 1).astype(np.float32))[:, None]
        x = np.concatenate([z, l / 6, np.sin(l), np.cos(l)], -1)
        x = np.maximum(x @ L[0][0] + L[0][1], 0)
        x = np.maximum(x @ L[1][0] + L[1][1], 0)
        return (1 / (1 + np.exp(-(x @ L[2][0] + L[2][1])))).astype(np.float32)
    return rhead


class Mem:
    """Card 182's memory, one step at a time: per world cell the last calm token and the last token of any clarity,
    each written when two looks in a row agree.
    Card 185 adds sightings: the last look at a cell whose token the region head does not expect to stay on its cell
    (belief under 0.5 that it is there 50 steps on). At most `cap` are kept, the oldest dropped first."""

    def __init__(self, d, tau, boil, head, rhead=None, cap=256):
        self.tau, self.boil, self.head = tau, boil, head
        self.rhead, self.cap, self.B, self.b_max, self.supersede = rhead, cap, {}, 0, True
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
        if self.rhead is not None:
            mv = np.flatnonzero(self.rhead(z, np.full(len(z), 50))[:, 0] < 0.5)
            for k in mv:
                self.B.pop((int(xs[k]), int(ys[k])), None)
                self.B[(int(xs[k]), int(ys[k]))] = (z[k], t)
            while len(self.B) > self.cap:
                self.B.pop(next(iter(self.B)))
            self.b_max = max(self.b_max, len(self.B))

    def sightings(self, t, w, b, nodrift):
        """Sightings the spoiler query flags, each with the belief that a like token is within 0, 2, 4 cells of it now.
        An earlier sighting is dropped once the view answers it: 0.6 of the 9 x 9 cells around it are in view, or a like
        token is in view within 4 cells of it (the same thing seen again, which has its own sighting)."""
        if not self.B:
            return None
        xs, ys, zv = self.view
        cells = np.array(list(self.B), int)
        Zs = np.stack([v[0] for v in self.B.values()])
        old = np.array([v[1] for v in self.B.values()]) < t              # this step's looks are the view itself
        inr = (np.abs(cells[:, None, 0] - xs[None]) <= 4) & (np.abs(cells[:, None, 1] - ys[None]) <= 4)
        disk = (np.minimum(cells + 4, 63) - np.maximum(cells - 4, 0) + 1).prod(1)
        like = (inr & (np.linalg.norm(Zs[:, None] - zv[None], axis=-1) < self.tau)).any(1) if self.supersede else False
        for c in cells[old & ((inr.sum(1) >= 0.6 * disk) | like)]:
            del self.B[tuple(c)]
        if not self.B:
            return None
        cells = np.array(list(self.B), int)
        Z = np.stack([v[0] for v in self.B.values()])
        hz = Z @ w + b >= 0
        if not hz.any():
            return None
        dt = t - np.array([v[1] for v in self.B.values()])[hz]
        return cells[hz], (np.ones((int(hz.sum()), 3), np.float32) if nodrift else self.rhead(Z[hz], dt))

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
    def __init__(self, env, percept, mem, stm, mode, goal, rng, revise="block", support=None, region=None, theta=None, bank=None, hz=None, qb=None):
        # card 188: qb = dict(protos, short, long = risk of each slot's tokens of unexplained pain within 30 and 150 steps, tb, ts)
        # or dict(truth = the tokens of each vital's counts) for the upper bound; None = cr3
        self.qb, self.maint, self.maint_log, self.rest, self.in_maint, self.topping = qb, None, [], False, False, False
        # card 194: urg = None (cr5: the slot being restored is kept until it is safe) | the margin by which another slot's
        # 30-step risk must exceed the current slot's for the agent to turn to it
        # pre = before a statement that takes control away fires, every other slot its body changes must show a safe token
        self.urg, self.mopen, self.switches, self.q_now, self.pre, self.pre_n = None, set(), 0, {}, False, 0
        # card 187: hz = dict(k=hazard by distance, on=interrupt, ti, tr = thresholds to interrupt and to resume, lam=steps a unit
        # of hazard is worth on a path, truth=add every zombie's true position (the upper bound)); None = cr2
        self.hz, self.D, self.flee, self.d_log, self.s1_ms, self.nav_ms, self.onsets = hz, None, False, [], [], [], 0
        if hz is not None:
            self.KT, self.RK = hazard_tables(hz["k"])
            self.D = np.zeros((64, 64), np.float32)
        # card 189: hz["clear"] = wait | approach, hz["sclear"] = index of the statement that clears a spoiler in front,
        # hz["kc"] = retreat steps (of the last 2 kc) after which the agent stops retreating and clears
        self.clear, self.cornered, self.clear_onsets, self.strikes, self.h_last = False, False, 0, 0, env._player.health
        self.fh = deque(maxlen=2 * int(hz["kc"])) if hz is not None and hz.get("clear") else None
        # card 193: hz["dpath"] = a flagged token's hazard reaches a cell only along cells that can be walked;
        # hz["shelter"] = dict(sbar, sbrk = the learned statements that make the front cell unwalkable and walkable again,
        # x = steps with no hazard near before the agent leaves, r = how far a place to close is looked for)
        self.sh, self.Fm, self.d_raw, self.n_flag = (hz.get("shelter") if hz is not None else None), None, 0.0, 0
        self.site, self.site_why, self.calm, self.pain_t, self.no_site, self.in_room = None, None, 0, deque(maxlen=8), -1, False
        self.sh_log, self.room_steps, self.sleep_in, self.sleep_out, self.stuck = [], 0, 0, 0, 0
        # card 195: hz["fc"] = dict(kind = toklag | pix | clock, F = the network, theta = the level that reads "high", fill, leave2)
        # the forecast g = expected share of the next 60 steps with a flagged token in view, averaged over its last 8 values
        self.fc = hz.get("fc") if hz is not None else None
        self.g, self.high, self.g_low, self.g_hist, self.f_hist, self.g_log, self.home, self._src = 0.0, False, 0, deque(maxlen=8), deque(maxlen=13), [], None, []
        self.light_last, self.seeks = None, 0
        # card 186 (revise == "world"): bank = {statement index: conditions confirmed in earlier episodes}
        self.bank = bank if bank is not None else {}
        self.protos, self.tau_w = stm.get("protos"), float(stm.get("tau", 0.6))
        self.again, self.tests = {}, []
        self.tried, self.surprises, self.rollbacks, self.promotions, self.last_Zw, self.last_toks = {}, [], 0, [], None, None
        self.region, self.theta, self.danger_log = region, theta, []       # card 185: None | learned | nodrift | truth
        self.env, self.w, self.p = env, env._world, env._player
        self.percept, self.mem, self.mode, self.goal, self.rng = percept, mem, mode, goal, rng
        self.S = [dict(S, conds=list(S["conds"]) + list(self.bank.get(i, [])), sup=(support[i] if support and i < len(support) else None), i=i, tent=None, rolled=[])
                  for i, S in enumerate(stm["statements"])]
        self.sp, self.revise, self.revisions = stm.get("spoiler"), revise, []
        from crafter import constants as C
        self.walk = [self.w._mat_ids[m] for m in C.walkable]
        self.t, self.skip, self.block, self.fails = 0, set(), {}, {}
        self.wander, self.wleft, self.last, self.last_Zb, self.last_front = None, 0, None, None, None
        self.plan_ms, self.kinds, self.Dany, self.F = [], [], False, None
        # card 192: with no goal given, the agent wants the effect of a statement it has not yet brought about this episode
        self.frontier, self.want, self.want_n, self.done, self.gaveup, self.want_log, self.patience = False, None, 0, set(), set(), [], 100

    # ---- declared System 1: walking on the true map
    def free(self, c):
        if self.F is not None:                          # card 187: the same test, read once a step for the whole map
            return 0 <= c[0] < 64 and 0 <= c[1] < 64 and bool(self.F[c])
        return 0 <= c[0] < 64 and 0 <= c[1] < 64 and self.w._mat_map[c] in self.walk and self.w._obj_map[c] == 0

    def path(self, goal, maxd=60):
        s = tuple(int(v) for v in self.p.pos)
        if self.hz is not None and self.hz["lam"] > 0 and self.Dany:
            return self.path_h(s, goal, maxd)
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

    def path_h(self, s, goal, maxd):
        """Card 187: the path that is cheapest in steps plus lam times the hazard of each cell entered. Cells of equal
        cost are taken in the order found, so with no hazard this is the breadth-first path."""
        lam, D = self.hz["lam"], self.D
        cost, prev, n_ins, h = {s: 0.0}, {s: None}, 0, [(0.0, 0, 0, s)]
        while h:
            c0, _, d, c = heapq.heappop(h)
            if c0 > cost[c]:
                continue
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
                if not self.free(n):
                    continue
                nc = c0 + 1.0 + lam * float(D[n])
                if nc < cost.get(n, 1e9):
                    cost[n], prev[n] = nc, c
                    n_ins += 1
                    heapq.heappush(h, (nc, n_ins, d + 1, n))
        return None

    def field(self):
        """Card 187: the hazard of every cell, from the tokens the spoiler query flags: those in view (the kernel around
        each) and the sightings of card 185 (the kernel spread over where each is believed to be)."""
        D = self.D
        D.fill(0)
        self.Fm = np.isin(self.w._mat_map, self.walk)
        self.F = self.Fm & (self.w._obj_map == 0)
        dp = self.hz.get("dpath")
        mx, my = int(self.p.pos[0]), int(self.p.pos[1])
        raw = 0.0                                       # the hazard at the agent's cell with walls ignored (cr5's field)
        xs, ys, z = self.mem.view
        w, b = self.sp["w"], self.sp["b"]
        hz = z @ w + b >= 0
        pts = [(int(x), int(y)) for x, y in zip(xs[hz], ys[hz])]
        if self.hz["truth"]:
            pts += [(int(o.pos[0]), int(o.pos[1])) for o in self.w.objects if type(o).__name__ == "Zombie"]
        self.n_flag = len({q for q in pts if abs(q[0] - mx) <= 4 and abs(q[1] - my) <= 3})
        for x, y in pts:
            x0, x1, y0, y1 = max(x - 4, 0), min(x + 5, 64), max(y - 4, 0), min(y + 5, 64)
            f = self.KT[x0 - x + 4:x1 - x + 4, y0 - y + 4:y1 - y + 4]
            if x0 <= mx < x1 and y0 <= my < y1:
                raw = max(raw, float(f[mx - x0, my - y0]))
            if dp:                                      # card 193: only the cells the token could walk to, within 8 steps
                m = self.reach(x, y, x0, x1, y0, y1, 8)
                if m is not None:
                    f = f * m
            np.maximum(D[x0:x1, y0:y1], f, out=D[x0:x1, y0:y1])
        sg = self.mem.sightings(self.t, w, b, self.region == "nodrift") if self.region in ("learned", "nodrift") else None
        if sg is not None:
            for (x, y), pr in zip(*sg):
                m = np.array([pr[0], max(pr[1] - pr[0], 0), max(pr[2] - max(pr[1], pr[0]), 0)], np.float32)
                f = (m[:, None, None] * self.RK).sum(0)
                x, y = int(x), int(y)
                x0, x1, y0, y1 = max(x - 8, 0), min(x + 9, 64), max(y - 8, 0), min(y + 9, 64)
                f = f[x0 - x + 8:x1 - x + 8, y0 - y + 8:y1 - y + 8]
                if x0 <= mx < x1 and y0 <= my < y1:
                    raw = max(raw, float(f[mx - x0, my - y0]))
                if dp:
                    m = self.reach(x, y, x0, x1, y0, y1, 16)
                    if m is not None:
                        f = f * m
                np.maximum(D[x0:x1, y0:y1], f, out=D[x0:x1, y0:y1])
        self.Dany = bool(pts) or sg is not None
        self.d_raw = raw
        self._src = [(x, y, 4, 8) for x, y in pts] + ([(int(x), int(y), 8, 16) for (x, y) in sg[0]] if sg is not None else [])

    def forecast(self, Zw, obs):
        """Card 195: read the forecast from the view now and 12 steps ago; "high" starts when it reaches the level and
        ends after x steps under it. The upper bound reads Crafter's clock instead."""
        fc = self.fc
        if fc["kind"] == "clock":
            l = float(self.w.daylight)
            g = float((l < 0.85 and self.light_last is not None and l < self.light_last) or l < 0.5)
            self.light_last = l
        else:
            if fc["kind"] == "pix":
                px = K.tiles(obs[None])[0][0].reshape(-1, 3).astype(np.float32) / 255
                f = np.concatenate([px.mean(0), px.std(0)])
            else:
                f = Zw.mean(0)
            self.f_hist.append(f)
            x = np.concatenate([f, f - self.f_hist[0]] if fc["kind"] == "pix" else [f, self.f_hist[0]])[None]
            x = (x - fc["F"]["mu"]) / fc["F"]["sd"]
            for i, (W, b) in enumerate(fc["F"]["L"]):
                x = x @ W + b
                if i < 2:
                    x = np.maximum(x, 0)
            g = float(1 / (1 + np.exp(-x[0, 0])))
        self.g_hist.append(g)
        self.g = float(np.mean(self.g_hist))
        self.high_n = getattr(self, "high_n", 0) + int(self.high)
        th = 0.5 if fc["kind"] == "clock" else fc["theta"]
        if self.g >= th:
            if not self.high:
                self.g_log.append((self.t, "high"))
            self.high, self.g_low = True, 0
        elif self.high:
            self.g_low += 1
            if self.g_low >= self.sh["x"]:
                self.high = False
                self.g_log.append((self.t, "low"))

    def door_reach(self):
        """Card 195: is the hazard above the level to resume at a cell beside the cell that closes the room? The field
        counts a flagged token, in view or remembered with the region head's belief, only where it can walk to."""
        if self.site is None:
            return self.calm < self.sh["x"]
        o, d = self.site
        b = (o[0] + d[0], o[1] + d[1])
        tg = [(o[0] + dx, o[1] + dy) for dx, dy in D4 if (o[0] + dx, o[1] + dy) != b and 0 <= o[0] + dx < 64 and 0 <= o[1] + dy < 64 and self.Fm[o[0] + dx, o[1] + dy]]
        return any(float(self.D[c]) > self.hz["tr"] for c in tg)    # the field there: kernel and belief, along walkable cells

    def reach(self, x, y, x0, x1, y0, y1, L):
        """Card 193: the cells of the window that can be walked to from (x, y) in at most L steps, over cells whose
        material can be walked on. None when every cell of the window can be walked on (nothing is cut off)."""
        W = self.Fm[x0:x1, y0:y1]
        if W.all():
            return None
        r = np.zeros(W.shape, bool)
        r[x - x0, y - y0] = True
        for _ in range(L):
            n = r.copy()
            n[1:] |= r[:-1]
            n[:-1] |= r[1:]
            n[:, 1:] |= r[:, :-1]
            n[:, :-1] |= r[:, 1:]
            n &= W
            n[x - x0, y - y0] = True
            if (n == r).all():
                break
            r = n
        return r

    # ---- card 193: a place the flagged tokens cannot walk to, made with the learned statements that close and open a cell
    def sealed(self):
        """The cells the agent can walk to from where it stands are at most four: no way leads out."""
        s = (int(self.p.pos[0]), int(self.p.pos[1]))
        seen, q = {s}, [s]
        for c in q:
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if 0 <= n[0] < 64 and 0 <= n[1] < 64 and self.Fm[n] and n not in seen:
                    seen.add(n)
                    q.append(n)
                    if len(seen) > 4:
                        return False
        return True

    def sh_tokens(self, Zb, toks):
        """Which remembered cells the opening statement accepts in front, which the closing statement accepts, and
        whether each statement's body conditions hold now."""
        Sb, Sk = self.S[self.sh["sbar"]], self.S[self.sh["sbrk"]]
        cells, Z, P = toks
        fb = next(c for c in Sb["conds"] if c["kind"] == "world" and c["where"] == "front")
        fk = next(c for c in Sk["conds"] if c["kind"] == "world" and c["where"] == "front")
        ok = P >= 0.5
        bar = {tuple(int(v) for v in c) for c in cells[ok & self.hb(fb, Z)]}
        brk = {tuple(int(v) for v in c) for c in cells[ok & self.hb(fk, Z)]}
        can_bar = all(self.hb(c, Zb[c["where"]]) for c in Sb["conds"] if c["kind"] == "body")
        can_brk = all(self.hb(c, Zb[c["where"]]) for c in Sk["conds"] if c["kind"] == "body")
        return bar, brk, can_bar, can_brk

    def site_ok(self, o, d, tk):
        """From o, the two cells on in direction d can be made a closed room: each is free or can be opened, every
        other cell beside them cannot be walked on, and o can be closed behind the agent."""
        bar, brk, can_bar, can_brk = tk
        me = (int(self.p.pos[0]), int(self.p.pos[1]))
        b, a = (o[0] + d[0], o[1] + d[1]), (o[0] + 2 * d[0], o[1] + 2 * d[1])
        if not (0 <= a[0] < 64 and 0 <= a[1] < 64) or not self.Fm[o] or (o not in bar and o != me):
            return False
        dig = 0
        for c in (b, a):
            if self.Fm[c]:
                if self.w._obj_map[c] != 0 and c != me:
                    return False
            elif c in brk and can_brk:
                dig += 1
            else:
                return False
        if not dig and not can_bar:                     # nothing to open: the cell that closes the room must be held already
            return False
        seen, q = {a, b}, [a, b]                        # with a and b open and o closed, at most four cells can be walked to
        for c in q:
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if 0 <= n[0] < 64 and 0 <= n[1] < 64 and self.Fm[n] and n != o and n not in seen:
                    if len(seen) >= 4 or self.w._obj_map[n] != 0:
                        return False
                    seen.add(n)
                    q.append(n)
        return True

    def find_site(self, tk, R):
        """The nearest cell o, by steps walked, with a direction for which site_ok holds."""
        s = (int(self.p.pos[0]), int(self.p.pos[1]))
        if self.fc is not None and self.home is not None and abs(self.home[0][0] - s[0]) + abs(self.home[0][1] - s[1]) <= 30 and self.site_ok(self.home[0], self.home[1], tk):
            return self.home                            # card 195: the room made last, if it can be closed again
        seen, q = {s}, deque([(s, 0)])
        while q:
            c, dist = q.popleft()
            for d in D4:
                if self.site_ok(c, d, tk):
                    return c, d
            if dist >= R:
                continue
            for dx, dy in D4:
                n = (c[0] + dx, c[1] + dy)
                if n not in seen and self.free(n):
                    seen.add(n)
                    q.append((n, dist + 1))
        return None

    def build(self, Zb, toks):
        """The next action toward a closed room at self.site = (o, d): walk to o; open the two cells on where they are
        not free; step to the far one and back, which leaves the agent facing o; close o."""
        tk = self.sh_tokens(Zb, toks)
        me, f = (int(self.p.pos[0]), int(self.p.pos[1])), (int(self.p.facing[0]), int(self.p.facing[1]))
        o, d = self.site
        b, a = (o[0] + d[0], o[1] + d[1]), (o[0] + 2 * d[0], o[1] + 2 * d[1])
        back = (-d[0], -d[1])
        Sb, Sk = self.S[self.sh["sbar"]], self.S[self.sh["sbrk"]]
        hit = self.S[self.hz["sclear"]]["action"] if self.hz.get("sclear") is not None else DO
        if me == a:
            return MOVE[back]
        if me == b:
            if not self.Fm[a]:
                return (Sk["action"] if f == d else MOVE[d]) if a in tk[1] and tk[3] else None
            if f == back:
                if self.w._obj_map[o] != 0:             # something stands in the way in: the clearing statement's action
                    return hit
                return Sb["action"] if tk[2] else None
            return MOVE[d]
        if not self.site_ok(o, d, tk):
            return None
        if me == o:
            if not self.Fm[b]:
                return Sk["action"] if f == d else MOVE[d]
            return hit if (self.w._obj_map[b] != 0 and f == d) else MOVE[d]
        r = self.path(lambda c: c == o, 40)
        return None if r is None or r == "here" else MOVE[r]

    def leave(self, Zb, toks):
        """Inside a closed room and wanting out: turn to a cell beside the agent that the opening statement accepts
        (the one closed last, if it is beside) and fire the statement; from the far cell, step back first."""
        _, brk, _, can_brk = self.sh_tokens(Zb, toks)
        me, f = (int(self.p.pos[0]), int(self.p.pos[1])), (int(self.p.facing[0]), int(self.p.facing[1]))
        if not can_brk:
            return None
        opts = [d for d in D4 if (me[0] + d[0], me[1] + d[1]) in brk and not self.Fm[me[0] + d[0], me[1] + d[1]]]
        door = self.site[0] if self.site is not None else None
        for d in opts:
            if (me[0] + d[0], me[1] + d[1]) == door:
                opts = [d]
        if door is not None and len(opts) != 1:         # not beside the cell closed last: step toward it inside the room
            for d in D4:
                n = (me[0] + d[0], me[1] + d[1])
                if 0 <= n[0] < 64 and 0 <= n[1] < 64 and self.Fm[n] and abs(n[0] - door[0]) + abs(n[1] - door[1]) == 1:
                    return MOVE[d]
        if not opts:
            return None
        return self.S[self.sh["sbrk"]]["action"] if f in opts else MOVE[opts[0]]

    def retreat(self):
        """Card 187, System 1: the first step of the cheapest way (steps plus lam times hazard) to a cell where the
        hazard is low enough to resume, looked for within 10 steps. Where there is none: the neighbouring cell with the
        least hazard (staying counts), ties to the cell with the safest way on."""
        s = tuple(int(v) for v in self.p.pos)
        if self.hz["lam"] > 0 and not self.hz.get("local"):
            r = self.path_h(s, lambda c: self.D[c] <= self.hz["tr"], 10)
            if r is not None and r != "here":
                self.cornered = False
                return MOVE[r]
        best = None
        for a, (dx, dy) in [(NOOP, (0, 0))] + [(MOVE[d], d) for d in D4]:
            n = (s[0] + dx, s[1] + dy)
            if a != NOOP and not self.free(n):
                continue
            on = [float(self.D[m]) for m in ((n[0] + ex, n[1] + ey) for ex, ey in D4) if m != s and self.free(m)]
            key = (round(float(self.D[n]), 3), min(on) if on else 9.0, a == NOOP)
            if best is None or key < best[0]:
                best = (key, a)
        self.cornered = best[1] == NOOP                 # card 189: no step lowers the hazard
        return best[1]

    def strike(self):
        """Card 189, System 1: use the learned statement that clears a spoiler in front. The nearest token in view that
        the spoiler query flags and the statement's front condition accepts: beside the agent, turn to it and fire the
        statement; further off, turn toward it and wait (or walk up to it). None when no such token is in view."""
        S = self.S[self.hz["sclear"]]
        s = np.array(self.p.pos, int)
        if self.hz.get("ctruth"):                       # the upper bound: where the zombies are
            pts = np.array([o.pos for o in self.w.objects if type(o).__name__ == "Zombie"], int).reshape(-1, 2)
            pts = pts[(np.abs(pts - s) <= (4, 3)).all(1)]
        else:
            fc = next(c for c in S["conds"] if c["kind"] == "world" and c["where"] == "front")
            xs, ys, z = self.mem.view
            m = self.hb(fc, z) & (z @ self.sp["w"] + self.sp["b"] >= 0)
            pts = np.stack([xs[m], ys[m]], 1)
        if not len(pts):
            return None
        f = tuple(int(v) for v in self.p.facing)
        infront = (pts == s + np.array(f)).all(1)       # one already in front is struck until it is gone
        tgt = pts[int(infront.argmax())] if infront.any() else pts[int(np.abs(pts - s).sum(1).argmin())]
        dx, dy = int(tgt[0] - s[0]), int(tgt[1] - s[1])
        if abs(dx) + abs(dy) == 1:
            if f == (dx, dy):
                self.strikes += 1
                return S["action"]
            return MOVE[(dx, dy)]
        if self.hz["clear"] == "approach":              # no way to it: None, and the retreat goes on
            return self.nav((int(tgt[0]), int(tgt[1])), "front")
        d = (int(np.sign(dx)), 0) if abs(dx) >= abs(dy) else (0, int(np.sign(dy)))
        return NOOP if f == d else MOVE[d]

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
            d = np.linalg.norm(np.atleast_2d(tok)[:, None] - c["support"][None], axis=-1).min(1) < c.get("rad", 0.02)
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
            danger = np.zeros(len(cand), np.float32)
            hz = Z @ self.sp["w"] + self.sp["b"] >= 0
            if self.region == "truth":                                     # the upper bound takes only the view from its tokens
                hz[len(self.mem.view[0]):] = False
            if hz.any():
                near = np.abs(cand[:, None] - cells[hz][None]).max(-1) <= 3
                danger = (near * P[hz][None]).max(1)
            if self.region in ("learned", "nodrift"):                      # card 185: sightings of tokens that move
                sg = self.mem.sightings(self.t, self.sp["w"], self.sp["b"], self.region == "nodrift")
                if sg is not None:
                    pc, pr = sg
                    m = np.stack([pr[:, 0], np.maximum(pr[:, 1] - pr[:, 0], 0), np.maximum(pr[:, 2] - np.maximum(pr[:, 1], pr[:, 0]), 0)], 1)
                    dl = np.clip(cand[:, None] - pc[None], -8, 8) + 8
                    far = (np.abs(cand[:, None] - pc[None]).max(-1) > 8)
                    d = (m.T[:, None] * RING[:, dl[..., 0], dl[..., 1]]).sum(0) * ~far
                    danger = np.maximum(danger, d.max(1))
            elif self.region == "truth":                                   # the upper bound: where the zombies are now
                zs = np.array([o.pos for o in self.w.objects if type(o).__name__ == "Zombie"], int).reshape(-1, 2)
                if len(zs):
                    danger = np.maximum(danger, (np.abs(cand[:, None] - zs[None]).max(-1) <= 4).any(1))
            val = val * (1 - danger)
            if self.theta is not None:                                     # a place believed this dangerous is a last resort
                val = np.where(danger >= self.theta, val * 1e-3, val)
            self.danger_log.append((float(danger[int(val.argmax())]), float(danger.max())))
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

    # ---- card 188: a body slot whose token comes before unexplained pain is restored before the goal goes on
    def slot_state(self, s, Zb):
        """(in danger, safe, the condition "the slot shows a safe token") for body slot s."""
        q = self.qb
        if "truth" in q:                                # the upper bound: true counts, danger at 2 or less, safe at 6 or more
            n = self.p.inventory[q["names"][s]]
            return n <= 2, n >= 6, dict(kind="body", where=s, support=q["truth"][s][6:], live=True)
        k = int(np.linalg.norm(q["protos"][s] - Zb[s], axis=1).argmin())
        ok = (q["long"][s] > 0) & (q["long"][s] <= q["ts"])
        if q["ts"] <= 0:                                # ablation: safe as soon as the token is not a danger token
            ok = (q["long"][s] > 0) & (q["short"][s] < q["tb"])
        return q["short"][s][k] >= q["tb"], bool(ok[k]), dict(kind="body", where=s, support=q["protos"][s][ok], live=True)

    def risk_now(self, s, Zb):
        """Card 194: how urgent body slot s is: the 30-step risk of the token it shows (the upper bound: fewer is worse)."""
        q = self.qb
        if "truth" in q:
            return -float(self.p.inventory[q["names"][s]])
        return float(q["short"][s][int(np.linalg.norm(q["protos"][s] - Zb[s], axis=1).argmin())])

    def before(self, X, s, st, Zb, Zw, toks):
        """Card 194. X is about to fire for slot s and takes control away until its try ends. A slot its learned effect
        also changes, and which does not show a safe token now, is restored first."""
        for s2 in sorted({sl for sl, _, _ in X["body"]} - {s}):
            if s2 not in st or st[s2][1] or not len(st[s2][2]["support"]):
                continue
            for P2 in self.producers_body(st[s2][2]):
                r2 = self.fire(P2, Zb, Zw, toks, [], 0)
                if r2 is not None:
                    if self.maint != s2:
                        self.maint_log.append((self.t, int(s2), "first"))
                        self.pre_n += 1
                    self.maint = s2
                    self.mopen.add(s2)
                    return r2
        return None

    def top_up(self, Zb, Zw, toks, inside=None):
        """Card 193: with nothing else wanted and no hazard near, a body slot not at its safest tokens (150-step risk
        within 0.01 of the slot's lowest) is brought there, where a known place serves (no search)."""
        q = self.qb
        if q is None:
            return None
        for s in (list(q["names"]) if "truth" in q else [k for k in range(1, len(Zb)) if (q["short"][k] >= q["tb"]).any()]):
            if "truth" in q:
                c = dict(kind="body", where=s, support=q["truth"][s][8:], live=True)
            else:
                lo = q["long"][s][q["long"][s] > 0]
                c = dict(kind="body", where=s, support=q["protos"][s][(q["long"][s] > 0) & (q["long"][s] <= lo.min() + 0.01)], live=True)
            if not len(c["support"]) or self.hb(c, Zb[s]):
                continue
            for Pn in self.producers_body(c):
                r = self.fire(Pn, Zb, Zw, toks, [], 0)
                if r is not None and r[0] != "explore":
                    if inside is not None:              # card 195: outside, nothing that takes control away; inside, only what needs no walk
                        away = r[0] == "act" and bool(r[3][-1].get("delayed"))
                        if (away and not inside) or (inside and r[0] != "act"):
                            continue
                    self.in_maint, self.topping = True, True
                    return r
        return None

    def maintain(self, Zb, Zw, toks):
        q = self.qb
        slots = list(q["names"]) if "truth" in q else list(range(1, len(Zb)))
        st = {s: self.slot_state(s, Zb) for s in slots}
        if self.maint is not None and st[self.maint][1]:
            self.maint_log.append((self.t, int(self.maint), "safe"))
            self.maint = None
        cands = ([self.maint] if self.maint is not None else []) + [s for s in slots if st[s][0] and s != self.maint]
        self.q_now = {s: self.risk_now(s, Zb) for s in slots if st[s][0] or s == self.maint}
        if self.urg is not None:                        # card 194: every slot in danger, or begun and not yet safe, most urgent first
            self.mopen = {s for s in self.mopen if not st[s][1]} | {s for s in slots if st[s][0]}
            u = {s: self.risk_now(s, Zb) + (self.urg if s == self.maint else 0.0) for s in self.mopen}
            cands = sorted(self.mopen, key=lambda s: (-u[s], s))
        for s in cands:
            c = st[s][2]
            if not len(c["support"]):
                continue
            for Pn in self.producers_body(c):
                r = self.fire(Pn, Zb, Zw, toks, [], 0)
                if r is not None:
                    if self.pre and r[0] == "act" and r[3][-1].get("delayed"):
                        r2 = self.before(r[3][-1], s, st, Zb, Zw, toks)
                        if r2 is not None:
                            return r2
                    if self.maint != s:
                        self.maint_log.append((self.t, int(s), "start"))
                        self.switches += self.maint is not None
                    self.maint = s
                    return r
        if self.maint is not None:
            self.maint_log.append((self.t, int(self.maint), "no way"))
            self.maint = None
        return None

    def plan(self, Zb, Zw, toks):
        self.in_maint, self.topping = False, False
        if self.qb is not None:
            r = self.maintain(Zb, Zw, toks)
            if r is not None:
                self.in_maint = True
                return r
            if self.fc is not None and self.high and self.fc["fill"]:     # card 195: hazard is coming: the body on its long horizon
                r = self.top_up(Zb, Zw, toks, inside=self.in_room)
                if r is not None:
                    return r
        if self.frontier:
            return self.plan_frontier(Zb, Zw, toks)
        if self.rest and self.goal_met(Zb):             # nothing is wanted: the agent stays where it is
            r = self.top_up(Zb, Zw, toks) if (self.sh is not None and self.sh.get("top") and not self.in_room and self.calm >= self.sh["x"]) else None
            return r if r is not None else ("idle", None, None, [])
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

    def plan_frontier(self, Zb, Zw, toks):
        """Card 192. The goal is the effect of one learned statement not yet brought about in this episode. Among those
        the planner has a way to now, the one with the least (steps of chain, counting a walk as one and a search as
        two) per unit of reliability; it is kept until its effect is seen, or dropped for the episode after `patience`
        decisions without it."""
        if self.want is not None and self.want["i"] in self.done:
            self.want = None
        if self.want is not None and self.want_n > self.patience:
            self.gaveup.add(self.want["i"])
            self.want = None
        if self.want is None:
            best, left = None, 0
            for S in self.S:
                if S["i"] in self.done or S["i"] in self.gaveup:
                    continue
                left += 1
                r = self.fire(S, Zb, Zw, toks, [], 0)
                if r is None:
                    continue
                key = (("act", "nav", "explore").index(r[0]) + len(r[3])) / max(S["reliability"] or 0, 0.05)
                if best is None or key < best[0]:
                    best = (key, S)
            if best is None:                            # nothing left: stay; nothing reachable now: look around
                return ("explore" if left else "idle", None, None, [])
            self.want, self.want_n = best[1], 0
            self.want_log.append((self.t, int(best[1]["i"])))
        self.want_n += 1
        r = self.fire(self.want, Zb, Zw, toks, [], 0)
        if r is None:
            self.want = None
            return ("explore", None, None, [])
        c = self.forward(r[3], Zb)                      # as for a given goal: the chain is checked forward first
        if c is not None:
            for Pn in self.producers_body(c):
                r2 = self.fire(Pn, Zb, Zw, toks, [], 0)
                if r2 is not None:
                    return r2
        return r

    def act(self, obs):
        import time
        Zw, Zb, px = self.percept(self.env, obs)
        self.mem.update(self.p.pos, Zw, px, self.t, self.p.sleeping)
        if self.fc is not None:
            self.forecast(Zw, obs)
        if self.p.sleeping:                                               # card 191: asleep (declared), the agent has no control; the try that
            self.kinds.append("asleep")                                   # put it to sleep is judged when control is back
            self.t += 1
            return NOOP
        toks = self.mem.tokens(self.t, self.mode)
        if self.last is not None and self.last[0] == "act" and self.revise == "world":
            S = self.last[3][-1]                                          # card 186: did the statement's own effect happen?
            if S["body"] and not self.effect(S, self.last_Zb, Zb):
                self.fails[id(S)] = self.fails.get(id(S), 0) + 1
                rho = S["reliability"] or 0                               # as many failures as its record makes a surprise (1 in 10)
                if self.fails[id(S)] >= max(2, int(np.ceil(np.log(0.1) / np.log(1 - rho))) if 0 < rho < 1 else 2):
                    self.fails[id(S)] = 0
                    if not self.revise_world(S, self.last_Zb, self.last_Zw, self.last_toks):
                        self.block[id(S)] = self.t + 15
            elif S["body"]:
                self.fails[id(S)] = 0
                self.done.add(S["i"])
                if S["tent"] is not None:
                    self.promote(S, self.last_Zb, self.last_Zw)
            elif S["front_after"] is not None and self.last_front is not None:     # card 192: an effect on the front cell alone
                if np.linalg.norm(Zw[self.last_front] - S["front_after"]) < self.tau_w:
                    self.done.add(S["i"])
        elif self.last is not None and self.last[0] == "act":             # surprise: the statement fired and nothing changed
            S = self.last[3][-1]
            if np.abs(Zb - self.last_Zb).max() < 1e-4 and S["body"]:
                self.fails[id(S)] = self.fails.get(id(S), 0) + 1
                if self.fails[id(S)] >= 2:
                    self.fails[id(S)] = 0
                    if not self.revise_statement(S, self.last_Zb):
                        self.block[id(S)] = self.t + 15
            else:
                self.fails[id(S)] = 0
        pain, self.h_last = self.p.health < self.h_last, self.p.health    # the declared pain signal (card 183)
        if self.hz is not None:                                           # card 187: the hazard field, then System 1
            t0 = time.perf_counter()
            self.field()
            d0 = float(self.D[int(self.p.pos[0]), int(self.p.pos[1])])
            self.d_log.append(d0)
            was = self.flee
            if self.hz["on"]:
                self.flee = d0 > self.hz["tr"] if self.flee else d0 >= self.hz["ti"]
            if self.sh is not None:                                       # card 193
                pain_h = pain and self.d_raw > self.hz["tr"]              # pain with a flagged token near (not hunger or thirst)
                if pain_h:
                    self.pain_t.append(self.t)
                # what starts it: more flagged tokens in view than one strike answers, or hurt again within the clearing window
                hot = self.n_flag >= self.sh["multi"] or sum(self.t - u <= 2 * self.hz["kc"] for u in self.pain_t) >= self.sh["pains"]
                self.calm = 0 if (hot or pain_h) else self.calm + 1
                was_in, self.in_room = self.in_room, self.sealed()
                self.room_steps += self.in_room
                if self.in_room and not was_in:
                    self.sh_log.append((self.t, "closed", self.site_why))
                    self.home = self.site if self.site is not None else self.home
                if was_in and not self.in_room:
                    self.sh_log.append((self.t, "open", None))
                    self.site = None
                if not self.in_room:
                    if self.site is None and self.flee and self.t > self.no_site:
                        if hot or (self.fc is not None and self.high):    # retreat and clearing are not ending it; or hazard is forecast (card 195)
                            self.site = self.find_site(self.sh_tokens(Zb, toks), self.sh["r"])
                            self.site_why = "threat"
                            if self.site is None and self.sh.get("debug"):
                                tk = self.sh_tokens(Zb, toks)
                                me = np.array(self.p.pos, int)
                                st = np.argwhere(self.w._mat_map == self.w._mat_ids["stone"])
                                print("no site t", self.t, "bar", len(tk[0]), "brk", len(tk[1]), "can", tk[2], tk[3], "tokens", len(toks[0]), "P>=.5", int((toks[2] >= 0.5).sum()),
                                      "nearest stone", int(np.abs(st - me).sum(1).min()) if len(st) else None, "nearest brk", min((abs(c[0] - me[0]) + abs(c[1] - me[1]) for c in tk[1]), default=None), flush=True)
                            self.no_site = self.t + (0 if self.site is not None else 10)
                            if self.site is not None:
                                self.sh_log.append((self.t, "start", "threat"))
                    if self.site is not None and self.site_why == "threat" and self.calm >= self.sh["x"] and not (self.fc is not None and self.high):
                        self.site = None                                  # the threat has gone before the room was closed
                    if self.site is not None and self.site_why == "forecast" and not self.high:
                        self.site = None
                    if self.site is not None:
                        a = self.build(Zb, toks)
                        if a is None:
                            self.site, self.no_site = None, self.t + 10
                        else:
                            self.s1_ms.append(1000 * (time.perf_counter() - t0))
                            self.kinds.append("shelter")
                            self.last, self.last_Zb, self.last_Zw, self.last_toks = ("flee", None, None, []), Zb, Zw, toks
                            self.t += 1
                            return int(a)
            a = self.retreat() if self.flee else None
            kind = "flee"
            if self.fh is not None:                                       # card 189: retreat first; clear when retreat is not ending it
                self.fh.append(int(self.flee))
                if not self.flee:
                    if self.clear:
                        self.fh.clear()
                    self.clear = False
                else:
                    if not self.clear and (sum(self.fh) >= self.hz["kc"] or self.cornered or (pain and self.hz.get("pain"))):
                        c = self.strike()
                        if c is not None:
                            self.clear, self.clear_onsets = True, self.clear_onsets + 1
                    if self.clear:
                        c = self.strike()
                        if c is not None:
                            a, kind = c, "clear"
            self.s1_ms.append(1000 * (time.perf_counter() - t0))
            if self.flee:
                self.onsets += not was
                self.kinds.append(kind)
                self.last, self.last_Zb, self.last_Zw, self.last_toks = ("flee", None, None, []), Zb, Zw, toks
                self.t += 1
                return int(a)
        t0 = time.perf_counter()
        r = self.plan(Zb, Zw, toks)
        self.plan_ms.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter()
        away = r[0] == "act" and bool(r[3]) and bool(r[3][-1].get("delayed"))      # the statement takes control away until its try ends
        rest = r[0] == "idle" and bool(self.sh) and bool(self.sh.get("rest"))     # nothing is wanted: the agent will not be acting either
        if self.sh is not None and (away or rest) and not self.in_room and self.site is None and self.t > self.no_site:
            self.site = self.find_site(self.sh_tokens(Zb, toks), self.sh["rb"])    # card 193: first a room, if one can be made near
            self.site_why = "commit"
            self.no_site = self.t + (0 if self.site is not None else 10)
            if self.site is not None:
                self.sh_log.append((self.t, "start", "commit"))
                b = self.build(Zb, toks)
                if b is not None:
                    self.nav_ms.append(1000 * (time.perf_counter() - t0))
                    self.kinds.append("shelter")
                    self.last, self.last_Zb, self.last_Zw, self.last_toks = ("flee", None, None, []), Zb, Zw, toks
                    self.t += 1
                    return int(b)
                self.site = None
        if self.fc is not None and self.high and not self.in_room and self.site is None and self.t > self.no_site and not self.in_maint:
            tk = self.sh_tokens(Zb, toks)                                 # card 195: hazard is forecast and the body is as full as it gets
            self.site, self.site_why = self.find_site(tk, self.sh["r"]), "forecast"
            b = None
            if self.site is not None:
                self.sh_log.append((self.t, "start", "forecast"))
                b = self.build(Zb, toks)
                if b is None:
                    self.site = None
            if self.site is None:                                         # no place known: toward the nearest remembered cell the opening statement accepts
                self.no_site = self.t + 3
                me = (int(self.p.pos[0]), int(self.p.pos[1]))
                near = sorted(tk[1], key=lambda c: abs(c[0] - me[0]) + abs(c[1] - me[1]))[:1]
                b = self.nav(near[0], "near2") if near and tk[3] else None
                if b == NOOP or (b is None and tk[3]):                    # there already, or none remembered: look further
                    b = self.explore()
                self.seeks += b is not None
            if b is not None:
                self.nav_ms.append(1000 * (time.perf_counter() - t0))
                self.kinds.append("shelter" if self.site is not None else "seek")
                self.last, self.last_Zb, self.last_Zw, self.last_toks = ("flee", None, None, []), Zb, Zw, toks
                self.t += 1
                return int(b)
        if away:
            self.sleep_in, self.sleep_out = self.sleep_in + self.in_room, self.sleep_out + (not self.in_room)
        out = False                                     # inside a closed room: does the plan need the way out?
        if r[0] == "act":
            a = r[1]
            S = r[3][-1] if r[3] else None
            fc = (int(self.p.pos[0] + self.p.facing[0]), int(self.p.pos[1] + self.p.facing[1]))
            out = self.in_room and S is not None and S["front_after"] is not None and S["i"] == self.sh["sbrk"] and not self.Fm[fc]
        elif r[0] == "idle":
            a = NOOP
        elif r[0] == "nav":
            a = self.nav(r[1], r[2])
            if a is None:
                out = self.in_room
                if not out:
                    self.skip.add(r[1])
                    a = self.explore()
        else:
            out = self.in_room
            if not out:
                a = self.explore()
        if out:                                         # it leaves once no hazard has been near for x steps
            if self.sh.get("leave2"):                   # card 195: no hazard forecast (or a slot in danger), and nothing that can walk to the door
                may = (self.fc is None or not self.high or (self.in_maint and not self.topping)) and not self.door_reach()
            else:
                may = self.calm >= self.sh["x"]
            a = self.leave(Zb, toks) if may else NOOP
            if a is None:
                a, self.stuck = NOOP, self.stuck + 1    # it may leave and has no way to
            r = ("wait" if a == NOOP else "leave", None, None, [])
        self.nav_ms.append(1000 * (time.perf_counter() - t0))
        self.kinds.append(("m:" if self.in_maint else "") + r[0])
        self.last, self.last_Zb, self.last_Zw, self.last_toks = r, Zb, Zw, toks
        self.last_front = IDX62[3 + self.p.facing[1], 4 + self.p.facing[0]]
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

    # ---- card 186: suspects among body slots and world regions, one tested at a time, kept when the retry works
    @staticmethod
    def effect(S, Z0, Z1):
        return any(((np.linalg.norm(bef - Z0[slot], axis=1) < 0.02) & (np.linalg.norm(aft - Z1[slot], axis=1) < 0.02)).any() for slot, bef, aft in S["body"])

    def suspects(self, S, Zb, Zw, toks):
        sup, tried = S["sup"], self.tried.setdefault(id(S), set())
        used = {c["where"] for c in S["conds"] if c["kind"] == "body"}
        own = {slot for slot, _, _ in S["body"]}
        nb = len(Zb)
        cb = [dict(kind="body", where=k, support=sup["support"][k], live=True, key=("b", k)) for k in range(nb)]
        cw = [dict(kind="world", where=w["where"], support=w["proto"][None], rad=self.tau_w, live=True, key=("w", j), cls=w["cls"]) for j, w in enumerate(sup.get("world", []))]
        gone = np.array([bool(len(c["support"])) and not self.hb(c, Zb[c["where"]]) for c in cb] + [not self.now(c, Zw) for c in cw])
        ab = sup["absent"]                              # the recorded failures that resemble now: none lacks what is present now
        focal = ab[~ab[:, ~gone].any(1)] if len(ab) else ab
        out = []
        for k, c in enumerate(cb):                      # a slot whose token was never seen at a recorded success
            if k in used or ("b", k) in tried or not gone[k]:
                continue
            c["lack"] = int(focal[:, k].sum())
            if c["lack"] > 0 and self.producers_body(c):
                out.append(((0, -c["lack"], 0, k), c))
        held = {c.get("key") for c in S["conds"]}
        for j, c in enumerate(cw):                      # a token present at nine in ten recorded successes and absent now
            if ("w", j) in tried or ("w", j) in held or not gone[nb + j]:
                continue
            c["lack"] = int(focal[:, nb + j].sum())
            if c["lack"] > 0 and (self.target(c, toks) is not None or self.producers_world(c)):
                out.append(((0, -c["lack"], 1 + ("front", "near1", "near2").index(c["where"]), j), c))
        if out or not self.again.get(id(S)):            # with nothing recorded to go on, the statement is first set aside once
            self.again[id(S)] = not out
            return [c for _, c in sorted(out, key=lambda x: x[0])]
        got = {c["where"] for _, c in out if c["kind"] == "body"}
        for k in range(len(Zb)):                        # nothing recorded names it: any slot a reliable statement can change from what it shows
            if k in used or k in own or k in got or ("f", k) in tried or ("b", k) in tried or self.protos is None:
                continue
            keep = np.linalg.norm(self.protos[k] - Zb[k], axis=1) >= 0.02
            if not keep.any():
                continue
            c = dict(kind="body", where=k, support=self.protos[k][keep], live=True, lack=0, key=("f", k))
            cost = [("act", "nav", "explore").index(r[0]) for P in self.producers_body(c) if P is not S and (P["reliability"] or 0) >= 0.5
                    for r in [self.fire(P, Zb, Zw, toks, [S], 0)] if r is not None]
            if cost:
                out.append(((1, min(cost), 0, k), c))
        return [c for _, c in sorted(out, key=lambda x: x[0])]

    def revise_world(self, S, Zb, Zw, toks):
        """The statement fired with every condition met and its effect did not happen. The condition under test was
        met and was not enough. If recorded failures point at it, it stays while the next suspect is tested (it may be
        one of several missing); if nothing recorded points at it, it is taken back. With no suspect left, every
        unconfirmed condition is taken back."""
        if S["sup"] is None:
            return False
        self.surprises.append(S["name"])
        if S["tent"] is not None:
            self.tried.setdefault(id(S), set()).add(S["tent"]["key"])
            if S["tent"]["lack"] > 0:
                S["rolled"].append(S["tent"])
            else:
                S["conds"] = [c for c in S["conds"] if c is not S["tent"]]
                self.rollbacks += 1
            S["tent"] = None
        last_round = self.again.get(id(S), False)
        cands = self.suspects(S, Zb, Zw, toks)
        if not cands:
            if last_round:                              # nothing recorded and nothing changeable is left to test
                self.rollbacks += len(S["rolled"])
                S["conds"] = [c for c in S["conds"] if not any(c is x for x in S["rolled"])]
                S["rolled"] = []
            return False
        S["tent"] = cands[0]
        S["conds"].append(cands[0])
        self.tests.append((self.t, S["name"], cands[0]["key"][0], int(cands[0]["key"][1]), int(cands[0]["lack"]), len(cands)))
        return True

    def promote(self, S, Zb, Zw):
        """The retry worked: the condition under test is kept for good, with those kept on beside it."""
        for c in [S["tent"]] + S["rolled"]:
            self.bank.setdefault(S["i"], []).append(c)
            self.promotions.append((S["name"], c["kind"], int(c["where"]) if c["kind"] == "body" else c["where"], c.get("cls"), c["key"][0]))
        S["tent"], S["rolled"] = None, []

    def settle(self, obs):
        """After the last action of an episode: see what it did, so a condition under test can still be kept."""
        if self.revise == "world" and self.last is not None and self.last[0] == "act":
            S, Zb = self.last[3][-1], self.percept(self.env, obs)[1]
            if S["body"] and S["tent"] is not None and self.effect(S, self.last_Zb, Zb):
                self.promote(S, self.last_Zb, self.last_Zw)

    def watch(self, obs):
        """A scripted step before control is handed over: perceive and remember, do not plan."""
        Zw, Zb, px = self.percept(self.env, obs)
        self.mem.update(self.p.pos, Zw, px, self.t, self.p.sleeping)
        self.t += 1
