"""Card 196: one planner in place of cr5's cascade (flee -> shelter -> clear -> maintain -> forecast -> top up -> plan).

What it reads, all learned from recorded play with no label:
  - statements (card 183's, and the statement with a late effect learned with card 196's segments: no "asleep" flag);
  - one model of the spoiler "pain" per step (card 196, risk.py): body tokens, flagged tokens by distance, and whether
    the agent is inside a stretch an action set off;
  - the world's own changes: each body token's spontaneous change per step, and how the nearest flagged token's
    distance changes per step when the agent stays, steps away or steps toward it.
Declared, as in cr1-cr5: the pose with facing, which token is which body slot, the pain signal, walking on the true map.

Each decision, every candidate is a chain that ends in the goal (or, with the goal made, in resting):
  goal     the goal's chain as now (card 184);
  prefix   any statement whose body effect applies to the tokens shown now, chained backward to its conditions, then the goal;
  clear    the statement that removes a flagged token in front (card 189's executor), then the goal;
  away     one step away from the nearest flagged token, then the goal.
Its belief is the product of the prefix's reliabilities and the belief that pain does not fire, carried forward one
event at a time: walking, the statement's effect (a late effect's stretch at the "inside" level), then the goal's chain,
with the body tokens and the flagged token's distance changing by the learned rates in the meantime. The highest wins.
No threshold decides when to restore a slot, flee, clear or sleep.
"""
import numpy as np

import agent as A
import seg

EXPLORE = 30                    # steps a search into the unknown is counted as (declared, as card 192's cost counted it as two)
REST = 150                      # the horizon over which resting is judged (declared; cr4's long horizon)


class U196(A.Agent):
    def __init__(self, env, percept, mem, stm, goal, rng, support, bank, risk, sclear, world=True, region="learned"):
        k = self.kernel(risk)
        hz = dict(k=k, on=False, ti=1.0, tr=1.0, lam=1.0, truth=False, local=False, clear="approach", kc=30, ctruth=False, pain=False, sclear=sclear,
                  dpath=False, shelter=None, fc=None)
        super().__init__(env, percept, mem, stm, "full", goal, rng, "world", support, region, None, bank, hz, None)
        self.fh = None
        self.R, self.world = risk, world
        self.G_prev, self.pos_prev, self.open, self.opened, self.open_steps = None, None, False, 0, 0
        self.choice_log, self.cand_ms = [], []
        P = risk["chase"]
        tot = {kk: np.array(v) for kk, v in P.items()}
        self.P_neutral = (tot["stay"] + tot["away"] + tot["toward"]) / 3
        self.wd = np.r_[risk["w"][risk["off"][-1]:risk["off"][-1] + 4], 0.0]        # pain rate added by a flagged token at 1..4, none
        self.w_in = float(risk["w"][risk["off"][-1] + 4])
        self.decay = [self.chain_of(s) for s in range(len(risk["protos"]))]
        self.decay_in = [self.chain_of(s, "inside") for s in range(len(risk["protos"]))]
        self.Pn_pow = np.empty((1200, 5, 5)); self.Pn_pow[0] = np.eye(5)
        for t in range(1, 1200):
            self.Pn_pow[t] = self.Pn_pow[t - 1] @ self.P_neutral
        self.last_Zb_now = None

    # ---- the learned pain model
    @staticmethod
    def kernel(risk):
        """Per-step chance of pain from a flagged token at Chebyshev distance 0..4 (the token's own cell counts as 1)."""
        off, w = risk["off"], risk["w"]
        k = [float(w[off[-1] + d]) for d in range(4)]   # expected health lost per step
        return [k[0]] + k

    def idx(self, Zb):
        return np.array([int(np.linalg.norm(self.R["protos"][s] - Zb[s], axis=1).argmin()) for s in range(len(Zb))])

    def chain_of(self, s, where="outside"):
        """Slot s's spontaneous changes: from each token, the most frequent next token and the steps it takes (1 / rate)."""
        out = {}
        for (u, v), r in self.R["drift"][where][s].items():
            tot = sum(rr for (uu, _), rr in self.R["drift"][where][s].items() if uu == u)
            if u not in out or r > out[u][2]:
                out[u] = (v, 1.0 / tot, r)
        return {u: (v, L) for u, (v, L, _) in out.items()}

    def body_logits(self, idx, L, inside=0):
        """The body's part of the pain rate (with the base rate) at each of the next L steps, the tokens changing by the
        world's own rates."""
        off, w = self.R["off"], self.R["w"]
        cur = idx.copy()
        lg = np.full(L, self.R["b"], np.float32)
        nxt = {}
        dec = self.decay_in if inside else self.decay
        if self.world:
            for s in range(1, len(cur)):
                if cur[s] in dec[s]:
                    nxt[s] = dec[s][cur[s]][1]
        t = 0
        while t < L:
            t1 = int(min([L] + [np.ceil(v) for v in nxt.values()]))
            t1 = max(t1, t + 1)
            lg[t:t1] += sum(float(w[off[s] + cur[s]]) for s in range(1, len(cur)))
            for s in [s for s, v in nxt.items() if np.ceil(v) <= t1]:
                cur[s] = dec[s][cur[s]][0]
                if cur[s] in dec[s]:
                    nxt[s] = nxt[s] + dec[s][cur[s]][1]
                else:
                    del nxt[s]
            t = t1
        return lg, cur

    def exposure(self, phases, d0s):
        """Expected health lost over phases [(steps, body idx or None to go on from the last, mode, inside[, gone])]: the
        body's rates, plus each flagged token's rate at its distance, every token carried by the learned chase record
        (rates add: two zombies hurt twice). mode is one for all tokens or one per token; "x*" holds x for the whole
        phase, otherwise it applies to the first step. gone: the tokens no longer there at the phase's end, or one
        distance state every token is at then."""
        P = []
        for d in ([d0s] if np.isscalar(d0s) else d0s):
            p = np.zeros(5); p[d] = 1.0; P.append(p)
        E, cur = 0.0, None
        for ph in phases:
            L, idx, mode, inside = ph[:4]
            L = int(max(L, 1))
            lg, cur = self.body_logits(idx if idx is not None else cur, L, inside)
            E += float(lg.sum())
            for j, p in enumerate(P):
                m = mode[j] if isinstance(mode, list) else mode
                if not self.world:
                    E += L * float(p @ self.wd)
                    continue
                if m.endswith("*"):
                    P0 = self.R["chase"][m[:-1]]
                    ps = np.empty((L, 5)); ps[0] = p
                    for t in range(1, L):
                        ps[t] = ps[t - 1] @ P0
                    P[j] = ps[-1] @ P0
                else:
                    P0 = self.R["chase"][m] if m in ("stay", "away", "toward") else self.P_neutral
                    ps = np.empty((L, 5)); ps[0] = p
                    if L > 1:
                        ps[1:] = (p @ P0) @ self.Pn_pow[:L - 1]
                    P[j] = ps[-1] @ (P0 if L == 1 else self.P_neutral)
                E += float((ps @ self.wd).sum())
            gone = ph[4] if len(ph) > 4 else ()
            if isinstance(gone, int):                   # every token now at this distance state (a retreat's end)
                P = [np.eye(5)[gone] for _ in P]
            elif gone:
                P = [p for j, p in enumerate(P) if j not in gone] or [np.eye(5)[4]]
        return E, cur

    # ---- segments: no "asleep" flag
    def segment(self, obs):
        G = seg.frame_token(obs[None])[0]
        pos = (int(self.p.pos[0]), int(self.p.pos[1]))
        moved = self.pos_prev is not None and pos != self.pos_prev
        bnd = self.G_prev is not None and not moved and float(np.linalg.norm(G - self.G_prev)) > self.R["cut"]
        self.G_prev, self.pos_prev = G, pos
        if self.open and (bnd or moved):
            self.open = False
        elif not self.open and bnd and self.last is not None and self.last[0] == "act":
            self.open, self.opened = True, self.opened + 1

    # ---- the chains and their beliefs
    def duration(self, r):
        if r is None:
            return 0
        kind = r[0]
        S = r[3][-1] if r[3] else None
        if kind == "act":
            return 1
        if kind == "nav":
            return abs(r[1][0] - int(self.p.pos[0])) + abs(r[1][1] - int(self.p.pos[1])) + 1
        if kind == "explore":
            return EXPLORE
        return 1

    def late(self, S, idx):
        """How long the stretch a statement with a late effect sets off lasts, from the token its main slot shows."""
        if not S.get("delayed"):
            return 0
        d = self.R["dur"].get(S["action"])
        if d is None:
            return 30
        return d["by_token"].get(int(idx[d["slot"]]), d["mean"])

    def flags(self):
        """Every flagged token that moves within 4 cells, nearest first (distance state 0..3, cell): in view, or remembered (card 185's sightings) where the region head believes a like
        token is still within 2 cells of where it was seen."""
        xs, ys, z = self.mem.view
        hz = z @ self.sp["w"] + self.sp["b"] >= 0
        if hz.any() and self.mem.rhead is not None:    # only tokens the region head does not expect to stay put (the sighting rule)
            hz[hz] = self.mem.rhead(z[hz], np.full(int(hz.sum()), 50))[:, 0] < 0.5
        pts = [np.stack([xs[hz], ys[hz]], 1)]
        sg = self.mem.sightings(self.t, self.sp["w"], self.sp["b"], False) if self.mem.rhead is not None else None
        if sg is not None:
            pts.append(sg[0][sg[1][:, 1] >= 0.5].astype(int).reshape(-1, 2))
        pts = np.unique(np.concatenate(pts), axis=0)
        me = np.array(self.p.pos, int)
        d = np.abs(pts - me).max(1) if len(pts) else np.zeros(0, int)
        o = [j for j in np.argsort(d, kind="stable") if 1 <= d[j] <= 4] if len(pts) else []
        if not o:
            return [4], [None]
        return [int(d[j]) - 1 for j in o], [pts[j] for j in o]

    def mode_of(self, a, tok):
        """What the agent's step does to its distance from the token: stay, away or toward (one per token for a list)."""
        if isinstance(tok, list):
            return [self.mode_of(a, t) for t in tok]
        if tok is None or a not in (A.LEFT, A.RIGHT, A.UP, A.DOWN):
            return "stay"
        me = np.array(self.p.pos, int)
        dv = {v: k for k, v in A.MOVE.items()}[a]
        n = me + np.array(dv)
        if not self.free(tuple(n)):
            return "stay"
        d0, d1 = np.abs(tok - me).max(), np.abs(tok - n).max()
        return "away" if d1 > d0 else "toward" if d1 < d0 else "stay"

    def first_action(self, r):
        if r is None:
            return None
        if r[0] == "act":
            return r[1]
        if r[0] == "nav":
            return self.nav(r[1], r[2])
        if r[0] == "idle":
            return A.NOOP
        return None

    def goal_chain(self, Zb, Zw, toks):
        if self.rest and self.goal_met(Zb):
            return ("idle", None, None, []), REST
        r = None
        for Gs in self.producers_goal():
            r = self.fire(Gs, Zb, Zw, toks, [], 0)
            if r is None:
                continue
            c = self.forward(r[3], Zb)
            if c is not None:
                for Pn in self.producers_body(c):
                    r2 = self.fire(Pn, Zb, Zw, toks, [], 0)
                    if r2 is not None:
                        r = r2
                        break
            break
        if r is None:
            r = ("explore", None, None, [])
        return r, self.duration(r) + max(len(r[3]) - 1, 0) + (REST if self.rest else 0)

    def decide(self, Zb, Zw, toks):
        idx = self.idx(Zb)
        d0, tok = self.flags()
        rg, Lg = self.goal_chain(Zb, Zw, toks)
        a_g = self.first_action(rg)
        cands = []
        E, _ = self.exposure([(Lg, idx, self.mode_of(a_g, tok), 0)], d0)
        cands.append((-E, "goal", rg))
        rate = lambda k, u: float(self.R["w"][self.R["off"][k] + u])
        pre = {}
        for S in self.S:                                # prefixes: statements whose body effect applies to the tokens now
            if not S["body"] or (rg[3] and S is rg[3][-1]):
                continue
            if np.abs(self.apply(S, Zb) - Zb).max() < 1e-6:
                continue
            r = self.fire(S, Zb, Zw, toks, [], 0)
            if r is None:
                continue
            pre[S["i"]] = (S, r)
            ph, after, rel = self.event(S, r, idx, tok, Zb, True)
            E, _ = self.exposure(ph + [(Lg, after, "neutral", 0)], d0)
            cands.append((np.log(rel) - E, f"prefix:{S['i']}", r))
            # a state change that moves another slot to a token with more pain (sleep leaving drink low): first the
            # statement that improves that slot, then this one, then the goal (the forward check's break becomes a condition)
            for k in range(1, len(idx)):
                if rate(k, after[k]) <= rate(k, idx[k]) + 1e-6:
                    continue
                for S2, r2 in [v for v in pre.values() if v[0] is not S] + [(X, None) for X in self.S if X["i"] not in pre and X is not S]:
                    if not S2["body"] or all(slot != k for slot, _, _ in S2["body"]):
                        continue
                    if rate(k, self.idx(self.apply(S2, Zb))[k]) >= rate(k, idx[k]):
                        continue
                    r2 = r2 if r2 is not None else self.fire(S2, Zb, Zw, toks, [], 0)
                    if r2 is None:
                        continue
                    ph2, after2, rel2 = self.event(S2, r2, idx, tok, Zb, True)
                    ph1, after1, rel1 = self.event(S, r, after2, None, Zb, False)
                    E, _ = self.exposure(ph2 + ph1 + [(Lg, after1, "neutral", 0)], d0)
                    cands.append((np.log(rel2 * rel1) - E, f"prefix:{S2['i']}>{S['i']}", r2))
        if tok[0] is not None and self.hz.get("sclear") is not None:
            Sc = self.S[self.hz["sclear"]]
            k = int(np.ceil(1.0 / max(Sc["reliability"] or 0.0, 0.05)))
            appr = max(int(np.abs(tok[0] - np.array(self.p.pos, int)).sum()) - 1, 0)
            n = len(tok)                                # clearing removes the nearest; the others go on as they would
            E, _ = self.exposure([(appr, idx, ["toward*"] + ["neutral"] * (n - 1), 0), (k, None, "stay*", 0, {0}), (Lg, None, "neutral", 0)], d0)
            cands.append((-E, "clear", None))
            a, Lr = self.away()
            if a is not None and Lr:                    # like clear, a complete event: the least-pain retreat to a cell no flagged
                E, _ = self.exposure([(Lr, idx, "away*", 0, 3), (Lg, None, "neutral", 0)], d0)   # token's rate reaches; the
                cands.append((-E, "away", a))           # tokens are still there, at distance 4, and may close again
            elif a is not None:                         # no such cell within 10 steps: one step, then on from where it leaves things
                E, _ = self.exposure([(1, idx, self.mode_of(a, tok), 0), (Lg + 2, None, "neutral", 0)], d0)
                cands.append((-E, "away", a))
        cands.sort(key=lambda c: -c[0])
        import os
        if os.environ.get("DEBUG196") and self.t % int(os.environ["DEBUG196"]) == 0:
            inv = self.p.inventory
            print(self.t, f"food {inv['food']} drink {inv['drink']} energy {inv['energy']} health {inv['health']} d0 {d0} Lg {Lg} open {self.open}",
                  [(round(float(c[0]), 3), c[1], (c[2][0], len(c[2][3])) if isinstance(c[2], tuple) else c[2]) for c in cands[:6]], flush=True)
        return cands

    def event(self, S, r, start, tok, Zb, first):
        """One statement as phases of the forward check: the walk to its conditions, its effect (repeated while its
        conditions still hold and its slot gains), and for a late effect its stretch. -> phases, body after, reliability."""
        rel = float(np.prod([max(X["reliability"] or 0, 1e-3) for X in r[3]]))
        Lw = self.duration(r) + len(r[3]) - 1
        _, mid = self.body_logits(start, max(Lw, 1))
        after = self.idx(self.apply(S, self.tok_of(mid, Zb)))
        reps = 0
        if not S.get("delayed") and S["front_after"] is None:
            while reps < 9:
                nxt = self.idx(self.apply(S, self.tok_of(after, Zb)))
                if (nxt == after).all():
                    break
                after, reps = nxt, reps + 1
        ph = [(Lw + reps, start, self.mode_of(self.first_action(r), tok) if first else "neutral", 0)]
        if S.get("delayed"):                            # inside the stretch the body changes at the world's inside rates; at its end,
            Ls = self.late(S, mid)                      # the statement's own pairs where they apply to the tokens it started from
            _, end = self.body_logits(mid, max(int(Ls), 1), 1)
            own = {k for k, bef, _ in S["body"] if np.linalg.norm(bef - self.R["protos"][k][mid[k]], axis=1).min() < 0.02}
            own |= {k for k, _, aft in S["body"] if len(aft) > 1 and np.linalg.norm(aft - aft[0], axis=1).max() < 0.02}
            after = np.array([after[k] if k in own else end[k] for k in range(len(mid))])
            ph.append((Ls, mid, "stay", 1))
        return ph, after, rel

    def away(self):
        """The first step of the path that carries the least pain (path_h on the field) to a cell no flagged token's
        rate reaches, within 10 steps, and the path's length; else the free neighbour with the lowest rate (length None)."""
        s = (int(self.p.pos[0]), int(self.p.pos[1]))
        r = self.path_h(s, lambda c: float(self.D[c]) <= 1e-9, 10, steps=True)
        if r is not None and r[0] != "here":
            return A.MOVE[r[0]], r[1]
        best = None
        for d in A.D4:
            n = (s[0] + d[0], s[1] + d[1])
            if self.free(n) and (best is None or float(self.D[n]) < best[0]):
                best = (float(self.D[n]), A.MOVE[d])
        return (best[1] if best is not None and best[0] < float(self.D[s]) else None), None

    @staticmethod
    def apply(S, Zb):
        """A statement's effect on the body tokens: its recorded pairs where the token now is one it started from; where
        every pair of a slot ends at one token (sleep: energy to full), that token from any start."""
        Zb = Zb.copy()
        for slot, bef, aft in S["body"]:
            d = np.linalg.norm(bef - Zb[slot], axis=1)
            if d.min() < 0.02:
                Zb[slot] = aft[int(d.argmin())]
            elif len(aft) > 1 and np.linalg.norm(aft - aft[0], axis=1).max() < 0.02:
                Zb[slot] = aft[0]
        return Zb

    def tok_of(self, idx, Zb):
        Z = Zb.copy()
        for s in range(len(idx)):
            Z[s] = self.R["protos"][s][idx[s]]
        return Z

    # ---- acting
    def act(self, obs):
        import time
        Zw, Zb, px = self.percept(self.env, obs)
        self.last_Zb_now = Zb
        self.segment(obs)
        self.mem.update(self.p.pos, Zw, px, self.t, self.open)
        toks = self.mem.tokens(self.t, self.mode)
        if not self.open:
            self.judge(Zb)
        else:
            self.open_steps += 1
        self.field()
        t0 = time.perf_counter()
        cands = self.decide(Zb, Zw, toks)
        self.plan_ms.append(1000 * (time.perf_counter() - t0))
        a, kind, r = None, None, None
        for score, kind, r in cands:
            if kind == "clear":
                a = self.strike()
            elif kind == "away":
                a = r
            elif r[0] == "explore":
                a = self.explore()
            elif r[0] == "nav":
                a = self.nav(r[1], r[2])
                if a is None:
                    self.skip.add(r[1])
                    a = self.explore()
            else:
                a = self.first_action(r)
            if a is not None:
                break
        if a is None:
            a, kind, r = A.NOOP, "idle", ("idle", None, None, [])
        self.choice_log.append(kind)
        import os
        if os.environ.get("TRACE196"):                  # diagnostic only: the truth is read here for printing, never for acting
            s0 = np.array(self.p.pos, int)
            zs = [tuple(np.array(o.pos, int) - s0) for o in self.w.objects if type(o).__name__ == "Zombie"]
            zs = [z for z in zs if max(abs(z[0]), abs(z[1])) <= 4]
            if self.t == 0 or zs or kind in ("clear", "away"):
                xs, ys, z = self.mem.view
                S = self.S[self.hz["sclear"]]
                fc = next(c for c in S["conds"] if c["kind"] == "world" and c["where"] == "front")
                m = self.hb(fc, z) & (z @ self.sp["w"] + self.sp["b"] >= 0)
                pts = [tuple(v) for v in (np.stack([xs[m], ys[m]], 1) - s0).tolist()]
                aw = self.away() if kind in ("clear", "away") else None
                print(f"TR t{self.t} hp{self.p.inventory['health']} {kind} a{a} face{tuple(self.p.facing)} zombie{zs} strikable{pts[:4]} Dhere{float(self.D[tuple(s0)]):.3f} awayLr{aw[1] if aw else '-'} top{[(round(float(c[0]),3), c[1]) for c in cands[:3]]}", flush=True)
        self.in_maint = kind.startswith("prefix")
        self.kinds.append(("open:" if self.open else "") + ("m:" if self.in_maint else "") + (r[0] if isinstance(r, tuple) else kind))
        if not self.open:
            if kind in ("clear", "away"):
                self.last, self.last_Zb, self.last_Zw, self.last_toks = ("flee", None, None, []), Zb, Zw, toks
            else:
                self.last, self.last_Zb, self.last_Zw, self.last_toks = r, Zb, Zw, toks
            self.last_front = A.IDX62[3 + self.p.facing[1], 4 + self.p.facing[0]]
        self.t += 1
        return int(a)

    def judge(self, Zb):
        """Card 186's judgement of the last try (unchanged), made only when no stretch is open."""
        if self.last is not None and self.last[0] == "act" and self.revise == "world":
            S = self.last[3][-1]
            if S["body"] and not self.effect(S, self.last_Zb, Zb):
                self.fails[id(S)] = self.fails.get(id(S), 0) + 1
                rho = S["reliability"] or 0
                if self.fails[id(S)] >= max(2, int(np.ceil(np.log(0.1) / np.log(1 - rho))) if 0 < rho < 1 else 2):
                    self.fails[id(S)] = 0
                    if not self.revise_world(S, self.last_Zb, self.last_Zw, self.last_toks):
                        self.block[id(S)] = self.t + 15
            elif S["body"]:
                self.fails[id(S)] = 0
                self.done.add(S["i"])
                if S["tent"] is not None:
                    self.promote(S, self.last_Zb, self.last_Zw)
            self.last = None

    def path_h(self, s, goal, maxd, steps=False):
        """Card 196: the path whose cells carry the least pain, -log(1 - h) per cell entered, with h the learned per-step
        chance at that cell (the body's part as now and the flagged tokens' part from the field)."""
        import heapq
        cb = self.R["b"] + float(sum(self.R["w"][self.R["off"][k] + u] for k, u in enumerate(self.idx(self.last_Zb_now)) if k))
        D = self.D
        cost, prev, n_ins, h = {s: 0.0}, {s: None}, 0, [(0.0, 0, 0, s)]
        while h:
            c0, _, d, c = heapq.heappop(h)
            if c0 > cost[c]:
                continue
            if goal(c):
                if c == s:
                    return ("here", 0) if steps else "here"
                while prev[c] != s:
                    c = prev[c]
                return ((c[0] - s[0], c[1] - s[1]), d) if steps else (c[0] - s[0], c[1] - s[1])
            if d >= maxd:
                continue
            for dx, dy in A.D4:
                n = (c[0] + dx, c[1] + dy)
                if not self.free(n):
                    continue
                nc = c0 + cb + float(D[n])
                if nc < cost.get(n, 1e9) - 1e-12:
                    cost[n], prev[n] = nc, c
                    n_ins += 1
                    heapq.heappush(h, (nc, n_ins, d + 1, n))
        return None
