"""Card 197: System 2 chains over condition-change events, with no step-by-step rollout and no candidate templates.

Read from card 197's event table (runs/197/events_<tokens>_s<seed>.pt), all learned from recorded play:
  action events   card 183's statements (with card 196's segments; sleep's late effect found with no flag);
  world events    each body slot's drift, a moving flagged token's approach / leave / arrive, and pain, whose
                  preconditions (body tokens, a moving flagged token at a distance, the regime) carry a power each.
Declared, as in cr1-cr5: the pose with facing, which token is which body slot, the pain signal, walking on the true map.

Each decision:
  1. The goal's chain (card 184's backward chaining through statements' conditions) is one event: its walk and its
     statements, ending with the goal's token; with the goal made and the body family's rest, "stay" until the next world
     event that would make a precondition of pain hold.
  2. Forward check, one event at a time and only at its two ends: the body at the end is the statement's own pairs and,
     for the event's length, the world's drift (each next token after 1 / rate steps); each moving flagged token's
     belief of being adjacent at the end comes from the approach and leave events for what the event does to its
     distance (closed form, 1 - (1 - r)^L). A precondition counts for the event's length times the mean of its belief at
     the two ends; p_spoil = 1 - exp(-sum power x steps).
  3. Where a precondition of pain holds at an event's start, or comes to hold at its end, the events that negate it are
     retrieved by their before -> after and inserted before it, as alternatives: a statement that moves that body slot
     to a token of lower power; for a flagged token, the statement that removes a flagged token in front, or a walk to a
     cell where no moving flagged token is within the preconditions' distances (walking is how any world condition about
     where the agent is gets met). Each inserted event is checked the same way, to depth 2. The chain as it was stays a
     candidate.
  4. Every chain's belief = product of its statements' reliabilities x product over its events of (1 - p_spoil).
     The first event of the highest is executed.
"""
import os
import time

import numpy as np

import agent as A
import seg


class U197(A.Agent):
    def __init__(self, env, percept, mem, stm, rng, support, bank, ev, sclear, oracle=False, world=True, region="learned", depth=2):
        hz = dict(k=[1.0, 0, 0, 0, 0], on=False, ti=1.0, tr=1.0, lam=1.0, truth=False, local=False, clear="approach", kc=30, ctruth=oracle, pain=False,
                  sclear=sclear, dpath=False, shelter=None, fc=None)
        super().__init__(env, percept, mem, stm, "full", None, rng, "world", support, region, None, bank, hz, None)
        self.E, self.world, self.oracle, self.depth = ev, world, oracle, depth
        self.protos = ev["protos"]
        NP = ev["np"]
        pw = ev["pain"]["power"]
        self.col = {s: int(ev["off"][s] - NP[0]) for s in range(1, 18)}
        nb = sum(NP[1:18])
        self.pw_body = {s: np.array(pw[self.col[s]:self.col[s] + NP[s]], np.float64) for s in range(1, 18)}
        self.pw_near = np.r_[0.0, pw[nb:nb + 4], 0.0]      # index by Chebyshev distance 1..4; 5 = not near
        self.pw_reg = float(pw[nb + 4])
        self.dmax = max([d for d in range(1, 5) if self.pw_near[d] > 0] or [0])
        self.hz["k"] = [float(self.pw_near[1])] + [float(v) for v in self.pw_near[1:5]]   # the user's rule (2026-12-01, fourth
        self.KT, self.RK = A.hazard_tables(self.hz["k"])  # message): walking weighs cells by pain's powers by distance, as cr5
        self.ch = ev["chase"]
        self.G_prev, self.pos_prev, self.open, self.opened, self.open_steps = None, None, False, 0, 0
        self.choice_log, self.last_Zb_now, self.reg_now = [], None, 0

    # ---- reading the state
    def idx(self, Zb):
        return np.array([int(np.linalg.norm(self.protos[s] - Zb[s], axis=1).argmin()) for s in range(len(Zb))])

    def tok_of(self, idx, Zb):
        Z = Zb.copy()
        for s in range(len(idx)):
            Z[s] = self.protos[s][idx[s]]
        return Z

    def segment(self, obs):
        """Card 196's segments: a stretch opens when the frame token jumps after an action with the pose still."""
        G = seg.frame_token(obs[None])[0]
        pos = (int(self.p.pos[0]), int(self.p.pos[1]))
        moved = self.pos_prev is not None and pos != self.pos_prev
        bnd = self.G_prev is not None and not moved and float(np.linalg.norm(G - self.G_prev)) > self.E["cut"]
        self.G_prev, self.pos_prev = G, pos
        r = self.E["regime"]
        self.reg_now = int(r["side"] * ((((G - r["mu"]) / r["sd"]) @ r["v"]) - r["cut"]) > 0)
        if self.open and (bnd or moved):
            self.open = False
        elif not self.open and bnd and self.last is not None and self.last[0] == "act":
            self.open, self.opened = True, self.opened + 1

    def flags(self):
        """Every moving flagged token within 4 cells: in view (the region head does not expect it to stay put; the oracle:
        a true zombie or skeleton), or remembered (card 185's sightings believed within 2 cells)."""
        xs, ys, z = self.mem.view
        if self.oracle:
            hz = z[:, 15] + z[:, 16] > 0
        else:
            hz = z @ self.sp["w"] + self.sp["b"] >= 0
            if hz.any() and self.mem.rhead is not None:
                hz[hz] = self.mem.rhead(z[hz], np.full(int(hz.sum()), 50))[:, 0] < 0.5
        pts = [np.stack([xs[hz], ys[hz]], 1)]
        if not self.oracle and self.mem.rhead is not None:
            sg = self.mem.sightings(self.t, self.sp["w"], self.sp["b"], False)
            if sg is not None:
                pts.append(sg[0][sg[1][:, 1] >= 0.5].astype(int).reshape(-1, 2))
        pts = np.unique(np.concatenate(pts), axis=0)
        me = np.array(self.p.pos, int)
        d = np.abs(pts - me).max(1) if len(pts) else np.zeros(0, int)
        return [dict(id=int(k), pos=pts[j], d=int(d[j]), q=float(d[j] == 1)) for k, j in enumerate(j for j in np.argsort(d, kind="stable") if 1 <= d[j] <= 4)]

    # ---- the world's events over an event of length L, at its two ends
    def drift_end(self, i0, s, L, where):
        R = self.E["drift"][where][s]
        cur, left = int(i0), float(L)
        for _ in range(12):
            out = {w: r for (u, w), r in R.items() if u == cur}
            if not out or 1.0 / sum(out.values()) > left:
                break
            left -= 1.0 / sum(out.values())
            cur = max(out, key=out.get)
        return cur

    def body_end(self, idx, L, where="outside"):
        if not self.world:
            return idx.copy()
        return np.array([idx[0]] + [self.drift_end(idx[s], s, L, where) for s in range(1, len(idx))])

    @staticmethod
    def p_within(r, L):
        return 1.0 - (1.0 - min(max(r, 0.0), 1.0)) ** max(L, 0)

    def q_end(self, tk, mode, L):
        """Belief that a moving flagged token is adjacent at the end of an event of length L, from its belief at the start."""
        if not self.world:
            return tk["q"]
        if tk.get("none"):                              # nothing near: it must arrive and then come close (two events in a row)
            r1, r2 = self.ch["arrive"], self.ch["approach"][mode]
            if L <= 0 or r1 <= 0 or r2 <= 0:
                return 0.0
            a, b = (1 - r1) ** L, (1 - r2) ** L
            return float(1 - (r2 * a - r1 * b) / (r2 - r1)) if abs(r2 - r1) > 1e-9 else float(self.p_within(r1, L / 2))
        return tk["q"] * (1 - self.p_within(self.ch["leave"][mode], L)) + (1 - tk["q"]) * self.p_within(self.ch["approach"][mode], L)

    def hazard(self, i0, i1, toks0, toks1, L):
        """Pain's preconditions over an event: each counts for L steps times the mean of its belief at the two ends."""
        h = L * self.pw_reg * self.reg_now
        for s in range(1, len(i0)):
            h += L * (self.pw_body[s][i0[s]] + self.pw_body[s][i1[s]]) / 2
        for a, b in zip(toks0, toks1):
            far = [(1 - a["q"]) * self.pw_near[a["d"]] if not a.get("none") and a["d"] >= 2 else 0.0,
                   (1 - b["q"]) * self.pw_near[b["d"]] if not b.get("none") and b["d"] >= 2 else 0.0]
            h += L * (self.pw_near[1] * (a["q"] + b["q"]) / 2 + sum(far) / 2)
        return h

    # ---- events
    def walk_len(self, r):
        if r is None:
            return 0
        if r[0] == "nav":
            return abs(r[1][0] - int(self.p.pos[0])) + abs(r[1][1] - int(self.p.pos[1]))
        if r[0] == "explore":
            w = self.wander
            return abs(w[0] - int(self.p.pos[0])) + abs(w[1] - int(self.p.pos[1])) if w is not None else 6
        return 0

    def mode_to(self, tk, dest):
        """What going from here to dest does to the token's distance: stay, away, toward or across (the two ends only)."""
        if tk.get("none") or dest is None:
            return "across" if dest is not None else "stay"
        me = np.array(self.p.pos, int)
        if (np.asarray(dest) == me).all():
            return "stay"
        d0, d1 = np.abs(tk["pos"] - me).max(), np.abs(tk["pos"] - np.asarray(dest)).max()
        return "away" if d1 > d0 else "toward" if d1 < d0 else "across"

    def late(self, S, idx):
        d = self.E["dur"].get(S["action"])
        if d is None:
            return 30
        return d["by_token"].get(int(idx[d["slot"]]), d["mean"])

    def ev_statement(self, name, r, S_last, rel, after_fn):
        dest = r[1] if r[0] == "nav" else None if r[0] in ("act", "idle") else (self.wander if self.wander is not None else None)
        L = self.walk_len(r) + max(len(r[3]), 1) if r[0] != "idle" else 1
        return dict(name=name, r=r, S=S_last, rel=rel, L=L, dest=dest, after=after_fn, kind="statement")

    def apply_chain(self, chain, i0, Zb):
        """The body after a chain of statements fires (each statement's own pairs; a slot whose pairs all end at one
        token: that token from any start), with the walk's drift before."""
        idx = i0.copy()
        for S in reversed(chain):
            Z = self.apply(S, self.tok_of(idx, Zb))
            idx = self.idx(Z)
        return idx

    @staticmethod
    def apply(S, Zb):
        Zb = Zb.copy()
        for slot, bef, aft in S["body"]:
            d = np.linalg.norm(bef - Zb[slot], axis=1)
            if d.min() < 0.02:
                Zb[slot] = aft[int(d.argmin())]
            elif len(aft) > 1 and np.linalg.norm(aft - aft[0], axis=1).max() < 0.02:
                Zb[slot] = aft[0]
        return Zb

    def goal_event(self, Zb, Zw, toks):
        if self.rest and self.goal_met(Zb):             # rest: stay until the next world event that makes a precondition hold
            return dict(name="stay", r=("idle", None, None, []), S=None, rel=1.0, L=None, dest=None, kind="stay")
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
        rel = float(np.prod([max(X["reliability"] or 0, 1e-3) for X in r[3]])) if r[3] else 1.0
        return self.ev_statement("goal", r, None, rel, None)

    def stay_len(self, idx, toks):
        """How long staying lasts: until a drifting body slot reaches a token of power, its expected time."""
        if not self.world:
            return 1
        T = []
        for s in range(1, len(idx)):
            if self.pw_body[s][idx[s]] > 0:
                continue
            R, cur, t = self.E["drift"]["outside"][s], int(idx[s]), 0.0
            for _ in range(12):
                out = {w: r for (u, w), r in R.items() if u == cur}
                if not out:
                    break
                t += 1.0 / sum(out.values())
                cur = max(out, key=out.get)
                if self.pw_body[s][cur] > 0:
                    T.append(t)
                    break
        return max(1, int(np.ceil(min(T)))) if T else 1    # the user's rule (2026-12-01, fourth message): body vitals only

    def step(self, e, idx, toks, Zb):
        """One event's two ends: (body at end, tokens at end, p_spoil, flipped preconditions at start or end)."""
        L = e["L"] if e["L"] is not None else self.stay_len(idx, toks)
        e["L_used"] = L
        if e["kind"] == "statement":
            Lw = max(L - max(len(e["r"][3]), 1), 0)
            mid = self.body_end(idx, Lw)
            i1 = self.apply_chain(e["r"][3], mid, Zb) if e["r"][3] else mid
            S = e["r"][3][-1] if e["r"][3] else None
            if S is not None and not S.get("delayed") and S.get("front_after") is None:   # the user's rule (2026-12-01, third
                reps = 0                                # message): repeated while its body slot keeps changing, as card 196
                while reps < 9:
                    nxt = self.idx(self.apply(S, self.tok_of(i1, Zb)))
                    if (nxt == i1).all():
                        break
                    i1, reps = nxt, reps + 1
                L = L + reps
                e["L_used"] = L
            if S is not None and S.get("delayed"):     # a late effect: the stretch at the inside rates, the statement's own slots at its end
                Ls = self.late(S, mid)
                end = self.body_end(mid, Ls, "inside")
                own = {k for k, bef, _ in S["body"] if np.linalg.norm(bef - self.protos[k][mid[k]], axis=1).min() < 0.02}
                own |= {k for k, _, aft in S["body"] if len(aft) > 1 and np.linalg.norm(aft - aft[0], axis=1).max() < 0.02}
                i1 = np.array([i1[k] if k in own else end[k] for k in range(len(mid))])
                L = Lw + Ls
                e["L_used"] = L
        elif e["kind"] == "walk":
            i1 = self.body_end(idx, L)
        elif e["kind"] == "clear":
            i1 = self.body_end(idx, L)
        else:                                           # stay
            i1 = self.body_end(idx, L)
        gone = (lambda tk: e["kind"] == "clear" and tk.get("id") == e["target"])
        toks1 = []
        for tk in toks:
            if gone(tk):
                continue                                # cleared
            if e["kind"] == "clear":
                mode = "stay"
            elif e["kind"] == "stay":
                mode = "stay"
            else:
                mode = self.mode_to(tk, e["dest"])
            q1 = self.q_end(tk, mode, L)
            d1 = tk["d"] if e["kind"] != "walk" or tk.get("none") else int(np.abs(tk["pos"] - np.asarray(e["dest"])).max())
            toks1.append(dict(tk, q=q1, d=min(d1, 5)))
        h = self.hazard(idx, i1, [t for t in toks if not gone(t)], toks1, L)
        for tk in toks:
            if gone(tk):                                # the target hurts until it is gone: half the event, from adjacent
                h += L * (self.pw_near[1] * (tk["q"] + 1.0) / 2) / 2
        p = 1 - np.exp(-h)
        flips = []
        for s in range(1, len(idx)):
            if self.pw_body[s][idx[s]] > 0:
                flips.append(("body", s, "start", self.pw_body[s][idx[s]]))
            elif self.pw_body[s][i1[s]] > 0:
                flips.append(("body", s, "end", self.pw_body[s][i1[s]]))
        for a in toks:
            if a.get("none"):
                continue
            if a["q"] >= 0.5 or self.pw_near[a["d"]] > 0:
                flips.append(("near", a["id"], "start", self.pw_near[1] if a["q"] >= 0.5 else self.pw_near[a["d"]]))
        if e["kind"] != "clear":
            for a, b in zip(toks, toks1):
                if a["q"] < 0.5 <= b["q"]:
                    flips.append(("near", a.get("id"), "end", self.pw_near[1]))
        return i1, toks1, p, flips

    def negations(self, f, idx, toks, Zb, Zw, wtoks):
        """Events whose before -> after negates precondition f."""
        out = []
        if f[0] == "body":
            s = f[1]
            for S in self.S:
                if not S["body"] or all(k != s for k, _, _ in S["body"]):
                    continue
                v = self.idx(self.apply(S, self.tok_of(idx, Zb)))[s]
                if v == idx[s] and f[2] == "start":
                    continue
                if self.pw_body[s][v] >= max(self.pw_body[s][idx[s]], f[3]) - 1e-12 and f[2] == "start":
                    continue
                r = self.fire(S, Zb, Zw, wtoks, [], 0)
                if r is None:
                    continue
                rel = float(np.prod([max(X["reliability"] or 0, 1e-3) for X in r[3]]))
                out.append(self.ev_statement(f"stm{S['i']}", r, S, rel, None))
        else:
            tj = next((t for t in toks if t.get("id") == f[1]), None)
            if tj is None:
                return out
            if self.hz.get("sclear") is not None and not tj.get("none"):
                Sc = self.S[self.hz["sclear"]]
                rho = max(Sc["reliability"] or 0.0, 0.05)
                k = int(np.ceil(1.0 / rho))
                appr = max(int(np.abs(tj["pos"] - np.array(self.p.pos, int)).sum()) - 1, 0)
                out.append(dict(name=f"clear{tj['id']}", r=None, S=Sc, rel=1 - (1 - rho) ** k, L=appr + k, dest=tj["pos"], kind="clear", target=tj["id"]))
            # the user's rule (2026-12-01, fourth message): walk to a cell where the token has no power
            pw_now = f[3]                               # the power this precondition carries (adjacent once the token is expected there)
            if not tj.get("none") and pw_now > 0:
                P = np.array(tj["pos"])
                st = self.path(lambda c: self.pw_near[min(int(np.abs(P - np.array(c)).max()), 5)] == 0, maxd=20)
                if st is not None and st != "here":
                    L, dest = self.path_len
                    out.append(dict(name="walk", r=("walk", A.MOVE[st]), S=None, rel=1.0, L=L, dest=dest, kind="walk"))
        return out

    def path(self, goal, maxd=60):
        """Card 184's walking on the true map (declared), also returning the path's length and end."""
        from collections import deque
        s = tuple(int(v) for v in self.p.pos)
        if goal(s):
            self.path_len = (0, s)
            return "here"
        if self.Dany and self.hz["lam"] > 0:            # card 187's path: steps plus lam times the hazard of each cell entered
            import heapq
            lam, D = self.hz["lam"], self.D
            cost, prev, n_ins, h = {s: 0.0}, {s: None}, 0, [(0.0, 0, 0, s)]
            while h:
                c0, _, d, c = heapq.heappop(h)
                if c0 > cost[c]:
                    continue
                if c != s and goal(c):
                    m, L = c, d
                    while prev[c] != s:
                        c = prev[c]
                    self.path_len = (L, np.array(m))
                    return (c[0] - s[0], c[1] - s[1])
                if d >= maxd:
                    continue
                for dx, dy in A.D4:
                    n = (c[0] + dx, c[1] + dy)
                    if not self.free(n):
                        continue
                    nc = c0 + 1.0 + lam * float(D[n])
                    if nc < cost.get(n, 1e9):
                        cost[n], prev[n] = nc, c
                        n_ins += 1
                        heapq.heappush(h, (nc, n_ins, d + 1, n))
            return None
        prev, q = {s: None}, deque([(s, 0)])
        while q:
            c, d = q.popleft()
            if d >= maxd:
                continue
            for dx, dy in A.D4:
                n = (c[0] + dx, c[1] + dy)
                if n in prev or not self.free(n):
                    continue
                prev[n] = c
                if goal(n):
                    L, m = d + 1, n
                    while prev[n] != s:
                        n = prev[n]
                    self.path_len = (L, np.array(m))
                    return (n[0] - s[0], n[1] - s[1])
                q.append((n, d + 1))
        return None

    def evaluate(self, chain, idx, toks, Zb):
        """Forward check, one event at a time: belief of the chain, and the first precondition that holds or comes to hold
        (at the event where it does)."""
        lb, first = 0.0, None
        cur_i, cur_t = idx, toks
        for k, e in enumerate(chain):
            i1, t1, p, flips = self.step(e, cur_i, cur_t, Zb)
            lb += np.log(max(e["rel"], 1e-9)) + np.log(max(1 - p, 1e-12))
            if first is None and flips:
                f = max(flips, key=lambda x: x[3])
                first = (k, f, cur_i, cur_t)
            cur_i, cur_t = i1, t1
        return lb, first, (cur_i, cur_t, sum(e["L_used"] for e in chain))

    def decide(self, Zb, Zw, wtoks):
        idx = self.idx(Zb)
        toks = self.flags()                             # the user's rule (2026-12-01, fourth message): no placeholder token when none is flagged
        chains = [[self.goal_event(Zb, Zw, wtoks)]]
        if self.rest and not self.goal_met(Zb):         # the user's rule (2026-12-01, third message): rest after the goal too
            chains = [chains[0] + [dict(name="stay", r=("idle", None, None, []), S=None, rel=1.0, L=None, dest=None, kind="stay")]]
        out, seen = [], set()
        frontier = [(chains[0], 0)]
        while frontier:
            ch, dep = frontier.pop(0)
            lb, first, end = self.evaluate(ch, idx, toks, Zb)
            out.append((lb, ch, end))
            if first is None or dep >= self.depth:
                continue
            k, f, i_k, t_k = first                     # inserted before event k, judged from the state the forward check gives there
            at = [(k, i_k, t_k)]
            g = next((j for j, e in enumerate(ch) if e["name"] == "goal"), None)
            if f[0] == "body" and g is not None and g < k:    # the user's rule (2026-12-01, fourth message): a body flip after the
                _, _, (i_g, t_g, _) = self.evaluate(ch[:g], idx, toks, Zb) if g > 0 else (None, None, (idx, toks, 0))
                at.append((g, i_g, t_g))               # goal is also negated before the goal
            for kk, i_a, t_a in at:
                for n in self.negations(f, i_a, t_a, Zb, Zw, wtoks):
                    key = tuple(e["name"] for e in ch[:kk]) + (n["name"],) + tuple(e["name"] for e in ch[kk:])
                    if key in seen:
                        continue
                    seen.add(key)
                    frontier.append((ch[:kk] + [n] + ch[kk:], dep + 1))
        if self.rest:                                   # the user's rule (2026-12-01): resting chains are judged over one span, the
            Lmax = max(c[2][2] for c in out)            # longest candidate's; a shorter one's end state goes on for the rest of it
            pad = []                                    # (one check at its two ends: the world's drift and the flagged tokens with the agent still)
            for lb, ch, (i_e, t_e, L) in out:
                if Lmax - L > 0:
                    e = dict(name="pad", kind="stay", r=("idle", None, None, []), rel=1.0, L=int(Lmax - L), dest=None)
                    _, _, p_, _ = self.step(e, i_e, t_e, Zb)
                    lb += np.log(max(1 - p_, 1e-12))
                pad.append((lb, ch, (i_e, t_e, L)))
            out = pad
        out.sort(key=lambda c: -c[0])
        if os.environ.get("TRACE197"):                  # card 197.1, data check 0: each candidate's chance of pain (read only)
            import json
            rows = [dict(names=[e["name"] for e in c[1]], lb=float(c[0]), L=int(c[2][2]),
                         p_pain=float(1 - np.exp(c[0] - sum(np.log(max(e["rel"], 1e-9)) for e in c[1])))) for c in out]
            with open(f"{os.environ['TRACE197']}_{os.getpid()}.jsonl", "a") as fh:
                fh.write(json.dumps(dict(t=int(self.t), rest=bool(self.rest), goal_met=bool(self.goal_met(Zb)), health=int(self.p.health), cands=rows)) + "\n")
        if os.environ.get("DEBUG197") and self.t % int(os.environ["DEBUG197"]) == 0:
            inv = self.p.inventory
            print(self.t, f"food {inv['food']} drink {inv['drink']} energy {inv['energy']} health {inv['health']} toks {[(t.get('d'), round(t['q'], 2)) for t in toks]}",
                  [(round(float(c[0]), 3), [e["name"] for e in c[1]]) for c in out[:5]], flush=True)
        return out

    # ---- acting
    def first_action(self, e):
        if e["kind"] == "clear":
            return self.strike()
        if e["kind"] == "walk":
            return e["r"][1]
        r = e["r"]
        if r[0] == "act":
            return r[1]
        if r[0] == "nav":
            a = self.nav(r[1], r[2])
            if a is None:
                self.skip.add(r[1])
                return self.explore()
            return a
        if r[0] == "explore":
            return self.explore()
        if r[0] == "idle":
            return A.NOOP
        return None

    def act(self, obs):
        Zw, Zb, px = self.percept(self.env, obs)
        self.last_Zb_now = Zb
        self.segment(obs)
        self.mem.update(self.p.pos, Zw, px, self.t, self.open)
        if self.open:                                   # inside a stretch the agent's action has no effect (its own segments say so)
            self.open_steps += 1
            self.kinds.append("open")
            self.choice_log.append("open")
            self.t += 1
            return A.NOOP
        toks = self.mem.tokens(self.t, self.mode)
        self.judge(Zb)
        self.field()
        t0 = time.perf_counter()
        cands = self.decide(Zb, Zw, toks)
        self.plan_ms.append(1000 * (time.perf_counter() - t0))
        a, e = None, None
        for _, ch, _ in cands:
            e = ch[0]
            a = self.first_action(e)
            if a is not None:
                break
        if a is None:
            a, e = A.NOOP, dict(name="idle", kind="stay", r=("idle", None, None, []))
        self.choice_log.append(e["name"])
        self.kinds.append(e["kind"] if e["kind"] != "statement" else e["r"][0])
        if e["kind"] in ("clear", "walk"):
            self.last, self.last_Zb, self.last_Zw, self.last_toks = ("flee", None, None, []), Zb, Zw, toks
        else:
            self.last, self.last_Zb, self.last_Zw, self.last_toks = e["r"], Zb, Zw, toks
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
