"""Card 202, live harness: unmodified Crafter worlds stepped together, with the learner's inputs built as in the recordings.

Each step, for every world still alive: the frame -> card 181's tokens (62 world, 18 body), the pose, and the episodic
bank's 25 x 25 window (tools/card201/prep.py's rule, kept up step by step). They are written into one dict `D` laid out
like the cached recordings (step index = world * tmax + t), so a model trained on the recordings reads them unchanged.

Nothing here reads the simulator except to score: health, light, achievements, and whether the agent is closed in.

  bash tools/card181/run.sh 300 python tools/card202/live.py --policy script|script0|random|noop [--episodes 50] [--steps 600]
      -> runs/202/live_<policy>.json      (the recording script is the upper bound: it reads the true map)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card203"))
import data as X  # noqa: E402
from data import K, OFF, P, W  # noqa: E402

ROOT = P.ROOT
SEED0 = 202000                                          # test worlds; validation worlds are SEED0 + 500 + i
PP = 64 + 2 * W + 16


def steady(env):
    """Crafter picks the creature to remove from a set ordered by memory address; order by position instead (card 186)."""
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
            if env._player.distance(obj.pos) >= despan_dist:
                w.remove(obj)
    env._balance_object = balance


class Worlds:
    def __init__(s, seeds, tmax, enc_seed=None, stats=None, dev="cuda"):
        import crafter
        s.n, s.tmax, s.t, s.dev = len(seeds), tmax, 0, dev
        s.envs = [crafter.Env(seed=int(sd), length=10 ** 6) for sd in seeds]
        for e in s.envs:
            steady(e)
        s.obs = [e.reset() for e in s.envs]
        s.alive = np.ones(s.n, bool)
        s.death = np.full(s.n, -1)
        s.log = dict(health=np.zeros((s.n, tmax), np.int8), light=np.zeros((s.n, tmax), np.float32), sealed=np.zeros((s.n, tmax), bool),
                     sleep=np.zeros((s.n, tmax), bool), act=np.full((s.n, tmax), -1, np.int8))
        s.tokens = enc_seed is not None
        if s.tokens:
            import torch
            import torch.nn as nn
            s.torch = torch
            net = nn.Sequential(nn.Linear(147, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 64)).to(dev)
            sd = torch.load(K.RUNS / f"enc_b_s{enc_seed}.pt")
            net.load_state_dict({k.replace("net.", ""): v for k, v in sd.items()})
            s.enc, s.stats = net.eval(), stats
            N = s.n * tmax
            s.D = dict(win=torch.full((N, 2, (2 * W + 1) ** 2), -1, dtype=torch.int32, device=dev),
                       zw=torch.zeros(N * 62, 64, dtype=torch.half, device=dev), zbs=torch.zeros(N, 18, 64, dtype=torch.half, device=dev),
                       face=torch.zeros(N, 2, device=dev), n=N)
            s.zb_raw = torch.zeros(N, 18, 64, dtype=torch.half, device=dev)                           # unscaled, for storing own play
            s.last0 = np.full((s.n, PP, PP), -1, np.int32)
            s.last1 = np.full((s.n, PP, PP), -1, np.int32)
            s.inview = np.zeros((s.n, PP, PP), bool)
            s.prev = [None] * s.n

    def index(s, i=None):
        """The step index in D of the current frame of every world (or of worlds i)."""
        i = np.arange(s.n) if i is None else np.asarray(i)
        return i * s.tmax + s.t

    def observe(s):
        """Write the current frame of every living world into D and the score log."""
        t = s.t
        live = np.flatnonzero(s.alive)
        for i in live:
            e = s.envs[i]; p = e._player
            s.log["health"][i, t], s.log["light"][i, t], s.log["sleep"][i, t] = p.health, e._world.daylight, p.sleeping
            if e._world.daylight < 0.5:
                x, y = int(p.pos[0]), int(p.pos[1])
                mat = np.zeros((7, 9), np.int8)
                for r in range(7):
                    for c in range(9):
                        xx, yy = x - 4 + c, y - 3 + r
                        if 0 <= xx < 64 and 0 <= yy < 64:
                            mat[r, c] = e._world._mat_map[xx, yy]
                s.log["sealed"][i, t] = X.sealed(mat)
        if not s.tokens or len(live) == 0:
            return
        torch = s.torch
        obs = np.stack([s.obs[i] for i in live])
        w, h = K.tiles(obs)
        tok = np.concatenate([w[:, P.M62].reshape(len(live), 62, 147), h.reshape(len(live), 18, 147)], 1)
        with torch.no_grad():
            z = torch.nn.functional.normalize(s.enc(torch.as_tensor(tok, device=s.dev).float() / 255), dim=-1)
        g = torch.as_tensor(live * s.tmax + t, device=s.dev)
        s.D["zw"].view(-1, 62, 64)[g] = z[:, :62].half()
        mu, sd = s.stats
        zb = z[:, 62:]
        s.zb_raw[g] = zb.half()
        s.D["zbs"][g] = torch.where(sd[0] > 1e-4, (zb - mu[0]) / sd[0].clamp(min=1e-4), torch.zeros_like(zb)).half()
        wins = np.full((len(live), 2, 2 * W + 1, 2 * W + 1), -1, np.int32)
        face = np.zeros((len(live), 2), np.float32)
        cells = np.arange(62)
        for k, i in enumerate(live):
            p = s.envs[i]._player
            px, py = int(p.pos[0]), int(p.pos[1])
            face[k] = p.facing
            x, y = px + OFF[:, 0] + W + 8, py + OFF[:, 1] + W + 8
            new = ~s.inview[i, x, y]
            s.last1[i, x[new], y[new]] = s.last0[i, x[new], y[new]]
            s.last0[i, x, y] = (i * s.tmax + t) * 62 + cells
            if s.prev[i] is not None:
                s.inview[i, s.prev[i][0], s.prev[i][1]] = False
            s.inview[i, x, y] = True
            s.prev[i] = (x, y)
            ax, ay = px + 8, py + 8
            wins[k, 0] = s.last0[i, ax:ax + 2 * W + 1, ay:ay + 2 * W + 1]
            wins[k, 1] = s.last1[i, ax:ax + 2 * W + 1, ay:ay + 2 * W + 1]
        s.D["win"][g] = torch.as_tensor(wins.reshape(len(live), 2, -1), device=s.dev)
        s.D["face"][g] = torch.as_tensor(face, device=s.dev)

    def step(s, acts):
        """acts: {world: action} for the living worlds."""
        for i, a in acts.items():
            s.log["act"][i, s.t] = a
            s.obs[i], _, done, _ = s.envs[i].step(int(a))
            if done:
                s.alive[i] = False
                s.death[i] = s.t
        s.t += 1

    def summary(s, marks=(300, 600, 900)):
        """Scores from the simulator: who is alive at each mark, what the dead died in, time closed in, achievements."""
        from crafter import constants as C
        T = s.t
        died = s.death >= 0
        res = dict(episodes=s.n, steps=T, mean_steps=float(np.where(died, s.death + 1, T).mean()))
        for m in marks:
            if m <= T:
                res[f"alive_{m}"] = float((~died | (s.death >= m)).mean())
        L, H = s.log["light"], s.log["health"]
        dl = np.array([L[i, s.death[i]] for i in np.flatnonzero(died)])
        res["deaths"] = int(died.sum()); res["deaths_in_dark"] = int((dl < 0.5).sum())
        valid = np.arange(T)[None] <= np.where(died, s.death, T - 1)[:, None]
        dark = (L[:, :T] < 0.3) & valid
        res["dark_steps_sealed"] = float(s.log["sealed"][:, :T][dark].mean()) if dark.any() else None
        res["dark_steps_asleep"] = float(s.log["sleep"][:, :T][dark].mean()) if dark.any() else None
        res["asleep_sealed"] = float(s.log["sealed"][:, :T][dark & s.log["sleep"][:, :T]].mean()) if (dark & s.log["sleep"][:, :T]).any() else None
        ach = np.array([[(e._player.achievements[k] > 0) if isinstance(e._player.achievements, dict) else (k in e._player.achievements)
                         for k in C.achievements] for e in s.envs])
        rate = ach.mean(0) * 100
        res["crafter_score"] = float(np.exp(np.log(1 + rate).mean()) - 1)
        res["achievements"] = {k: float(r) for k, r in zip(C.achievements, rate) if r > 0}
        res["death_step"] = [int(x) for x in s.death]
        return res


if __name__ == "__main__":
    arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
    POL, NEP, STEPS, VAL = arg("--policy", "script"), int(arg("--episodes", 50)), int(arg("--steps", 600)), "--val" in sys.argv
    sys.path.insert(0, str(ROOT / "tools" / "card181"))
    import record as R
    t0 = time.time()
    seeds = SEED0 + 500 * VAL + np.arange(NEP)
    Wd = Worlds(seeds, STEPS)
    rng = np.random.default_rng(0)
    R.EPS = 0.15 if POL == "script" else 0.0
    ex = [R.Explorer(e, np.random.default_rng(int(sd))) for e, sd in zip(Wd.envs, seeds)] if POL.startswith("script") else None
    for t in range(STEPS):
        Wd.observe()
        live = np.flatnonzero(Wd.alive)
        if len(live) == 0:
            break
        if ex:
            acts = {i: ex[i].act()[0] for i in live}
        elif POL == "random":
            acts = {i: int(rng.integers(0, 17)) for i in live}
        else:
            acts = {i: 0 for i in live}
        Wd.step(acts)
    res = Wd.summary()
    res["policy"], res["seconds"] = POL, time.time() - t0
    out = ROOT / "runs" / "202" / f"live_{POL}{'_val' if VAL else ''}_{NEP}x{STEPS}.json"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "death_step"}))
