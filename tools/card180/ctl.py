"""Card 180, data check: can a script turn, walk, dig, collect and place in the yard, and how long does each take?

  tools/card107/cprun tools/card180/ctl.py [--seed S] [--skip 4] [--w 448] [--h 252]  -> runs/180/ctl.json

One decision is `skip` game frames with the same keys. The script aims with the truth (it is the recorder, not the
learner); the learner's inputs are the frame, the action and the pose only.
"""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
from craftium import CraftiumEnv

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "180"
arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, SKIP, W, H = int(arg("--seed", 1021)), int(arg("--skip", 4)), int(arg("--w", 448)), int(arg("--h", 252))
EYE = 1.6

conf = dict(max_block_generate_distance=3, hud_scaling=0.5, fov=90, console_alpha=0, smooth_lighting=False,
            performance_tradeoffs=True, enable_particles=False, mobs_spawn=False, only_peaceful_mobs=True,
            wm_seed=SEED, wm_n=4, wm_mob="mobs_mc:sheep", wm_blocks=8, wm_walls=2)
t0 = time.monotonic()
env = CraftiumEnv(env_dir=str(RUNS / "envs" / "yard_env"), obs_width=W, obs_height=H, init_frames=200, game_id="VoxeLibre",
                  _minetest_conf=conf, sync_mode=True, seed=SEED, run_dir_prefix=str(RUNS / "luanti_runs"),
                  max_timesteps=None, frameskip=SKIP)
env.mt.proc_env = {**os.environ, "SDL_VIDEODRIVER": "offscreen"}
obs, info = env.reset()
t_reset = time.monotonic() - t0
LOG = Path(env.mt.run_dir) / "worlds" / "world" / "wm_yard.log"
n_dec, frames = 0, [obs]


def step(keys=(), mouse=(0.0, 0.0)):
    global obs, info, n_dec
    a = {k: 1 for k in keys}
    a["mouse"] = list(mouse)
    obs, r, term, trunc, info = env.step(a)
    n_dec += 1
    frames.append(obs)
    return info


def pose():
    p = np.asarray(info["player_pos"], float)
    return p, float(info["player_yaw"]), float(info["player_pitch"])


def log_lines():
    return open(LOG).read().splitlines()


def blocks():
    """Wool blocks of the layout still standing, from the log (truth)."""
    b, gone = {}, set()
    for l in log_lines():
        if l.startswith("B ") and "wool" in l:
            _, x, y, z, name = l.split()
            b[(int(x), int(y), int(z))] = name
        elif l.startswith("N "):
            _, s, kind, x, y, z, name = l.split()
            k = (int(x), int(y), int(z))
            if kind == "dig":
                gone.add(k)
            else:
                b[k] = name; gone.discard(k)
    return {k: v for k, v in b.items() if k not in gone}


def events():
    return [l.split() for l in log_lines() if l.startswith("N ")]


def last_S():
    for l in reversed(log_lines()):
        if l.startswith("S "):
            return l
    return ""


def want(target):
    """Yaw and pitch (degrees) that look from the eye at a point."""
    p, _, _ = pose()
    d = np.asarray(target, float) - (p + [0, EYE, 0])
    return math.degrees(math.atan2(-d[0], d[2])), math.degrees(math.atan2(-d[1], math.hypot(d[0], d[2])))


def wrap(a):
    return (a + 180) % 360 - 180


def aim(target, gain, tol=1.5, max_dec=120, keys=()):
    """Turn until the look is within tol degrees of the target. gain: mouse units per degree, signs measured below."""
    for k in range(max_dec):
        ty, tp = want(target)
        _, y, p = pose()
        ey, ep = wrap(ty - y), tp - p
        if abs(ey) < tol and abs(ep) < tol:
            return k
        step(keys, (float(np.clip(gain[0] * ey, -0.5, 0.5)), float(np.clip(gain[1] * ep, -0.5, 0.5))))
    return max_dec


res = dict(seed=SEED, skip=SKIP, size=[W, H], reset_seconds=round(t_reset, 1))
for _ in range(10):
    step()
# 1. degrees turned per decision, per unit of mouse, yaw and pitch
turn = {}
for m in (0.02, 0.05, 0.2):
    _, y0, p0 = pose()
    for _ in range(5):
        step(mouse=(m, 0.0))
    for _ in range(3):
        step()
    _, y1, p1 = pose()
    for _ in range(3):
        step(mouse=(0.0, m / 4))
    for _ in range(3):
        step()
    _, y2, p2 = pose()
    turn[str(m)] = dict(yaw_deg_per_decision=round((y1 - y0) / 5, 2), pitch_deg_per_decision_at_quarter=round((p2 - p1) / 3, 2))
res["turn"] = turn
gy = 0.2 / turn["0.2"]["yaw_deg_per_decision"]                    # mouse units per degree of yaw (signed)
gp = 0.05 / turn["0.2"]["pitch_deg_per_decision_at_quarter"]
gain = (0.6 * gy, 0.6 * gp)
res["mouse_units_per_degree"] = [round(gy, 5), round(gp, 5)]

# 2. walk to the nearest wool block, dig it by hand, collect it, place it
t1 = time.monotonic()
d0 = n_dec
trials = []
for trial in range(3):
    bl = blocks()
    p, _, _ = pose()
    key = min(bl, key=lambda k: np.hypot(k[0] - p[0], k[2] - p[2]))
    tgt = np.array([key[0], key[1], key[2]], float)                # a node's centre is its integer position
    r = dict(block=list(key), name=bl[key], start_distance=round(float(np.hypot(key[0] - p[0], key[2] - p[2])), 1))
    a0 = n_dec
    for _ in range(400):                                           # approach: turn toward it, walk while roughly facing
        p, y, _ = pose()
        dist = np.hypot(tgt[0] - p[0], tgt[2] - p[2])
        if dist < 2.5:
            break
        ty, tp = want(tgt)
        ey = wrap(ty - y)
        step(("forward",) if abs(ey) < 25 else (), (float(np.clip(gain[0] * ey, -0.5, 0.5)), 0.0))
    r["approach_decisions"] = n_dec - a0
    r["aim_decisions"] = aim(tgt, gain)
    n_ev = len(events())
    a0 = n_dec
    for _ in range(150):                                           # hold dig until the log shows the node dug
        step(("dig",))
        if len(events()) > n_ev:
            break
    ev = events()[n_ev:]
    r["dig_decisions"] = n_dec - a0
    r["dug"] = bool(ev and ev[0][2] == "dig" and (int(ev[0][3]), int(ev[0][4]), int(ev[0][5])) == key)
    a0 = n_dec
    for _ in range(60):                                            # walk onto the dropped item
        if " V " in last_S() or "| V " in last_S():
            break
        ty, _ = want(tgt)
        _, y, _ = pose()
        step(("forward",), (float(np.clip(gain[0] * wrap(ty - y), -0.5, 0.5)), 0.0))
    s = last_S()
    r["collect_decisions"] = n_dec - a0
    r["inventory_after"] = s.split("| V ")[1].split(" | ")[0] if "| V " in s else ""
    r["wielded_after"] = s.split(" | ")[0].split()[-1]
    # place it on the floor two blocks ahead: look down at that floor cell, press place
    p, y, _ = pose()
    yr = math.radians(y)
    spot = np.array([p[0] - 2.0 * math.sin(yr), 16.5, p[2] + 2.0 * math.cos(yr)])
    step(("slot_1",))
    r["aim_floor_decisions"] = aim(spot, gain)
    n_ev = len(events())
    a0 = n_dec
    for _ in range(10):
        step(("place",))
        step()
        if len(events()) > n_ev:
            break
    ev = events()[n_ev:]
    r["place_decisions"] = n_dec - a0
    r["placed"] = bool(ev and ev[0][2] == "place")
    r["placed_at"] = [int(v) for v in ev[0][3:6]] if ev else None
    for _ in range(25):                                            # step back and turn away before the next one
        step(("backward",), (0.1, 0.0))
    trials.append(r)
res["trials"] = trials
res["decisions_per_second"] = round((n_dec - d0) / (time.monotonic() - t1), 1)
res["decisions"] = n_dec
s = last_S().split(" | ")[0].split()
res["game_steps"], res["time_of_day"] = int(s[1]), float(s[9])
res["mobs_in_log"] = sorted({l.split()[2] for line in log_lines()[-50:] for l in line.split(" | ") if l.startswith("M ")})
import shutil
RUNS.mkdir(exist_ok=True)
shutil.copy(LOG, RUNS / "ctl.log")
env.close()
np.savez_compressed(RUNS / "ctl_frames.npz", frames=np.stack(frames[::10]))
json.dump(res, open(RUNS / "ctl.json", "w"), indent=1)
print(json.dumps(res, indent=1))
