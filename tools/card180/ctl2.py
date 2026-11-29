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
            repeat_place_time=0.02, safe_dig_and_place=False, wm_seed=SEED, wm_n=4, wm_mob="mobs_mc:sheep", wm_blocks=8, wm_walls=2)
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



def yard_events():
    return [e for e in events() if 108 <= int(e[3]) <= 132 and 90 <= int(e[5]) <= 114]

def inv():
    s = last_S()
    return s.split("| V ")[1].split(" | ")[0] if "| V " in s else ""

PX = 1.0 / (W // 2)                                   # one pixel of mouse per game frame
def aim_px(target, tol=1.2, max_dec=150):
    """Turn in whole pixels (the smallest turn the game accepts) until within tol degrees."""
    for k in range(max_dec):
        ty, tp = want(target)
        _, y, p = pose()
        ey, ep = wrap(ty - y), tp - p
        if abs(ey) < tol and abs(ep) < tol:
            return k
        nx = 0 if abs(ey) < tol else int(np.clip(round(abs(ey) / 1.08), 1, 40)) * (-1 if ey > 0 else 1)
        ny = 0 if abs(ep) < tol else int(np.clip(round(abs(ep) / 1.08), 1, 40)) * (-1 if ep > 0 else 1)
        step((), (nx * PX + 1e-6 * np.sign(nx), ny * PX * (W // 2) / (H // 2) + 1e-6 * np.sign(ny)))
    return max_dec

for _ in range(10):
    step()
out = {}
bl = blocks(); p, _, _ = pose()
key = min(bl, key=lambda k: np.hypot(k[0] - p[0], k[2] - p[2]))
tgt = np.array(key, float)
out["aim_px_decisions"] = aim_px(tgt)
ty, tp = want(tgt); _, y, pp = pose()
out["aim_error_deg"] = [round(wrap(ty - y), 2), round(tp - pp, 2)]
n = len(yard_events())
for _ in range(60):
    step(("dig",))
    if len(yard_events()) > n: break
for _ in range(80):
    if inv(): break
    pq, y, _ = pose()
    near = np.hypot(tgt[0] - pq[0], tgt[2] - pq[2]) < 0.6
    ty, _ = want(tgt); ey = wrap(ty - y)
    nx = 0 if abs(ey) < 3 or near else int(np.clip(round(abs(ey) / 1.08), 1, 40)) * (-1 if ey > 0 else 1)
    step(() if near or abs(ey) > 20 else ("forward",), (nx * PX + 1e-6 * np.sign(nx), 0.0))
out["inv_after_collect"] = inv()
p, y, _ = pose(); yr = math.radians(y)
spot = np.array([p[0] - 2.0 * math.sin(yr), 16.5, p[2] + 2.0 * math.cos(yr)])
out["aim_floor"] = aim_px(spot)
tests = [("tap 1 decision", lambda: (step(("place",)), step())),
         ("hold 12 decisions", lambda: [step(("place",)) for _ in range(12)]),
         ("slot_1 then hold 6", lambda: (step(("slot_1",)), step(), [step(("place",)) for _ in range(6)])),
         ("sneak + place 6", lambda: [step(("sneak", "place")) for _ in range(6)]),
         ("aux1 6", lambda: [step(("aux1",)) for _ in range(6)])]
for name, fn in tests:
    n = len(yard_events()); fn(); [step() for _ in range(4)]
    out[name] = dict(new_events=[" ".join(e) for e in yard_events()[n:]], inv=inv())
    if yard_events()[n:]: break
import shutil
shutil.copy(LOG, RUNS / "ctl2.log")
env.close()
np.savez_compressed(RUNS / "ctl2_frames.npz", frames=np.stack(frames[-40:]))
print(json.dumps(out, indent=1))
