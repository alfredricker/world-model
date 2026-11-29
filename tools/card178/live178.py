"""Card 178: live runs. Every agent draws from its own random stream, so all agents get the same problems.

  live178.py --mode dev|fresh --arm og5|c171|hand|kept [--ckpt gate_kept]    30 (dev, seeds 102/101) or 100 (fresh, seeds
                                   502/501) mixed and locked put-away problems -> runs/178/live_<mode>_<arm>.json
  live178.py --task <1..5> --arm kept|og5 [--ckpt wnet_0]                    50 benchmark episodes, seed 0 -> runs/178/plan_task<t>_<arm>.json
arms: og5 (card 169's planner and card 168's weights), c171 (card 171's agent and weights), hand / kept (card 171's
agent over this card's weights: runs/178/<ckpt>.pt).
"""
import json, os, resource
import gymnasium as gym
import numpy as np
import torch
import plan as P
import agent171 as A171
import model178 as M8

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
OUT = P.ROOT / "runs/178"
arg = P.arg


class OwnStream:
    """The agent's random choices come from its own generator, restarted at the start of every run."""
    @property
    def rng(self):
        return self.__dict__["_own"]

    @rng.setter
    def rng(self, _):
        self.__dict__["_own"] = np.random.default_rng(777)


class Og5(OwnStream, P.SceneBFSAgent):
    pass


class C171(OwnStream, A171.RangeAgent):
    pass


class C178(OwnStream, A171.RangeAgent):
    def __init__(self, rng, **kw):
        keep = A171.M1.SceneWNet171
        A171.M1.SceneWNet171 = M8.SceneWNet178
        try:
            super().__init__(rng, **kw)
        finally:
            A171.M1.SceneWNet171 = keep
        self.net.drop = 0.0
        self.net.eval()


def build(arm, ckpt):
    rng = np.random.default_rng(0)
    if arm == "og5":
        return Og5(rng, own_path=A171.OWN, practice=False)
    if arm == "c171":
        return C171(rng, ckpt_path=P.ROOT / "runs/171/scene_wnet_0.pt", own_path=A171.OWN, practice=False)
    return C178(rng, ckpt_path=OUT / f"{ckpt}.pt", own_path=A171.OWN, practice=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arm, mode, task = arg("--arm", "kept"), arg("--mode", "dev"), int(arg("--task", 0))
    ckpt = arg("--ckpt", f"gate_{arm}" if mode == "dev" and not task else "wnet_0")
    ag = build(arm, ckpt)
    env = gym.make("visual-scene-v0", terminate_at_goal=False, width=P.R, height=P.R)
    if task:
        res = P.run_episodes(ag, env, task, int(arg("--n", 50)), seed=0)
        name = f"plan_task{task}_{arm}"
    else:
        n, (s_mix, s_put) = (30, (102, 101)) if mode == "dev" else (100, (502, 501))
        res = dict(mix=P.run_episodes(ag, env, "mix", n, seed=s_mix), locked_put=P.run_episodes(ag, env, "put", n, seed=s_put))
        name = f"live_{mode}_{arm}"
    res["var_map"], res["arm"], res["ckpt"] = ag.var_map, arm, (ckpt if arm in ("hand", "kept") else None)
    json.dump(res, open(OUT / f"{name}.json", "w"), indent=1)
    b = lambda r: {k: v for k, v in r.items() if k in ("success_pct", "mean_touches", "mean_bfs_ms", "cube_hidden_pct")}
    print(name, json.dumps(b(res) if task else {k: b(res[k]) for k in ("mix", "locked_put")}), flush=True)
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
