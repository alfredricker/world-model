"""Card 178, data check: where the needless touches of the model-driven search come from. Live, self-made problems only.

  locate.py --arm both|card170 [--n 100] [--seed 401]    locked put-away problems -> runs/178/locate_<arm>.json

The agent is card 171's (arm both) or card 170's, unchanged; it acts on its own plan. At every decision the search is run
again from the same state with the vectors of the fixture slots replaced by their recalled twins (the mean of the 16
remembered vectors nearest the slot's value: what the search itself puts in an imagined state), all four at once and one
at a time. Values are not changed, so the state "says" the same thing. Truth is read for scoring only: a touch is needless
if it is on the window or its lock while both are at the goal.
"""
import json, os, resource
import gymnasium as gym
import numpy as np
import torch
import plan as P
import agent as A170
import agent171 as A171

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
OUT = P.ROOT / "runs/178"
arg = P.arg
name = lambda chain: [f"{o['kind']}({o['slot']})" for o in chain] if chain else []


def probe_cls(base):
    class Probe(base):
        _inner = False

        def bfs_plan(self, root_st, goal_st, **kw):
            out = super().bfs_plan(root_st, goal_st, **kw)
            if not self._inner and not kw.get("nocond") and not kw.get("relax"):
                self._last = (root_st, goal_st, out[0])
            return out

        def twin(self, st, slots):
            s = dict(st); s["h"] = st["h"].copy()
            for k in slots:
                s["h"][k] = self.snap_slide_h(int(k), float(st["val"][k]))
            return s

        @torch.no_grad()
        def p_own(self, st, ops):
            if not ops:
                return []
            n = len(ops)
            tr = self.net.forward_transition(
                torch.from_numpy(np.stack([st["h"]] * n)).to(self.dev), torch.full((n,), float(st["vis_logit"]), device=self.dev),
                torch.from_numpy(np.stack([st["aim"]] * n).astype(np.float32)).to(self.dev), torch.from_numpy(np.stack([o["u_act"] for o in ops])).to(self.dev))
            p = tr["p_chg"].cpu().numpy()
            return [round(float(p[i, o["slot"]]), 3) for i, o in enumerate(ops)]

        @torch.no_grad()
        def step(self, st, op):
            """One imagined touch, as the search does it. -> next state, p(change) per slot."""
            tr = self.net.forward_transition(
                torch.from_numpy(st["h"][None]).to(self.dev), torch.tensor([float(st["vis_logit"])], device=self.dev),
                torch.from_numpy(st["aim"][None].astype(np.float32)).to(self.dev), torch.from_numpy(op["u_act"][None]).to(self.dev))
            p = tr["p_chg"][0].cpu().numpy(); val_next = tr["val_next"][0].cpu().numpy()
            use_rng = getattr(self, "use_rng", False)
            mov, chg = self.mov_si, p >= 0.5
            nh, nval, nrng = st["h"].copy(), st["val"].copy(), dict(st.get("rng", {}))
            for k in np.where(chg)[0]:
                if k != mov:
                    nval[k] = val_next[k]; nh[k] = self.snap_slide_h(int(k), float(nval[k])); nrng.pop(int(k), None)
                    if use_rng and int(k) in self.slide_sis:
                        nrng[int(k)] = (float(tr["q_lo"][0, k]), float(tr["q_hi"][0, k]))
            nvis_l, naim, nin = float(st["vis_logit"]), st["aim"].copy(), bool(st["in_cont"])
            if chg[mov]:
                nvis_l = float(tr["vis_next_logit"][0])
                if nvis_l >= 0.0:
                    naim = tr["aim_next"][0].cpu().numpy().copy(); nin = bool(naim[2] > self.z_cut)
            return dict(h=nh, val=nval, vis_logit=nvis_l, p_vis=float(1.0 / (1.0 + np.exp(-nvis_l))), aim=naim, in_cont=nin, rng=nrng), p

        def roll(self, root, goal, ops):
            """Imagine a chain touch by touch. -> per touch: its own slot's p(change) and the other slots called changed;
            where it stops; if it runs through, which parts of the goal the end state misses."""
            st = dict(root); st.setdefault("rng", dict(self._rng_of(st)) if hasattr(self, "_rng_of") else {})
            if hasattr(self, "tol_imag") and not hasattr(self, "_rng_of"):
                self._tol = self.tol_imag
            try:
                steps, stop = [], None
                for i, op in enumerate(ops):
                    nxt, p = self.step(st, op)
                    steps.append(dict(op=f"{op['kind']}({op['slot']})", p_own=round(float(p[op["slot"]]), 3),
                                      also=[int(k) for k in np.where(p >= 0.5)[0] if k != op["slot"]]))
                    if p[op["slot"]] < 0.5:
                        stop = i
                        break
                    st = nxt
                miss = None
                if stop is None:
                    miss = [f"lock {c}" for c in self.lock_sis if (st["val"][c] > 0.0) != (goal["val"][c] > 0.0)]
                    same = (lambda s: self.slide_same(st, goal, s)) if hasattr(self, "slide_same") else (lambda s: abs(st["val"][s] - goal["val"][s]) <= self._tol[s])
                    miss += [f"slide {s}" for s in self.slide_sis if not same(s)]
                    if not self.goal_met(st, goal) and not miss:
                        miss.append("cube")
                    elif goal["p_vis"] < 0.5 and not (st["p_vis"] < 0.5 and st["in_cont"]):
                        miss.append("cube")
                return dict(steps=steps, stop=stop, miss=miss)
            finally:
                if hasattr(self, "tol_imag") and not hasattr(self, "_rng_of"):
                    self._tol = self.cuts

        def decide(self, now_raw, goal_raw, nocond=False):
            self._last = None
            act, log = super().decide(now_raw, goal_raw, nocond=nocond)
            if self._last is not None:
                root, goal, chain = self._last
                fix = [k for k in range(self.net.n_slots) if k != self.mov_si]
                self._inner = True
                try:
                    pr = dict(plan=name(chain), twin_all=name(self.bfs_plan(self.twin(root, fix), goal)[0]),
                              twin_one={int(k): name(self.bfs_plan(self.twin(root, [k]), goal)[0]) for k in fix})
                    ops = [o for o in self.candidate_ops(root, goal) if o["kind"] in ("slide", "put_in")]
                    pr["ops"] = [f"{o['kind']}({o['slot']}{',' + o['dir'] if 'dir' in o else ''})" for o in ops]
                    pr["p_read"] = self.p_own(root, ops)
                    pr["p_twin_all"] = self.p_own(self.twin(root, fix), ops)
                    pr["p_twin_one"] = {int(k): self.p_own(self.twin(root, [k]), ops) for k in fix}
                    pr["d_twin"] = {int(k): round(float(np.linalg.norm(root["h"][k] - self.snap_slide_h(int(k), float(root["val"][k])))), 3) for k in fix}
                    if chain:
                        f = (chain[0]["kind"], chain[0]["slot"])
                        direct = [o for o in chain if (o["kind"], o["slot"]) != f]
                        pr["roll_plan"] = self.roll(root, goal, chain)
                        pr["roll_without_first"] = self.roll(root, goal, direct) if direct and len(direct) < len(chain) - 1 else None
                finally:
                    self._inner = False
                log["probe"] = pr
            return act, log
    return Probe


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    arm, n, seed = arg("--arm", "both"), int(arg("--n", 100)), int(arg("--seed", 401))
    rng = np.random.default_rng(0)
    if arm == "both":
        ag = probe_cls(A171.RangeAgent)(rng, ckpt_path=P.ROOT / "runs/171/scene_wnet_0.pt", own_path=A171.OWN, practice=False)
    else:
        ag = probe_cls(A170.ModelEffectsAgent)(rng, own_path=A170.OWN, practice=False)
    env = gym.make("visual-scene-v0", terminate_at_goal=False, width=P.R, height=P.R)
    res = P.run_episodes(ag, env, "put", n, seed=seed)
    res["var_map"], res["arm"] = ag.var_map, arm
    json.dump(res, open(OUT / f"locate_{arm}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1), flush=True)
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
