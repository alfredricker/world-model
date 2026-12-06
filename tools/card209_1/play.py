"""Card 209.1, data: the agent's own play toward goals it draws from its own bank (data policy, declared C3).

In new unmodified worlds the recording script plays the first 20 to 140 steps (as before a trial of card 209); from
there the agent of card 209 acts: at each step the action whose imagined next state is closest to "this token beside
me". It keeps one goal at a time, a world token drawn from its own bank 2 to 15 cells away (rarer tokens more often,
never one that no code names), until that token is observed beside it or 40 steps pass. The agent reads tokens, pose
and bank only. The simulator's labels (position, the local map, the items, asleep) are stored beside each step for
scoring, as in the recordings; the position is the declared pose.

Stored in the layout of the caches, so a fit reads recordings and own play alike: the first worlds as
`own<round>s<seed>` (to learn from), the last --held as `own<round>hs<seed>` (held out).

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 590 python tools/card209_1/play.py --seed 0 --round 1
      [--model 208.3/t_tok_plain_code_mask_bal_plik_s0] [--ckpt cl_td_before_s0] [--cdir 209] [--worlds 240] [--held 40] [--steps 190]
      -> runs/202/cache/{meta,win,z}_own<round>[h]s<seed>*, runs/209.1/play_own<round>s<seed>.json   (world seeds 205000 + ...)
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if "--out" not in sys.argv:
    sys.argv += ["--out", "209.1"]
_spec = importlib.util.spec_from_file_location("close209", HERE.parent / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
S, PL, P, NA, OFF, W, dev, arg, prep2 = C.S, C.PL, C.P, C.NA, C.OFF, C.W, C.dev, C.arg, C.prep2
sys.path.insert(0, str(P.ROOT / "tools" / "card202"))
import live as LV  # noqa: E402

sys.path.insert(0, str(P.ROOT / "tools" / "card181"))
import record as R  # noqa: E402

SEED, RND = C.SEED, int(arg("--round", 1))
CK, CDIR = arg("--ckpt", f"cl_td_before_s{SEED}"), P.ROOT / "runs" / arg("--cdir", "209")
NW, HELD, STEPS, HOLD = int(arg("--worlds", 240)), int(arg("--held", 40)), int(arg("--steps", 190)), 40
SIDE = 2 * W + 1


@torch.no_grad()
def choose(net, M, D, idx, z, g):
    St = M.encode(D, idx)
    sc = torch.stack([torch.sigmoid(C.beside_score(net, C.imagine(M, St, torch.full_like(idx, a)), z)) for a in range(NA)], 1)
    return (sc + 1e-6 * torch.rand(sc.shape, device=dev, generator=g)).argmax(1)


def dump(name, Wd, worlds, lab, T0, src):
    """The steps lived by these worlds, in the caches' layout: world after world, step after step."""
    D = Wd.D
    lens = np.where(Wd.death >= 0, Wd.death + 1, Wd.t)
    rows = np.concatenate([i * STEPS + np.arange(lens[i]) for i in worlds])
    new = np.full(Wd.n * STEPS, -1, np.int64); new[rows] = np.arange(len(rows))
    rt = torch.as_tensor(rows, device=dev)
    win = D["win"][rt].cpu().numpy().astype(np.int64)
    c = np.clip(win, 0, None)
    win = np.where(win >= 0, new[c // 62] * 62 + c % 62, -1).astype(np.int32)
    z = torch.cat([D["zw"].view(-1, 62, 64)[rt], Wd.zb_raw[rt]], 1).cpu().numpy()
    ep = np.concatenate([np.full(lens[i], k) for k, i in enumerate(worlds)])
    tin = np.concatenate([np.arange(lens[i]) for i in worlds])
    wid = np.concatenate([np.full(lens[i], i) for i in worlds])
    last = np.r_[ep[1:] != ep[:-1], True]
    act = Wd.log["act"].reshape(-1)[rows].astype(np.int8)
    meta = dict(ep=ep, tin=tin, act=act, lab=act, face=D["face"][rt].cpu().numpy().astype(np.int8), light=Wd.log["light"].reshape(-1)[rows],
                sleep=Wd.log["sleep"].reshape(-1)[rows], ev_death=last & (Wd.death[wid] >= 0), scripted=np.ones(len(rows), bool), last=last,
                src=np.full(len(rows), src, np.int8), agent=tin >= T0[wid], **{k: v.reshape((-1,) + v.shape[2:])[rows] for k, v in lab.items()})
    np.savez(prep2.CACHE / f"meta_{name}.npz", **meta)
    np.save(prep2.CACHE / f"z_{name}_s{SEED}.npy", z)
    np.save(prep2.CACHE / f"win_{name}.npy", win.reshape(len(rows), 2, SIDE, SIDE))
    return meta


if __name__ == "__main__":
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.44)))
    C.OUT.mkdir(parents=True, exist_ok=True)
    M, mck = C.load_model()
    net, ck = C.load_close(CK, CDIR)
    seeds = 205000 + 10000 * SEED + 1000 * RND + np.arange(NW)
    Wd = LV.Worlds(seeds, STEPS, enc_seed=SEED, stats=ck["stats"])
    D = Wd.D
    D["pact"] = torch.full((D["n"],), NA, dtype=torch.long, device=dev)
    R.EPS = 0.0
    ex = [R.Explorer(e, np.random.default_rng(int(sd))) for e, sd in zip(Wd.envs, seeds)]
    from crafter import constants as CC
    ITEMS = list(CC.items)
    rng = np.random.default_rng(1000 * SEED + RND)
    g = torch.Generator(device=dev).manual_seed(1000 * SEED + RND)
    T0 = rng.integers(20, 141, NW)
    lab = dict(pos=np.zeros((NW, STEPS, 2), np.int16), mat=np.zeros((NW, STEPS, 7, 9), np.int8), obj=np.zeros((NW, STEPS, 7, 9), np.int8),
               inv=np.zeros((NW, STEPS, len(ITEMS)), np.int8))
    prev = torch.full((NW,), NA, dtype=torch.long, device=dev)
    gtok = torch.zeros(NW, 64, device=dev)
    gage = np.full(NW, HOLD)
    dist = torch.as_tensor(np.abs(np.arange(SIDE * SIDE) // SIDE - W) + np.abs(np.arange(SIDE * SIDE) % SIDE - W), device=dev)
    far = (dist >= 2) & (dist <= 15)
    stat = dict(drawn=0, reached=0, none_to_draw=0)
    with torch.no_grad():
        for t in range(STEPS):
            Wd.observe()
            lv = np.flatnonzero(Wd.alive)
            if len(lv) == 0:
                break
            for i in lv:
                e = Wd.envs[i]; p = e._player
                lab["pos"][i, t] = p.pos
                lab["mat"][i, t], lab["obj"][i, t] = R.local(e)
                lab["inv"][i, t] = [p.inventory[k] for k in ITEMS]
            D["pact"][torch.as_tensor(Wd.index(lv), device=dev)] = prev[torch.as_tensor(lv, device=dev)]
            acts = {int(i): int(ex[i].act()[0]) for i in lv if t < T0[i]}
            ag = np.array([i for i in lv if t >= T0[i]], int)
            if len(ag):
                idx = torch.as_tensor(Wd.index(ag), device=dev); it = torch.as_tensor(ag, device=dev)
                zv = D["zw"].view(-1, 62, 64)[idx][:, C.NB4].float()
                hit = ((zv * gtok[it][:, None]).sum(-1) > C.TH).any(1).cpu().numpy() & (gage[ag] < HOLD)
                stat["reached"] += int(hit.sum())
                for k, i in enumerate(ag):
                    if not (hit[k] or gage[i] >= HOLD):
                        continue
                    e = D["win"][int(idx[k]), 0].long()
                    known = e >= 0
                    z = D["zw"][e.clamp(min=0)].float()
                    ok = known & ((z @ C.CW.T).amax(-1) > C.TH)                  # a code names it
                    if not (ok & far).any():
                        stat["none_to_draw"] += 1
                        continue
                    cnt = ((z @ z.T > C.TH) & known[None]).sum(1).float().clamp(min=1)
                    j = int(torch.multinomial(torch.where(ok & far, 1.0 / cnt, torch.zeros_like(cnt)), 1, generator=g))
                    gtok[i], gage[i] = z[j], 0
                    stat["drawn"] += 1
                a = choose(net, M, D, idx, gtok[it], g).cpu().numpy()
                acts.update({int(i): int(v) for i, v in zip(ag, a)})
                gage[ag] += 1
            for i, a in acts.items():
                prev[i] = a
            Wd.step(acts)
    res = Wd.summary(marks=())
    tr, he = np.arange(NW - HELD), np.arange(NW - HELD, NW)
    out = {}
    for name, worlds, src in ((f"own{RND}s{SEED}", tr, 30), (f"own{RND}hs{SEED}", he, 0)):
        m = dump(name, Wd, worlds, lab, T0, src)
        ag, act, day = m["agent"], m["act"].astype(int), m["light"] >= 0.5
        out[name] = dict(steps=int(len(act)), agent_steps=int(ag.sum()), agent_day_steps=int((ag & day).sum()), agent_asleep=float(m["sleep"][ag].mean()),
                         agent_action_share={PL.KINDS[k]: float((PL.KIND[act[ag]] == k).mean()) for k in range(6)},
                         agent_actions=np.bincount(act[ag], minlength=NA).tolist())
    res.update(round=RND, model=C.MODEL, ckpt=CK, worlds=NW, held=HELD, goals=stat, goal_reached_share=stat["reached"] / max(stat["drawn"], 1), sets=out, seconds=time.time() - t0)
    json.dump(res, open(C.OUT / f"play_own{RND}s{SEED}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("death_step", "achievements")}))
