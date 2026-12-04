"""Card 202.1: the agent's own play toward goals it draws from its own bank (data policy, declared C3).

In new unmodified worlds the agent keeps one goal at a time. It draws an entry of its bank 3 to 15 cells away, rarer
tokens more often (weight 1 / the number of entries in its bank window that look the same; no labels), and wants that
token beside it; or, with probability 0.3, a body token seen in the data. It keeps the goal until the token is observed
where the goal says (beside the agent, or in the body slot), or 40 steps pass. It acts by softmax(-closeness / tau)
over the actions the support head gives 2% or more. Nothing reads the simulator.

Stored in the layout of the caches (card 202's dagger.py), so the next fit reads recordings and own play alike.

  bash tools/card181/run.sh 580 python tools/card202_1/play.py --ckpt cl_B_conv_r0_s0 --round 1 [--worlds 300]
      [--steps 600] [--tau 0.3]      -> runs/202/cache/{meta,win,z}_op<round>s<seed>*      (world seeds 205000 + ...)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.argv += ["--arm", "A"] if "--arm" not in sys.argv else []
sys.path.insert(0, str(Path(__file__).resolve().parent))
import close as C  # noqa: E402
from close import NA, P, PL, W, arg, dev, prep2  # noqa: E402

sys.path.insert(0, str(P.ROOT / "tools" / "card202"))
import live as LV  # noqa: E402

CK, RND, NW, STEPS, TAU = arg("--ckpt", ""), int(arg("--round", 1)), int(arg("--worlds", 300)), int(arg("--steps", 600)), float(arg("--tau", 0.3))
P_BODY, HOLD = 0.3, 40
SIDE = 2 * W + 1

if __name__ == "__main__":
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.5)))
    net, ck = C.load_net(CK)
    seed = ck["seed"]
    seeds = 205000 + 10000 * seed + 1000 * RND + np.arange(NW)
    Wd = LV.Worlds(seeds, STEPS, enc_seed=seed, stats=ck["stats"])
    D = Wd.D
    g = torch.Generator(device=dev).manual_seed(100 * seed + RND)
    rng = np.random.default_rng(100 * seed + RND)
    prev = torch.full((NW,), NA, dtype=torch.long, device=dev)
    lin = torch.arange(SIDE * SIDE, device=dev)
    dist = (lin // SIDE - W).abs() + (lin % SIDE - W).abs()
    far = (dist >= 3) & (dist <= 15)
    nb4 = torch.as_tensor(C.NB4, device=dev)
    gpool = {k: v.to(dev) for k, v in ck["gpool"].items()}
    gset = torch.zeros(NW, 4, PL.LAT, device=dev)                 # the goal's embeddings (a body goal repeats one)
    gtok = torch.zeros(NW, 64, device=dev)
    gslot = torch.full((NW,), -1, dtype=torch.long, device=dev)   # -1: a world goal
    gage = np.full(NW, HOLD + 1)
    stat = dict(drawn=0, reached=0, body=0, body_reached=0)
    with torch.no_grad():
        for t in range(STEPS):
            Wd.observe()
            lv = np.flatnonzero(Wd.alive)
            if len(lv) == 0:
                break
            idx = torch.as_tensor(Wd.index(lv), device=dev); lvt = torch.as_tensor(lv, device=dev)
            # is the goal observed where it says?
            zv = D["zw"].view(-1, 62, 64)[idx][:, nb4].float()                                        # (m, 4, 64)
            hit_w = ((zv * gtok[lvt][:, None]).sum(-1) > C.TH_COS).any(1)
            sl = gslot[lvt].clamp(min=0)
            hit_b = (D["zbs"][idx, sl].float() - gtok[lvt]).abs().amax(-1) < 1e-2
            hit = torch.where(gslot[lvt] >= 0, hit_b, hit_w).cpu().numpy() & (gage[lv] <= HOLD)
            stat["reached"] += int(hit.sum()); stat["body_reached"] += int((hit & (gslot[lvt] >= 0).cpu().numpy()).sum())
            for k, i in enumerate(lv):
                if not (hit[k] or gage[i] >= HOLD):
                    continue
                e = D["win"][int(idx[k]), 0].long()
                ok = (e >= 0) & far
                if rng.random() < P_BODY or not ok.any():
                    j = int(rng.integers(0, len(gpool["slot"])))
                    gtok[i], gslot[i] = gpool["tok"][j], gpool["slot"][j]
                    gset[i] = net.psi_body(gtok[i][None], gslot[i][None]).expand(4, -1)
                    stat["body"] += 1
                else:
                    z = D["zw"][e.clamp(min=0)].float()                                               # (625, 64)
                    known = e >= 0
                    cnt = ((z @ z.T > C.TH_COS) & known[None]).sum(1).float().clamp(min=1)
                    w = torch.where(ok, 1.0 / cnt, torch.zeros_like(cnt))
                    j = int(torch.multinomial(w, 1, generator=g))
                    gtok[i], gslot[i] = z[j], -1
                    gset[i] = net.goal_set(z[j][None])[0]
                gage[i] = 0
                stat["drawn"] += 1
            h = net.state(D, idx, prev[lvt], None)
            dcl = net.closeness(h, gset[lvt])
            p0 = torch.softmax(net.policy(h, net.gnull[None].expand(len(lv), -1)), 1)
            ok = (p0 >= 0.02) | (p0 == p0.amax(1, keepdim=True))
            a = torch.multinomial(torch.softmax((-dcl).masked_fill(~ok, -1e9) / TAU, 1), 1, generator=g)[:, 0]
            prev[lvt] = a
            gage[lv] += 1
            Wd.step({int(i): int(x) for i, x in zip(lv, a.cpu().numpy())})
    res = Wd.summary()
    lens = np.where(Wd.death >= 0, Wd.death + 1, Wd.t)
    rows = np.concatenate([i * STEPS + np.arange(lens[i]) for i in range(NW)])
    new = np.full(NW * STEPS, -1, np.int64); new[rows] = np.arange(len(rows))
    rt = torch.as_tensor(rows, device=dev)
    win = D["win"][rt].cpu().numpy().astype(np.int64)
    c = np.clip(win, 0, None)
    win = np.where(win >= 0, new[c // 62] * 62 + c % 62, -1).astype(np.int32)
    z = torch.cat([D["zw"].view(-1, 62, 64)[rt], Wd.zb_raw[rt]], 1).cpu().numpy()
    ep = np.concatenate([np.full(lens[i], i) for i in range(NW)])
    tin = np.concatenate([np.arange(lens[i]) for i in range(NW)])
    last = np.r_[ep[1:] != ep[:-1], True]
    act = Wd.log["act"].reshape(-1)[rows].astype(np.int8)
    meta = dict(ep=ep, tin=tin, act=act, lab=act, face=D["face"][rt].cpu().numpy().astype(np.int8), light=Wd.log["light"].reshape(-1)[rows],
                sleep=Wd.log["sleep"].reshape(-1)[rows], ev_death=last & (Wd.death[ep] >= 0), scripted=np.ones(len(rows), bool),
                src=np.full(len(rows), 20 + RND, np.int8))
    nm = f"op{RND}s{seed}"
    np.savez(prep2.CACHE / f"meta_{nm}.npz", **meta)
    np.save(prep2.CACHE / f"z_{nm}_s{seed}.npy", z)
    np.save(prep2.CACHE / f"win_{nm}.npy", win.reshape(len(rows), 2, SIDE, SIDE))
    res.update(round=RND, ckpt=CK, tau=TAU, rows=int(len(rows)), goals=stat, goal_reached_share=stat["reached"] / max(stat["drawn"], 1),
               action_share={PL.KINDS[k]: float((PL.KIND[act] == k).mean()) for k in range(6)}, seconds=time.time() - t0)
    json.dump(res, open(C.OUT / f"play_{nm}_{CK}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("death_step", "achievements")}))
