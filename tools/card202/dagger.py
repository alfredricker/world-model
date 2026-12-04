"""Card 202: the learner's own play, labelled by the demonstrator (DAgger, Ross et al. 2011).

The policy acts in fresh unmodified worlds. At every state it reaches, the recording script (the demonstrator, which
reads the true map; declared, C3) is asked what it would do there; that answer is stored as the label and the learner's
own action is what is executed (the script's, with probability --mix). The learner's inputs are unchanged: tokens, pose
and bank. Stored in the format of the caches, so the next fit reads recordings and own play alike; the executed actions
and how each episode ended are kept too, so the critic learns from what the learner's own actions led to.

  bash tools/card181/run.sh 580 python tools/card202/dagger.py --ckpt pol_full_nb_s0 --round 1 [--worlds 200] [--steps 600]
      [--temp 0.5] [--mix 0.0]      -> runs/202/cache/{meta,win,z}_dag<round>*      (world seeds 204000 + 1000 * round + i)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.argv += ["--live", "x"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live as LV  # noqa: E402
import policy as PL  # noqa: E402
import prep2  # noqa: E402

sys.path.insert(0, str(PL.P.ROOT / "tools" / "card181"))
import record as R  # noqa: E402

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
CK, RND, NW, STEPS = arg("--ckpt", "pol_full_s0"), int(arg("--round", 1)), int(arg("--worlds", 200)), int(arg("--steps", 600))
TEMP, MIX = float(arg("--temp", 0.5)), float(arg("--mix", 0.0))
dev = "cuda"

if __name__ == "__main__":
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.5)))
    ck = torch.load(PL.OUT / f"{CK}.pt")
    PL.BANK, PL.NEARON, PL.READ = ck["bank"], ck.get("near", False), ck.get("read", "sum")
    net = PL.Net().to(dev); net.load_state_dict(ck["net"]); net.eval()
    seeds = 204000 + 1000 * RND + np.arange(NW)
    Wd = LV.Worlds(seeds, STEPS, enc_seed=ck["seed"], stats=ck["stats"])
    D = Wd.D
    R.EPS = 0.0
    ex = [R.Explorer(e, np.random.default_rng(int(sd))) for e, sd in zip(Wd.envs, seeds)]
    lab = np.full((NW, STEPS), -1, np.int8)
    g = torch.Generator(device=dev).manual_seed(RND)
    rng = np.random.default_rng(RND)
    prev = torch.full((NW,), PL.NA, dtype=torch.long, device=dev)
    with torch.no_grad():
        for t in range(STEPS):
            Wd.observe()
            lv = np.flatnonzero(Wd.alive)
            if len(lv) == 0:
                break
            idx = torch.as_tensor(Wd.index(lv), device=dev); lvt = torch.as_tensor(lv, device=dev)
            h = net.state(D, idx, prev[lvt], None)
            lg = torch.log_softmax(net.policy(h, net.gnull[None].expand(len(lv), -1)), 1)
            a = (lg.argmax(1) if TEMP <= 0 else torch.multinomial(torch.softmax(lg / TEMP, 1), 1, generator=g)[:, 0]).cpu().numpy()
            for k, i in enumerate(lv):
                lab[i, t] = ex[i].act()[0]
                if MIX > 0 and rng.random() < MIX:
                    a[k] = lab[i, t]
            prev[lvt] = torch.as_tensor(a, device=dev)
            Wd.step({int(i): int(x) for i, x in zip(lv, a)})
    res = Wd.summary()
    # the steps lived, in the caches' layout: world after world, step after step
    T = Wd.t
    lens = np.where(Wd.death >= 0, Wd.death + 1, T)
    rows = np.concatenate([i * STEPS + np.arange(lens[i]) for i in range(NW)])
    new = np.full(NW * STEPS, -1, np.int64); new[rows] = np.arange(len(rows))
    rt = torch.as_tensor(rows, device=dev)
    win = D["win"][rt].cpu().numpy().astype(np.int64)                                                # entries: old step * 62 + cell
    ok = win >= 0
    win = np.where(ok, new[np.clip(win, 0, None) // 62] * 62 + np.clip(win, 0, None) % 62, -1).astype(np.int32)
    z = torch.cat([D["zw"].view(-1, 62, 64)[rt], Wd.zb_raw[rt]], 1).cpu().numpy()
    ep = np.concatenate([np.full(lens[i], i) for i in range(NW)])
    tin = np.concatenate([np.arange(lens[i]) for i in range(NW)])
    last = np.r_[ep[1:] != ep[:-1], True]
    meta = dict(ep=ep, tin=tin, act=Wd.log["act"].reshape(-1)[rows].astype(np.int8), lab=lab.reshape(-1)[rows],
                face=D["face"][rt].cpu().numpy().astype(np.int8), light=Wd.log["light"].reshape(-1)[rows],
                sleep=Wd.log["sleep"].reshape(-1)[rows], ev_death=last & (Wd.death[ep] >= 0), scripted=np.ones(len(rows), bool),
                src=np.full(len(rows), 10 + RND, np.int8))
    C = prep2.CACHE
    np.savez(C / f"meta_dag{RND}.npz", **meta)
    np.save(C / f"z_dag{RND}_s{ck['seed']}.npy", z)
    np.save(C / f"win_dag{RND}.npy", win.reshape(len(rows), 2, 2 * LV.W + 1, 2 * LV.W + 1))
    agree = float((meta["act"] == meta["lab"]).mean())
    res.update(round=RND, ckpt=CK, temp=TEMP, mix=MIX, rows=int(len(rows)), agree_with_demonstrator=agree, seconds=time.time() - t0)
    json.dump(res, open(PL.OUT / f"dag{RND}_{CK}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("death_step", "achievements")}))
