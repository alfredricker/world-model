"""Card 175: card 174's fit (tools/card174/fit174.py) plus one term, a cost on correlation between coordinates.

  fit175.py --K 6 --seed 2 --cov 0.3 --steps 4000 --out k6_s2_c03 [--amp 1]     -> runs/175/<out>.pt
  --cov 0 is card 174's fit exactly.
  --trace N prints each coordinate's deviation every N steps; --floor x sets the floor below; --onset N switches the cost on
  at step N (full at N + 400); --var w adds VICReg's variance hinge at 0.2. The last three are the gate's diagnostics.
The term: over every state of the batch (1,824 frames), the correlation matrix of the K coordinates; the cost is the sum of its
squared off-diagonal entries (Barlow Twins' redundancy term, on one view). A coordinate's deviation is floored at 0.02, the
factor rule's "unused" line, so a coordinate that has gone flat costs nothing. Scale-free: shrinking a coordinate does not pay.
"""
import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import os, resource
import factors as FA

OUT = FA.ROOT / "runs/175"
AMP = bool(int(FA.arg("--amp", 0)))
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
TAU, LAM_SLOW = 0.5, 1.0
LAM_COV = float(FA.arg("--cov", 0.0))
TRACE = int(FA.arg("--trace", 0))
ONSET, LAM_VAR = int(FA.arg("--onset", 0)), float(FA.arg("--var", 0.0))


FLOOR = float(FA.arg("--floor", 0.02))


def corr_cost(s, floor=FLOOR):
    z = s - s.mean(0, keepdim=True)
    cov = z.T @ z / (len(s) - 1)
    sd = cov.diagonal().clamp_min(0).sqrt().clamp_min(floor)
    c = cov / (sd[:, None] * sd[None, :])
    return c.pow(2).sum() - c.diagonal().pow(2).sum()
DEV, T, BATCH, BUF, SWAP, SWAP_EVERY = FA.DEV, FA.T, FA.BATCH, FA.BUF, FA.SWAP, FA.SWAP_EVERY
arg = FA.arg


def fit():
    K, seed, out = int(arg("--K", 8)), int(arg("--seed", 0)), arg("--out", "fit")
    steps, bound = int(arg("--steps", 4000)), bool(int(arg("--bound", 0)))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    ck = torch.load(FA.OUT / "g.pt", map_location=DEV, weights_only=False)
    assert ck.get("win", 5) == FA.WIN and ck.get("ring", [6, 20]) == [FA.RING_LO, FA.RING_HI]
    g = FA.PoseTerm().to(DEV); g.load_state_dict(ck["state_dict"]); g.eval()
    for p in g.parameters():
        p.requires_grad_(False)
    meta = FA.load_meta("train")
    X = np.load(FA.OUT / "feat_train.npy", mmap_mode="r")
    NE = X.shape[0]
    pose_all = ((meta["pose"] - ck["mu"]) / ck["sd"]).astype(np.float32)
    ids = rng.choice(NE, BUF, replace=False)
    feat = torch.from_numpy(np.stack([np.asarray(X[i]) for i in ids])).to(DEV)
    pose = torch.from_numpy(pose_all[ids]).to(DEV)
    tr_keys = ("cube", "drawer", "window", "locks")
    cast = lambda k, a: np.asarray(a, np.float32 if k != "locks" else np.int64)
    truth = [torch.from_numpy(cast(k, meta[k][ids])).to(DEV) for k in tr_keys] if bound else None

    net = FA.Factors(K=K).to(DEV)
    net.log_tau.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    t0, acc_run, last = time.time(), 0.0, time.time()
    zero = torch.zeros(BATCH, dtype=torch.long, device=DEV)
    for st in range(1, steps + 1):
        if st % SWAP_EVERY == 0:
            slots, new = rng.choice(BUF, SWAP, replace=False), rng.choice(NE, SWAP, replace=False)
            sl = torch.from_numpy(slots).to(DEV)
            feat[sl] = torch.from_numpy(np.stack([np.asarray(X[i]) for i in new])).to(DEV)
            pose[sl] = torch.from_numpy(pose_all[new]).to(DEV)
            if bound:
                for k_i, k in enumerate(tr_keys):
                    truth[k_i][sl] = torch.from_numpy(cast(k, meta[k][new])).to(DEV)
        e, t, ce, ct = FA.sample_by_truth(pose, truth, BATCH, gen) if bound else FA.sample(pose, BATCH, gen)
        C = ce.shape[1]
        t1 = torch.where(t < T - 1, t + 1, t - 1)                                         # the consecutive step
        frames = torch.cat([feat[e, t], feat[e, t1], feat[ce.reshape(-1), ct.reshape(-1)]], 0).float()
        with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
            s = net(frames)
        s = s.float()
        sa, s1, sc = s[:BATCH], s[BATCH:2 * BATCH], s[2 * BATCH:].reshape(BATCH, C, K)
        logit = -(sa[:, None] - sc).abs().sum(-1) / TAU
        if not bound:
            logit = logit + g(pose[e, t][:, None].expand(-1, C, -1), pose[ce, ct])
        nce = F.cross_entropy(logit, zero)
        slow = (sa - s1).abs().sum(-1).mean()
        cc = corr_cost(s)
        ramp = 1.0 if not ONSET else min(1.0, max(0.0, (st - ONSET) / 400.0))      # --onset N: no cost before step N, full at N + 400
        loss = nce + LAM_SLOW * slow + LAM_COV * ramp * cc
        if LAM_VAR:                                                                 # --var w: VICReg's variance hinge at 0.2
            loss = loss + LAM_VAR * F.relu(0.2 - s.std(0)).mean()
        for pg in opt.param_groups:
            pg["lr"] = 1e-3 * min(1.0, st / 200.0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        scaler.step(opt); scaler.update()
        acc_run = 0.98 * acc_run + 0.02 * float((logit.argmax(1) == 0).float().mean())
        if TRACE and (st % TRACE == 0 or st in (1, 10, 25, 50, 100)):
            print(f"trace {st} nce {nce.item():.3f} corr {cc.item():.3f} std " + " ".join(f"{x:.3f}" for x in s.std(0).tolist()), flush=True)
        if time.time() - last > 30 or st == steps:
            last = time.time()
            print(f"step {st} {time.time()-t0:.0f}s nce {nce.item():.3f} slow {slow.item():.3f} corr {cc.item():.3f} picks true {100*acc_run:.1f}% "
                  f"std {s.std(0).mean().item():.3f} used {(s.std(0) > 0.02).sum().item()}/{K}", flush=True)
    torch.save(dict(state_dict=net.state_dict(), K=K, seed=seed, steps=steps, sec=round(time.time() - t0, 1), bound=bound,
                    picks_true_pct=round(100 * acc_run, 1), tau=TAU, lam_slow=LAM_SLOW, lam_cov=LAM_COV, floor=FLOOR, onset=ONSET, lam_var=LAM_VAR, amp=AMP), OUT / f"{out}.pt")
    print(f"saved {out}.pt steps {steps} in {time.time()-t0:.0f}s picks true {100*acc_run:.1f}% | peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
          f"peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fit()
