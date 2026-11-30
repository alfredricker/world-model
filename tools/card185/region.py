"""Card 185: belief about a token at the scale of a region, learned from the agent's own re-observations.

A sighting is a token z seen at world cell p at step t0. For a later step t1 of the same episode and a radius r, the
target is 1 if some cell in view at t1 within r of p (Chebyshev) shows a token within tau of z. A target counts only
where enough of the disk is in view at t1 (shares below). No class is used for the targets; classes score them.

  bash tools/card181/run.sh 500 python tools/card185/region.py --check [--seed 0]      data check -> runs/185/check_s<seed>.json
  bash tools/card181/run.sh 500 python tools/card185/region.py --seed 0                fit and test the head -> runs/185/rhead_s<seed>.pt, region_s<seed>.json
"""
import json
import resource
import sys
import time

import numpy as np
import torch

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, CHECK = int(arg("--seed", 0)), "--check" in sys.argv

import mem as M                                         # noqa: E402
from mem import K                                       # noqa: E402

torch.cuda.set_per_process_memory_fraction(0.5)
dev = "cuda"
RUNS = K.ROOT / "runs" / "185"
RADII, SHARE = (0, 2, 4), (1.0, 0.8, 0.6)               # a target at radius r counts when this share of the disk is in view
DTS = np.array([1, 2, 3, 4, 6, 8, 11, 15, 20, 28, 40, 55, 80, 110, 150, 200, 300, 450])
BINS = [(1, 5), (6, 20), (21, 50), (51, 150), (151, 10 ** 6)]
BIN_NAMES = ["1-5", "6-20", "21-50", "51-150", ">150"]
RC = M.RC
OFF = np.stack([RC[:, 1] - 4, RC[:, 0] - 3], 1)         # view cell -> offset (dx, dy) from the agent
TRAIN, TEST = ("train", "poke", "revisit"), ("test", "revisit_test")
GROUPS = dict(creature=[14, 15, 16], cow=[14], zombie=[15], skeleton=[16], arrow=[17], static=[K.ID[k] for k in K.STATIC], ground=[K.ID[k] for k in ("grass", "sand", "path", "water")])


def load(names):
    parts, off = [], 0
    for nm in names:
        p = K.load(nm)
        p["ep"] = p["ep"].astype(np.int64) + off
        off = int(p["ep"].max()) + 1
        parts.append(p)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def next_view(D):
    """For every step and view cell: the next step at which the same world cell is looked at (awake), or 10**9."""
    n = len(D["ep"])
    out = np.full((n, 62), 10 ** 9, np.int64)
    for a, b in M.episodes(D):
        nxt = np.full((64, 64), 10 ** 9, np.int64)
        for t in range(b - 1, a - 1, -1):
            x, y = D["pos"][t, 0] + OFF[:, 0], D["pos"][t, 1] + OFF[:, 1]
            inb = (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
            out[t, inb] = nxt[x[inb], y[inb]]
            if not D["sleep"][t]:
                nxt[x[inb], y[inb]] = t
    return out


def pairs(D, Z, tau, rng, k=3):
    """Sightings (every token that differs from the look at its cell one step before, plus k cells a step at random)
    and, for each, later steps: a fixed ladder of delays and the cell's next return to view."""
    sd = M.step_distance(D, Z)
    changed = np.nan_to_num(sd, nan=0.0) >= tau
    x, y = D["pos"][:, 0:1] + OFF[None, :, 0], D["pos"][:, 1:2] + OFF[None, :, 1]
    pick = (changed | (rng.random(changed.shape) < k / 62)) & ~D["sleep"][:, None] & (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
    t0, i = np.nonzero(pick)
    nv = next_view(D)[t0, i]
    end = np.zeros(len(D["ep"]), np.int64)
    for a, b in M.episodes(D):
        end[a:b] = b
    T1 = np.concatenate([t0[:, None] + DTS[None], nv[:, None]], 1)
    ok = T1 < end[t0][:, None]
    ok[:, -1] &= ~np.isin(nv - t0, DTS)                 # the return is not counted twice
    ok &= ~D["sleep"][np.minimum(T1, len(D["ep"]) - 1)]
    s, j = np.nonzero(ok)
    return dict(t0=t0[s], i=i[s], t1=T1[s, j], gap=T1[s, j] <= nv[s], changed=changed[t0[s], i[s]])


@torch.no_grad()
def label(D, Zg, P, tau):
    """Targets by tokens (y), the same by true class (yc, scoring only) and whether each radius counts (v)."""
    pos = torch.tensor(D["pos"].astype(np.int64), device=dev)
    off = torch.tensor(OFF, device=dev)
    cls = torch.tensor(D["cls"][:, M.M62].astype(np.int64), device=dev)
    n = len(P["t0"])
    y, yc, v = (np.zeros((n, 3), bool) for _ in range(3))
    for s in range(0, n, 16384):
        t0, i, t1 = (torch.tensor(P[k][s:s + 16384], device=dev) for k in ("t0", "i", "t1"))
        p = pos[t0] + off[i]
        q = pos[t1][:, None] + off[None]
        inb = ((q >= 0) & (q < 64)).all(-1)
        d = (q - p[:, None]).abs().amax(-1)
        match = ((Zg[t1] - Zg[t0, i][:, None]).norm(dim=-1) < tau) & inb
        same = (cls[t1] == cls[t0, i][:, None]) & inb
        for a, (r, sh) in enumerate(zip(RADII, SHARE)):
            inr = (d <= r) & inb
            disk = ((p + r).clamp(max=63) - (p - r).clamp(min=0) + 1).prod(-1)
            v[s:s + 16384, a] = (inr.sum(1) >= sh * disk - 1e-6).cpu().numpy()
            y[s:s + 16384, a] = (match & inr).any(1).cpu().numpy()
            yc[s:s + 16384, a] = (same & inr).any(1).cpu().numpy()
    return y, yc, v


def build(names, seed, rng):
    D = load(names)
    Zw, _ = M.encode(D, seed, "_b")
    stm = torch.load(K.ROOT / "runs" / "183" / f"statements_z_s{seed}.pt", weights_only=False)
    tau = float(torch.load(K.ROOT / "runs" / "182" / f"head_b_s{seed}.pt", weights_only=False)["tau"])
    P = pairs(D, Zw, tau, rng)
    Zg = torch.tensor(Zw, device=dev)
    P["y"], P["yc"], P["v"] = label(D, Zg, P, tau)
    P["dt"] = P["t1"] - P["t0"]
    P["cls"] = D["cls"][:, M.M62][P["t0"], P["i"]]
    P["ep"] = D["ep"][P["t0"]]
    return D, Zw, P, stm, tau


def bin_of(dt):
    b = np.full(len(dt), -1)
    for k, (lo, hi) in enumerate(BINS):
        b[(dt >= lo) & (dt <= hi)] = k
    return b


def auroc(s, y):
    y = y.astype(bool)
    if y.all() or not y.any():
        return float("nan")
    o = np.argsort(s, kind="stable")
    r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, r) / cnt)[inv]
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def ece(p, y, nb=10):
    b = np.minimum((p * nb).astype(int), nb - 1)
    return float(sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any()))


class Head(torch.nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(d + 3, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU())
        self.out = torch.nn.Linear(128, 3)

    def forward(self, z, dt):
        l = torch.log1p(dt.float().clamp(min=1))[:, None]
        return self.out(self.body(torch.cat([z, l / 6, torch.sin(l), torch.cos(l)], -1)))


if __name__ == "__main__":
    t0 = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(185 + SEED)
    res = dict(seed=SEED, radii=RADII, share=SHARE)
    if CHECK:
        for split, names in (("train", TRAIN), ("test", TEST)):
            D, Zw, P, stm, tau = build(names, SEED, rng)
            b = bin_of(P["dt"])
            out = {}
            for form, fm in (("all", np.ones(len(b), bool)), ("unseen_between", P["gap"])):
                out[form] = {}
                for g, ids in GROUPS.items():
                    m = np.isin(P["cls"], ids) & fm
                    rows = {}
                    for k, bn in enumerate(BIN_NAMES):
                        row = {}
                        for a, r in enumerate(RADII):
                            mm = m & (b == k) & P["v"][:, a]
                            row[f"r{r}"] = dict(n=int(mm.sum()), same_class=float(P["yc"][mm, a].mean()) if mm.any() else None,
                                                token_match=float(P["y"][mm, a].mean()) if mm.any() else None,
                                                agree=float((P["y"][mm, a] == P["yc"][mm, a]).mean()) if mm.any() else None)
                        rows[bn] = row
                    out[form][g] = rows
            res[split] = out
            sp = stm["spoiler"]
            zc = Zw.reshape(-1, 64)[::7]
            cc = D["cls"][:, M.M62].reshape(-1)[::7]
            aw = np.repeat(~D["sleep"], 62)[::7]
            fl = zc @ sp["w"] + sp["b"] >= 0
            res[split + "_spoiler_flag_by_class"] = {K.NAMES[c]: [int((cc[aw] == c).sum()), float(fl[aw & (cc == c)].mean())] for c in np.unique(cc[aw]) if (cc[aw] == c).sum() >= 30}
            sd = M.step_distance(D, Zw)
            ch = (np.nan_to_num(sd, nan=0.0) >= tau) & ~D["sleep"][:, None]
            c62 = D["cls"][:, M.M62]
            res[split + "_sightings"] = dict(steps=int((~D["sleep"]).sum()), changed_per_step=float(ch.sum() / (~D["sleep"]).sum()),
                                             changed_by_group={g: int(ch[np.isin(c62, ids)].sum()) for g, ids in GROUPS.items()},
                                             share_of_group_looks_that_changed={g: float(ch[np.isin(c62, ids) & ~D["sleep"][:, None]].mean()) for g, ids in GROUPS.items()},
                                             changed_flagged_by_spoiler=float((Zw[ch] @ sp["w"] + sp["b"] >= 0).mean()))
            print(f"== {split}: {len(P['t0'])} pairs; spoiler region {sp['region']}; flagged by class:",
                  {k: round(v[1], 3) for k, v in res[split + '_spoiler_flag_by_class'].items()})
            print("   sightings:", res[split + "_sightings"])
            for form in out:
                print(f"   -- {form}: P(same class within r) | P(token match within r) | n   by delay bin {BIN_NAMES}")
                for g in GROUPS:
                    for r in RADII:
                        cells = [out[form][g][bn][f"r{r}"] for bn in BIN_NAMES]
                        print(f"   {g:9s} r={r}  " + "  ".join("   -- " if c["n"] == 0 else f"{c['same_class']:.2f}|{c['token_match']:.2f}|{c['n']:<6d}" for c in cells))
        json.dump(res, open(RUNS / f"check_s{SEED}.json", "w"), indent=1)
    if not CHECK:
        torch.manual_seed(SEED)
        D, Zw, P, stm, tau = build(TRAIN, SEED, rng)
        Zg = torch.tensor(Zw, device=dev)
        T = {k: torch.tensor(P[k], device=dev) for k in ("t0", "i", "dt", "y", "v")}
        val = torch.tensor(P["ep"] % 7 == 0, device=dev)
        tr, va = torch.nonzero(~val)[:, 0], torch.nonzero(val)[:, 0]
        head = Head().to(dev)
        opt = torch.optim.Adam(head.parameters(), 1e-3)
        loss_of = lambda idx: (torch.nn.functional.binary_cross_entropy_with_logits(
            head(Zg[T["t0"][idx], T["i"][idx]], T["dt"][idx]), T["y"][idx].float(), reduction="none") * T["v"][idx]).sum() / T["v"][idx].sum()
        best, curve = (1e9, None), []
        EPOCHS = 8
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EPOCHS * (len(tr) // 8192 + 1))
        for epoch in range(EPOCHS):
            perm = tr[torch.randperm(len(tr), device=dev)]
            for s in range(0, len(perm), 8192):
                opt.zero_grad()
                loss_of(perm[s:s + 8192]).backward()
                opt.step(); sched.step()
            with torch.no_grad():
                lv = float(np.mean([float(loss_of(va[s:s + 65536])) for s in range(0, len(va), 65536)]))
            curve.append(lv)
            if lv < best[0]:
                best = (lv, {k: v.clone() for k, v in head.state_dict().items()})
        head.load_state_dict(best[1])
        res.update(pairs_train=int(len(tr)), pairs_val=int(len(va)), val_loss=curve, tau=tau)
        torch.save(dict(head=best[1], tau=tau, radii=RADII), RUNS / f"rhead_s{SEED}.pt")
        del Zg, T
        D, Zw, P, stm, tau = build(TEST, SEED, np.random.default_rng(1850 + SEED))
        Zg = torch.tensor(Zw, device=dev)
        with torch.no_grad():
            pr = np.concatenate([torch.sigmoid(head(Zg[torch.tensor(P["t0"][s:s + 65536], device=dev), torch.tensor(P["i"][s:s + 65536], device=dev)],
                                                    torch.tensor(P["dt"][s:s + 65536], device=dev))).cpu().numpy() for s in range(0, len(P["t0"]), 65536)])
        b = bin_of(P["dt"])
        mob = np.isin(P["cls"], GROUPS["creature"])
        res["test"] = {}
        for tgt, Y in (("class", P["yc"]), ("token", P["y"])):
            o = {}
            for a, r in enumerate(RADII):
                m = mob & P["v"][:, a]
                o[f"r{r}"] = dict(
                    n_dt_le_30=int((m & (P["dt"] <= 30)).sum()), auroc_dt_le_30=auroc(pr[m & (P["dt"] <= 30), a], Y[m & (P["dt"] <= 30), a]),
                    mean_p_dt_le_20=float(pr[m & (P["dt"] <= 20), a].mean()), mean_p_dt_gt_150=float(pr[m & (P["dt"] > 150), a].mean()),
                    rate_dt_le_20=float(Y[m & (P["dt"] <= 20), a].mean()), rate_dt_gt_150=float(Y[m & (P["dt"] > 150), a].mean()),
                    ece_creatures=ece(pr[m, a], Y[m, a]), ece_all_tokens=ece(pr[P["v"][:, a], a], Y[P["v"][:, a], a]),
                    base_rate_dt_le_30=float(Y[m & (P["dt"] <= 30), a].mean()),
                    by_group={g: {bn: [int((np.isin(P["cls"], ids) & P["v"][:, a] & (b == k)).sum()),
                                       float(pr[np.isin(P["cls"], ids) & P["v"][:, a] & (b == k), a].mean()), float(Y[np.isin(P["cls"], ids) & P["v"][:, a] & (b == k), a].mean())]
                                  for k, bn in enumerate(BIN_NAMES)} for g, ids in GROUPS.items()})
            res["test"][tgt] = o
        c4 = res["test"]["class"]["r4"]
        res["criterion1"] = dict(auroc=c4["auroc_dt_le_30"], recent_minus_stale=c4["mean_p_dt_le_20"] - c4["mean_p_dt_gt_150"], ece=c4["ece_creatures"])
        print(f"seed {SEED}: val loss by epoch {[round(x, 4) for x in curve]}")
        for tgt in ("class", "token"):
            for r in RADII:
                c = res["test"][tgt][f"r{r}"]
                print(f"  {tgt:5s} r={r}: creatures, delay <= 30: AUROC {c['auroc_dt_le_30']:.3f} (n {c['n_dt_le_30']}, base rate {c['base_rate_dt_le_30']:.2f});"
                      f" mean belief <=20 {c['mean_p_dt_le_20']:.2f} (rate {c['rate_dt_le_20']:.2f}), >150 {c['mean_p_dt_gt_150']:.2f} (rate {c['rate_dt_gt_150']:.2f});"
                      f" ECE creatures {c['ece_creatures']:.3f}, all tokens {c['ece_all_tokens']:.3f}")
        for g in ("cow", "zombie", "skeleton", "arrow", "static", "ground"):
            for r in RADII:
                c = res["test"]["class"][f"r{r}"]["by_group"][g]
                print(f"    {g:8s} r={r} belief|class rate: " + "  ".join(f"{c[bn][1]:.2f}|{c[bn][2]:.2f}" for bn in BIN_NAMES))
        json.dump(res, open(RUNS / f"region_s{SEED}.json", "w"), indent=1)
    print(f"{time.time() - t0:.0f} s, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
