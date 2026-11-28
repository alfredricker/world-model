"""Card 175: scoring. Truth is read here and nowhere else.

  score175.py [--set val|fresh] <name> ...     runs/175/<name>.pt (else runs/174, runs/173) -> runs/175/score_<set>_<name>.json

Factors: card 173's label-free rule (tools/card173/score173.py). What is new against card 174's scoring:
  A factor belongs to the variable whose windows move it most (mean 5-step change where only that variable differs), if that
  is at least 3 times its change where nothing differs; otherwise it belongs to none. A variable's factors are pooled, so a
  variable with two numbers to it (the cube on the table) may hold two factors without one being counted as stray.
  Reading (AUROC), share of change and stray movement are card 174's, over the pooled coordinates.
  The cube's two table axes: R^2 of x and of y from the cube's coordinates, linear and quadratic (squares and products),
  fitted on half the episodes and tested on the other half, frames with the cube on the table.
  Label-free: the correlation cost of the state (sum of squared off-diagonal correlations) and the held-out loss.
"""
import json, os, resource, sys
import numpy as np
import torch
import factors as FA
import score as SC
import score173 as S3
import score174 as S4

OUT = FA.ROOT / "runs/175"
DEV, NAMES, GAP, T, SET = FA.DEV, SC.NAMES, S3.GAP, FA.T, S4.SET
FLOOR = 3.0


def r2(X, y, a, b):
    X1 = np.c_[X, np.ones(len(X))]
    w, *_ = np.linalg.lstsq(X1[a], y[a], rcond=None)
    p = X1[b] @ w
    return round(float(1 - ((y[b] - p) ** 2).sum() / ((y[b] - y[b].mean()) ** 2).sum()), 3)


def quad(X):
    k = X.shape[1]
    return np.c_[X, X ** 2, np.stack([X[:, i] * X[:, j] for i in range(k) for j in range(i)], 1)] if k > 1 else np.c_[X, X ** 2]


def find(name):
    for d in (OUT, FA.ROOT / "runs/174", S3.OUT):
        if (d / f"{name}.pt").exists():
            return d / f"{name}.pt"
    raise FileNotFoundError(name)


def main():
    mv, Xv = S4.load_set()
    sets = S4.pair_sets(mv)
    Xt = np.load(FA.OUT / "feat_train.npy", mmap_mode="r")
    E = mv["drawer"].shape[0]
    D = S3.differ(mv); n = D.sum(-1); nf = S4.near_flip(mv)
    ep = np.repeat(np.arange(E), T); tab = SC.on_table(mv["cube"]).reshape(-1)
    a, b = (ep < E // 2) & tab, (ep >= E // 2) & tab
    cx, cy = mv["cube"][..., 0].reshape(-1), mv["cube"][..., 1].reshape(-1)
    for name in [x for x in sys.argv[1:] if not x.startswith("--") and x not in ("val", "fresh")]:
        ck = torch.load(find(name), map_location=DEV, weights_only=False)
        K = ck["K"]
        net = FA.Factors(K=K).to(DEV); net.load_state_dict(ck["state_dict"]); net.eval()
        with torch.no_grad():
            S_tr = SC.encode(net, Xt[:100].reshape(-1, 1024, 64)).reshape(100, T, K)
            S = SC.encode(net, Xv)
        Sv = S.reshape(E, T, K)
        used, groups, _ = S3.factor_rule(S_tr)
        if not groups:
            used, groups = np.ones(K, bool), [[k] for k in range(K)]
        c = np.abs(Sv[:, GAP:] - Sv[:, :-GAP]) * used[None, None]
        tot = c.sum(-1)
        f = np.stack([c[..., g].sum(-1) for g in groups], -1)                                   # [E, T-GAP, factor]
        mov = np.stack([f[D[..., i] & (n == 1)].mean(0) for i in range(5)], 0)                  # [variable, factor]
        none = f[(n == 0) & ~nf].mean(0)
        owner = [int(mov[:, j].argmax()) if mov[:, j].max() >= FLOOR * none[j] else -1 for j in range(len(groups))]
        coords = {v: sorted(k for j, g in enumerate(groups) if owner[j] == i for k in g) for i, v in enumerate(NAMES)}
        share, stray, stray_press = {}, {}, {}
        for i, v in enumerate(NAMES):
            if not coords[v]:
                share[v], stray[v], stray_press[v] = 0.0, None, None
                continue
            fv = c[..., coords[v]].sum(-1); m = D[..., i] & (n == 1)
            share[v] = round(100 * float(fv[m].sum() / tot[m].sum()), 1)
            stray[v] = round(100 * float(fv[~D[..., i] & ~nf].mean() / fv[m].mean()), 1)
            stray_press[v] = round(100 * float(fv[~D[..., i] & nf].mean() / fv[m].mean()), 1)

        def dist(nm, ia, ib):
            d = np.abs(S[ia] - S[ib]) * used[None]
            return dict(whole=d.sum(-1), own={v: d[:, coords[v]].sum(-1) for v in NAMES})
        c1 = SC.crit1(dist, sets)[SET]
        u = np.where(used)[0]
        C = np.corrcoef(S[:, u].T)
        cube = coords["cube"]
        axes = dict(coordinates=cube, n_factors=sum(o == 0 for o in owner))
        for tag, y in (("x", cx), ("y", cy)):
            axes[tag] = dict(linear=r2(S[:, cube], y, a, b), quadratic=r2(quad(S[:, cube]), y, a, b),
                             each_linear={int(k): r2(S[:, [k]], y, a, b) for k in cube}) if cube else None
            axes[tag + "_whole_state_quadratic"] = r2(quad(S[:, u]), y, a, b)
        r = dict(set=SET, K=K, seed=ck["seed"], steps=ck["steps"], lam_cov=ck.get("lam_cov", 0.0),
                 n_used=int(used.sum()), factors=[[int(k) for k in g] for g in groups], n_factors=len(groups),
                 owner=[NAMES[o] if o >= 0 else None for o in owner], n_unowned=sum(o < 0 for o in owner), coordinates=coords,
                 each_variable_has_a_factor=bool(all(coords[v] for v in NAMES)), n_with_factor=sum(bool(coords[v]) for v in NAMES),
                 reading={v: (c1[v]["own"] if coords[v] else None) for v in NAMES}, share_pct=share, stray_pct=stray, stray_hand_on_button_pct=stray_press,
                 n_share_80=sum(x >= 80.0 for x in share.values()), cube_axes=axes,
                 corr_cost=round(float((C ** 2).sum() - (np.diag(C) ** 2).sum()), 3), max_abs_corr=round(float(np.abs(C - np.eye(len(u))).max()), 2),
                 std_per_coordinate=[round(float(x), 3) for x in S.std(0)])
        if not ck.get("bound") and SET == "val":
            ckg = torch.load(FA.OUT / "g.pt", map_location=DEV, weights_only=False)
            g = FA.PoseTerm().to(DEV); g.load_state_dict(ckg["state_dict"]); g.eval()
            r["held_out"] = S3.val_nce(Sv, torch.from_numpy(((mv["pose"] - ckg["mu"]) / ckg["sd"]).astype(np.float32)).to(DEV), g)
        json.dump(r, open(OUT / f"score_{SET}_{name}.json", "w"), indent=1)
        print(f"[{SET} {name}] K {K} cov {r['lam_cov']} factors {r['factors']} owner {r['owner']} | has {r['n_with_factor']}/5 | reading {r['reading']} | share {share} | stray {stray}"
              f" | cube x {axes['x']} y {axes['y']} | corr cost {r['corr_cost']} max {r['max_abs_corr']} | held-out {r.get('held_out')}", flush=True)
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
