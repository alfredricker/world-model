"""Card 177, after the verdict: why the drawer reads weakly. No training; existing fits and checkpoints only. Truth scores.

  drawer.py -> runs/177/drawer.json
For the picked label-free fit (k12_s5h) and the fit whose drawer reads best (k12_s2h), drawer with the window as control:
  A  the state against truth on test frames: R^2 of the opening from the tied factor (first direction; its coordinates;
     quadratic), error in cm by condition (cube on the table or in the drawer, hand at the part or away), the shift of a
     read-out fitted with the cube on the table when the cube is inside, and how well 4 cm steps of opening are told apart
  B  card 141's two pair cells at each stage: one frame's value, the carried value, the model's read value (at the best cut
     found with truth on training pairs, and at the model's own cut), with og5 beside it
  C  the targets on the training frames against truth, card 177's and card 168's: carried value, "changed", the 22% shut
     rule, and the cube's in-view target
"""
import json, os, resource
import numpy as np
import torch
import common as C141
import model as M
import fslots as FS
from premise2 import best_cut

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
OUT = M.ROOT / "runs/177"
rd = lambda x, k=1: None if x is None else round(float(x), k)


def lin(XL, yL, XT):
    A = lambda X: np.c_[X, np.ones(len(X))]
    w, *_ = np.linalg.lstsq(A(XL), yL, rcond=None)
    return A(XT) @ w


def quad(X):
    k = X.shape[1]
    return np.c_[X, X ** 2, np.stack([X[:, i] * X[:, j] for i in range(k) for j in range(i)], 1)] if k > 1 else np.c_[X, X ** 2]


def r2(p, y):
    return round(float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3)


def pair_rows(v, tL, tT, aL, bL, aT, bT, fL, fT, mL=None, mT=None, own_cut=None, split=None):
    """fL, fT: a value per frame ([N] or [N, k]); the distance of a pair is the L1 difference."""
    dist = lambda f, a, b: np.abs(f[a] - f[b]).reshape(len(a), -1).sum(-1)
    dL, dT = dist(fL, aL, bL), dist(fT, aT, bT)
    kL = np.ones(len(aL), bool) if mL is None else mL[aL] & mL[bL]
    kT = np.ones(len(aT), bool) if mT is None else mT[aT] & mT[bT]
    gL = np.abs(tL[v][aL] - tL[v][bL]); gT = np.abs(tT[v][aT] - tT[v][bT])
    kk = kL & ((gL < 0.01) | (gL >= 0.04))
    bc = best_cut(dL[kk], (gL >= 0.04)[kk])
    sc = lambda cut, k: {c.split()[1]: x["bal"] for c, x in C141.score_pairs(tT, aT[k], bT[k], {v: dT[k] > cut}).items() if "1-4" not in c}
    out = dict(best_cut=sc(bc, kT), pairs_scored_pct=rd(100 * kT.mean()))
    if own_cut is not None:
        out["own_cut"] = sc(own_cut, kT)
    if split:
        k4 = kT & ((gT < 0.01) | (gT >= 0.04))
        for name, m in split.items():
            k = k4 & m
            out[name] = dict(bal=C141.bal(dT[k] > bc, (gT >= 0.04)[k]), n=int(k.sum()))
    return out


def targets_check(meta, tgt, t, tc, ep):
    same = ep[:-1] == ep[1:]
    out = {}
    for v in ("drawer", "window"):
        si = max(meta["eff_sis"], key=lambda s: abs(np.corrcoef(tgt["val_y"][tgt["val_m"][:, s], s], t[v][tgt["val_m"][:, s]])[0, 1]))
        m = tgt["val_m"][:, si]
        hc = tgt["slot_has_chg"][:, si] & same
        out[v] = dict(slot=int(si), frames_with_target_pct=rd(100 * m.mean()), value_corr=rd(abs(np.corrcoef(tgt["val_y"][m, si], t[v][m])[0, 1]), 3),
                      changed_bal=C141.bal(tgt["slot_chg"][hc, si] > 0.5, (np.abs(t[v][1:] - t[v][:-1]) > 0.01)[hc]))
    ci = meta["cont_si"]
    m = tgt["val_m"][:, ci]
    s = tgt["val_y"][:, ci]
    span = max(abs(meta["s_open"] - meta["s_closed"]), 1e-3)
    shut = np.abs(s - meta["s_closed"]) < 0.22 * span
    y = t["drawer"] < 0.03
    dv = np.abs(s - meta["s_closed"])
    bc = best_cut(-dv[m], y[m])
    ins = t["where"] != "table"
    vm, vy = tgt["vis_m"], tgt["vis_y"] > 0.5
    out["shut_rule"] = dict(container_is_drawer=bool(out["drawer"]["slot"] == ci), bal=C141.bal(shut[m], y[m]), bal_best_cut_on_the_value=C141.bal(-dv[m] > bc, y[m]),
                            truly_shut_pct=rd(100 * y[m].mean()), called_shut_pct=rd(100 * shut[m].mean()),
                            called_shut_but_open_cm_median=rd(100 * np.median(t["drawer"][m & shut & ~y])) if (m & shut & ~y).any() else None)
    out["cube_in_view_target"] = dict(frames_with_target_pct=rd(100 * vm.mean()), bal_all=C141.bal(vy[vm], (t["where"] != "hidden")[vm]),
                                      cube_in_drawer=dict(n=int((vm & ins).sum()), with_target_pct=rd(100 * (vm & ins).sum() / max(ins.sum(), 1)),
                                                          bal=C141.bal(vy[vm & ins], (t["where"] == "open")[vm & ins])))
    return out


def main():
    tL, tT = C141.truth(C141.LEARN), C141.truth(C141.TEST)
    ZL, tcL, epL = M.load_split(C141.LEARN)
    ZT, tcT, epT = M.load_split(C141.TEST)
    aL, bL = C141.pairs(tL, seed=0); aT, bT = C141.pairs(tT, seed=0)
    res = {}

    def models(names):
        out = {}
        for nm in names:
            ck = torch.load(M.ROOT / nm, map_location=M.DEV, weights_only=False)
            net = M.SceneWNet(n_slots=ck["n_slots"], mov_si=ck["mov_si"]).to(M.DEV); net.load_state_dict(ck["state_dict"]); net.eval()
            out[nm] = (M.encode_all(net, ZL)[1], M.encode_all(net, ZT)[1], ck)
        return out

    # ---- card 168's rules: targets and model (og5)
    meta8, tgt8 = M.discover_slots(ZL, tcL, epL)
    res["card168"] = dict(targets=targets_check(meta8, tgt8, tL, tcL, epL))
    og5 = models(["runs/168/scene_wnet_0.pt"])["runs/168/scene_wnet_0.pt"]
    res["card168"]["pairs_model"] = {v: pair_rows(v, tL, tT, aL, bL, aT, bT, og5[0][:, og5[2]["var_map"][v]], og5[1][:, og5[2]["var_map"][v]],
                                                  own_cut=og5[2]["meta"]["slot_cuts"][og5[2]["var_map"][v]]) for v in ("drawer", "window")}
    print("card168", json.dumps(res["card168"]), flush=True)

    for fit, wn in (("k12_s5h", ["runs/177/wnet_k12_s5h_0.pt", "runs/177/wnet_k12_s5h_1.pt", "runs/177/wnet_k12_s5h_2.pt"]), ("k12_s2h", ["runs/177/wnet_k12_s2h_0.pt"])):
        FS.FIT = fit
        meta, tgt = FS.factor_slots(ZL, tcL, epL)
        SL, ST, G = FS.state(ZL), FS.state(ZT), FS.groups()
        r = dict(targets=targets_check(meta, tgt, tL, tcL, epL), state={}, pairs={})
        g = meta["group"]
        plT = np.linalg.norm(tcT[:, None, :3] - meta["cen"][None], axis=-1).argmin(1)
        md = models(wn)
        for v in ("drawer", "window"):
            si = r["targets"][v]["slot"]
            u = meta["slots"][si]
            c = G[meta["tie"][si]]
            atL, atT = g[tgt["pl"]] == u, g[plT] == u
            XL, XT = SL[:, c], ST[:, c]
            mu = XL[~atL].mean(0)
            v1 = np.linalg.svd(XL[~atL] - mu, full_matrices=False)[2][0]
            pL, pT = (XL - mu) @ v1, (XT - mu) @ v1
            sd0, m0 = pL[~atL].std() + 1e-6, pL[~atL].mean()
            pL, pT = (pL - m0) / sd0, (pT - m0) / sd0
            yL, yT = 100 * tL[v], 100 * tT[v]
            # A. the state against truth
            pq = lin(quad(XL), yL, quad(XT))
            insL, insT = tL["where"] != "table", tT["where"] != "table"
            err = np.abs(pq - yT)
            ref = ~insL & ~atL
            pb = lin(quad(XL[ref]), yL[ref], quad(XT))
            rk = lambda x: np.argsort(np.argsort(x)).astype(float)
            clean = ~insT & ~atT
            bins = [(lo, lo + 4) for lo in range(0, int(np.ceil(yT.max())), 4)]
            mb = [(pT[clean & (yT >= lo) & (yT < hi)].mean(), pT[clean & (yT >= lo) & (yT < hi)].std(), int((clean & (yT >= lo) & (yT < hi)).sum())) for lo, hi in bins]
            r["state"][v] = dict(
                coordinates=[int(k) for k in c], opening_max_cm=rd(yT.max()),
                r2_first_direction=r2(lin(pL[:, None], yL, pT[:, None]), yT), r2_coordinates_linear=r2(lin(XL, yL, XT), yT), r2_coordinates_quadratic=r2(pq, yT),
                r2_whole_state_quadratic=r2(lin(quad(SL), yL, quad(ST)), yT), rank_corr_first_direction=rd(abs(np.corrcoef(rk(pT), rk(yT))[0, 1]), 3),
                median_error_cm=dict(all=rd(np.median(err), 2), cube_on_table_hand_away=rd(np.median(err[~insT & ~atT]), 2), cube_in_drawer_hand_away=rd(np.median(err[insT & ~atT]), 2),
                                     hand_at_part=rd(np.median(err[atT]), 2)),
                frames_pct=dict(cube_in_drawer=rd(100 * insT.mean()), hand_at_part=rd(100 * atT.mean())),
                read_out_fitted_with_cube_on_table=dict(shift_cm_cube_on_table=rd(np.mean((pb - yT)[~insT & ~atT]), 2), shift_cm_cube_in_drawer=rd(np.mean((pb - yT)[insT & ~atT]), 2),
                                                        median_error_cm_cube_in_drawer=rd(np.median(np.abs(pb - yT)[insT & ~atT]), 2)),
                steps_of_4cm=[dict(cm=f"{lo}-{hi}", n=n, mean=rd(m, 2), sd=rd(s, 2)) for (lo, hi), (m, s, n) in zip(bins, mb)],
                separation_of_adjacent_steps=[rd(abs(mb[i + 1][0] - mb[i][0]) / np.sqrt((mb[i][1] ** 2 + mb[i + 1][1] ** 2) / 2 + 1e-9), 2) for i in range(len(mb) - 1) if min(mb[i][2], mb[i + 1][2]) >= 20])
            # B. the pair cells, stage by stage
            split = {"cube in drawer in either frame": insT[aT] | insT[bT], "cube on table in both": ~(insT[aT] | insT[bT]), "hand at part in either frame": atT[aT] | atT[bT],
                     "hand away in both": ~(atT[aT] | atT[bT])}
            cT, cmT = FS.carry(epT, atT, pT, False)
            rows = {"one frame, first direction": pair_rows(v, tL, tT, aL, bL, aT, bT, pL, pT, split=split),
                    "one frame, the factor's coordinates": pair_rows(v, tL, tT, aL, bL, aT, bT, XL, XT, split=split),
                    "carried value (the target's form)": pair_rows(v, tL, tT, aL, bL, aT, bT, tgt["val_y"][:, si], cT, mL=tgt["val_m"][:, si], mT=cmT, split=split)}
            for nm, (VL, VT, ck) in md.items():
                k = ck["var_map"][v]
                rows["model " + nm.split("/")[-1]] = pair_rows(v, tL, tT, aL, bL, aT, bT, VL[:, k], VT[:, k], own_cut=ck["meta"]["slot_cuts"][k], split=split)
                rows["model " + nm.split("/")[-1]]["value_corr_with_truth"] = rd(abs(np.corrcoef(VT[:, k], yT)[0, 1]), 3)
            r["pairs"][v] = rows
        res[fit] = r
        print(fit, json.dumps(r), flush=True)
    json.dump(res, open(OUT / "drawer.json", "w"), indent=1)
    print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
