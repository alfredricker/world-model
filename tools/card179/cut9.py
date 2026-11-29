"""Card 179: the cut that says two readings of a slide differ, measured on the kind of pairs it is used on. No truth.

Card 168 sets it from consecutive frames with nothing changed: max(1.35 x the 94th percentile of |value change|, 0.18).
Two consecutive frames are one touch apart and nearly the same picture; the test and the planner compare frames far apart
(a frame with a goal image). Here the same form and the same constants are measured over every pair of frames between two
touches of the part (the part cannot have moved; the hand, the cube and the other parts have).
"""
import numpy as np
import model as M


def stretch_pairs(ep, at, v):
    d = []
    for e_id in np.unique(ep):
        idx = np.where(ep == e_id)[0]
        s0 = 0
        for k_i in range(len(idx)):
            if k_i == len(idx) - 1 or at[idx[k_i]]:
                x = v[idx[s0:k_i + 1]]
                if len(x) >= 2:
                    i, j = np.triu_indices(len(x), 1)
                    d.append(np.abs(x[i] - x[j]))
                s0 = k_i + 1
    return np.concatenate(d)


def new_cuts(Val, meta, tc, ep):
    pl = np.linalg.norm(tc[:, None, :3] - meta["cen"][None], axis=-1).argmin(1)
    out = {}
    for k, kd in enumerate(meta["slot_kind"]):
        if kd == "slide":
            d = stretch_pairs(ep, meta["group"][pl] == meta["slots"][k], Val[:, k])
            out[k] = float(max(1.35 * np.quantile(d, 0.94), 0.18))
    return out


def recut(net, meta, Z, tc, ep):
    new = new_cuts(M.encode_all(net, Z)[1], meta, tc, ep)
    meta["slot_cuts_consecutive"] = {k: meta["slot_cuts"][k] for k in new}
    meta["slot_cuts"] = {**meta["slot_cuts"], **new}
    return meta
