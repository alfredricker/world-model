"""Card 177: factor_slots, card 168's discover_slots with its five patch rules replaced by the frozen label-free state.

Same outputs as tools/card168/model.py's discover_slots (meta, targets), so SceneWNet, its training, card 168's test and
card 169's planner run unchanged. No truth.

Replaced: what is a slide (patch-change ratio), a slide's value (SVD of patch change), "changed" (Otsu on patch change),
a lock's state (2-means over Fisher patches), which lock belongs to which slide (press-flip rate).
In their place: the 12 numbers of a frozen fit of cards 174/176 (FACTOR_FIT, default the lowest held-out loss of six),
grouped into factors by card 173's label-free rule (the groups stored by card 176's scoring).
  tie      a touched place -> the factor its touches move most
  value    the first principal direction of that factor's coordinates, carried over the stretch between touches of the place
  changed  the carried value's change across a touch of the place above its change when the place was not touched
           (1.35 x the 94th percentile, measured between two halves of a stretch)
  state    2-means over the factor's coordinates
  lock of  place b is the lock of place a if b's state before a pull at a tells moved from not moved (balanced accuracy >= 70%)
Kept from card 168, unchanged: the places (k-means on contacts, 15% links), the movable group, the carry-over while the hand is
on a part, the cube's position and presence targets and the 22% "shut" rule.
"""
import json, os
import numpy as np
import torch
from sklearn.cluster import KMeans
import factors as FA
import model as M

ROOT = M.ROOT
FIT = os.environ.get("FACTOR_FIT", "k12_s5h")
CONTRAST = 70.0


def find(name):
    for d in ("runs/176", "runs/174"):
        if (ROOT / d / f"{name}.pt").exists():
            return ROOT / d / f"{name}.pt"
    raise FileNotFoundError(name)


def state(Z):
    ck = torch.load(find(FIT), map_location=M.DEV, weights_only=False)
    net = FA.Factors(K=ck["K"]).to(M.DEV); net.load_state_dict(ck["state_dict"]); net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(Z), 256):
            out.append(net(torch.from_numpy(np.ascontiguousarray(Z[i:i + 256])).to(M.DEV).float()).cpu().numpy())
    return np.concatenate(out, 0)


def groups():
    return json.load(open(ROOT / f"runs/176/score_fresh_{FIT}.json"))["factors"]


def carry(ep, at, raw, binary):
    """Over each stretch that ends with a touch of the part: the median (or majority) of the frames with the hand elsewhere."""
    out = np.zeros(len(raw), np.float32) if binary else raw.astype(np.float32).copy()
    msk = np.zeros(len(raw), bool)
    for e_id in np.unique(ep):
        idx = np.where(ep == e_id)[0]
        s0 = 0
        for k_i in range(len(idx)):
            if k_i == len(idx) - 1 or at[idx[k_i]]:
                seg = idx[s0:k_i + 1]
                clean = seg[~at[seg]]
                if len(clean) > 0:
                    out[seg] = float(np.mean(raw[clean]) >= 0.5) if binary else float(np.median(raw[clean]))
                    msk[seg] = True
                s0 = k_i + 1
    return out, msk


def carried_noise(ep, at, raw):
    """How far a carried value moves when nothing happened: within each stretch, the median of every other frame against the
    median of the rest (frames with the hand elsewhere)."""
    d = []
    for e_id in np.unique(ep):
        idx = np.where(ep == e_id)[0]
        s0 = 0
        for k_i in range(len(idx)):
            if k_i == len(idx) - 1 or at[idx[k_i]]:
                seg = idx[s0:k_i + 1]
                clean = seg[~at[seg]]
                if len(clean) >= 2:
                    d.append(abs(float(np.median(raw[clean[::2]])) - float(np.median(raw[clean[1::2]]))))
                s0 = k_i + 1
    return np.array(d)


def bal(x, y):
    return 100.0 * float(x[y].mean() + (~x[~y]).mean()) / 2


def factor_slots(Z, tc, ep):
    # ---- kept from card 168: places, groups of places, the movable group
    km = KMeans(10, n_init=10, random_state=0).fit(tc[:, :3])
    pl = km.labels_
    cen = km.cluster_centers_.astype(np.float32)
    same = ep[:-1] == ep[1:]
    disp = np.linalg.norm(tc[:, 3:6] - tc[:, :3], axis=1)
    mv = disp > 0.3
    ca = pl[mv]
    cb = np.linalg.norm(tc[mv, None, 3:6] - cen[None], axis=-1).argmin(1)
    T = np.zeros((10, 10), np.float64)
    np.add.at(T, (ca, cb), 1)
    Sm = T / np.maximum(T.sum(1, keepdims=True), 1)
    link = (Sm >= 0.15) & (Sm.T >= 0.15)
    g = np.arange(10)
    for _ in range(10):
        for a in range(10):
            for b in range(10):
                if link[a, b]:
                    g[a] = g[b] = min(g[a], g[b])
    min_touches = max(120, int(0.02 * len(tc)))
    slots = [int(u) for u in np.unique(g) if (g[pl] == u).sum() >= min_touches]
    n_slots = len(slots)
    mov_u = max(slots, key=lambda u: int((g == u).sum()))
    mov_si = slots.index(mov_u)

    slot_chg = np.zeros((len(tc) - 1, n_slots), np.float32)
    slot_has_chg = np.zeros((len(tc) - 1, n_slots), bool)
    val_y = np.zeros((len(tc), n_slots), np.float32)
    val_m = np.zeros((len(tc), n_slots), bool)
    slot_kind = ["other"] * n_slots
    slot_kind[mov_si] = "mov"
    m_mov = (g[pl[:-1]] == mov_u) & same
    slot_chg[same, mov_si] = (m_mov[same] & (disp[:-1][same] > 0.25)).astype(np.float32)
    slot_has_chg[same, mov_si] = True

    # ---- new: the label-free state in place of the patch rules
    S, G = state(Z), groups()
    dF = np.stack([np.abs(S[1:][:, c] - S[:-1][:, c]).sum(-1) for c in G], 1)             # [touch, factor]
    base = dF[same].mean(0) + 1e-9
    fix = [si for si in range(n_slots) if si != mov_si]
    tie, tie_rel, prop, pm, cut, chg, st, stm = {}, {}, {}, {}, {}, {}, {}, {}
    for si in fix:
        u = slots[si]
        at = g[pl] == u
        m = (g[pl[:-1]] == u) & same
        rel = dF[m].mean(0) / base
        tie[si] = int(rel.argmax())
        tie_rel[si] = [round(float(x), 2) for x in rel]
        X = S[:, G[tie[si]]]
        mu = X[~at].mean(0)
        v1 = np.linalg.svd(X[~at] - mu, full_matrices=False)[2][0]
        s_raw = (X - mu) @ v1
        s_raw = (s_raw - s_raw[~at].mean()) / (s_raw[~at].std() + 1e-6)
        prop[si], pm[si] = carry(ep, at, s_raw, False)
        d_raw = np.abs(s_raw[1:] - s_raw[:-1])
        cut[si] = float(1.35 * np.quantile(carried_noise(ep, at, s_raw), 0.94))             # for a carried value
        cut_raw = float(1.35 * np.quantile(d_raw[same & ~at[:-1] & ~at[1:]], 0.94))          # for a single frame's value
        both = same & pm[si][:-1] & pm[si][1:]
        chg[si] = m & np.where(both, np.abs(prop[si][1:] - prop[si][:-1]) > cut[si], d_raw > cut_raw)
        st_raw = KMeans(2, n_init=10, random_state=0).fit(X[~at]).predict(X)
        st[si], stm[si] = carry(ep, at, st_raw, True)

    contrast, cause_of = {}, {}
    for a in fix:
        att = (g[pl[:-1]] == slots[a]) & same & (disp[:-1] > 0.10)
        ya = chg[a][att]
        if min(int(ya.sum()), int((~ya).sum())) < 20:
            continue
        for b in fix:
            if b == a:
                continue
            k = stm[b][:-1][att]
            x, y = st[b][:-1][att][k] > 0.5, ya[k]
            if min(int(y.sum()), int((~y).sum())) < 20:
                continue
            v = bal(x, y)
            contrast[(a, b)] = round(max(v, 100.0 - v), 1)
        cands = {b: v for (a2, b), v in contrast.items() if a2 == a}
        if cands and max(cands.values()) >= CONTRAST:
            cause_of[a] = max(cands, key=cands.get)
    eff_sis = sorted(cause_of)
    for a in eff_sis:
        slot_kind[a] = "slide"
        val_y[:, a], val_m[:, a] = prop[a], pm[a]
        slot_chg[same, a] = chg[a][same].astype(np.float32)
        slot_has_chg[same, a] = True
    for a, b in cause_of.items():
        slot_kind[b] = "lock"
        att = (g[pl[:-1]] == slots[a]) & same & (disp[:-1] > 0.10) & stm[b][:-1]
        s_b = st[b][:-1][att] > 0.5
        r0 = float(chg[a][att][~s_b].mean()) if (~s_b).any() else 0.0
        r1 = float(chg[a][att][s_b].mean()) if s_b.any() else 0.0
        lst = (1.0 - st[b] if r0 > r1 else st[b]).astype(np.float32) * stm[b]                # 1 = the slide moves when pulled
        val_y[:, b], val_m[:, b] = lst, stm[b]
        both_l = same & stm[b][:-1] & stm[b][1:]
        slot_chg[same, b] = (both_l[same] & (np.abs(lst[1:][same] - lst[:-1][same]) > 0.5)).astype(np.float32)
        slot_has_chg[same & both_l, b] = True

    # ---- kept from card 168: the cube's position and presence, with the container read from its slide's value
    zc = tc[g[pl] == mov_u, 2]
    z_med = float(np.median(zc))
    z_mad = float(np.median(np.abs(zc - z_med)))
    z_cut = z_med + 6.0 * max(z_mad, 0.02)
    put_m = (g[pl[:-1]] == mov_u) & same & (disp[:-1] > 0.25) & (tc[:-1, 5] > z_cut)
    put_xy = np.median(tc[:-1][put_m, 3:5], 0) if put_m.any() else np.zeros(2, np.float32)
    cont_si = min(eff_sis, key=lambda si: np.linalg.norm(cen[g == slots[si], :2].mean(0) - put_xy)) if eff_sis else None
    is_cont_shut = np.zeros(len(Z), bool)
    s_open, s_closed = 0.0, 0.0
    if cont_si is not None and put_m.any():
        s_vals = val_y[:, cont_si]
        s_open = float(np.median(s_vals[np.where(put_m)[0] + 1]))
        q_lo, q_hi = float(np.quantile(s_vals[val_m[:, cont_si]], 0.05)), float(np.quantile(s_vals[val_m[:, cont_si]], 0.95))
        s_closed = q_lo if abs(s_open - q_lo) > abs(s_open - q_hi) else q_hi
        span = max(abs(s_open - s_closed), 1e-3)
        is_cont_shut = np.abs(s_vals - s_closed) < 0.22 * span
    aim_y = np.zeros((len(Z), 3), np.float32)
    aim_m = np.zeros(len(Z), bool)
    vis_y = np.zeros(len(Z), np.float32)
    vis_m = np.zeros(len(Z), bool)
    pre_mov = (g[pl] == mov_u) & (disp > 0.25)
    aim_y[pre_mov] = tc[pre_mov, :3]
    aim_m[pre_mov] = True
    vis_y[pre_mov] = 1.0
    vis_m[pre_mov] = True
    for e_id in np.unique(ep):
        idx = np.where(ep == e_id)[0]
        inside_cont = False
        cur_pos = None
        for k_i, idx_i in enumerate(idx):
            if pre_mov[idx_i]:
                inside_cont = bool(tc[idx_i, 2] > z_cut)
                cur_pos = tc[idx_i, :3]
            elif inside_cont:
                if is_cont_shut[idx_i]:
                    vis_y[idx_i] = 0.0; vis_m[idx_i] = True
                elif cont_si is not None and abs(val_y[idx_i, cont_si] - s_open) < 0.35 * abs(s_open - s_closed):
                    vis_y[idx_i] = 1.0; vis_m[idx_i] = True
                    if cur_pos is not None and not aim_m[idx_i]:
                        aim_y[idx_i] = cur_pos; aim_m[idx_i] = True
            elif cur_pos is not None:
                if not aim_m[idx_i]:
                    aim_y[idx_i] = cur_pos; aim_m[idx_i] = True
                vis_y[idx_i] = 1.0; vis_m[idx_i] = True
            if pre_mov[idx_i]:
                inside_cont = bool(tc[idx_i, 5] > z_cut)
                cur_pos = tc[idx_i, 3:6]
                if k_i + 1 < len(idx):
                    nxt_i = idx[k_i + 1]
                    if not aim_m[nxt_i]:
                        aim_y[nxt_i] = cur_pos; aim_m[nxt_i] = True
                    vis_y[nxt_i] = 1.0; vis_m[nxt_i] = True
            elif inside_cont and cont_si is not None and k_i < len(idx) - 1 and slot_chg[idx_i, cont_si] > 0.5:
                cur_pos = None
                slot_chg[idx_i, mov_si] = 1.0

    meta = dict(
        cen=cen, group=g, slots=slots, slot_kind=slot_kind, mov_si=mov_si,
        eff_sis=eff_sis, cause_of=cause_of, cont_si=cont_si, z_cut=z_cut, s_open=s_open, s_closed=s_closed,
        factor_fit=FIT, factors=G, tie=tie, tie_rel=tie_rel, chg_cut={k: round(v, 3) for k, v in cut.items()},
        contrast={f"{a}<-{b}": v for (a, b), v in contrast.items()},
    )
    targets = dict(
        pl=pl, same=same, slot_chg=slot_chg, slot_has_chg=slot_has_chg,
        val_y=val_y, val_m=val_m, aim_y=aim_y, aim_m=aim_m, vis_y=vis_y, vis_m=vis_m,
    )
    return meta, targets
