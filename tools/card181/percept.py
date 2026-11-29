"""Card 181, measurement A: a tile encoder trained with no labels and no decoder, and what a linear read-out finds in it.

Training signal: the pose says which view cell of one frame is the same world tile in another frame of the episode.
For each tile, the same world tile in the other frame is the positive; every other tile of both frames is a negative,
in one softmax (card 098.2: both light conditions among the candidates). Inventory slots are tied the same way between
frames a few steps apart. Labels are used only by the read-outs at the end.

  bash tools/card181/run.sh 400 python tools/card181/percept.py --seed 0 [--steps 3000] [--arm enc|raw]
      -> runs/181/percept_<arm>_s<seed>.json, runs/181/enc_s<seed>.pt
"""
import json
import resource
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import common as K

t0 = time.time()
arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED, STEPS, ARM, DIM = int(arg("--seed", 0)), int(arg("--steps", 3000)), arg("--arm", "enc"), int(arg("--dim", 64))
BATCH, TEMP, MAXGAP, CUT = 192, float(arg("--temp", 0.1)), int(arg("--maxgap", 200)), 0.7
VAL = "--val" in sys.argv                               # choose settings on learning episodes 85-99, never on the test episodes
LIGHT_SHARE, ALIGN = float(arg("--lightshare", 0.0)), float(arg("--align", 0.0))
CSAT, WARM, FAR = float(arg("--c", 0.5)), int(arg("--warm", 0)), float(arg("--far", 0.0))
CTX, FILT = "--ctx" in sys.argv, arg("--filter", "both")
PAIR, ETAG = arg("--pair", "light"), arg("--tag", "")     # --pair bright: no simulator daylight in the sampler (card 182.1)
dev = "cuda"
torch.cuda.set_per_process_memory_fraction(0.5)
torch.manual_seed(SEED); np.random.seed(SEED)
rng = np.random.default_rng(SEED)
M62 = np.ones((7, 9), bool); M62[3, 4] = False
RC = np.argwhere(M62)                                   # the 62 view cells that are not the agent's own
STATIC = ["water", "grass", "stone", "path", "sand", "tree", "coal", "iron", "table", "furnace", "lava", "diamond"]
KEY = ["tree", "stone", "coal", "iron", "table", "water", "grass", "sand", "path"]


class Enc(nn.Module):
    def __init__(self, d=DIM):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(147 + (6 if CTX else 0), 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, d))

    def forward(self, x):                               # x: (B, 80, 147) uint8: the tiles of B frames
        x = x.float() / 255
        if CTX:                                         # the frame's own mean colour and spread, the same for all its tiles
            w = x[:, :62].reshape(len(x), -1, 3)
            x = torch.cat([x, torch.cat([w.mean(1), w.std(1)], -1)[:, None].expand(-1, 80, -1)], -1)
        return F.normalize(self.net(x), dim=-1)


def tokens(D):
    """(n, 80, 147) uint8 on the GPU: 62 world tiles then 18 inventory slots."""
    w, h = K.tiles(D["obs"])
    n = len(w)
    return torch.cat([torch.tensor(w[:, M62].reshape(n, 62, 147)), torch.tensor(h.reshape(n, 18, 147))], 1).to(dev)


def match_table():
    """For a pose difference (dx, dy): for each of the 62 cells, the index of the same world tile in the other frame, or -1."""
    idx = -np.ones((7, 9), int); idx[M62] = np.arange(62)
    tab = -np.ones((17, 13, 62), int)
    for dx in range(-8, 9):
        for dy in range(-6, 7):
            for i, (r, c) in enumerate(RC):
                r2, c2 = r - dy, c - dx
                if 0 <= r2 < 7 and 0 <= c2 < 9:
                    tab[dx + 8, dy + 6, i] = idx[r2, c2]
    return torch.tensor(tab, device=dev)


def moved_flags(D, tok, tab):
    """(n, 62) bool, no labels: the tile's pixels differ from the same world tile one step later or one step earlier by
    far more than the frame's typical tile does (a creature came or went, a block was dug or placed)."""
    n = len(tok)
    pos, ep = torch.tensor(D["pos"].astype(int), device=dev), torch.tensor(D["ep"].astype(np.int64), device=dev)
    vol = torch.zeros(n, 62, dtype=torch.bool, device=dev)
    for i in range(0, n - 1, 4096):
        a = torch.arange(i, min(i + 4096, n - 1), device=dev)
        d = pos[a + 1] - pos[a]
        okp = (ep[a] == ep[a + 1]) & (d[:, 0].abs() <= 8) & (d[:, 1].abs() <= 6)
        m = tab[(d[:, 0] + 8).clamp(0, 16), (d[:, 1] + 6).clamp(0, 12)]
        ch = changed(tok[a, :62], tok[a + 1, :62], m) & okp[:, None]
        vol[a] |= ch
        bi = torch.arange(len(a), device=dev)[:, None].expand(-1, 62)[ch]
        vol[a[bi] + 1, m[ch]] = True
    return vol


def changed(ta, tb, m):
    """ta, tb: (B, 62, 147) bytes; m: (B, 62) the cell of tb for each cell of ta, or -1. True where the matched tile's
    mean pixel change is over twice the pair's median change plus 3 grey levels."""
    g = torch.gather(tb, 1, m.clamp(min=0)[:, :, None].expand(-1, -1, 147)).float()
    diff = (ta.float() - g).abs().mean(-1)
    valid = m >= 0
    med = torch.where(valid, diff, torch.full_like(diff, float("nan"))).nanmedian(1).values.nan_to_num(0)
    return valid & (diff > 2 * med[:, None] + 3)


def train(D, tok):
    enc = Enc().to(dev)
    opt = torch.optim.AdamW(enc.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS)
    tab = match_table()
    vol = moved_flags(D, tok, tab)
    print(f"tiles flagged as changing between neighbouring steps: {float(vol.float().mean()):.4f}", flush=True)
    ep, pos, light = D["ep"], D["pos"].astype(int), D["light"]
    if PAIR in ("bright", "sat"):                       # a measure of the frame itself, scaled to 0-1 by its 1st and 99th percentiles:
        if PAIR == "bright":                            # its mean pixel value, or its mean colour saturation (night is grey)
            br = D["obs"][:, :49, :63].reshape(len(ep), -1).mean(1)
        else:
            br = np.concatenate([(D["obs"][i:i + 4000, :49, :63].max(-1).astype(np.float32) - D["obs"][i:i + 4000, :49, :63].min(-1)).mean((1, 2))
                                 for i in range(0, len(ep), 4000)])
        lo, hi = np.percentile(br, 1), np.percentile(br, 99)
        light = np.clip((br - lo) / (hi - lo), 0, 1)
        print(f"sampler uses the frame's own {PAIR} measure; correlation with the simulator's daylight {np.corrcoef(light, D['light'])[0, 1]:.3f}", flush=True)
    n = len(ep)
    hud_pos = torch.arange(62, 80, device=dev)
    rows = torch.arange(BATCH, device=dev)[:, None].expand(BATCH, 80)
    log = []
    for step in range(STEPS):
        # frame pairs of one episode whose views overlap: 40% a few steps apart, the rest up to MAXGAP apart,
        # and a share of those must differ in light
        a = rng.integers(0, n, BATCH * 24)
        u = rng.random(len(a))
        g = np.where(u < 0.4, rng.integers(1, 6, len(a)), rng.integers(6, MAXGAP + 1, len(a)))
        b = np.minimum(a + g, n - 1)
        d = pos[b] - pos[a]
        ok = (ep[a] == ep[b]) & (np.abs(d[:, 0]) <= 6) & (np.abs(d[:, 1]) <= 4) & (b > a)
        ok &= (u < 1 - LIGHT_SHARE) | (np.abs(light[a] - light[b]) >= 0.3)
        a, b, d, g = a[ok][:BATCH], b[ok][:BATCH], d[ok][:BATCH], g[ok][:BATCH]
        B = len(a)
        at, bt = torch.tensor(a, device=dev), torch.tensor(b, device=dev)
        za, zb = enc(tok[at]), enc(tok[bt])                                                         # (B, 80, d)
        m = tab[torch.tensor(d[:, 0] + 8, device=dev), torch.tensor(d[:, 1] + 6, device=dev)]        # (B, 62)
        near = torch.tensor(g <= 5, device=dev)
        # a tile is tied to the same world tile in the other frame only if nothing shows it changed:
        # near pairs: the pixels themselves; far pairs: it was not changing at either end
        keep_near = ~changed(tok[at, :62], tok[bt, :62], m)
        keep_far = ~vol[at] & ~torch.gather(vol[bt], 1, m.clamp(min=0))
        if FILT == "none":
            keep_near = keep_far = torch.ones_like(m, dtype=torch.bool)
        elif FILT == "near":
            keep_far = torch.ones_like(m, dtype=torch.bool)
        m = torch.where((m >= 0) & torch.where(near[:, None], keep_near, keep_far), m, torch.full_like(m, -1))
        tgt = torch.cat([m, torch.where(near[:, None], hud_pos[None].expand(B, 18), torch.full((B, 18), -1, device=dev))], 1)
        back = torch.full((B, 80), -1, device=dev)
        valid = tgt >= 0
        back[rows[:B][valid], tgt[valid]] = torch.arange(80, device=dev)[None].expand(B, 80)[valid]
        loss, al = 0, 0
        for zx, zy, t in ((za, zb, tgt), (zb, za, back)):
            cand = torch.cat([zx, zy], 1)               # (B, 160, d): own frame, then the other frame
            logit = zx @ cand.transpose(1, 2) / TEMP    # (B, 80, 160)
            logit = logit.masked_fill(torch.eye(80, 160, device=dev, dtype=torch.bool)[None], -1e9)
            v = t >= 0
            loss = loss + F.cross_entropy(logit[v], (t[v] + 80))
            if ALIGN and step >= WARM:                  # sparse change: a tile that did not change keeps its token
                vn = v & near[:, None]
                dist = (zx[vn] - zy[rows[:B][vn], t[vn]]).norm(dim=-1)
                al = al + ALIGN * dist.mean()
                if FAR:                                 # far pairs: pulled together only when already near
                    vf = v & ~near[:, None]
                    dist = (zx[vf] - zy[rows[:B][vf], t[vf]]).norm(dim=-1)
                    al = al + FAR * (dist * (dist.detach() < CSAT)).mean()
        loss = loss + al
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 500 == 0 or step == STEPS - 1:
            log.append((step, float(loss) / 2))
            print(f"step {step} loss {float(loss) / 2:.3f} of which sparse change {float(al) / 2:.3f} pairs {B}", flush=True)
    return enc, log


def embed(enc, tok):
    with torch.no_grad():
        return torch.cat([enc(tok[i:i + 4096]) for i in range(0, len(tok), 4096)])


def linear_probe(X, y, n_out, epochs=30, weight=None):
    """Multinomial logistic regression on frozen features (labels: scoring only)."""
    f = (lambda x: x.float() / 255) if X.dtype == torch.uint8 else (lambda x: x)     # raw pixels stay bytes until used
    lin = nn.Linear(X.shape[1], n_out).to(dev)
    opt = torch.optim.Adam(lin.parameters(), 1e-2)
    sub = f(X[torch.randperm(len(X), device=dev)[:200000]])
    mu, sd = sub.mean(0, keepdim=True), sub.std() + 1e-6        # one scale for all dimensions: a per-dimension scale would
    #                                                             blow up directions that do not vary in the fitting set
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(perm), 8192):
            j = perm[i:i + 8192]
            loss = F.cross_entropy(lin((f(X[j]) - mu) / sd), y[j], weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return lambda Z: torch.cat([lin((f(Z[i:i + 65536]) - mu) / sd).argmax(1) for i in range(0, len(Z), 65536)])


def bal(pred, y, names, min_n=30):
    rec = {}
    for nme in names:
        m = y == K.ID[nme]
        if int(m.sum()) >= min_n:
            rec[nme] = float((pred[m] == K.ID[nme]).float().mean())
    return (float(np.mean(list(rec.values()))) if rec else float("nan")), rec


def world_scores(Ztr, Dtr, Zte, Dte, res):
    """Read-outs of the 62 world tokens: fitted on day tiles of the learning episodes only."""
    def parts(Z, D):
        y = torch.tensor(D["cls"][:, M62].reshape(-1).astype(np.int64), device=dev)
        light = torch.tensor(np.repeat(D["light"], 62), device=dev)
        ns = torch.tensor(K.noise_share(D["light"])[:, M62].reshape(-1), device=dev)
        awake = torch.tensor(np.repeat(~D["sleep"], 62), device=dev)
        return Z[:, :62].reshape(-1, Z.shape[-1]), y, light, ns, awake
    Xa, ya, la, na, aa = parts(Ztr, Dtr)
    Xb, yb, lb, nb, ab = parts(Zte, Dte)
    fit = (la >= 0.8) & aa & (ya > 0)
    sel = torch.nonzero(fit)[:, 0]
    sel = sel[torch.randperm(len(sel), device=dev)[:800000]]
    cnt = torch.bincount(ya[sel], minlength=20).float()
    cw = torch.where(cnt > 0, (cnt.sum() / cnt.clamp(min=1)) ** 0.5, torch.zeros_like(cnt))
    pred = linear_probe(Xa[sel], ya[sel], 20, weight=cw)(Xb)
    day = (lb >= 0.8) & ab & (yb > 0)
    night = (lb < 0.3) & ab & (yb > 0) & (nb < CUT)
    dusk = (lb >= 0.3) & (lb < 0.8) & ab & (yb > 0)
    for name, m in (("day", day), ("dusk_dawn", dusk), ("night_readable", night)):
        for group, names in (("key_static", KEY), ("all_static", STATIC), ("mobs", K.MOBS)):
            ba, rec = bal(pred[m], yb[m], names)
            res[f"{name}|{group}"] = dict(balanced=ba, per_class=rec)
        res[f"{name}|cells"] = int(m.sum())
    # confusions the card asks for, at night
    conf = {}
    for a_, b_ in (("table", "grass"), ("table", "path"), ("coal", "stone"), ("iron", "stone"), ("stone", "path")):
        m = night & (yb == K.ID[a_])
        conf[f"{a_} read as {b_}"] = float((pred[m] == K.ID[b_]).float().mean()) if int(m.sum()) else None
    res["night_confusions"] = conf
    key = torch.tensor([K.ID[x] for x in KEY], device=dev)
    res["night_accuracy_by_noise_share"] = {}
    for lo, hi in ((0, 0.2), (0.2, 0.4), (0.4, 0.55), (0.55, 0.7)):
        m = (lb < 0.3) & ab & torch.isin(yb, key) & (nb >= lo) & (nb < hi)
        res["night_accuracy_by_noise_share"][f"{lo}-{hi}"] = [float((pred[m] == yb[m]).float().mean()), int(m.sum())]
    res["accuracy_by_light"] = {}
    for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.01)):
        m = (lb >= lo) & (lb < hi) & ab & torch.isin(yb, key) & (nb < CUT)
        res["accuracy_by_light"][f"{lo}-{hi}"] = [float((pred[m] == yb[m]).float().mean()), int(m.sum())]
    # the same read-out fitted on day and night together: what the features hold when the labels cover the night
    fit2 = aa & (ya > 0) & (na < CUT)
    sel = torch.nonzero(fit2)[:, 0]
    sel = sel[torch.randperm(len(sel), device=dev)[:800000]]
    pred2 = linear_probe(Xa[sel], ya[sel], 20, weight=cw)(Xb)
    ba, rec = bal(pred2[night], yb[night], KEY)
    res["night_readable|key_static|probe_fitted_on_day_and_night"] = dict(balanced=ba, per_class=rec)


def body_scores(Ztr, Dtr, Zte, Dte, res):
    """Is each item held? Read from the 18 inventory tokens by a linear read-out per item."""
    Xa, Xb = Ztr[:, 62:].reshape(len(Ztr), -1), Zte[:, 62:].reshape(len(Zte), -1)
    out = {}
    for item in ["sapling", "wood", "stone", "coal", "iron", "wood_pickaxe", "stone_pickaxe", "wood_sword", "stone_sword"]:
        k = K.ITEMS.index(item)
        ya = torch.tensor((Dtr["inv"][:, k] > 0).astype(np.int64), device=dev)
        yb = torch.tensor((Dte["inv"][:, k] > 0).astype(np.int64), device=dev)
        if int(yb.sum()) < 30 or int((1 - yb).sum()) < 30:
            continue
        pred = linear_probe(Xa, ya, 2, epochs=8)(Xb)
        r = {}
        for nm, m in (("day", torch.tensor(Dte["light"] >= 0.8, device=dev)), ("night", torch.tensor(Dte["light"] < 0.3, device=dev))):
            pos_, neg_ = m & (yb == 1), m & (yb == 0)
            r[nm] = float((pred[pos_].float().mean() + (1 - pred[neg_].float()).mean()) / 2) if int(pos_.sum()) and int(neg_.sum()) else None
        out[item] = r
    res["body"] = out
    vals = [v for r in out.values() for v in r.values() if v is not None]
    res["body_min"] = float(min(vals))


if __name__ == "__main__":
    Dtr, Dte = K.load("train"), K.load("test")
    if VAL:
        cut = np.unique(Dtr["ep"])[85]
        Dte = {k: v[Dtr["ep"] >= cut] for k, v in Dtr.items()}
        Dtr = {k: v[Dtr["ep"] < cut] for k, v in Dtr.items()}
    ttr, tte = tokens(Dtr), tokens(Dte)
    res = dict(arm=ARM, seed=SEED, steps=STEPS)
    if ARM == "enc":
        enc, log = train(Dtr, ttr)
        res["loss"] = log
        res["train_seconds"] = time.time() - t0
        if not VAL:
            torch.save(enc.state_dict(), K.RUNS / f"enc{ETAG}_s{SEED}.pt")
        Ztr, Zte = embed(enc, ttr), embed(enc, tte)
    else:                                               # raw pixels, no encoder
        Ztr, Zte = ttr, tte
    world_scores(Ztr, Dtr, Zte, Dte, res)
    body_scores(Ztr, Dtr, Zte, Dte, res)
    res["seconds"] = time.time() - t0
    res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    for k in ("day|key_static", "night_readable|key_static", "night_readable|key_static|probe_fitted_on_day_and_night", "day|mobs", "night_readable|mobs"):
        print(k, round(res[k]["balanced"], 3), {a: round(b, 3) for a, b in res[k]["per_class"].items()})
    print("night accuracy by noise share", res["night_accuracy_by_noise_share"], "| accuracy by light", res["accuracy_by_light"])
    print("body", res["body_min"])
    print(f"{res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB, peak GPU {res['peak_gpu_gb']:.2f} GB")
    tag = arg("--tag", "")
    json.dump(res, open(K.RUNS / f"percept_{ARM}{'_val' if VAL else ''}{tag}_s{SEED}.json", "w"), indent=1)
