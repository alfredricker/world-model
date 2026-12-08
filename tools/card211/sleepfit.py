"""Card 211, statement B: "sleep is followed by pain", its condition read from the memory around the sleeper.

A try is a sleep that starts by day in the recordings of tries (try211). It fails (pain) if health falls at any step
from the sleep action to the step after waking: cr5's declared pain signal. The reader is fitted on the learning
episodes' tries, pain against none, and scored on held-out worlds beside: the best condition of card 183's form (one
token with a linear property in front, within one cell or within two; also negated), how many of the four sides are
solid, and the simulator's "a creature cannot reach the sleeper" (labels: scoring only).

Then the card's third criterion: memory is changed as placing stone would leave it, on sides that close the place and
on sides that do not, and the reader is asked again.

  MEMMAX=28G bash tools/card181/run.sh 590 python tools/card211/sleepfit.py --seed 0 [--its 1500]
"""
import importlib.util, itertools, json, math, sys, time
from collections import deque
from pathlib import Path
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "211"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
sys.path.insert(0, str(Path(__file__).parent))
from reader import Reader  # noqa: E402
S, PL, P, K, dev, arg = C.S, C.PL, C.P, C.K, C.dev, C.arg
t00 = time.time()
torch.cuda.set_per_process_memory_fraction(0.44)
torch.manual_seed(C.SEED); np.random.seed(C.SEED)
C.OUT.mkdir(parents=True, exist_ok=True)
ITS, BS, RAD = int(arg("--its", 1500)), 128, int(arg("--radius", 6))
AUG, TARGET, TAG = "--aug" in sys.argv, arg("--fit", "pain"), arg("--rtag", "")   # --aug: each batch is turned or mirrored about the sleeper (8 ways); --fit reach: a diagnostic fitted on the simulator's label
W, SIDE = C.W, C.SIDE
WALK = {K.ID[n] for n in ("grass", "sand", "path")}
SIDES = ((2, 4), (4, 4), (3, 3), (3, 5))                           # view cells (row, col) above, below, left, right of the agent
SOFF = ((0, -1), (0, 1), (-1, 0), (1, 0))                          # the same as offsets (dx, dy)
M, mck = C.load_model()


def reach(c):
    seen, q = {(3, 4)}, deque([(3, 4)])
    while q:
        i, j = q.popleft()
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if not (0 <= a < 7 and 0 <= b < 9): return True
            if (a, b) not in seen and int(c[a, b]) in WALK: seen.add((a, b)); q.append((a, b))
    return False


def sleeps(D):
    sl, ep, hp = np.asarray(D["sleep"]).astype(bool), np.asarray(D["ep"]), np.asarray(D["inv"])[:, 0].astype(int)
    mat, light, tm = np.asarray(D["mat"]), np.asarray(D["light"]), np.asarray(D["trymode"])
    act, stone, pos = D["act"].cpu().numpy(), np.asarray(D["inv"])[:, 6].astype(int), np.asarray(D["pos"])
    rows, n, t = [], len(sl), 1
    while t < n:
        if sl[t] and not sl[t - 1] and ep[t] == ep[t - 1]:
            e = t
            while e + 1 < n and sl[e + 1] and ep[e + 1] == ep[t]: e += 1
            e2 = e + 1 if e + 1 < n and ep[e + 1] == ep[t] else e
            d = np.diff(hp[t - 1:e2 + 1])
            c = mat[t - 1]
            free = [k for k, (a, b) in enumerate(SIDES) if int(c[a, b]) in WALK]
            r = reach(c)
            close = keep = None
            if r:                                                  # the fewest sides (at most two) whose closing shuts the place, and as many that do not
                for k in (1, 2):
                    for sub in itertools.combinations(free, k):
                        c2 = c.copy()
                        for s_ in sub: c2[SIDES[s_]] = K.ID["stone"]
                        if not reach(c2):
                            if close is None: close = sub
                        elif keep is None or len(keep) < k: keep = sub
                    if close is not None: break
                if close is not None and (keep is None or len(keep) != len(close)): keep = None
            ps = next((q for q in range(t - 2, max(t - 9, 0), -1) if act[q] == 7 and stone[q + 1] < stone[q] and ep[q] == ep[t] and (pos[q] == pos[t - 1]).all()), None)
            rows.append(dict(t=t - 1, ps=ps, ps_closes=(None if ps is None else bool(reach(mat[ps]) and not reach(mat[ps + 1]))), pain=bool((d < 0).any()), hit=bool((d <= -2).any()), day=bool(light[t - 1] >= 0.5), reachable=r, solid=4 - len(free),
                             mode=int(tm[t - 1]), ep=int(ep[t]), close=close, keep=keep, len=e - t + 1))
            t = e
        t += 1
    return rows


def inputs(D, rows, net, t=None):
    t = torch.as_tensor([r["t"] for r in rows] if t is None else t, device=dev)
    vec, known, zb, z0s, m0s = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(t), 256):
            St = M.encode(D, t[i:i + 256])
            v, k, _ = net.around(St["z0"], St["m0"], torch.zeros(len(St["z0"]), 2, dtype=torch.long, device=dev))
            vec.append(v.half()); known.append(k); zb.append(St["zbs"].half())
    return torch.cat(vec), torch.cat(known), torch.cat(zb), t


def auroc(score, lab):
    score, lab = np.asarray(score, float), np.asarray(lab, float)
    if lab.sum() == 0 or lab.sum() == len(lab): return None
    r = np.argsort(np.argsort(score, kind="stable")) + 1.0
    return float((r[lab > 0].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum())))


def load(name):
    D = C.prep2.load([name], C.SEED); PL.prepare(D, mck["stats"]); S.attach(D); C.positions(D)
    return D


net = Reader(1, W, SIDE, RAD, drop=0.1, width=int(arg("--width", 128)), layers=int(arg("--layers", 2))).to(dev)
ctr = net.off.abs().amax(1)
_o, _n = net.off, 2 * RAD + 1
SYM = []                                                           # the 8 turns and mirrors of the square, as orders of the reader's positions
for a, b, c, d in ((1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0), (-1, 0, 0, 1), (1, 0, 0, -1), (0, 1, 1, 0), (0, -1, -1, 0)):
    SYM.append((a * _o[:, 0] + b * _o[:, 1] + RAD) * _n + c * _o[:, 0] + d * _o[:, 1] + RAD)                                        # distance of each reader position from the sleeper
SETS, FRAC = arg("--sets", "try211").split(","), float(arg("--frac", 1.0))
rowsL, parts, STONE, epoff = [], [], None, 0
for nm in SETS:
    L = load(nm)
    rw = [r for r in sleeps(L) if r["day"]]
    for r in rw: r["ep"] += epoff
    epoff += int(np.asarray(L["ep"]).max()) + 1
    v_, k_, b_, t_ = inputs(L, rw, net)
    parts.append((v_, k_, b_, L["face"].long()[t_])); rowsL += rw
    if STONE is None:   # the token a placed stone leaves: the faced position's token one step after a place-stone that used up a stone (label-free)
        act, inv = L["act"].cpu().numpy(), np.asarray(L["inv"])
        ps = np.flatnonzero((act[:-1] == 7) & (inv[1:, 6] < inv[:-1, 6]) & (np.asarray(L["ep"])[1:] == np.asarray(L["ep"])[:-1]) & (np.asarray(L["light"])[1:] >= 0.5))[:2000]
        OFFv = torch.as_tensor(C.OFF, device=dev)
        fc = L["face"].long()[torch.as_tensor(ps, device=dev)]
        cell = (OFFv[None] == fc[:, None]).all(-1).float().argmax(1)
        STONE = F.normalize(L["zw"].view(-1, 62, 64)[torch.as_tensor(ps + 1, device=dev), cell].float().mean(0), dim=0)
    del L; torch.cuda.empty_cache()
vL, kL, bL, faceL = (torch.cat([q[i_] for q in parts]) for i_ in range(4))
del parts
yL = torch.as_tensor([r["pain" if TARGET == "pain" else "reachable"] for r in rowsL], device=dev).float()
epL = np.array([r["ep"] for r in rowsL]); val = torch.as_tensor(epL % 7 == 0, device=dev)
trn = ~val & torch.as_tensor((epL * 7919) % 100 < FRAC * 100, device=dev)
if arg("--modes", ""):                                      # card 211.1's data check: fit only on some kinds of try (record.py's trymode codes)
    mk = torch.as_tensor(np.isin([r["mode"] for r in rowsL], [int(q) for q in arg("--modes", "").split(",")]), device=dev)
    trn, val = trn & mk, val & mk
print(f"learning: {len(rowsL)} sleeps by day from {SETS}, {int(trn.sum())} fitted on, {int(val.sum())} for validation, pain {float(yL.mean()):.3f}; {time.time() - t00:.0f} s", flush=True)
E = load(arg("--test", "try211_test"))
rowsA = sleeps(E)
rowsE = [r for r in rowsA if r["day"]]; rowsN = [r for r in rowsA if not r["day"]]
vE, kE, bE, tE = inputs(E, rowsE, net)
vN, kN, bN, tN = inputs(E, rowsN, net)
faceE = E["face"].long()[tE]
yE = np.array([r["pain"] for r in rowsE]); hitE = np.array([r["hit"] for r in rowsE]); reE = np.array([r["reachable"] for r in rowsE]); solE = np.array([r["solid"] for r in rowsE])


def run(net, v, k, b):
    with torch.no_grad():
        return torch.cat([net(v[i:i + 512].float(), k[i:i + 512], torch.ones_like(k[i:i + 512]), b[i:i + 512].float())[:, 0] for i in range(0, len(v), 512)])


# ------------------------------------------------------------------------------------------ the reader
opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
g = torch.Generator(device=dev).manual_seed(C.SEED)
itr = torch.nonzero(trn)[:, 0]
val_i = val
best, log = (1e9, None, 0), []
for it in range(ITS):
    net.train()
    for pg in opt.param_groups:
        pg["lr"] = 3e-4 * min(1, (it + 1) / 100) * (0.5 * (1 + math.cos(math.pi * it / ITS)) * 0.95 + 0.05)
    i = itr[torch.randint(0, len(itr), (BS,), device=dev, generator=g)]
    pm = SYM[int(torch.randint(0, 8, (1,), generator=g, device=dev))] if AUG else SYM[0]
    loss = F.binary_cross_entropy_with_logits(net(vL[i][:, pm].float(), kL[i][:, pm], torch.ones_like(kL[i]), bL[i].float())[:, 0], yL[i])
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 50 == 49:
        net.eval()
        vl = float(F.binary_cross_entropy_with_logits(run(net, vL[val], kL[val], bL[val]), yL[val]))
        log.append(dict(it=it + 1, train=float(loss.detach()), val=vl))
        if vl < best[0]: best = (vl, {k_: v_.clone() for k_, v_ in net.state_dict().items()}, it + 1)
net.load_state_dict(best[1]); net.eval()
print(f"reader: best validation loss {best[0]:.3f} at iteration {best[2]}; {time.time() - t00:.0f} s", flush=True)
pE = torch.sigmoid(run(net, vE, kE, bE)).cpu().numpy()
pN = torch.sigmoid(run(net, vN, kN, bN)).cpu().numpy()

# ------------------------------------------------------------------------------------------ card 183's form: one token
def region(name, fc):
    if name == "front": return (net.off[None] == fc[:, None]).all(-1)
    r = 1 if name == "within one" else 2
    return ((ctr <= r) & (ctr > 0))[None].expand(len(fc), -1)


one = {}
for name in ("front", "within one", "within two"):
    w = nn.Linear(64, 1).to(dev); ab = nn.Parameter(torch.tensor([1.0, 0.0], device=dev))
    o1 = torch.optim.Adam(list(w.parameters()) + [ab], 0.01)
    def score(v, k, fc):
        q = w(v.float())[..., 0].masked_fill(~(region(name, fc) & k), -1e4)
        return ab[0] * q.amax(1).clamp(min=-50) + ab[1]
    for it in range(600):
        l = F.binary_cross_entropy_with_logits(score(vL[trn], kL[trn], faceL[trn]), yL[trn]); o1.zero_grad(); l.backward(); o1.step()
    with torch.no_grad():
        one[name] = dict(train_loss=float(l), heldout_auroc=auroc(score(vE, kE, faceE).cpu().numpy(), yE))
bestone = min(one, key=lambda k_: one[k_]["train_loss"])

# ------------------------------------------------------------------------------------------ the third criterion: memory changed as placing stone would leave it
bar = float(yL[torch.as_tensor([not r["reachable"] for r in rowsL], device=dev)].mean()) + 0.05
if arg("--bar", "closed") == "pair":     # card 211.1: halfway between the pain rates of the open and the sealed sleeps of the paired tries (learning recordings)
    mL = np.array([r["mode"] for r in rowsL]); yLn = yL.cpu().numpy()
    bar = 0.5 * (float(yLn[np.isin(mL, (8, 11, 13, 14, 12)) & np.array([r["reachable"] for r in rowsL])].mean()) + float(yLn[np.isin(mL, (9, 10, 13, 14, 12)) & ~np.array([r["reachable"] for r in rowsL])].mean()))
def edited(rows, key):
    idx = [i for i, r in enumerate(rows) if r["close"] is not None and r[key] is not None]
    v, k = vE[idx].clone().float(), kE[idx].clone()
    for j, i in enumerate(idx):
        for s_ in rows[i][key]:
            pos = int(torch.nonzero((net.off == torch.tensor(SOFF[s_], device=dev)).all(-1))[0, 0])
            v[j, pos], k[j, pos] = STONE, True
    return idx, torch.sigmoid(run(net, v, k, bE[idx])).cpu().numpy()
ic, pc = edited(rowsE, "close"); ik, pk = edited(rowsE, "keep")
crit3 = dict(bar=bar, closing=dict(n=len(ic), below_bar=float((pc < bar).mean()), mean_before=float(pE[ic].mean()), mean_after=float(pc.mean()),
                                   one_side=dict(n=int(sum(len(rowsE[i]["close"]) == 1 for i in ic)), below_bar=float(np.mean([p < bar for i, p in zip(ic, pc) if len(rowsE[i]["close"]) == 1]))),
                                   two_sides=dict(n=int(sum(len(rowsE[i]["close"]) == 2 for i in ic)), below_bar=float(np.mean([p < bar for i, p in zip(ic, pc) if len(rowsE[i]["close"]) == 2] or [np.nan])))),
             not_closing=dict(n=len(ik), below_bar=float((pk < bar).mean()) if len(ik) else None, mean_before=float(pE[ik].mean()) if len(ik) else None, mean_after=float(pk.mean()) if len(ik) else None),
             unchanged_reachable_below_bar=float((pE[reE] < bar).mean()), unchanged_closed_below_bar=float((pE[~reE] < bar).mean()))

rp = [r for r in rowsE if r["ps"] is not None]
placed = {}
if rp:
    sps = [r["ps"] for r in rp]
    v0, k0, b0, t0_ = inputs(E, rp, net, sps); v1, k1, b1, _ = inputs(E, rp, net, [q + 1 for q in sps])
    fc = E["face"].long()[t0_]
    posn = (net.off[None] == fc[:, None]).all(-1).float().argmax(1)
    vi, ki = v0.clone().float(), k0.clone()
    ar_ = torch.arange(len(rp), device=dev)
    vi[ar_, posn], ki[ar_, posn] = STONE, True
    p0, pi, p1 = (torch.sigmoid(run(net, a_, b_, c_)).cpu().numpy() for a_, b_, c_ in ((v0, k0, b0), (vi, ki, b0), (v1, k1, b1)))
    cl = np.array([r["ps_closes"] for r in rp])
    for nm_, m_ in (("the stone closes the place", cl), ("it does not", ~cl)):
        if m_.sum():
            placed[nm_] = dict(n=int(m_.sum()), before_below_bar=float((p0[m_] < bar).mean()), mean_before=float(p0[m_].mean()), mean_imagined=float(pi[m_].mean()), mean_real_after=float(p1[m_].mean()),
                               imagined_below_bar=float((pi[m_] < bar).mean()), real_below_bar=float((p1[m_] < bar).mean()), falls=float((p1[m_] < p0[m_]).mean()), halves=float((p1[m_] < 0.5 * p0[m_]).mean()), median_before=float(np.median(p0[m_])), median_after=float(np.median(p1[m_])), mean_abs_imagined_minus_real=float(np.abs(pi[m_] - p1[m_]).mean()))
mdE = np.array([r["mode"] for r in rowsE]); bymode = {}
for q in range(15):
    if (mdE == q).sum():
        bymode[q] = dict(n=int((mdE == q).sum()), pain=float(yE[mdE == q].mean()), reader=float(np.asarray(pE)[mdE == q].mean()))
prE = np.isin(mdE, (8, 9, 10, 11, 12, 13, 14)); pair_auroc = auroc(np.asarray(pE)[prE], reE[prE]) if prE.sum() and 0 < reE[prE].mean() < 1 else None
print(f"PAIR{TAG}: bar {bar:.3f}; among the held-out sleeps of new tries ({int(prE.sum())}), the reader tells one a creature can reach from one it cannot at AUROC {pair_auroc if pair_auroc is None else round(pair_auroc, 3)}", flush=True)
opE = np.isin(mdE, (8, 11)); lo = opE & (np.asarray(pE) < bar); hi = opE & (np.asarray(pE) >= bar)
calib = dict(open_sleeps=int(opE.sum()), under_bar=dict(n=int(lo.sum()), pain=float(yE[lo].mean()) if lo.sum() else None, reader=float(np.asarray(pE)[lo].mean()) if lo.sum() else None),
             over_bar=dict(n=int(hi.sum()), pain=float(yE[hi].mean()) if hi.sum() else None, reader=float(np.asarray(pE)[hi].mean()) if hi.sum() else None))
print("OPENCALIB" + TAG, calib, flush=True)
print("PLACED" + TAG, {k_: {a_: round(b_, 3) for a_, b_ in v_.items()} for k_, v_ in placed.items()}, flush=True)
print("BYMODE" + TAG, {q: (v["n"], round(v["pain"], 3), round(v["reader"], 3)) for q, v in bymode.items()}, flush=True)
res = dict(seed=C.SEED, sets=SETS, frac=FRAC, by_mode=bymode, open_pair_sleeps_by_answer=calib, bar=bar, pair_auroc=pair_auroc, test=arg("--test", "try211_test"), fitted_on=int(trn.sum()), best_validation_loss=best[0], placed_stone=placed, radius=RAD, learning_sleeps=len(rowsL), validation_sleeps=int(val.sum()), heldout_sleeps=len(rowsE), heldout_pain=float(yE.mean()), best_iteration=best[2],
           auroc_pain=dict(reader=auroc(pE, yE), one_token=one, best_one_token=bestone, best_one_token_auroc=one[bestone]["heldout_auroc"],
                           solid_sides=auroc(-solE, yE), cannot_be_reached=auroc(reE.astype(float), yE)),
           auroc_hit=dict(reader=auroc(pE, hitE), cannot_be_reached=auroc(reE.astype(float), hitE), solid_sides=auroc(-solE, hitE)),
           reader_says_reachable_auroc=auroc(pE, reE),
           three_solid_sides=dict(n=int((solE == 3).sum()), reader_auroc_pain=auroc(pE[solE == 3], yE[solE == 3]), reader_says_reachable_auroc=auroc(pE[solE == 3], reE[solE == 3])),
           mean_p=dict(reachable=float(pE[reE].mean()), closed=float(pE[~reE].mean()), pain_rate_reachable=float(yE[reE].mean()), pain_rate_closed=float(yE[~reE].mean())),
           dark_starts=dict(n=len(rowsN), auroc_pain=auroc(pN, [r["pain"] for r in rowsN]), mean_p=float(pN.mean()), pain_rate=float(np.mean([r["pain"] for r in rowsN]))),
           criterion3=crit3, log=log[::4], seconds=time.time() - t00)
torch.save(dict(net=net.state_dict(), radius=RAD, stone=STONE.cpu()), C.OUT / f"reader_sleep{TAG}_s{C.SEED}.pt")
json.dump(res, open(C.OUT / f"sleepfit{TAG}_s{C.SEED}.json", "w"), indent=1)
c3 = res["criterion3"]
pl = " | placed: " + "; ".join(f"{k_}: n {v_['n']} before {v_['mean_before']:.2f} (below bar {v_['before_below_bar']:.2f}) imagined {v_['mean_imagined']:.2f} real {v_['mean_real_after']:.2f} below bar {v_['imagined_below_bar']:.2f}/{v_['real_below_bar']:.2f}" for k_, v_ in placed.items())
try:
    print(f"SUMMARY{TAG}: fitted on {int(trn.sum())}, val loss {best[0]:.4f}, best it {best[2]} | pain AUROC reader {res['auroc_pain']['reader']:.3f} one-token {res['auroc_pain']['best_one_token_auroc']:.3f} reach-flag {res['auroc_pain']['cannot_be_reached']:.3f} | hit {res['auroc_hit']['reader']:.3f} | says-reachable {res['reader_says_reachable_auroc']:.3f}, at 3 solid {res['three_solid_sides']['reader_says_reachable_auroc']:.3f} | crit3 closing {c3['closing']['below_bar']:.2f} (n {c3['closing']['n']}; 1 side {c3['closing']['one_side']['below_bar']:.2f}, 2 sides {c3['closing']['two_sides']['below_bar']:.2f}) not closing {c3['not_closing']['below_bar']} (n {c3['not_closing']['n']}) unchanged: reachable {c3['unchanged_reachable_below_bar']:.2f} closed {c3['unchanged_closed_below_bar']:.2f} | mean p reachable {res['mean_p']['reachable']:.3f} closed {res['mean_p']['closed']:.3f}{pl} | {res['seconds']:.0f} s")
except TypeError:                                   # a measure that does not exist for this held-out set
    print(f"SUMMARY{TAG}: fitted on {int(trn.sum())}, val loss {best[0]:.4f}, best it {best[2]} | pain AUROC reader {res['auroc_pain']['reader']:.3f}", flush=True)
