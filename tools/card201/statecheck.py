"""Card 201, two checks on a trained model's state c_t (after the gate; the user's go-ahead, 2026-12-01).

  (1) What does c_t hold that the current frame does not? Linear probes (fitted with labels, scoring only) on c_t and on
      the raw tokens of the current frame, for the card's ten conditions (all readable from the frame) and for five
      conditions the frame cannot show: a food or drink tick within the next 5 steps (needs the count since the last),
      health dropped within the last 10 steps, a zombie seen within the last 10 steps with none in view, a table seen
      earlier in the episode with none in view. Reference for the ticks: steps since the last tick, from truth.
  (2) Are the steps where c_t changes most the listed events? A threshold on |c_t - c_{t-1}| (and on the change of the
      mean state over 4 steps before and after), fitted with labels on the learning recordings exactly as the plain
      change of body tokens was, scored on test and neglect_test.

  bash tools/card181/run.sh 300 python tools/card201/statecheck.py --arm B --lam 0 --tag _gate --seed 0
      reads runs/201/<name>.pt -> runs/201/state_<name>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gated as G  # noqa: E402
from gated import DC, K, P, S  # noqa: E402

dev = "cuda"
NFIT = 60000
EXTRA = ("food_tick_in_5", "drink_tick_in_5", "health_dropped_in_last_10", "zombie_seen_in_last_10_none_in_view",
         "table_seen_before_none_in_view")


def shifted_any(x, ep, k, past):
    """x true at any of the k steps before (past) or after t, inside the episode."""
    out = np.zeros(len(x), bool)
    for j in range(1, k + 1):
        same = ep[j:] == ep[:-j]
        if past:
            out[j:] |= x[:-j] & same
        else:
            out[:-j] |= x[j:] & same
    return out


def since_last(x, tin):
    """Steps since x was last true, or since the episode began."""
    out = np.zeros(len(x), np.float32)
    c = 0
    for t in range(len(x)):
        c = 0 if (x[t] or tin[t] == 0) else c + 1
        out[t] = c
    return out


def extra(D):
    """-> labels (n, 5) bool, masks (n, 5) bool (the steps each label is scored on), references {name: (n,) score}"""
    ep, tin = D["ep"], D["tin"]
    inv = D["inv"].astype(np.int16)
    same = np.r_[False, ep[1:] == ep[:-1]]
    d = np.diff(inv, axis=0, prepend=inv[:1]); d[~same] = 0
    cls = np.asarray(D["cls"])
    zom = (cls == K.ID["zombie"]).any((1, 2))
    tab = (cls == K.ID["table"]).any((1, 2))
    cs = np.cumsum(tab) - tab
    before = (cs - cs[np.arange(len(ep)) - tin]) > 0
    y = np.stack([shifted_any(d[:, 1] < 0, ep, 5, False), shifted_any(d[:, 2] < 0, ep, 5, False),
                  shifted_any(D["ev_hdrop"], ep, 10, True), shifted_any(zom, ep, 10, True), before], 1)
    ones = np.ones(len(ep), bool)
    m = np.stack([ones, ones, ones, ~zom, ~tab], 1)
    ref = dict(food_tick_in_5=since_last(d[:, 1] < 0, tin), drink_tick_in_5=since_last(d[:, 2] < 0, tin))
    return y, m, ref


def features(D, C, idx):
    """The three inputs of a probe at steps idx: the state; the frame's body tokens; body and world tokens."""
    n = D["n"]
    ix = torch.as_tensor(idx, device=dev)
    body = D["zbs"][ix].float().flatten(1)
    world = D["zw"].view(n, 62, 64)[ix].float().flatten(1) * 8
    return dict(state=C[ix], frame_body=body, frame_all=torch.cat([body, world], 1))


def probe(Xa, ya, ma, Xb, yb, mb):
    """One linear read-out per label, each fitted and scored on its own steps. -> AUROC per label (None if too few)."""
    mu, sd = Xa.mean(0, keepdim=True), Xa.std(0, keepdim=True) + 1e-4
    Xa, Xb = (Xa - mu) / sd, (Xb - mu) / sd
    lin = nn.Linear(Xa.shape[1], ya.shape[1]).to(dev)
    opt = torch.optim.Adam(lin.parameters(), 1e-2 if Xa.shape[1] < 1000 else 2e-3, weight_decay=1e-4)
    w = ma / ma.sum(0, keepdim=True)
    rate = (ya * ma).sum(0) / ma.sum(0)
    pw = ((1 - rate) / rate.clamp(min=1e-4)).clamp(max=100)
    for _ in range(500):
        loss = (F.binary_cross_entropy_with_logits(lin(Xa), ya, pos_weight=pw, reduction="none") * w).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        sc = lin(Xb)
    out = []
    for i in range(ya.shape[1]):
        k = mb[:, i] > 0
        pos = int(yb[k, i].sum())
        out.append(S.auroc_fast(sc[k, i], yb[k, i]) if 30 <= pos <= int(k.sum()) - 30 else None)
    return out


def lasting(C, ep, k=4):
    """|mean of c over steps t..t+k-1 minus mean over t-k..t-1|, the windows cut at the episode's ends."""
    n = len(ep)
    ep_t = torch.as_tensor(ep, device=dev)
    aft, na, bef, nb = torch.zeros_like(C), torch.zeros(n, 1, device=dev), torch.zeros_like(C), torch.zeros(n, 1, device=dev)
    aft += C; na += 1
    for j in range(1, k + 1):
        s = (ep_t[j:] == ep_t[:-j])[:, None].float()
        bef[j:] += C[:-j] * s; nb[j:] += s
        if j < k:
            aft[:-j] += C[j:] * s; na[:-j] += s
    return ((aft / na - bef / nb.clamp(min=1)).norm(dim=-1) * (nb[:, 0] > 0)).cpu().numpy()


def signals(D, C):
    first = torch.as_tensor(D["tin"] == 0, device=dev)
    d = torch.zeros(len(C), device=dev)
    d[1:] = (C[1:] - C[:-1]).norm(dim=-1)
    d[first] = 0
    sd = C.std(0, keepdim=True) + 1e-4
    z = torch.zeros(len(C), device=dev)
    z[1:] = ((C[1:] - C[:-1]) / sd).norm(dim=-1)
    z[first] = 0
    b, w = S.change_signal(D)
    return dict(state_change=d.cpu().numpy(), state_change_standardised=z.cpu().numpy(), state_change_lasting_4=lasting(C, D["ep"]),
                body_tokens=np.asarray(b), all_tokens=np.asarray(b + w))


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.manual_seed(0)
    net = G.Net().to(dev)
    net.load_state_dict(torch.load(G.OUT / f"{G.NAME}.pt"))
    net.eval()
    res = dict(model=G.NAME)

    L = P.load("learn", G.SEED)
    stats = G.prepare(L)
    with torch.no_grad():
        CL, _ = G.run_all(net, L)
    torch.cuda.empty_cache()
    sigL = signals(L, CL)
    thr = {k: DC.best_threshold(s, L) for k, s in sigL.items()}
    torch.cuda.empty_cache()
    yL, mL, _ = extra(L)
    idx = np.sort(np.random.default_rng(0).choice(L["n"], NFIT, replace=False))
    FL = {k: v.cpu() for k, v in features(L, CL, idx).items()}
    ya = torch.cat([L["cond"][torch.as_tensor(idx, device=dev)], torch.as_tensor(yL[idx], device=dev).float()], 1)
    ma = torch.cat([torch.ones(NFIT, 10, device=dev), torch.as_tensor(mL[idx], device=dev).float()], 1)
    del L, CL
    torch.cuda.empty_cache()

    E = P.load("eval", G.SEED)
    G.prepare(E, stats)
    with torch.no_grad():
        CE, _ = G.run_all(net, E)
    torch.cuda.empty_cache()
    yE, mE, ref = extra(E)
    sel = np.flatnonzero(E["src"] < 2)
    sigE = signals(E, CE)
    torch.cuda.empty_cache()
    FE = {k: v.cpu() for k, v in features(E, CE, sel).items()}
    st = torch.as_tensor(sel, device=dev)
    yb = torch.cat([E["cond"][st], torch.as_tensor(yE[sel], device=dev).float()], 1)
    mb = torch.cat([torch.ones(len(sel), 10, device=dev), torch.as_tensor(mE[sel], device=dev).float()], 1)
    names = list(G.PROBES) + list(EXTRA)
    res["probes"] = {}
    for f in FL:
        res["probes"][f] = dict(zip(names, probe(FL[f].to(dev), ya, ma, FE[f].to(dev), yb, mb)))
        torch.cuda.empty_cache()
    res["probes"]["steps_since_last_tick_truth"] = {k: S.auroc(v[sel], yE[sel][:, EXTRA.index(k)]) for k, v in ref.items()}
    res["positives"] = {n: int((yb[:, i] * mb[:, i]).sum()) for i, n in enumerate(names)}
    res["steps"] = {n: int(mb[:, i].sum()) for i, n in enumerate(names)}
    print(f"{'condition':38s} {'state':>7s} {'body':>7s} {'frame':>7s}   positives / steps")
    for n in names:
        r = [res["probes"][f][n] for f in ("state", "frame_body", "frame_all")]
        extra_s = f"   steps since last tick {res['probes']['steps_since_last_tick_truth'][n]:.3f}" if n in ref else ""
        print(f"{n:38s} " + " ".join(f"{x:7.3f}" if x is not None else "      -" for x in r) + f"   {res['positives'][n]} / {res['steps'][n]}{extra_s}")
    for part, ns in (("the card's ten", names[:10]), ("needing memory", names[10:])):
        print(f"mean, {part}: " + ", ".join(f"{f} {np.mean([res['probes'][f][n] for n in ns if res['probes'][f][n] is not None]):.3f}"
                                             for f in ("state", "frame_body", "frame_all")))

    # (2) boundaries from the change of the state
    sub = {k: E[k][sel] for k in ["ep", "tin"] + [f"ev_{e}" for e in P.EVENTS + ("other_body",)]}
    first = sub["tin"] == 0
    listed = np.zeros(len(sel), bool)
    for e in P.EVENTS:
        listed |= sub[f"ev_{e}"]
    quiet = ~S.near(listed | sub["ev_other_body"], sub["ep"]) & ~first
    res["boundaries"] = {}
    print(f"\n{'signal':28s} {'rate':>6s} {'prec':>6s} {'F1(5)':>6s} {'F1(3)':>6s} {'len.':>6s} | best threshold on the held-out set: rate, F1(3) | AUROC event/quiet, event/other body change")
    for k, s in sigE.items():
        s = s[sel]
        sc = S.boundary_scores(s > thr[k], sub, first)
        o = S.boundary_scores(s > DC.best_threshold(s, sub), sub, first)
        a1 = S.auroc(np.r_[s[listed], s[quiet]], np.r_[np.ones(listed.sum()), np.zeros(quiet.sum())])
        ob = sub["ev_other_body"] & ~S.near(listed, sub["ep"])
        a2 = S.auroc(np.r_[s[listed], s[ob]], np.r_[np.ones(listed.sum()), np.zeros(ob.sum())])
        res["boundaries"][k] = dict(threshold=thr[k], **sc, oracle=dict(rate=o["rate"], strict_macro_f1_groups3=o["strict"]["macro_f1_groups3"],
                                                                         recall=o["strict"]["recall"], precision=o["strict"]["precision"]),
                                    auroc_listed_vs_quiet=a1, auroc_listed_vs_other_body=a2)
        print(f"{k:28s} {sc['rate']:6.3f} {sc['strict']['precision']:6.3f} {sc['strict']['macro_f1']:6.3f} {sc['strict']['macro_f1_groups3']:6.3f}"
              f" {sc['lenient']['macro_f1']:6.3f} | {o['rate']:.3f}, {o['strict']['macro_f1_groups3']:.3f} | {a1:.3f}, {a2:.3f}"
              f"   recall " + "/".join(f"{sc['strict']['recall'][e]:.2f}" for e in P.EVENTS))
    json.dump(res, open(G.OUT / f"state_{G.NAME}.json", "w"), indent=1)
