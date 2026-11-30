"""Card 188: which body tokens come before pain that nothing around the agent explains.

Pain is the declared signal (health falls, or the episode ends in death). A pain step is explained when a token the
spoiler query flags is within 2 cells; the rest is unexplained. For each step the label is "unexplained pain within H
steps". One logistic model reads, for every body slot but the one whose fall is the pain signal, which of the slot's
known tokens it shows (card 183's prototypes; no item is named), and adds one weight per (slot, token). Fitting all
slots together lets the slot that carries the risk take it from slots that merely change over an episode.
q_body(slot, token) = the model's risk with every other slot as on an average step.

  bash tools/card181/run.sh 400 python tools/card188/qbody.py --seed 0  -> runs/188/qbody_s<seed>.pt, .json
"""
import json
import sys

import numpy as np
import torch

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED = int(arg("--seed", 0))
HS = (30, 150)
DEBUG = "--debug" in sys.argv

import mem as M                                         # noqa: E402
from mem import K                                       # noqa: E402
import agent as A                                       # noqa: E402

stm = torch.load(K.ROOT / "runs" / "183" / f"statements_z_s{SEED}.pt", weights_only=False)
sp, protos = stm["spoiler"], stm["protos"]
NP = [len(p) for p in protos]
OFF = np.r_[0, np.cumsum(NP)]


def feats(name):
    D = K.load(name)
    Zw, Zb = M.encode(D, SEED, "_b")
    near = (Zw[:, A.NEAR2] @ sp["w"] + sp["b"] >= 0).any(1)
    del Zw
    inv, ep = D["inv"].astype(int), D["ep"]
    same = np.r_[ep[1:] == ep[:-1], False]
    pain = (np.r_[inv[:-1, 0] - inv[1:, 0], 0] > 0) & same
    start = np.r_[0, np.flatnonzero(~same[:-1]) + 1]
    end = np.r_[np.flatnonzero(~same[:-1]), len(ep) - 1]
    pain[end[(end - start + 1) < 600]] = True           # an episode that ends early ended in death
    un = pain & ~near
    idx = np.stack([np.linalg.norm(Zb[:, s, None] - protos[s][None], axis=-1).argmin(1) for s in range(18)], 1)
    gap = np.stack([np.linalg.norm(Zb[:, s, None] - protos[s][None], axis=-1).min(1) for s in range(18)], 1)
    ys = {}
    for H in HS:                                        # unexplained pain within H steps, in the same episode
        y = np.zeros(len(ep), bool)
        for a, b in zip(start, end + 1):
            c = np.r_[0, np.cumsum(un[a:b])]
            y[a:b] = c[np.minimum(np.arange(b - a) + H, b - a)] - c[:b - a] > 0
        ys[H] = y
    return dict(idx=idx, y=ys, inv=inv[:, :4], un=un, pain=pain, far=float((gap > 0.02).mean()), n=len(ep))


def onehot(idx):
    X = np.zeros((len(idx), OFF[-1]), np.float32)
    for s in range(1, 18):                              # slot 0 is the slot whose fall is the pain signal
        X[np.arange(len(idx)), OFF[s] + idx[:, s]] = 1
    return X


def auroc(score, y):
    o = np.argsort(score, kind="stable")
    r = np.empty(len(o)); r[o] = np.arange(1, len(o) + 1)
    for v in np.unique(score):                          # mean rank over ties
        m = score == v
        r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


tr = [feats(n) for n in ("train", "poke", "revisit", "neglect")]
te = {n: feats(n) for n in ("neglect_test", "test")}
Xtr = torch.tensor(onehot(np.concatenate([f["idx"] for f in tr])))
res = dict(seed=SEED, steps_fit=int(len(Xtr)), tokens_off_prototype=float(np.mean([f["far"] for f in tr])),
           unexplained_fit=int(sum(f["un"].sum() for f in tr)), pain_fit=int(sum(f["pain"].sum() for f in tr)), horizons={})
out = dict(protos=protos, risk={}, base={})
for H in HS:
    y = torch.tensor(np.concatenate([f["y"][H] for f in tr]).astype(np.float32))
    w = torch.zeros(Xtr.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, y) + 1e-4 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    wn, bn = w.detach().numpy().copy(), float(b.detach())
    used = Xtr.sum(0).numpy()
    freq = used / max(1.0, float(len(Xtr)))
    mean = np.array([float((freq[OFF[s]:OFF[s + 1]] * wn[OFF[s]:OFF[s + 1]]).sum()) for s in range(18)])     # what each slot adds on an average step
    risk = []
    for s in range(18):                                 # the slot shows this token, every other slot as on an average step
        seen = used[OFF[s]:OFF[s + 1]] >= 50
        z = bn + wn[OFF[s]:OFF[s + 1]] + mean.sum() - mean[s]
        risk.append(np.where(seen, 1 / (1 + np.exp(-z)), 0.0))
    out["risk"][H] = risk
    out["base"][H] = float(1 / (1 + np.exp(-(bn + mean.sum()))))
    rr = dict(positive_share=float(y.mean()), base_risk=out["base"][H], auroc={})
    for n, f in te.items():
        sc = onehot(f["idx"]) @ wn
        rr["auroc"][n] = auroc(np.round(sc, 4), f["y"][H])
        rr.setdefault("positives", {})[n] = int(f["y"][H].sum())
    # for the report only (truth): the risk of each vital's tokens by the count the token stands for
    allidx, allinv = np.concatenate([f["idx"] for f in tr]), np.concatenate([f["inv"] for f in tr])
    for s, nm in ((1, "food"), (2, "drink"), (3, "energy")):
        lvl = {}
        for k in range(NP[s]):
            m = allidx[:, s] == k
            if m.sum() >= 50:
                lvl[int(np.bincount(allinv[m, s]).argmax())] = round(float(out["risk"][H][s][k]), 3)
        rr[nm] = dict(sorted(lvl.items()))
    top = sorted(((float(out["risk"][H][s].max()), s) for s in range(18)), reverse=True)[:6]
    rr["highest_risk_by_slot"] = [(s, round(v, 3)) for v, s in top]
    res["horizons"][H] = rr
    print(SEED, H, rr, flush=True)
torch.save(out, K.ROOT / "runs" / "188" / f"qbody_s{SEED}.pt")
json.dump(res, open(K.ROOT / "runs" / "188" / f"qbody_s{SEED}.json", "w"), indent=1)
if DEBUG:
    inv = np.concatenate([f["inv"] for f in tr]); y30 = np.concatenate([f["y"][30] for f in tr]); un = np.concatenate([f["un"] for f in tr]); pain = np.concatenate([f["pain"] for f in tr])
    print("pain", pain.sum(), "unexplained", un.sum(), "unexplained with a vital at 0", (un & (inv[:, 1:4] == 0).any(1)).sum())
    for s, nm in ((1, "food"), (2, "drink"), (3, "energy")):
        print(nm, [round(float(y30[inv[:, s] == l].mean()), 3) for l in range(10)])
    print("all vitals > 2:", float(y30[(inv[:, 1:4] > 2).all(1)].mean()))
