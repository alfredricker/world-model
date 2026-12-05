"""Card 208.2, data check: are the encoder's tokens near-discrete, so that a codebook can name the next token?

Codes are found from the tokens alone: a token further than the match tolerance from every code so far starts a new
code (cosine 0.995 for world tokens, 0.01 for body tokens: the tolerances of cards 202.2 and 208); a code is then the
mean of its members. Labels are used only to score.

  MEMMAX=24G bash tools/card181/run.sh 400 python tools/card208_2/codes.py --seed 0
      -> runs/208.2/codes_s<seed>.pt (the codebooks), runs/208.2/datacheck_s<seed>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card208"))
import step as S  # noqa: E402
from step import CELL, K, P, PL, dev, prep2  # noqa: E402

OUT = P.ROOT / "runs" / S.arg("--out", "208.2")
ITERATE = "--iterate" in sys.argv        # card 208.3: merge until no two codes lie within the tolerance of each other
CAP = 4096
nm = lambda k: K.NAMES[k] if k < len(K.NAMES) else f"creature{k - 12}"


def near_w(x, C):
    """-> the best cosine to a code, and which code."""
    best, arg = torch.full((len(x),), -2.0, device=dev), torch.zeros(len(x), dtype=torch.long, device=dev)
    for i in range(0, len(x), 200000):
        c, a = (x[i:i + 200000].float() @ C.T).max(1)
        best[i:i + 200000], arg[i:i + 200000] = c, a
    return best, arg


def near_b(x, C):
    """Body tokens: the largest difference in any number to the nearest code (negated, so larger is nearer)."""
    best, arg = torch.full((len(x),), -1e9, device=dev), torch.zeros(len(x), dtype=torch.long, device=dev)
    for i in range(0, len(x), 20000):
        d = -(x[i:i + 20000, None].float() - C[None]).abs().amax(-1)
        c, a = d.max(1)
        best[i:i + 20000], arg[i:i + 20000] = c, a
    return best, arg


def leaders(X, near, th, norm):
    C = X[:1].float()
    for i in range(0, len(X), 200000):
        x = X[i:i + 200000].float()
        un = x[near(x, C)[0] <= th]
        while len(un) and len(C) < CAP:
            C = torch.cat([C, un[:1]])
            un = un[near(un, un[:1])[0] <= th]
    _, a = near(X, C)                                              # a code is the mean of its members
    M = torch.zeros_like(C)
    for i in range(0, len(X), 200000):
        M.index_add_(0, a[i:i + 200000], X[i:i + 200000].float())
    cnt = torch.bincount(a, minlength=len(C))
    M = M / cnt.clamp(min=1)[:, None]
    M = F.normalize(M, dim=-1) if norm else M
    keep = cnt >= 5
    return M[keep], cnt[keep], int((~keep).sum())


def merge(C, cnt, X, near, th, norm):
    """Codes whose means lie within the tolerance of a larger code are one code; means are then taken again."""
    order = torch.argsort(cnt, descending=True)
    kept = []
    for j in order.tolist():
        if not kept or near(C[j:j + 1], C[kept])[0][0] <= th:
            kept.append(j)
    C = C[kept]
    _, a = near(X, C)
    M = torch.zeros_like(C)
    for i in range(0, len(X), 200000):
        M.index_add_(0, a[i:i + 200000], X[i:i + 200000].float())
    cnt = torch.bincount(a, minlength=len(C))
    M = M / cnt.clamp(min=1)[:, None]
    return (F.normalize(M, dim=-1) if norm else M), cnt


def purity(code, cls, ncode):
    t = torch.zeros(ncode, 40, device=dev).index_put_((code, cls), torch.ones(len(code), device=dev), accumulate=True)
    return float(t.amax(1).sum() / t.sum()), t


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.46)
    g = torch.Generator(device=dev).manual_seed(0)
    out = {}
    L = prep2.load("learn2", S.SEED)
    stats = PL.prepare(L); S.attach(L)
    n = L["n"]
    day = ~L["dark"]
    zw = L["zw"].view(n, 62, 64)
    # ---- world codes, from daylight training tokens
    td = torch.nonzero(day)[:, 0]
    pick = td[torch.randperm(len(td), device=dev, generator=g)[:60000]]
    X = zw[pick].reshape(-1, 64)
    X = X[torch.randperm(len(X), device=dev, generator=g)]
    Cw, cntw, dropped = leaders(X, near_w, S.TH, True)
    before = int(len(Cw))
    Cw, cntw = merge(Cw, cntw, X, near_w, S.TH, True)
    rounds = 1
    while ITERATE and (Cw @ Cw.T).fill_diagonal_(-1).max() > S.TH and rounds < 20:
        Cw, cntw = merge(Cw, cntw, X, near_w, S.TH, True)
        rounds += 1
    pc = (Cw @ Cw.T).fill_diagonal_(-1).amax(1)
    out["world_codes"] = dict(codes=int(len(Cw)), merge_rounds=rounds, codes_before_merging=before, nearest_other_code_cos_max=float(pc.max()), codes_with_another_within_0p99=int((pc > 0.99).sum()), sample_tokens=int(len(X)), codes_dropped_under_5_members=dropped, cap_hit=bool(len(Cw) + dropped >= CAP),
                              codes_holding_99pct=int((torch.sort(cntw, descending=True)[0].cumsum(0) < 0.99 * cntw.sum()).sum()) + 1)
    # ---- body codes, from every training step (day and dark: body tokens match in both, card 208)
    tb = torch.randperm(n, device=dev, generator=g)[:100000]
    Xb = L["zbs"][tb][:, :16].reshape(-1, 64)
    Xb = Xb[torch.randperm(len(Xb), device=dev, generator=g)]
    Cb, cntb, droppedb = leaders(Xb, near_b, -S.THB, False)
    out["body_codes"] = dict(codes=int(len(Cb)), sample_tokens=int(len(Xb)), codes_dropped_under_5_members=droppedb)
    torch.save(dict(world=Cw.cpu(), body=Cb.cpu(), stats=stats, seed=S.SEED), OUT / f"codes_s{S.SEED}.pt")
    # `do` by what is faced, in the recordings by day: how often something changes (which outcomes the state does not decide)
    t = torch.nonzero(L["nxt"] & day & (L["act"] == 5))[:, 0]
    f = L["facel"][t]
    cc = CELL[f[:, 0] + 4, f[:, 1] + 3].clamp(min=0)
    c0, c1 = L["clsflat"][t, cc], L["clsflat"][t + 1, cc]
    d = L["invt"][t + 1] - L["invt"][t]
    eff = d != 0
    eff[:, :4] = False
    eff[:, 1:3] = d[:, 1:3] > 0
    out["do_by_faced_kind_train"] = {nm(k): dict(steps=int((c0 == k).sum()), something_changes=float(((c1 != c0) | eff.any(1))[c0 == k].float().mean()))
                                     for k in torch.unique(c0).tolist() if (c0 == k).sum() >= 100}
    del L, zw, X, Xb
    torch.cuda.empty_cache()
    # ---- held-out worlds: does a code name the token within the tolerance, and does it name one kind?
    E = P.load("eval", S.SEED); PL.prepare(E, stats); S.attach(E)
    n = E["n"]
    held = E["nxt"] & torch.as_tensor(E["src"] < 2, device=dev)
    zw, cls = E["zw"].view(n, 62, 64), E["clsflat"]
    for lab, m in (("day", held & ~E["dark"]), ("dark", held & E["dark"])):
        t = torch.nonzero(m)[:, 0]
        best, code = near_w(zw[t].reshape(-1, 64), Cw)
        c = cls[t].reshape(-1)
        pur, tab = purity(code, c, len(Cw))
        r = dict(tokens=int(len(best)), within_tolerance=float((best > S.TH).float().mean()), cos_p01=float(torch.quantile(best[:1000000].float(), 0.01)),
                 code_names_one_kind=pur)
        if lab == "day":
            kinds = torch.nonzero(tab.sum(0) > 0)[:, 0].tolist()
            r["codes_per_kind"] = {nm(k): int((tab.argmax(1) == k)[tab.sum(1) > 0].sum()) for k in kinds}
            r["within_tolerance_by_kind"] = {nm(k): [float((best[c == k] > S.TH).float().mean()), int((c == k).sum())] for k in kinds}
            # the same position one step on, where the kind did not change and the agent stood still: same code?
            still = m & (E["shift"] == 0).all(1) & ~E["dark"].roll(-1)
            ts = torch.nonzero(still)[:, 0]
            _, c0 = near_w(zw[ts].reshape(-1, 64), Cw)
            _, c1 = near_w(zw[ts + 1].reshape(-1, 64), Cw)
            same = (cls[ts] == cls[ts + 1]).reshape(-1)
            r["unchanged_position_keeps_its_code"] = float((c0 == c1)[same].float().mean())
            ck = cls[ts].reshape(-1)
            r["keeps_its_code_by_kind"] = {nm(k): [float((c0 == c1)[same & (ck == k)].float().mean()), int((same & (ck == k)).sum())] for k in kinds}
            r["changed_position_changes_its_code"] = float((c0 != c1)[~same].float().mean())
        bb, bcode = near_b(E["zbs"][t][:, :16].reshape(-1, 64), Cb)
        slot = torch.arange(16, device=dev)[None].expand(len(t), -1).reshape(-1)
        tb_ = torch.zeros(len(Cb) * 16, 10, device=dev).index_put_((bcode * 16 + slot, E["invt"][t].reshape(-1)), torch.ones(len(bcode), device=dev), accumulate=True)
        r["body"] = dict(tokens=int(len(bb)), within_tolerance=float((bb > -S.THB).float().mean()), code_in_its_slot_names_one_count=float(tb_.amax(1).sum() / tb_.sum()))
        out[lab] = r
    # ---- outcomes the state does not decide: `do` by what is faced (daylight, held out)
    t = torch.nonzero(held & ~E["dark"] & (E["act"] == 5))[:, 0]
    f = E["facel"][t]
    cc = CELL[f[:, 0] + 4, f[:, 1] + 3].clamp(min=0)
    c0, c1 = cls[t, cc], cls[t + 1, cc]
    d = E["invt"][t + 1] - E["invt"][t]
    eff = d != 0
    eff[:, :4] = False
    eff[:, 1:3] = d[:, 1:3] > 0
    out["do_by_faced_kind"] = {nm(k): dict(steps=int((c0 == k).sum()), faced_position_changed=float((c1 != c0)[c0 == k].float().mean()),
                                           nothing_changed=float(((c1 == c0) & ~eff.any(1))[c0 == k].float().mean()))
                               for k in torch.unique(c0).tolist() if (c0 == k).sum() >= 30}
    json.dump(out, open(OUT / f"datacheck_s{S.SEED}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
