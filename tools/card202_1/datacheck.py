"""Card 202.1, data check (section 4). The evaluator's labels choose and count cases only.

  bash tools/card181/run.sh 400 python tools/card202_1/datacheck.py      -> runs/202.1/datacheck_s0.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.argv += ["--arm", "A"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import close as C  # noqa: E402
from close import K, KINDS4, P, PL, X, dev, prep2  # noqa: E402

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.6)
    C.OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    L = prep2.load("learn2", 0)
    stats = PL.prepare(L, None)
    C.attach(L)
    n = L["n"]
    # 1. moves other than the script's
    res["recordings_random_action_share"] = float(1 - L["scripted"].mean())
    res["own_play_differs_from_script"] = {f.stem: 1 - json.load(open(f))["agree_with_demonstrator"] for f in sorted((P.ROOT / "runs" / "202").glob("dag*_pol*.json"))}
    # 2. positives: a kind 4 to 12 cells away in the bank, then beside the agent within 50 steps
    day = (L["light"] >= 0.5) & ~L["sleep"]
    nb = [(3 + dy, 4 + dx) for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    pos = {}
    for kind in KINDS4:
        beside = np.zeros(n, bool)
        for r, c in nb:
            beside |= L["cls"][:, r, c] == K.ID[kind]
        to = X.next_true(beside, L["ep"])
        dmin, inv, anyv = [], [], []
        for i in range(0, n, 4096):
            t = torch.arange(i, min(i + 4096, n), device=dev)
            d, _, _, niv, av = C.targets(L, t, kind)
            dmin.append(d.cpu().numpy()); inv.append(niv.cpu().numpy()); anyv.append(av.cpu().numpy())
        dmin, inv, anyv = np.concatenate(dmin), np.concatenate(inv), np.concatenate(anyv)
        far = day & (dmin >= 4) & (dmin <= 12)
        pos[kind] = dict(steps=int(far.sum()), in_view=int((far & inv).sum()), bank_only=int((far & ~anyv).sum()),
                         beside_within_50=float((to[far] <= 50).mean()), beside_within_50_in_view=float((to[far & inv] <= 50).mean()),
                         beside_within_50_bank_only=float((to[far & ~anyv] <= 50).mean()) if (far & ~anyv).any() else None,
                         positives=int((to[far] <= 50).sum()))
    res["positives"] = pos
    # 3. does a token name its kind across worlds? nearest stored token from the recordings, for held-out tokens
    E = P.load("eval", 0)
    PL.prepare(E, stats)
    C.attach(E)
    g = torch.Generator(device=dev).manual_seed(0)
    dl = torch.as_tensor(np.flatnonzero(day), device=dev)
    de = torch.as_tensor(np.flatnonzero((E["light"] >= 0.5) & ~E["sleep"] & (E["src"] < 2)), device=dev)
    rt, rc = dl[torch.randint(0, len(dl), (200000,), device=dev, generator=g)], torch.randint(0, 62, (200000,), device=dev, generator=g)
    qt, qc = de[torch.randint(0, len(de), (20000,), device=dev, generator=g)], torch.randint(0, 62, (20000,), device=dev, generator=g)
    ref, refc = L["zw"][rt * 62 + rc].float(), L["clsflat"][rt, rc]
    q, qcls = E["zw"][qt * 62 + qc].float(), E["clsflat"][qt, qc]
    nn_ = torch.cat([(q[i:i + 2000] @ ref.T).argmax(1) for i in range(0, len(q), 2000)])
    same = (refc[nn_] == qcls).cpu().numpy()
    qn = qcls.cpu().numpy()
    res["token_names_kind"] = dict(all=float(same.mean()), by_kind={k: [float(same[qn == K.ID[k]].mean()), int((qn == K.ID[k]).sum())] for k in K.ID if (qn == K.ID[k]).sum() >= 20})
    # 4. test cases
    idx = np.flatnonzero((E["src"] < 2) & (E["light"] >= 0.5) & ~E["sleep"])
    cases = {}
    for kind in KINDS4:
        a = b = 0
        for i in range(0, len(idx), 4096):
            t = torch.as_tensor(idx[i:i + 4096], device=dev)
            d, _, _, niv, av = C.targets(E, t, kind)
            m = (d >= 2) & (d <= 12)
            a += int((m & niv).sum()); b += int((m & ~av).sum())
        cases[kind] = dict(in_view=a, bank_only=b)
    res["test_cases"] = cases
    res["test_cases_total"] = dict(in_view=sum(v["in_view"] for v in cases.values()), bank_only=sum(v["bank_only"] for v in cases.values()))
    json.dump(res, open(C.OUT / "datacheck_s0.json", "w"), indent=1)
    print(json.dumps(res))
