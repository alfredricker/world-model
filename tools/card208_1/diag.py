"""Card 208.1, diagnostic after the gate: where does a fit predict a change that did not happen, and which blocked
moves does it miss? Reads a saved fit; trains nothing.

  MEMMAX=24G bash tools/card181/run.sh 300 python tools/card208_1/diag.py --target lab --plain --out 208.1 --seed 0
      -> runs/208.1/diag_<fit>.json
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "card208"))
import step as S  # noqa: E402
from step import D5, CELL, K, P, PL, dev, mapi  # noqa: E402

nm = lambda k: K.NAMES[k] if k < len(K.NAMES) else f"creature{k - 12}"

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.44)
    ck = torch.load(S.OUT / f"{S.NAME}.pt")
    net = S.Net().to(dev).eval()
    net.load_state_dict(ck["net"])
    E = P.load("eval", S.SEED); PL.prepare(E, ck["stats"]); S.attach(E)
    M = S.Model(net)
    te = torch.nonzero(E["nxt"] & torch.as_tensor(E["src"] < 2, device=dev) & ~E["dark"])[:, 0]
    false_by, noth_by, slot_false, face_false, blk = Counter(), Counter(), Counter(), Counter(), []
    bins = {}
    if M.code:                                                    # each code's kind, by majority over held-out daylight tokens (scoring only)
        tab = torch.zeros(len(S.CW), 40, device=dev)
        for i in range(0, len(te), 2000):
            tt = te[i:i + 2000]
            cd = (E["zw"].view(-1, 62, 64)[tt].float() @ S.CW.T).argmax(-1).reshape(-1)
            tab.index_put_((cd, E["clsflat"][tt].reshape(-1)), torch.ones(len(cd), device=dev), accumulate=True)
        ckind = tab.argmax(1)
    with torch.no_grad():
        for i in range(0, len(te), 384):
            t = te[i:i + 384]
            act = E["act"][t]
            St = M.begin(E, t)
            o, pose, bo = net.heads(St, act)
            if M.code:                                            # card 208.2: the imagined tokens are the most probable codes
                _, o, bo = M(E, t, act)
            f = E["facel"][t]
            c = CELL[f[:, 0] + 4, f[:, 1] + 3].clamp(min=0)
            ar = torch.arange(len(t), device=dev)
            pf = o[ar, mapi(f[:, 0], f[:, 1])]
            c0, c1 = E["clsflat"][t, c], E["clsflat"][t + 1, c]
            i0, i1 = E["invt"][t], E["invt"][t + 1]
            if S.TARGET == "tok":
                fpred = (torch.nn.functional.normalize(pf, dim=-1) * E["zw"].view(-1, 62, 64)[t, c].float()).sum(-1) <= S.TH
                name = S.body_names(bo, ck["proto"], ck["pok"])
            else:
                fpred, name = pf.argmax(-1) != c0, bo[:, :16].argmax(-1)
            bpred = name != i0
            if M.code:                                            # `do` at a creature: mass on the codes matching the faced token, on other codes of its kind, elsewhere
                zc, zn = E["zw"].view(-1, 62, 64)[t, c].float(), E["zw"].view(-1, 62, 64)[t + 1, c].float()
                pw = M.pw[ar, mapi(f[:, 0], f[:, 1])]
                same = (zc @ S.CW.T) > S.TH
                nc = (zn @ S.CW.T).argmax(-1)
                for kn in ("cow", "zombie"):
                    mk = (act == 5) & (c0 == K.ID[kn])
                    if not mk.any():
                        continue
                    sib = (ckind[None] == K.ID[kn]) & ~same
                    obs_same = same.gather(1, nc[:, None])[:, 0]
                    obs_sib = sib.gather(1, nc[:, None])[:, 0]
                    b = bins.setdefault(kn, torch.zeros(5, device=dev))
                    b += torch.stack([mk.sum(), (pw * same).sum(-1)[mk].sum(), (pw * sib).sum(-1)[mk].sum(), obs_same[mk].sum(), obs_sib[mk].sum()]).float()
            nothing = (c0 == c1) & (i1 == i0).all(1) & (act >= 5) & (act != 6)
            for j in torch.nonzero(nothing)[:, 0].tolist():
                key = (int(act[j]) if act[j] > 5 else "do", nm(int(c0[j])))
                noth_by[key] += 1
                if fpred[j] or bpred[j].any():
                    false_by[key] += 1
                    if fpred[j]:
                        face_false[key] += 1
                    for k in torch.nonzero(bpred[j])[:, 0].tolist():
                        slot_false[(key[0], key[1], k, int(i0[j, k]), int(name[j, k]))] += 1
            mv = (act >= 1) & (act <= 4)
            b = mv & (E["shift"][t] == 0).all(1)
            a4 = act.clamp(max=4)
            ah = E["clsflat"][t, CELL[D5[a4, 0] + 4, D5[a4, 1] + 3].clamp(min=0)]
            for j in torch.nonzero(b)[:, 0].tolist():
                blk.append((nm(int(ah[j])), float(pose[j, :2].abs().max())))
    out = dict(fit=S.NAME,
               do_at_a_creature={kn: dict(steps=int(b[0]), given_to_the_same_token=float(b[1] / b[0]), given_to_another_code_of_its_kind=float(b[2] / b[0]),
                                          next_is_the_same_token=float(b[3] / b[0]), next_is_another_code_of_its_kind=float(b[4] / b[0])) for kn, b in bins.items()},
               false_change_by_action_and_faced=[dict(action=str(k[0]), faced=k[1], nothing_steps=n, false=false_by[k], faced_position_false=face_false[k])
                                                 for k, n in noth_by.most_common() if n >= 15 or false_by[k] >= 5],
               false_body_slots=[dict(action=str(k[0]), faced=k[1], slot=k[2], count_now=k[3], predicted=k[4], n=n) for k, n in slot_false.most_common(25)],
               blocked=[dict(by=w, n=len(v), missed=int((np.array(v) >= 0.5).sum()), median_abs_shift=float(np.median(v)), p90=float(np.percentile(v, 90)))
                        for w in sorted({w for w, _ in blk}) for v in [[x for ww, x in blk if ww == w]] if len(v) >= 10])
    json.dump(out, open(S.OUT / f"diag_{S.NAME}.json", "w"), indent=1)
    print(out["do_at_a_creature"])
    for k in ("false_change_by_action_and_faced", "false_body_slots", "blocked"):
        print(k)
        for r in out[k]:
            print("  ", r)
