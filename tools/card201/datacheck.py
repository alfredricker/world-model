"""Card 201, data check and the baselines that need no model.

  (a) the true event boundaries of the five classes in the held-out recordings, and in the learning recordings;
  (b) returns of tables to view after 50 steps or more (and across a dark interval), creature sightings seen again;
  (c) the plain-change baseline: a threshold on the summed change of tokens between two frames, fitted with labels on the
      learning recordings (the strongest threshold it could have), and detections placed at random at the same rate;
  (d) last-seen memory read by the day read-out: the baseline for the model's memory.

  bash tools/card181/run.sh 300 python tools/card201/datacheck.py [--seed 0]   -> runs/201/datacheck_s<seed>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prep as P  # noqa: E402
import score as S  # noqa: E402
from prep import K  # noqa: E402

arg = lambda k, d: next((sys.argv[i + 1] for i in range(len(sys.argv) - 1) if sys.argv[i] == k), d)
SEED = int(arg("--seed", 0))
torch.cuda.set_per_process_memory_fraction(0.5)
OUT = P.ROOT / "runs" / "201"
MOBS = [K.ID[m] for m in K.MOBS]
TABLE = K.ID["table"]


def readout(D):
    """Card 181's read-out: a linear classifier of the class of a world token, fitted with labels on day tiles of the
    learning recordings (scoring only). -> a function from tokens (m, 64) to class log-probabilities (m, 20)."""
    n = len(D["ep"])
    c62 = np.flatnonzero(np.arange(63) != 31)
    y = torch.as_tensor(D["cls"].reshape(n, -1)[:, c62].reshape(-1).astype(np.int64), device="cuda")
    fit = torch.as_tensor(np.repeat((D["light"] >= 0.8) & ~D["sleep"], 62), device="cuda") & (y > 0)
    sel = torch.nonzero(fit)[:, 0]
    sel = sel[torch.randperm(len(sel), device="cuda", generator=torch.Generator("cuda").manual_seed(0))[:800000]]
    X, y = D["zw"][sel].float(), y[sel]
    cnt = torch.bincount(y, minlength=20).float()
    cw = torch.where(cnt > 0, (cnt.sum() / cnt.clamp(min=1)) ** 0.5, torch.zeros_like(cnt))
    lin = torch.nn.Linear(64, 20).cuda()
    opt = torch.optim.Adam(lin.parameters(), 1e-2)
    for _ in range(30):
        perm = torch.randperm(len(X), device="cuda")
        for i in range(0, len(perm), 8192):
            k = perm[i:i + 8192]
            loss = torch.nn.functional.cross_entropy(lin(X[k] * 8), y[k], weight=cw)
            opt.zero_grad(); loss.backward(); opt.step()
    return lambda Z: torch.log_softmax(lin(torch.nn.functional.normalize(Z.float(), dim=-1) * 8), -1).detach()


def best_threshold(sig, D, key="macro_f1_groups3"):
    """The threshold on a change signal with the best score on D (labels: this is the baseline at its strongest)."""
    best = (-1, None)
    first = D["tin"] == 0
    for q in np.unique(np.quantile(sig[sig > 0], np.linspace(0.02, 0.995, 60))):
        s = S.boundary_scores(sig > q, D, first)["strict"][key]
        if s > best[0]:
            best = (s, float(q))
    return best[1]


if __name__ == "__main__":
    L, E = P.load("learn", SEED), P.load("eval", SEED)
    res = dict(seed=SEED)
    # (a) events
    res["events"] = {}
    for name, D in (("learn", L), ("eval", E)):
        for i, src in enumerate(P.SETS[name]):
            m = D["src"] == i
            res["events"][src] = dict(steps=int(m.sum()), episodes=int(len(np.unique(D["ep"][m]))),
                                      **{k: int(D[f"ev_{k}"][m].sum()) for k in P.EVENTS + ("other_body",)})
            print(src, res["events"][src], flush=True)
    Efull = E
    E = dict(E, **{k: v[E["src"] < 2] for k, v in E.items() if isinstance(v, np.ndarray) and len(v) == len(E["ep"])})   # boundaries: test and neglect_test
    keep = torch.as_tensor(np.flatnonzero(Efull["src"] < 2), device="cuda")
    E["zb"], E["win"], E["zw"] = Efull["zb"][keep], Efull["win"][keep], Efull["zw"][:len(keep) * 62]
    anyev = np.zeros(len(E["ep"]), bool)
    for k in P.EVENTS:
        anyev |= E[f"ev_{k}"]
    res["eval_event_step_share"] = float(anyev.mean())
    res["eval_any_body_change_share"] = float((anyev | E["ev_other_body"]).mean())
    print(f"held out: a listed event on {anyev.mean():.3f} of steps; any change of a body token on {(anyev | E['ev_other_body']).mean():.3f}")

    # (c) plain change, and how visible each event class is in it
    res["plain_change"] = {}
    sig = {}
    for name, D in (("learn", L), ("eval", E)):
        b, w = S.change_signal(D)
        sig[name] = dict(body=b, all=b + w, world=w)
    vis = {}
    for k in P.EVENTS + ("other_body",):
        m = E[f"ev_{k}"]
        vis[k] = dict(body=float(np.median(sig["eval"]["body"][m])), world=float(np.median(sig["eval"]["world"][m])))
    quiet = ~S.near(anyev | E["ev_other_body"], E["ep"]) & (E["tin"] > 0)
    vis["no_body_change"] = dict(body=float(np.median(sig["eval"]["body"][quiet])), world=float(np.median(sig["eval"]["world"][quiet])))
    res["median_change_at_events"] = vis
    print("median plain change at each event class (body tokens, world tokens):", json.dumps(vis))
    firstE = E["tin"] == 0
    for kind in ("all", "body", "world"):
        for key in ("macro_f1_groups3", "macro_f1"):
            thr = best_threshold(sig["learn"][kind], L, key)
            sc = S.boundary_scores(sig["eval"][kind] > thr, E, firstE)
            res["plain_change"][f"{kind}|fit_on_{key}"] = dict(threshold=thr, **sc)
            print(f"plain change ({kind}, threshold fitted on {key}): rate {sc['rate']:.3f} strict macro F1 {sc['strict']['macro_f1']:.3f}"
                  f" three groups {sc['strict']['macro_f1_groups3']:.3f} lenient macro {sc['lenient']['macro_f1']:.3f}"
                  f" sleep recall {sc['strict']['recall']['sleep']:.2f}", flush=True)
    rng = np.random.default_rng(0)
    res["random"] = {}
    for rate in (0.05, 0.10, 0.15):
        sc = [S.boundary_scores(rng.random(len(E["ep"])) < rate, E, firstE) for _ in range(5)]
        res["random"][str(rate)] = dict(strict_macro_f1=float(np.mean([s["strict"]["macro_f1"] for s in sc])),
                                        strict_macro_f1_groups3=float(np.mean([s["strict"]["macro_f1_groups3"] for s in sc])),
                                        lenient_macro_f1=float(np.mean([s["lenient"]["macro_f1"] for s in sc])))
    print("detections at random:", json.dumps(res["random"]))

    # (b), (d) returns of tables and creature sightings; last seen read by the day read-out
    ro = readout(L)
    E = Efull
    R = S.returns(E, 50)
    test = E["src"][R["t"]] == 0
    last_tok = E["zw"][torch.as_tensor(R["e"], device="cuda")]
    p_last = ro(last_tok)[:, TABLE].cpu().numpy()
    res["returns"] = {}
    for name, m in (("all", np.ones(len(R["t"]), bool)), ("across_dark", R["dark"]), ("test_only", test)):
        y = R["now"][m] == TABLE
        res["returns"][name] = dict(returns=int(m.sum()), table_now=int(y.sum()), table_last_seen=int((R["last"][m] == TABLE).sum()),
                                    last_seen_auroc=S.auroc_fast(torch.as_tensor(p_last[m]), torch.as_tensor(y)),
                                    last_seen_truth_auroc=S.auroc((R["last"][m] == TABLE).astype(float), y))
        print(f"returns after 50 steps or more ({name}):", res["returns"][name], flush=True)
    G = S.sightings(E, MOBS)
    res["sightings"] = dict(n=int(len(G["t0"])), seen_again_within_4=float(G["y"].mean()),
                            by_class={K.NAMES[c]: [int((G["cls"] == c).sum()), float(G["y"][G["cls"] == c].mean())] for c in MOBS},
                            recency_auroc=S.auroc(-G["dt"].astype(float), G["y"]))
    print("creature sightings seen again within 30 steps:", res["sightings"], flush=True)
    json.dump(res, open(OUT / f"datacheck_s{SEED}.json", "w"), indent=1)
