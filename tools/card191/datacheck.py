"""Card 191, data check: the sleeps in recorded play. A sleep runs from the step whose action puts the agent to sleep
(awake at t, asleep at t + 1) to the first step it is awake again.

  bash tools/card181/run.sh 200 python tools/card191/datacheck.py  -> runs/191/datacheck.json
"""
import json

import numpy as np

import common as K

out = {}
for nm in ("train", "poke", "revisit", "neglect", "test", "neglect_test"):
    D = dict(np.load(K.RUNS / f"{nm}.npz"))
    ep, sl, act, inv = D["ep"], D["sleep"].astype(bool), D["act"].astype(int), D["inv"].astype(int)
    n = len(ep)
    same = np.r_[ep[1:] == ep[:-1], False]
    start = np.flatnonzero(~sl & np.r_[sl[1:], False] & same)
    rows = []
    for t in start:
        e = t + 1
        while e < n and ep[e] == ep[t] and sl[e]:
            e += 1
        ended = e < n and ep[e] == ep[t]
        if not ended:
            e -= 1
        rows.append((int(act[t]), e - t, inv[t, 3], inv[e, 3], inv[e, 1] - inv[t, 1], inv[e, 2] - inv[t, 2], inv[e, 0] - inv[t, 0], bool(ended), float(D["light"][t]),
                     int((np.diff(inv[t:e + 1, 0]) < -1).sum())))
    R = np.array(rows, float).reshape(-1, 10)
    tries = int(((act == 6) & ~sl & same).sum())
    r = dict(steps=n, sleep_actions_awake=tries, sleeps=len(R), share_of_steps_asleep=float(sl.mean()))
    if len(R):
        full = R[:, 7] > 0
        r.update(started_by_action_6=float((R[:, 0] == 6).mean()), ended_awake_in_episode=int(full.sum()),
                 length=dict(mean=float(R[full, 1].mean()), median=float(np.median(R[full, 1])), max=float(R[full, 1].max()), min=float(R[full, 1].min())),
                 energy_at_start={str(int(v)): int(c) for v, c in zip(*np.unique(R[full, 2], return_counts=True))},
                 energy_at_wake={str(int(v)): int(c) for v, c in zip(*np.unique(R[full, 3], return_counts=True))},
                 energy_rose=float((R[full, 3] > R[full, 2]).mean()), woke_full=float((R[full, 3] == 9).mean()),
                 food_change=dict(mean=float(R[full, 4].mean()), fell=float((R[full, 4] < 0).mean())),
                 drink_change=dict(mean=float(R[full, 5].mean()), fell=float((R[full, 5] < 0).mean())),
                 health_fell=float((R[full, 6] < 0).mean()), hit_by_a_creature_asleep=float((R[full, 9] > 0).mean()),
                 light_at_start=dict(mean=float(R[:, 8].mean()), under_0_5=float((R[:, 8] < 0.5).mean())))
        # sleep actions that did not put the agent to sleep (energy already full)
        r["sleep_actions_with_no_sleep"] = int(tries - (R[:, 0] == 6).sum())
        # one step after the action: does the energy slot's count change? (what card 183 looks at)
        a6 = np.flatnonzero((act == 6) & ~sl & same)
        r["energy_changes_one_step_after_the_action"] = float((inv[a6 + 1, 3] != inv[a6, 3]).mean()) if len(a6) else None
    # energy levels seen, awake
    r["energy_levels_awake"] = {str(int(v)): int(c) for v, c in zip(*np.unique(inv[~sl, 3], return_counts=True))}
    out[nm] = r
    print(nm, json.dumps(r), flush=True)
json.dump(out, open(K.ROOT / "runs" / "191" / "datacheck.json", "w"), indent=1)
