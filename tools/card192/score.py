"""Card 192: tables from the result files of the two modes.

Mode A is family 17 of tools/card184/run.py (unmodified Crafter, 400 steps, goal a stone pickaxe); mode B is family 22
(unmodified Crafter from an ordinary start until death or 1,000 steps, no goal given: the agent wants the effect of a
learned statement it has not yet brought about, tools/card184/agent.py plan_frontier). The agent and the selector live
in card 184's files; this script only reads results.

  bin/prun <venv>/bin/python tools/card192/score.py runs/192/<file>_s{seed}.json ...   -> one line per file, and the per-achievement table
"""
import json
import sys

import numpy as np

ACH = None
for f in sys.argv[1:]:
    d = json.load(open(f))
    for fam, r in d["families"].items():
        rows = [x for x in d["rows"] if str(x["fam"]) == fam]
        dead = [x for x in rows if x["dead"]]
        by = {c: sum(x["death_cause"] == c for x in dead) for c in ("creature", "deprivation", "lava")}
        line = dict(file=f.split("/")[-1][-60:], fam=fam, n=len(rows), success=round(r["success"], 3), goal=round(r["goal"], 3), alive=round(1 - r["dead"], 3),
                    survived=round(float(np.mean([x["steps"] for x in rows])), 1), deaths=by, in_dark=sum((x["light_at_death"] or 1) < 0.5 for x in dead),
                    asleep_at_death=sum(any(h[0] == x["died_at"] and h[4] is True for h in x["hlog"]) for x in dead),
                    unlocked=round(r["unlocked"], 2), sleeps=round(r["sleeps"], 2), plan_ms=round(d["plan_ms"]["mean"], 2), plan_worst=round(d["plan_ms"]["worst"], 1))
        if "crafter_score" in r:
            line["crafter_score"] = round(r["crafter_score"], 2)
            print(json.dumps(line))
            print("   ", {k: round(v) for k, v in sorted(r["unlocked_pct"].items(), key=lambda kv: -kv[1])})
        else:
            print(json.dumps(line))
