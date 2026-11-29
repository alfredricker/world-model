"""Card 178: tab178.py, the tables from runs/178/locate_<arm>.json. No GPU.   -> runs/178/locate_summary.json"""
import json, collections
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "runs/178"
out = {}
for arm in ("both", "card170"):
    d = json.load(open(R / f"locate_{arm}.json"))
    W, WL = d["var_map"]["window"], d["var_map"]["lock1"]
    n_t = n_need = agree = 0
    by = collections.Counter(); one = collections.Counter(); alln = collections.Counter(); pl = []; dist = {"needless": [], "other": []}
    blocked = collections.Counter()
    for e in d["log"]:
        g = e["goal"]
        for t in e["touches"]:
            if not t.get("act"):
                continue
            n_t += 1
            pr = t.get("probe")
            tr = t["truth"]; slot = t["act"][1]
            need = slot in (W, WL) and abs(abs(tr["window"]) - abs(g["window"])) < 0.04 and tr["locks"][1] == g["locks"][1]
            if pr:
                first = lambda p: (p[0] if p else None)
                alln["decisions"] += 1
                alln["twin_all changes the first touch"] += first(pr["twin_all"]) != first(pr["plan"])
                alln["twin_all gives a shorter plan"] += bool(pr["twin_all"]) and len(pr["twin_all"]) < len(pr["plan"])
                alln["twin_all gives a longer plan or none"] += (not pr["twin_all"] and bool(pr["plan"])) or len(pr["twin_all"]) > len(pr["plan"])
                dist["needless" if need else "other"].append(pr["d_twin"])
            if not need:
                continue
            n_need += 1
            vn, vg = t["val_now"], t["val_goal"]
            if not (((vn[WL] > 0) == (vg[WL] > 0)) and abs(vn[W] - vg[W]) <= 0.18) or not pr:
                by["the reading itself says off goal"] += 1
                continue
            agree += 1
            f0 = pr["plan"][0]
            gone = lambda p: not any(x in (f"press({WL})", f"slide({W})") for x in p) and bool(p)
            by["gone with all four slots recalled" if gone(pr["twin_all"]) else "stays with all four recalled"] += 1
            for k, p in pr["twin_one"].items():
                one[k] += gone(p)
            pl.append(len(pr["plan"]) - len(pr["twin_all"]) if pr["twin_all"] else None)
            # which first-step touches does the model call "does nothing" as read, and "works" once recalled
            for o, a, b in zip(pr["ops"], pr["p_read"], pr["p_twin_all"]):
                if a < 0.5 <= b:
                    blocked[o] += 1
    med = lambda L, k: round(sorted(x[k] for x in L)[len(L) // 2], 3) if L else None
    ks = list(dist["other"][0].keys()) if dist["other"] else []
    out[arm] = dict(success_pct=d["success_pct"], touches=n_t, needless=n_need, needless_pct=round(100 * n_need / n_t, 1), reading_agrees=agree, outcome=dict(by),
                    gone_with_one_slot_recalled=dict(one), plan_shorter_by=dict(collections.Counter(pl)), all_decisions=dict(alln),
                    touches_blocked_as_read_and_working_once_recalled=dict(blocked),
                    median_distance_read_to_twin={c: {k: med(dist[c], k) for k in ks} for c in dist})
    print(arm, json.dumps(out[arm], indent=1))
json.dump(out, open(R / "locate_summary.json", "w"), indent=1)

# ---- the plan replayed without its detour: where does the model stop it?
out2 = {}
for arm in ("both", "card170"):
    d = json.load(open(R / f"locate_{arm}.json"))
    W, WL, D, DL = (d["var_map"][k] for k in ("window", "lock1", "drawer", "lock0"))
    nm = {W: "window", WL: "window's lock", D: "drawer", DL: "drawer's lock"}
    cat = collections.Counter(); stop_at = collections.Counter(); miss = collections.Counter(); pcmp = []; ex = []
    for e in d["log"]:
        g = e["goal"]
        for t in e["touches"]:
            pr = t.get("probe")
            if not t.get("act") or not pr:
                continue
            tr = t["truth"]; slot = t["act"][1]
            vn, vg = t["val_now"], t["val_goal"]
            if not (slot in (W, WL) and abs(abs(tr["window"]) - abs(g["window"])) < 0.04 and tr["locks"][1] == g["locks"][1]):
                continue
            if not (((vn[WL] > 0) == (vg[WL] > 0)) and abs(vn[W] - vg[W]) <= 0.18):
                continue
            r = pr.get("roll_without_first")
            if r is None:
                cat["no there-and-back in the plan"] += 1
                continue
            if r["stop"] is not None:
                cat["stopped: a touch predicted to do nothing"] += 1
                s = r["steps"][r["stop"]]
                stop_at[(s["op"], "first touch" if r["stop"] == 0 else "after imagined touches")] += 1
                # the same touch inside the chosen plan
                rp = pr["roll_plan"]["steps"]
                same = [x for x in rp if x["op"] == s["op"]]
                pcmp.append((s["p_own"], same[0]["p_own"] if same else None))
                if len(ex) < 4:
                    ex.append(dict(plan=pr["plan"], without=[x["op"] + f":{x['p_own']}" for x in r["steps"]], with_detour=[x["op"] + f":{x['p_own']}" for x in rp]))
            elif r["miss"]:
                cat["runs through, end state misses the goal"] += 1
                miss[tuple(r["miss"])] += 1
                also = [(x["op"], tuple(x["also"])) for x in r["steps"] if x["also"]]
                if len(ex) < 6:
                    ex.append(dict(plan=pr["plan"], miss=r["miss"], side_effects_without=also, side_effects_with=[(x["op"], tuple(x["also"])) for x in pr["roll_plan"]["steps"] if x["also"]]))
            else:
                cat["reaches the goal in imagination"] += 1
    lo = [a for a, b in pcmp]; hi = [b for a, b in pcmp if b is not None]
    md = lambda L: round(sorted(L)[len(L) // 2], 3) if L else None
    out2[arm] = dict(names=nm, outcome=dict(cat), stopped_at={f"{k[0]} ({k[1]})": v for k, v in stop_at.most_common()}, missed={" + ".join(k): v for k, v in miss.most_common()},
                     p_of_stopped_touch_median=md(lo), p_of_same_touch_inside_the_plan_median=md(hi), examples=ex)
    print(arm, json.dumps(out2[arm], indent=1)[:3800])
out["without_detour"] = out2
json.dump(out, open(R / "locate_summary.json", "w"), indent=1)
