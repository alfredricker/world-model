"""Card 178: live summaries. No GPU.   sum178.py dev|fresh  -> runs/178/live_<mode>_summary.json"""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "runs/178"
mode = sys.argv[1]
arms = [a for a in ("og5", "c171", "hand", "kept") if (R / f"live_{mode}_{a}.json").exists()]
D = {a: json.load(open(R / f"live_{mode}_{a}.json")) for a in arms}
out = {}
for a in arms:
    d = D[a]; W, WL = d["var_map"]["window"], d["var_map"]["lock1"]
    n_t = need = misread = 0; fails = two = gave = 0
    for e in d["locked_put"]["log"]:
        g = e["goal"]; k = 0
        for t in e["touches"]:
            if not t.get("act"):
                continue
            n_t += 1
            tr = t["truth"]
            if t["act"][1] in (W, WL) and abs(abs(tr["window"]) - abs(g["window"])) < 0.04 and tr["locks"][1] == g["locks"][1]:
                need += 1; k += 1
                vn, vg = t["val_now"], t["val_goal"]
                misread += not (((vn[WL] > 0) == (vg[WL] > 0)) and abs(vn[W] - vg[W]) <= 0.18)
        if not e["success"]:
            fails += 1; two += k >= 2; gave += bool(e["gave_up"])
    out[a] = dict(mix_pct=d["mix"]["success_pct"], put_pct=d["locked_put"]["success_pct"], put_touches=n_t, needless=need,
                  needless_pct=round(100 * need / max(n_t, 1), 1), needless_reading_off_goal=misread,
                  touches_per_put_episode=d["locked_put"]["mean_touches"], search_ms_put=d["locked_put"]["mean_bfs_ms"],
                  put_failures=fails, failures_with_two_or_more_needless=two, failures_gave_up=gave)
ref = arms[0]
same = {}
for a in arms[1:]:
    for s in ("mix", "locked_put"):
        L0, L1 = D[ref][s]["log"], D[a][s]["log"]
        same[f"{a} {s}"] = sum(x["start"] == y["start"] and x["goal"] == y["goal"] for x, y in zip(L0, L1))
out["problems_identical_to_" + ref] = same
json.dump(out, open(R / f"live_{mode}_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
