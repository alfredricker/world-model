import json, sys
def show(tag, r):
    for lab in ("day", "dark"):
        a = r.get("arrival", {}).get(lab, {}); p = r[lab]["pose"]; i = r[lab].get("interactions", {}).get("do_place_make", {})
        f = lambda v: "n/a" if v is None else f"{v:.3f}"
        print(f"{tag:22s} {lab:4s} arrival auroc {f(a.get('auroc'))} four-move {f(a.get('preferred_move_brings_nearer'))} (chance {f(a.get('chance'))}, rows {a.get('rows')}) blocked-arrival {f(a.get('blocked_arrival_accuracy'))} ({a.get('blocked_toward_rows')} of {a.get('blocked_rows')} blocked) | blocked {p['blocked_recognised'][0]:.3f} free {p['free_right'][0]:.4f} | changed matched {f(i.get('matched'))} ({i.get('changed_targets')}) false change {f(i.get('false_change'))} ({i.get('nothing_steps')}) strict body {f(i.get('body_strict'))}")
        if "interactions" in r[lab]:
            print("      ", {k: (round(v["matched"], 3), v["changed_targets"], None if v["false_change"] is None else round(v["false_change"], 3)) for k, v in r[lab]["interactions"].items() if k != "do_place_make"}, {k: round(v[0], 3) for k, v in r[lab]["world"].items()})
for p in sys.argv[1:]:
    r = json.load(open(p))
    if "held_out" in r:
        show(r["name"] + f" it{r['iters']}", r["held_out"])
        if "own_play" in r: print("   own play:", {l: (r["own_play"][l]["pose"], {k: round(v[0], 3) for k, v in r["own_play"][l]["world"].items()}) for l in ("day", "dark")})
    else:
        for k, v in r.items(): show(k, v)
