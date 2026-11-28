"""Card 176: the verdict per size from runs/176/score_{fresh,val}_k<K>_s<seed>h.json. No GPU.   -> runs/176/verdict.json"""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "runs/176"
V = ["cube", "drawer", "window", "lock0", "lock1"]
out = {}
for K in (8, 12):
    rows = []
    for s in range(6):
        f, v = (json.load(open(R / f"score_{st}_k{K}_s{s}h.json")) for st in ("fresh", "val"))
        read = {x: (f["reading"][x] if f["reading"][x] is not None else 0.5) for x in V}
        stray = {x: (f["stray_pct"][x] if f["stray_pct"][x] is not None else 100.0) for x in V}
        bad = (not f["each_variable_has_a_factor"]) or min(read.values()) < 0.95
        rows.append(dict(seed=s, has=f["n_with_factor"], read=read, share=f["share_pct"], stray=stray, bad=bad, held_out=v["held_out"]["loss"],
                         n_factors=f["n_factors"], owner=f["owner"], unowned=f["n_unowned"], n_used=f["n_used"], cube_axes=f["cube_axes"],
                         press=f["stray_hand_on_button_pct"], val_has=v["n_with_factor"]))
        print(f"K {K} seed {s}: has {f['n_with_factor']}/5 used {f['n_used']} factors {f['n_factors']} owner {f['owner']} | read " + " ".join(f"{read[x]:.3f}" for x in V)
              + " | share " + " ".join(f"{f['share_pct'][x]:.0f}" for x in V) + " | stray " + " ".join(f"{stray[x]:.1f}" for x in V) + f" | held-out {v['held_out']['loss']:.4f} | bad {bad}"
              + f" | cube x {f['cube_axes']['x'] and f['cube_axes']['x']['quadratic']} y {f['cube_axes']['y'] and f['cube_axes']['y']['quadratic']}")
    mean = lambda k: {x: round(sum(r[k][x] for r in rows) / 6, 3) for x in V}
    mr, ms, mt = mean("read"), mean("share"), mean("stray")
    c1 = all(r["has"] == 5 for r in rows)
    c2 = dict(reading=min(mr.values()) >= 0.95, share=sum(x >= 80 for x in ms.values()) >= 4, stray=max(mt.values()) < 10)
    bad, good = [r["held_out"] for r in rows if r["bad"]], [r["held_out"] for r in rows if not r["bad"]]
    c3 = None if not bad else (min(bad) > max(good) if good else None)
    out[K] = dict(criterion1=c1, seeds_with_all_five=sum(r["has"] == 5 for r in rows), mean_reading=mr, mean_share=ms, mean_stray=mt, criterion2=c2, criterion2_all=all(c2.values()),
                  n_bad=len(bad), criterion3=c3, held_out=[r["held_out"] for r in rows], rows=rows)
    print(f"K {K}: c1 {c1} ({out[K]['seeds_with_all_five']}/6) | mean read {mr} | share {ms} | stray {mt} | c2 {c2} | bad {len(bad)} c3 {c3}\n")
json.dump(out, open(R / "verdict.json", "w"), indent=1)
