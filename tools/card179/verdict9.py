"""Card 179: the verdict from runs/179. No GPU.  -> experiments/179-.../results.json"""
import json
from pathlib import Path
R = Path(__file__).resolve().parents[2]
O = R / "runs/179"
PICK, GUARD = "wnet_k12_s0h_0", "wnet_k12_s5h_0"
m, oth = json.load(open(O / "eval_main.json")), json.load(open(O / "eval_others.json"))
r168 = json.load(open(R / "experiments/168-consequence-trained-scene-world-model/results.json"))
r177 = json.load(open(R / "experiments/177-factors-in-place-of-the-patch-rules/results.json"))
og5_pairs, og5_con = r168["mean_pairs"], r168["mean_consequences"]
cells = [c for c in m["mean"]["pairs"] if "1-4" not in c]
gap = {c: round(m["mean"]["pairs"][c] - og5_pairs[c], 2) for c in m["mean"]["pairs"]}
c1 = dict(nine_cell_mean=m["mean"]["mean_non14_bal"], per_seed=[m["per"][n]["mean_non14_bal"] for n in m["names"]], bar=92.0, og5=r168["mean_non14_bal"], gap_to_og5=gap,
          cells_more_than_5_under=[c for c in cells if gap[c] < -5.0])
c1["pass"] = bool(c1["nine_cell_mean"] >= 92.0 and not c1["cells_more_than_5_under"])
con = m["mean"]["consequences"]
c2 = dict(pull_bal=con["pull_bal"], lock_swap_flip_pct=con["counterfactual_lock_flip_pct"], og5_pull=og5_con["pull_bal"], og5_swap=og5_con["counterfactual_lock_flip_pct"])
c2["pass"] = bool(c2["pull_bal"] >= 88.0 and c2["lock_swap_flip_pct"] >= 85.0)
og5_live = [json.load(open(R / f"runs/169/plan_task{t}_s0.json"))["success_pct"] for t in range(1, 6)]


def live(w):
    L = [O / f"live_{w}/plan_task{t}_s0.json" for t in range(1, 6)]
    if not all(p.exists() for p in L):
        return None
    D = [json.load(open(p)) for p in L]
    pct = [d["success_pct"] for d in D]
    pr = O / f"live_{w}/practice_summary.json"
    return dict(tasks_pct=pct, mean=round(sum(pct) / 5, 2), tasks_more_than_10_under=[t + 1 for t in range(5) if pct[t] < og5_live[t] - 10.0],
                steps_when_solved=[d["mean_steps_when_success"] for d in D], mean_touches=[d["mean_touches"] for d in D],
                practice={k: v["success_pct"] for k, v in json.load(open(pr)).items() if isinstance(v, dict)} if pr.exists() else None)


c3 = live(PICK)
if c3:
    c3.update(og5_tasks_pct=og5_live, og5_mean=round(sum(og5_live) / 5, 2))
    c3["pass"] = bool(c3["mean"] >= 85.4 and not c3["tasks_more_than_10_under"])
others = {n: dict(slot_kind=d["slot_kind"], nine_cell=d["mean_non14_bal"], pull=d["consequences"]["pull_bal"], swap=d["consequences"]["counterfactual_lock_flip_pct"],
                  hide=d["consequences"]["drawer_touch_hides_cube_bal"], pairs=d["pairs"]) for n, d in oth["per"].items()}
oc = O / "eval_old_cut.json"
res = dict(card="179", factor_fit="k12_s0h", criterion1=c1, criterion2=c2, criterion3=c3, main=m, other_fits=others, guard_pick_live=live(GUARD),
           reported=dict(imagined_press_flip_pct=con["counterfactual_imagined_press_flip_pct"], og5_imagined_press=og5_con["counterfactual_imagined_press_flip_pct"],
                         drawer_touch_hides_cube=con["drawer_touch_hides_cube_bal"], og5_hide=og5_con["drawer_touch_hides_cube_bal"]),
           with_card177_cut=json.load(open(oc)) if oc.exists() else None, card177=dict(criterion1=r177["criterion1"], criterion3=r177["criterion3"], other_fits=r177["other_fits"]),
           premise=json.load(open(O / "premise.json")), og5_practice=json.load(open(R / "runs/169/practice_summary.json")))
json.dump(res, open(R / "experiments/179-shut-by-two-clusters-and-a-cut-for-distant-frames/results.json", "w"), indent=1)
print(json.dumps(dict(c1=c1, c2=c2, c3=c3, guard_live=res["guard_pick_live"], reported=res["reported"], others={n: (d["nine_cell"], d["pull"], d["swap"], d["hide"]) for n, d in others.items()}), indent=1))
