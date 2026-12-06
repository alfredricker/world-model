"""Card 209.1: what a one-step model imagines on the agent's own play, against what happened there.

On the agent's own daylight steps of a held-out set of own play (tools/card209_1/play.py), with the imagined state read
as the closeness reads it (the most probable code at each map position):
  moves        a move that did not shift the agent: is no shift imagined? a move that did: is its shift?
  failed tries a do, place or make, awake, after which the faced material and the items held are unchanged (simulator,
               scoring only): does the imagined map beside the agent differ from the one imagined for doing nothing?
  tries that worked   the same where something changed: does the imagined map differ?
  sleep        a sleep that works (the agent is asleep next) and one that does not (its energy is full): does the
               imagined map differ from the one imagined for doing nothing? and how much of an asleep view no code names.

  MEMMAX=24G GPU_FRAC=0.5 bash tools/card181/run.sh 300 python tools/card209_1/own.py --seed 0 --model 208.3/t_tok_plain_code_mask_bal_plik_s0
      [--set own1hs0]      -> runs/209.1/own_<model>_<set>.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if "--out" not in sys.argv:
    sys.argv += ["--out", "209.1"]
_spec = importlib.util.spec_from_file_location("close209", HERE.parent / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)
S, PL, P, NA, dev, arg, prep2 = C.S, C.PL, C.P, C.NA, C.dev, C.arg, C.prep2
NAMES = ["noop", "left", "right", "up", "down", "do", "sleep", "place_stone", "place_table", "place_furnace", "place_plant", "make_wood_pickaxe",
         "make_stone_pickaxe", "make_iron_pickaxe", "make_wood_sword", "make_stone_sword", "make_iron_sword"]
GROUPS = dict(do=[5], place_table=[8], place_other=[7, 9, 10], make=list(range(11, 17)))

if __name__ == "__main__":
    SET = arg("--set", f"own1hs{C.SEED}")
    torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.44)))
    C.OUT.mkdir(parents=True, exist_ok=True)
    M, mck = C.load_model()
    O = prep2.load([SET], C.SEED)
    PL.prepare(O, mck["stats"]); S.attach(O)
    agent = torch.as_tensor(O["agent"], device=dev)
    te = torch.nonzero(O["nxt"] & agent & ~O["dark"])[:, 0]
    near = (C.DX.abs() <= 1) & (C.DY.abs() <= 1)
    R = {k: [] for k in ("act", "blocked", "sh_ok", "awake", "asleep_next", "nothing", "diff_near", "diff_any", "next_nocode")}
    with torch.no_grad():
        for i in range(0, len(te), 256):
            t = te[i:i + 256]
            act = O["act"][t]
            St = M.encode(O, t)
            st, st0 = C.imagine(M, St, act), C.imagine(M, St, torch.zeros_like(act))
            dm = (st["code"] != st0["code"]) & st["known"] & st0["known"]
            f = O["facel"][t]
            c = S.CELL[f[:, 0] + 4, f[:, 1] + 3].clamp(min=0)
            same = (O["matflat"][t, c] == O["matflat"][t + 1, c]) & (O["invt"][t][:, 4:] == O["invt"][t + 1][:, 4:]).all(1)
            awake, asn = ~O["sleepb"][t], O["sleepb"][t + 1]
            R["act"].append(act); R["blocked"].append((O["shift"][t] == 0).all(1)); R["sh_ok"].append((st["shift"] == O["shift"][t]).all(1))
            R["awake"].append(awake); R["asleep_next"].append(asn); R["nothing"].append(same & awake & ~asn)
            R["diff_near"].append((dm & near[None]).any(1)); R["diff_any"].append(dm.any(1))
            R["next_nocode"].append(((O["zw"].view(-1, 62, 64)[t + 1].float() @ C.CW.T).amax(-1) <= C.TH).float().mean(1))
    R = {k: torch.cat(v).float().cpu().numpy() for k, v in R.items()}
    act, aw = R["act"].astype(int), R["awake"] > 0
    mv = (act >= 1) & (act <= 4)
    rate = lambda v, m: [float(v[m].mean()) if m.any() else None, int(m.sum())]
    res = dict(model=C.MODEL, set=SET, agent_day_steps=int(len(act)), asleep_share=float(1 - aw.mean()),
               moves=dict(blocked_seen=rate(R["sh_ok"], mv & aw & (R["blocked"] > 0)), free_right=rate(R["sh_ok"], mv & aw & (R["blocked"] == 0))))
    tries = (act >= 5) & (act != 6) & aw
    res["failed_tries"] = dict(effect_imagined_beside=rate(R["diff_near"], tries & (R["nothing"] > 0)), effect_imagined_anywhere=rate(R["diff_any"], tries & (R["nothing"] > 0)),
                               by_action={k: rate(R["diff_near"], tries & (R["nothing"] > 0) & np.isin(act, v)) for k, v in GROUPS.items()})
    worked = tries & (R["nothing"] == 0) & (R["asleep_next"] == 0)
    res["tries_that_worked"] = dict(effect_imagined_beside=rate(R["diff_near"], worked), by_action={k: rate(R["diff_near"], worked & np.isin(act, v)) for k, v in GROUPS.items()})
    sl = (act == 6) & aw
    res["sleep"] = dict(steps=int(sl.sum()), then_asleep=rate(R["asleep_next"], sl), next_view_no_code_names=rate(R["next_nocode"], sl & (R["asleep_next"] > 0)),
                        effect_imagined_when_it_works=rate(R["diff_any"], sl & (R["asleep_next"] > 0)), effect_imagined_when_it_fails=rate(R["diff_any"], sl & (R["asleep_next"] == 0)))
    res["noop_steps"] = int(((act == 0) & aw).sum())
    res["actions"] = {NAMES[a]: int((act == a).sum()) for a in range(NA) if (act == a).any()}
    name = f"own_{C.MODEL.replace('/', '_')}_{SET}"
    json.dump(res, open(C.OUT / f"{name}.json", "w"), indent=1)
    print(name, json.dumps(res))
