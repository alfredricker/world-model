"""Card 179, reported: the pair cells of this card's models with card 177's cut (consecutive frames) in place of the new one.
  oldcut.py <ckpt> ...  -> runs/179/eval_old_cut.json   (test episodes; run after the freeze)"""
import copy, json, os, sys
import torch
import common as C141
import model as M
import ev as E

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
Z, tc, ep = M.load_split(E.TEST_SETS)
t = C141.truth(E.TEST_SETS)
out = {}
for nm in sys.argv[1:]:
    ck = torch.load(M.ROOT / "runs/179" / f"{nm}.pt", map_location=M.DEV, weights_only=False)
    net = M.SceneWNet(n_slots=ck["n_slots"], mov_si=ck["mov_si"]).to(M.DEV); net.load_state_dict(ck["state_dict"]); net.eval()
    meta = copy.copy(ck["meta"]); meta["slot_cuts"] = {**meta["slot_cuts"], **meta["slot_cuts_consecutive"]}
    rep = E.score_representation(net, meta, ck["var_map"], Z, t)
    out[nm] = dict(pairs={k: v["bal"] for k, v in rep["pairs"].items()}, mean_non14_bal=rep["mean_non14_bal"], cuts_new=ck["meta"]["slot_cuts"], cuts_old=ck["meta"]["slot_cuts_consecutive"])
    print(nm, out[nm]["pairs"], out[nm]["mean_non14_bal"], flush=True)
json.dump(out, open(M.ROOT / "runs/179/eval_old_cut.json", "w"), indent=1, default=float)
