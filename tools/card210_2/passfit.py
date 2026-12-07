"""Card 210.2: whether a step can be taken onto a token, read from the one-step model.

Card 210.1's closeness carries a goal's worth across the remembered map through positions "a step can be taken onto",
and learned that from the closeness's own loss, which taught it little (water 0.999). Here the same small readout over
a token's code is fitted to the one-step model's own answer: on recorded daytime states, for each of the four moves,
does the model say the agent's position changes, given the token standing where the move leads. Nothing else of card
210.1's fit changes. An unknown map position counts as the model's answer averaged over all recorded queries.

Two signals for the same readout (--signal):
  model   the one-step model's answer for all four moves                      -> cl_td_before_pm_s<seed>
  tries   what the recordings show for the move that was taken (a try)        -> cl_td_before_pe_s<seed>

  MEMMAX=24G bash tools/card181/run.sh 900 python tools/card210_2/passfit.py --seed 0 --signal model [--its 600]
  -> runs/210.2/<name>.pt and .json (offline measures as tools/card209/close.py reports them)
"""
import importlib.util, json, math, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]
if "--out" not in sys.argv: sys.argv += ["--out", "210.2"]
_spec = importlib.util.spec_from_file_location("close209", ROOT / "tools" / "card209" / "close.py")
C = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(C)
S, PL, P, dev, arg = C.S, C.PL, C.P, C.dev, C.arg
t00 = time.time()
torch.cuda.set_per_process_memory_fraction(float(arg("--gpu", 0.44)))
torch.manual_seed(C.SEED)
C.OUT.mkdir(parents=True, exist_ok=True)
ITS, BS = int(arg("--its", 600)), int(arg("--bs", 256))
SRC = arg("--from", f"cl_td_before_p_s{C.SEED}")
SIGNAL = arg("--signal", "model")
NAME = f"cl_td_before_{'pm' if SIGNAL == 'model' else 'pe'}_s{C.SEED}"
M, mck = C.load_model()
net, ck = C.load_close(SRC, ROOT / "runs" / "210.1")
L = C.prep2.load(["learn2"], C.SEED); PL.prepare(L, mck["stats"]); S.attach(L)
valid = torch.nonzero(L["nxt"] & ~L["dark"])[:, 0]
for p_ in net.parameters():
    p_.requires_grad_(False)
for p_ in net.passable.parameters():
    p_.requires_grad_(True)
opt = torch.optim.AdamW(net.passable.parameters(), 2e-3, weight_decay=0)
g = torch.Generator(device=dev).manual_seed(C.SEED)
MJ = [int(C.mapi(C.MOVES[a, 0], C.MOVES[a, 1])) for a in range(4)]
log, moved_sum, n_sum, seen = [], 0.0, 0, torch.zeros(C.CW.shape[0], device=dev)
for it in range(ITS):
    t = valid[torch.randint(0, len(valid), (BS,), device=dev, generator=g)]
    with torch.no_grad():
        St = M.encode(L, t)
        cur = (St["z0"] @ C.CW.T).argmax(-1)
        code = torch.stack([cur[:, MJ[a]] for a in range(4)], 1)                    # (B, 4) the token each move leads onto
        if SIGNAL == "model":
            moved = torch.stack([(C.imagine(M, St, torch.full((BS,), a + 1, device=dev))["shift"] == C.MOVES[a]).all(1) for a in range(4)], 1).float()
            use = torch.ones_like(moved)
        else:                                                     # the move the recording took, and whether the agent's position changed
            moved = torch.stack([(L["shift"][t] == C.MOVES[a]).all(1) for a in range(4)], 1).float()
            use = torch.stack([L["act"][t] == a + 1 for a in range(4)], 1).float()
        emb = net.zp(C.CW)
    logit = net.passable(emb)[:, 0] + 2.0
    loss = (F.binary_cross_entropy_with_logits(logit[code], moved, reduction="none") * use).sum() / use.sum().clamp(min=1)
    opt.zero_grad(); loss.backward(); opt.step()
    moved_sum += float((moved * use).sum()); n_sum += float(use.sum()); seen.index_add_(0, code.flatten(), use.flatten())
    if it % 100 == 0 or it == ITS - 1:
        agree = float((((logit[code] > 0).float() == moved).float() * use).sum() / use.sum().clamp(min=1))
        log.append(dict(it=it, secs=round(time.time() - t00, 1), loss=float(loss.detach()), agree=agree)); print(log[-1], flush=True)
base = moved_sum / n_sum
with torch.no_grad():
    net.pass_unknown.fill_(math.log(base / (1 - base)))
nL = L["n"]
del L
torch.cuda.empty_cache()
net.eval()
ck = dict(ck, net=net.state_dict(), passfrom=SIGNAL, pass_its=ITS, pass_unknown=base, source=SRC)
torch.save(ck, C.OUT / f"{NAME}.pt")
E = P.load("eval", C.SEED); PL.prepare(E, mck["stats"]); S.attach(E)
res = dict(name=NAME, source=SRC, seed=C.SEED, form=C.FORM, kiter=C.KIT, passfrom=SIGNAL, iters=ITS, batch=BS, train_steps=nL, unknown_position=base,
           codes_seen_as_destination=int((seen > 0).sum()), codes=int(len(seen)), log=log)
res["offline"] = C.offline(net, M, E)
res["seconds"] = time.time() - t00
json.dump(res, open(C.OUT / f"{NAME}.json", "w"), indent=1)
print(f"\n{NAME}: {ITS} iterations, {res['seconds']:.0f} s; unknown position {base:.3f}; codes seen {res['codes_seen_as_destination']} of {res['codes']}")
print("offline:", json.dumps(res["offline"]))
