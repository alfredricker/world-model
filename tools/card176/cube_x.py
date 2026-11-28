"""Card 176, data check (no training): why is the cube's x on the table not learned?   -> runs/176/cube_x.json

A. How the cube moves in the validation episodes: its path along x, y and z, split by whether it is lifted, and how much of
   each step's movement the change of the arm's pose explains (linear R^2, half the episodes fitted, half tested).
B. What the loss needs: over the loss's own negatives (12 near-pose moments 6-20 steps away, 4 of other episodes), how often
   each true variable differs from the anchor, and how often it is the only one that does.
C. What the loss would gain: the true x (or y, z), scaled to [-1, 1] and times a weight, is appended to an existing fit's
   state. Change in the held-out loss, and in the training objective (loss + 1.0 x change between consecutive steps).
"""
import json, os
import numpy as np
import torch
import torch.nn.functional as F
import factors as FA
import score as SC
import score173 as S3

torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GPU_FRAC", 0.5)))
DEV, T, TAU = FA.DEV, FA.T, 0.5
mv = FA.load_meta("val")
E = mv["drawer"].shape[0]
cube = mv["cube"].astype(np.float64)
out = {}

# A
tab = SC.on_table(cube)
d = cube[:, 1:] - cube[:, :-1]
mvd = np.linalg.norm(d, axis=-1) > 0.001
lift = ~(tab[:, 1:] & tab[:, :-1])
path = lambda m: [round(float(np.abs(d[..., a][m]).sum()), 2) for a in range(3)]
ckg = torch.load(FA.OUT / "g.pt", map_location=DEV, weights_only=False)
pose_n = ((mv["pose"] - ckg["mu"]) / ckg["sd"]).astype(np.float32)
dp = pose_n[:, 1:] - pose_n[:, :-1]
ep = np.repeat(np.arange(E)[:, None], T - 1, 1)


def r2(X, y, a, b):
    X1 = np.c_[X, np.ones(len(X))]
    w, *_ = np.linalg.lstsq(X1[a], y[a], rcond=None)
    p = X1[b] @ w
    return round(float(1 - ((y[b] - p) ** 2).sum() / ((y[b] - y[b].mean()) ** 2).sum()), 3)


A = dict(steps=int(d.shape[0] * d.shape[1]), steps_cube_moves_pct=round(100 * float(mvd.mean()), 1), of_which_lifted_pct=round(100 * float(lift[mvd].mean()), 1),
         path_m_xyz=dict(all=path(mvd), lifted=path(mvd & lift), on_table=path(mvd & ~lift)), pose_change_explains_cube_step={})
for tag, m in (("lifted", mvd & lift), ("on_table", mvd & ~lift)):
    a, b = m & (ep < E // 2), m & (ep >= E // 2)
    X = dp.reshape(-1, 12)
    A["pose_change_explains_cube_step"][tag] = dict(n=int(m.sum()), **{ax: r2(X, d[..., i].reshape(-1), a.reshape(-1), b.reshape(-1)) for i, ax in enumerate("xyz")})
rest = tab & np.r_["1", np.zeros((E, 1), bool), ~mvd]                       # at rest on the table
A["at_rest_on_table_std_cm"] = dict(x=round(100 * float(cube[..., 0][tab].std()), 1), y=round(100 * float(cube[..., 1][tab].std()), 1))
out["A_how_the_cube_moves"] = A
print(json.dumps(A), flush=True)

# B and C share the loss's own sample of moments
g = FA.PoseTerm().to(DEV); g.load_state_dict(ckg["state_dict"]); g.eval()
pose = torch.from_numpy(pose_n).to(DEV)
gen = torch.Generator(device=DEV); gen.manual_seed(0)
e, t, ce, ct = FA.sample(pose, 40000, gen)
with torch.no_grad():
    gl = g(pose[e, t][:, None].expand(-1, ce.shape[1], -1), pose[ce, ct])
en, tn, cen, ctn = e.cpu().numpy(), t.cpu().numpy(), ce.cpu().numpy(), ct.cpu().numpy()
va = dict(cube_x=cube[..., 0], cube_y=cube[..., 1], cube_z=cube[..., 2], drawer=mv["drawer"], window=mv["window"], lock0=mv["locks"][..., 0].astype(float), lock1=mv["locks"][..., 1].astype(float))
thr = dict(cube_x=0.01, cube_y=0.01, cube_z=0.01, drawer=0.01, window=0.01, lock0=0.5, lock1=0.5)
Dn = np.stack([np.abs(va[k][cen, ctn] - va[k][en, tn][:, None]) > thr[k] for k in va], -1)       # [n, 17, 7]
B = {}
for tag, cols in (("true_moment_within_5", [0]), ("near_pose_6_to_20_steps", list(range(1, 13))), ("other_episodes", list(range(13, 17)))):
    x = Dn[:, cols].reshape(-1, len(va)); n1 = x.sum(-1)
    B[tag] = dict(nothing_differs_pct=round(100 * float((n1 == 0).mean()), 1),
                  differs_pct={k: round(100 * float(x[:, i].mean()), 1) for i, k in enumerate(va)},
                  the_only_one_pct={k: round(100 * float((x[:, i] & (n1 == 1)).mean()), 2) for i, k in enumerate(va)})
x = Dn[:, 1:13]; cubexyz = x[..., :3].any(-1); others = x[..., 3:].any(-1)
B["near_pose_cube_differs_in"] = dict(x_and_not_y_pct=round(100 * float((x[..., 0] & ~x[..., 1]).mean()), 2), y_and_not_x_pct=round(100 * float((x[..., 1] & ~x[..., 0]).mean()), 2),
                                     both_pct=round(100 * float((x[..., 0] & x[..., 1]).mean()), 2))
out["B_what_the_loss_needs"] = B
print(json.dumps(B), flush=True)

Xv = np.load(FA.OUT / "feat_val.npy", mmap_mode="r").reshape(-1, 1024, 64)
zero = torch.zeros(len(e), dtype=torch.long, device=DEV)
C = {}
axes = {}
for i, ax in enumerate("xyz"):
    c = cube[..., i]; lo, hi = c.min(), c.max()
    cn = (c - lo) / (hi - lo) * 2 - 1
    axes[ax] = (torch.from_numpy(cn.astype(np.float32)).to(DEV), float(np.abs(cn[:, 1:] - cn[:, :-1]).mean()))
for name in ("k6_s0h", "k6_s1h", "k6_s2h", "k8_s0h", "k12_s0h"):
    ck = torch.load(FA.ROOT / "runs/174" / f"{name}.pt", map_location=DEV, weights_only=False)
    net = FA.Factors(K=ck["K"]).to(DEV); net.load_state_dict(ck["state_dict"]); net.eval()
    with torch.no_grad():
        S = torch.from_numpy(SC.encode(net, Xv).reshape(E, T, ck["K"])).to(DEV)
    base_d = (S[e, t][:, None] - S[ce, ct]).abs().sum(-1)
    base = float(F.cross_entropy(-base_d / TAU + gl, zero))
    slow0 = float((S[:, 1:] - S[:, :-1]).abs().sum(-1).mean())
    r = dict(held_out=round(base, 4), change_cost=round(slow0, 4))
    for ax, (cn, sl) in axes.items():
        dd = (cn[e, t][:, None] - cn[ce, ct]).abs()
        rows = {}
        for w in (0.25, 0.5, 1.0, 2.0, 4.0):
            l = float(F.cross_entropy(-(base_d + w * dd) / TAU + gl, zero))
            rows[w] = dict(loss_change=round(l - base, 4), change_cost=round(w * sl, 4), objective_change=round(l - base + w * sl, 4))
        r["true_" + ax] = rows
    C[name] = r
    print(name, json.dumps(r), flush=True)
out["C_what_the_loss_would_gain"] = C
json.dump(out, open(FA.ROOT / "runs/176/cube_x.json", "w"), indent=1)
import resource
print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, peak RAM {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.2f} GB", flush=True)
