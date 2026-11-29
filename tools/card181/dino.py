"""Card 181, baseline arm: frozen DINOv2 ViT-S/14 features per tile, read by the same linear read-out as the encoder.
The 63 x 63 play area is enlarged 8 times (504 x 504, so a tile is 4 x 4 patches) and a tile's patches are averaged.

  bash tools/card181/run.sh 400 python tools/card181/dino.py   -> runs/181/percept_dino.json
"""
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import common as K
import percept as P

t0 = time.time()
dev = "cuda"
rng = np.random.default_rng(0)
hub = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'
enc = torch.hub.load(str(hub), 'dinov2_vits14', source='local', pretrained=False)
enc.load_state_dict(torch.load(Path.home() / '.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth', map_location='cpu'))
enc = enc.to(dev).eval().half()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def pick(D, mask, n):
    i = np.flatnonzero(mask)
    i = np.sort(rng.choice(i, min(n, len(i)), replace=False))
    return {k: v[i] for k, v in D.items()}


def feats(D):
    out = []
    with torch.no_grad():
        for i in range(0, len(D["obs"]), 64):
            x = torch.tensor(D["obs"][i:i + 64, :63, :63], device=dev).permute(0, 3, 1, 2).float() / 255
            x = F.interpolate(x, scale_factor=8, mode="nearest")
            tok = enc.forward_features(((x - MEAN) / STD).half())["x_norm_patchtokens"]      # (B, 36 * 36, 384)
            g = tok.float().view(-1, 9, 4, 9, 4, 384).mean((2, 4))[:, :7]                    # (B, 7, 9, 384)
            out.append(g[:, torch.tensor(P.M62, device=dev)])
    return torch.cat(out)


Dtr, Dte = K.load("train"), K.load("test")
A = pick(Dtr, (Dtr["light"] >= 0.8) & ~Dtr["sleep"], 4000)
B = pick(Dte, ((Dte["light"] >= 0.8) | (Dte["light"] < 0.3)) & ~Dte["sleep"], 5000)
res = dict(arm="dino", frames=dict(fit=len(A["obs"]), test=len(B["obs"])))
P.world_scores(feats(A), A, feats(B), B, res)
res["seconds"] = time.time() - t0
res["peak_ram_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
for k in ("day|key_static", "night_readable|key_static", "night_readable|key_static|probe_fitted_on_day_and_night", "day|mobs", "night_readable|mobs"):
    print(k, round(res[k]["balanced"], 3), {a: round(b, 3) for a, b in res[k]["per_class"].items()})
print(f"{res['seconds']:.0f} s, peak RAM {res['peak_ram_gb']:.2f} GB, peak GPU {res['peak_gpu_gb']:.2f} GB")
json.dump(res, open(K.RUNS / "percept_dino.json", "w"), indent=1)
