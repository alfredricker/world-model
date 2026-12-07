"""Card 211: a statement's world condition as a reader over the tokens remembered around a position.

Input: every map position within `radius` of p as one token (its vector if known, a flag for known, a flag for inside
the map, where it is from p), and the 18 body tokens (vector and slot). A set: tokens attend to each other; the
answer is read from a query token. Output: logits, one per effect asked (one for "pain follows sleep"; one per world
code for "a token of this code shows").
"""
import torch
import torch.nn as nn


class Reader(nn.Module):
    def __init__(s, n_out, W, SIDE, radius=6, width=128, layers=2, body=True, drop=0.0):
        super().__init__()
        s.W, s.SIDE, s.R, s.body = W, SIDE, radius, body
        ar = torch.arange(-radius, radius + 1)
        s.register_buffer("off", torch.stack(torch.meshgrid(ar, ar, indexing="ij"), -1).view(-1, 2))
        s.tok = nn.Linear(64 + 2, width)
        s.pos = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, width))
        s.btok, s.slot = nn.Linear(64, width), nn.Embedding(18, width)
        s.q = nn.Parameter(torch.zeros(1, 1, width))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=drop, batch_first=True, norm_first=True), layers)
        s.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.ReLU(), nn.Linear(2 * width, n_out))

    def around(s, z0, m0, rel):
        """The map (m, SIDE*SIDE, 64), (m, SIDE*SIDE) read around positions rel (m, 2): vectors, known, inside the map."""
        W, SIDE = s.W, s.SIDE
        x, y = rel[:, :1] + s.off[None, :, 0], rel[:, 1:] + s.off[None, :, 1]
        inside = (x.abs() <= W) & (y.abs() <= W)
        idx = (x.clamp(-W, W) + W) * SIDE + y.clamp(-W, W) + W
        return z0.gather(1, idx[..., None].expand(-1, -1, z0.shape[-1])), m0.gather(1, idx) & inside, inside

    def forward(s, vec, known, inside, zb=None):
        x = s.tok(torch.cat([vec * known[..., None], known[..., None].float(), inside[..., None].float()], -1)) + s.pos(s.off.float() / s.R)[None]
        parts = [s.q.expand(len(x), -1, -1), x]
        if s.body and zb is not None:
            parts.append(s.btok(zb) + s.slot.weight[None])
        x = torch.cat(parts, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = s.enc(x)
        return s.out(x[:, 0].float())
