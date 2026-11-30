"""Card 196: event boundaries from the view as a whole, with no "asleep" flag.

The adapter adds one token for the frame as a whole: the mean and the spread of each colour channel over the view, and
the mean spread across channels (card 195's pixel statistics). Card 181's encoder was trained to ignore light and tint,
so its tile tokens barely change when the view goes grey (data check 1). A boundary is a step whose change of that
token is beyond its usual change: the cut between the two clusters of step changes (`two_means`, no labels; Zacks et
al. 2007, a boundary where a tracked feature changes beyond its usual error).

A try ends at the next step, unless that step is a boundary: then the action set off a stretch that is not the agent's
ordinary state, and the try ends at the next boundary (control is back).
"""
import numpy as np


def frame_token(obs):
    """(n, 64, 64, 3) frames -> (n, 7): mean and spread of R, G, B over the view, and the mean spread across channels."""
    px = obs[:, :49, :63].astype(np.float32).reshape(len(obs), -1, 3) / 255      # the 7 x 9 world view, not the inventory
    return np.concatenate([px.mean(1), px.std(1), px.std(-1).mean(1, keepdims=True)], 1)


def step_change(G, ep, pos):
    """||G_t - G_{t-1}|| within an episode, where the agent's own pose did not change (a change its own motion does not
    explain); 0 at an episode's first step and where the pose changed."""
    d = np.r_[0.0, np.linalg.norm(np.diff(G, axis=0), axis=1)]
    d[np.r_[True, ep[1:] != ep[:-1]]] = 0.0
    d[np.r_[False, (pos[1:] != pos[:-1]).any(1)]] = 0.0
    return d


def cut_of(d, ep):
    import mem as M
    x = np.log(d[d > 0] + 1e-4)                        # changes span orders of magnitude: split in log space
    return float(np.exp(M.two_means(x)) - 1e-4)


def ends(B, ep, pos):
    """Where each try ends. A try at t ends at t + 1, unless step t + 1 is a boundary: then the action set off a stretch
    in which the agent may have no control, and the try ends at the first later step that is a boundary or at which the
    agent's own pose has moved (its motion follows its actions again). A step inside such a stretch starts no try.
    -> end (n where the episode ends first), opened (the try opened a stretch), inside (the step lies inside one)."""
    n = len(ep)
    e, opened, inside = np.arange(n) + 1, np.zeros(n, bool), np.zeros(n, bool)
    moved = np.r_[False, (pos[1:] != pos[:-1]).any(1)]
    t = 0
    while t < n - 1:
        if B[t + 1] and ep[t + 1] == ep[t]:
            u = t + 2
            while u < n and ep[u] == ep[t] and not (B[u] or moved[u]):
                u += 1
            opened[t], e[t] = True, (u if (u < n and ep[u] == ep[t]) else n)
            inside[t + 1:min(u, n)] = True
            t = u
            continue
        t += 1
    return e, opened, inside
