"""True H0 status of a frozen candidate: integrate the true density over grid cells."""
import itertools
import numpy as np


def cell_probs(dist, grid, cells, cache):
    need = [c for c in cells if c not in cache]
    if need:
        d, h = grid.d, grid.h
        g = {2: 4, 3: 3}.get(d, 2)
        sub = (np.array(list(itertools.product(range(g), repeat=d))) + 0.5) / g
        lo = grid.origin + np.asarray(need, float) * h
        pts = (lo[:, None, :] + sub[None] * h).reshape(-1, d)
        val = dist.pdf(pts).reshape(len(need), -1).mean(1) * h**d
        for c, v in zip(need, val):
            cache[c] = v
    return sum(cache[c] for c in cells)


def true_ratio(dist, grid, cand, cache):
    vol = grid.h ** grid.d
    if not cand.S or not cand.A[0] or not cand.A[1]:
        return np.nan
    dS = cell_probs(dist, grid, cand.S, cache) / (len(cand.S) * vol)
    r = [cell_probs(dist, grid, A, cache) / (len(A) * vol) / max(dS, 1e-300) for A in cand.A]
    return min(r)
