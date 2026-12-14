"""SC-DENS single split, cross-fit and multi-split (proposal v1.7 config frozen; aggregation rules fixed in PREREG_v2.md).

For a split b with candidate p-values (frozen-config SC-DENS, lambda = 1.5) define for k >= 2
    p_b(k) = min{ q' : BY at level q' + parent-child rule gives >= k groups }   (1 if never).
p_b(2) is a valid p-value for H0(2) "no true split" (all candidate nulls true => FDR = FWER).
Rules
    SC1 : split b = 0 only, K_hat = groups at BY q.
    SCXF: split 0 and its swap (D <-> V): P(k) = min(1, 2 min(p_0(k), p_0swap(k)))        (Bonferroni)
    SCMS: B = 20 splits: P(k) = min(1, 2 median_b p_b(k))   (Meinshausen, Meier & Buehlmann 2009, gamma = .5)
    K_hat = max{k : P(k') <= q for all 2 <= k' <= k} (1 if P(2) > q).
Exact guarantee holds for the claim K_hat >= 2 (k = 2); for k > 2 the rule is a heuristic, checked empirically.
"""
import json
import numpy as np
from sc_dens import Config, discover, build_geometry, certify, by_reject, final_partition

FROZEN = json.load(open(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "..", "prototype", "frozen_config_v1.3.json")))["config"]
CFG = Config(**FROZEN)
B_MS = 20


def run_split(X, Di, Vi):
    D, V = X[Di], X[Vi]
    disc = discover(D, CFG)
    grid = build_geometry(D, disc, CFG)
    res = certify(V, grid, disc["cands"], CFG, CFG.lam)
    return disc["cands"], np.array([r["p"] for r in res])


def pk_curve(cands, p, kmax=12):
    """p_b(k) for k = 2..kmax, and the partition giving the first k reached."""
    m = len(p)
    out = {k: 1.0 for k in range(2, kmax + 1)}
    if m == 0:
        return out
    Hm = np.sum(1.0 / np.arange(1, m + 1))
    levels = np.unique(np.sort(p) * m * Hm / np.arange(1, m + 1))
    for lv in levels:
        g = len(final_partition(cands, by_reject(p, min(lv * (1 + 1e-12), 1e300))))
        for k in range(2, min(g, kmax) + 1):
            out[k] = min(out[k], float(lv))
    return {k: min(1.0, v) for k, v in out.items()}


def khat(P, q):
    k = 1
    while (k + 1) in P and P[k + 1] <= q:
        k += 1
    return k


def groups_at(cands, p, level):
    return final_partition(cands, by_reject(p, level * (1 + 1e-12))) if len(p) else []


def sc_all(X, seed, qs=(0.05, 0.10), B=B_MS):
    """Returns per rule and q: K_hat and (D indices of) groups for recovery."""
    n = len(X)
    nV = int(round(CFG.rho * n))
    splits = []
    for b in range(B):
        perm = np.random.default_rng([seed, b]).permutation(n)
        Vi, Di = perm[:nV], perm[nV:]
        cands, p = run_split(X, Di, Vi)
        splits.append((Di, cands, p, pk_curve(cands, p)))
    # swap of split 0 (V becomes discovery set); equal sizes because rho = .5
    perm = np.random.default_rng([seed, 0]).permutation(n)
    Vi, Di = perm[:nV], perm[nV:]
    c_sw, p_sw = run_split(X, Vi, Di)
    sw = (Vi, c_sw, p_sw, pk_curve(c_sw, p_sw))
    out = {}
    for q in qs:
        # SC1
        Di0, c0, p0, P0 = splits[0]
        g = groups_at(c0, p0, q) if len(p0) else []
        out[("SC1", q)] = dict(K=max(len(g), 1) if len(p0) else 1, groups=[Di0[x] for x in g])
        out[("SC1", q)]["K"] = khat(P0, q)
        # SCXF
        P = {k: min(1.0, 2 * min(P0[k], sw[3][k])) for k in P0}
        K = khat(P, q)
        out[("SCXF", q)] = dict(K=K, groups=_pick([splits[0], sw], K))
        # SCMS
        P = {k: min(1.0, 2 * float(np.median([s[3][k] for s in splits]))) for k in P0}
        K = khat(P, q)
        out[("SCMS", q)] = dict(K=K, groups=_pick(splits, K))
    return out


def _pick(spl, K):
    """display partition: split with the smallest p_b(K), cut at that level (D indices -> X indices)."""
    if K < 2:
        return []
    b = min(range(len(spl)), key=lambda i: spl[i][3][K])
    Di, c, p, P = spl[b]
    return [Di[x] for x in groups_at(c, p, P[K])]
