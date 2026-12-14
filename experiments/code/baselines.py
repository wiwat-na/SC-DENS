"""Baselines for SC-DENS (proposal v1.4, sec 05). All use the full sample (no split).

modeclus      : reimplementation of the SAS MODECLUS saddle test (Sarle & Kuo 1993) from
                the SAS/STAT documentation. Fixed-radius uniform kernel, valley-seeking
                (hill-climbing) clusters, mode-vs-saddle z on non-overlapping neighbour
                counts, p from the range of u normals, JOIN of the least significant
                cluster until all are significant; K = max over several radii.
                Formulas checked against SAS/STAT 'The MODECLUS Procedure' (Significance
                Tests, p. 6356): n_ij^- = #(N_i^- & N_j^-), c_m = n_m^- - n_ms^-, c_s = n_s^- - n_ms^-
                (0 if B_k empty), q = 1/2 (2/3 if B_k empty),
                z = (c_m - q (c_m + c_s) - 1/2) / sqrt(q (1-q) (c_m + c_s)),
                p = P(R(u)/sqrt2 >= z) (the doc writes Pr(z > R(u)/sqrt2); read as the upper tail).
                Valley seeking follows METHOD=2 (densest neighbour with higher density).
hdbscan       : sklearn HDBSCAN, discovery only (no error control). Stability is not a p-value.
gao_ward      : selective-inference test of a difference in means between two Ward clusters
                (Gao, Bien & Witten 2024), sigma from the pooled overall variance (clusterpval
                default), truncation set found by bisection on the interval containing the
                observed statistic (approximation; exact for a connected S). Top-down: K grows
                while the newly created pair is significant at alpha.
shc_sigclust  : SigClust (Liu et al. 2008) 2-means cluster index vs Gaussian null with the
                node covariance, applied top-down on the Ward tree with the SHC FWER rule
                alpha * (n_node - 1) / (n - 1) (Kimes et al. 2017).
Each returns a label vector (-1 = unassigned/noise).
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage, to_tree
from scipy.spatial import cKDTree
from scipy.stats import chi, norm


# ---------------------------------------------------------------- MODECLUS
def _range_cdf(w, u, grid=np.linspace(-8, 8, 2001)):
    """P(range of u iid N(0,1) <= w)."""
    if u <= 1:
        return 1.0
    dx = grid[1] - grid[0]
    integ = norm.pdf(grid) * np.clip(norm.cdf(grid + w) - norm.cdf(grid), 0, 1) ** (u - 1)
    return float(min(1.0, u * integ.sum() * dx))


def modeclus_radius(X, r, alpha=0.05, min_size=None):
    n = len(X)
    tree = cKDTree(X)
    nbrs = tree.query_ball_point(X, r)
    nbrs = [np.asarray(nb, int) for nb in nbrs]
    cnt = np.array([len(nb) for nb in nbrs], float)       # n_i (includes self)
    f = cnt                                               # density proportional to n_i
    # valley seeking: each point points to its densest neighbour (ties -> lower index); roots = modes
    parent = np.array([nb[np.lexsort((nb, -f[nb]))[0]] if f[nb].max() > f[i] else i
                       for i, nb in enumerate(nbrs)])
    for _ in range(64):
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt
    lab = np.unique(parent, return_inverse=True)[1]
    u = int(np.ceil((0.2 + 0.05 * np.sqrt(n)) * np.sum(1.0 / (cnt[cnt > 1] + 1))))
    sets = [set(map(int, nb)) for nb in nbrs]

    from scipy.sparse import csr_matrix
    rows = np.repeat(np.arange(n), [len(nb) for nb in nbrs])
    M = csr_matrix((np.ones(len(rows)), (rows, np.concatenate(nbrs))), shape=(n, n))

    cache = {}

    def stats(lab):
        out = {}
        for k in np.unique(lab[lab >= 0]):
            if k in cache:
                out[k] = cache[k]; continue
            mem = np.nonzero(lab == k)[0]
            m = mem[np.argmax(f[mem])]
            other = (lab >= 0) & (lab != k)
            n_oth = (M[mem] @ other.astype(float))
            f_oth = (M[mem] @ (f * other))
            bd = n_oth > 0
            # SAS/STAT 'The MODECLUS Procedure', Significance Tests (p. 6356): counts use
            # N_i^- (neighbours excluding i itself); isolated clusters (B_k empty) are tested
            # with c_s = 0, q_k = 2/3.
            if not bd.any():
                s, q = None, 2.0 / 3.0
                cm, cs = cnt[m] - 1, 0.0
            else:
                sc = np.where(bd, 0.2 * f[mem] * cnt[mem] + f_oth, -np.inf)
                s, q = int(mem[np.argmax(sc)]), 0.5
                nms = len((sets[m] - {m}) & (sets[s] - {s}))
                cm, cs = cnt[m] - 1 - nms, cnt[s] - 1 - nms
            tot = cm + cs
            z = (cm - q * tot - 0.5) / np.sqrt(q * (1 - q) * tot) if tot > 0 else -np.inf
            p = 1.0 - _range_cdf(np.sqrt(2) * z, u) if z > 0 else 1.0
            out[k] = cache[k] = (z, p, s, len(mem))
        return out

    def invalidate(lab, ks):
        # stats of k depend on its members and on which neighbouring points are in other clusters
        touched = set(ks)
        for k in ks:
            mem = np.nonzero(lab == k)[0]
            if len(mem):
                nb = np.unique(M[mem].indices)
                touched |= set(np.unique(lab[nb]).tolist())
        for k in touched:
            cache.pop(k, None)

    # dissolve / join tiny clusters first (size < min_size), then the JOIN loop on p
    while True:
        st = stats(lab)
        ks = list(st)
        if len(ks) <= 1:
            break
        small = [k for k in ks if st[k][3] < min_size] if min_size else []
        if small:
            k = min(small, key=lambda k: st[k][3])
        else:
            bad = [k for k in ks if st[k][1] > alpha]
            if not bad:
                break
            k = min(bad, key=lambda k: st[k][0])
        s = st[k][2]
        if s is None:
            invalidate(lab, [k]); lab[lab == k] = -1
            continue
        # join to the cluster whose members among the saddle's neighbours have the largest density sum
        nb = nbrs[s]; nb = nb[(lab[nb] != k) & (lab[nb] >= 0)]
        tot = {}
        for j in nb:
            tot[lab[j]] = tot.get(lab[j], 0.0) + f[j]
        t = max(tot, key=tot.get)
        invalidate(lab, [k, t]); lab[lab == k] = t; invalidate(lab, [t])
    lab = np.where(lab >= 0, np.unique(lab, return_inverse=True)[1] - (lab.min() < 0), -1)
    return lab


def modeclus(X, alpha=0.05, k_rule=0.4, mults=(0.5, 1.0, 2.0), join_small=False):
    """join_small=False follows SAS (no minimum cluster size); True = v1 behaviour of this file
    (clusters < 3% of n joined first), kept only as a sensitivity variant."""
    n, d = X.shape
    k0 = max(10, int(round(n ** k_rule)))
    min_size = max(15, int(np.ceil(0.03 * n)))
    rk = cKDTree(X).query(X, k=k0 + 1)[0][:, -1]
    best = None
    for mlt in mults:                                       # neighbour count ~ mlt * k0
        r = float(np.median(rk)) * mlt ** (1 / d)
        lab = modeclus_radius(X, r, alpha, min_size if join_small else None)
        K = len(np.unique(lab[lab >= 0]))
        if best is None or K > best[0]:
            best = (K, lab)
    return best[1]


# ---------------------------------------------------------------- HDBSCAN
def hdbscan(X, k_rule=0.4):
    from sklearn.cluster import HDBSCAN
    n = len(X)
    return HDBSCAN(min_cluster_size=max(15, int(np.ceil(0.03 * n))),
                   min_samples=max(10, int(round(n ** k_rule)))).fit_predict(X)


# ---------------------------------------------------------------- Gao et al. selective test (Ward)
def _ward_labels(X, K):
    return fcluster(linkage(X, "ward"), K, "maxclust") - 1


def _same_partition_pair(lab, G1, G2):
    a, b = lab[G1], lab[G2]
    return (np.all(a == a[0]) and np.all(b == b[0]) and a[0] != b[0]
            and np.sum(lab == a[0]) == len(G1) and np.sum(lab == b[0]) == len(G2))


def gao_test(X, K, G1, G2, sigma, iters=14):
    d = X.shape[1]
    diff = X[G1].mean(0) - X[G2].mean(0)
    obs = float(np.linalg.norm(diff))
    dirv = diff / obs
    nu2 = 1 / len(G1) + 1 / len(G2)
    nu = np.zeros(len(X)); nu[G1] = 1 / len(G1); nu[G2] = -1 / len(G2)

    def ok(phi):
        Xp = X + np.outer(nu / nu2 * (phi - obs), dirv)
        return _same_partition_pair(_ward_labels(Xp, K), G1, G2)

    scale = sigma * np.sqrt(nu2)

    def edge(lo_in, hi_out):            # bisection between an inside point and an outside point
        for _ in range(iters):
            mid = 0.5 * (lo_in + hi_out)
            if ok(mid):
                lo_in = mid
            else:
                hi_out = mid
        return lo_in
    # upper edge
    hi = obs * 2 + 10 * scale
    b = np.inf if ok(hi) else edge(obs, hi)
    a = 0.0 if ok(0.0) else edge(obs, 0.0)
    if d == 2:                                   # Rayleigh: exact log tail, no underflow
        lsf = lambda x: -0.5 * (x / scale) ** 2
    else:
        lsf = chi(d, scale=scale).logsf
    la, lo, lb = lsf(a), lsf(obs), (lsf(b) if np.isfinite(b) else -np.inf)
    # p = (sf(obs) - sf(b)) / (sf(a) - sf(b)), computed in log space (far-tail cancellation)
    num = np.exp(lo - la) - np.exp(lb - la)
    den = 1.0 - np.exp(lb - la)
    if den <= 0:
        return 1.0
    return float(np.clip(num / den, 0, 1))


def gao_ward(X, alpha=0.05, Kmax=6, min_size=None):
    n, d = X.shape
    min_size = min_size or max(15, int(np.ceil(0.03 * n)))
    sigma = float(np.sqrt(((X - X.mean(0)) ** 2).sum() / (n * d - d)))
    Z = linkage(X, "ward")
    lab = np.zeros(n, int)
    for K in range(2, Kmax + 1):
        new = fcluster(Z, K, "maxclust") - 1
        prev = fcluster(Z, K - 1, "maxclust") - 1
        # the pair created at this cut = the two new clusters whose union is an old one
        split = None
        for c in np.unique(prev):
            sub = np.unique(new[prev == c])
            if len(sub) == 2:
                split = sub
        G1, G2 = np.nonzero(new == split[0])[0], np.nonzero(new == split[1])[0]
        if min(len(G1), len(G2)) < min_size:
            break
        if gao_test(X, K, G1, G2, sigma) > alpha:
            break
        lab = new
    return lab


# ---------------------------------------------------------------- SigClust + SHC
def _ci_2means(X, rng):
    from sklearn.cluster import KMeans
    km = KMeans(2, n_init=3, random_state=int(rng.integers(1 << 30))).fit(X)
    tot = ((X - X.mean(0)) ** 2).sum()
    return km.inertia_ / tot


def sigclust_p(X, rng, sims=100):
    ci = _ci_2means(X, rng)
    ev, V = np.linalg.eigh(np.cov(X.T))
    ev = np.maximum(ev, 1e-12)
    null = [_ci_2means(rng.standard_normal(X.shape) * np.sqrt(ev), rng) for _ in range(sims)]
    return (1 + np.sum(np.asarray(null) <= ci)) / (sims + 1)


def shc_sigclust(X, rng, alpha=0.05, min_size=None, sims=100):
    n = len(X)
    min_size = min_size or max(15, int(np.ceil(0.03 * n)))
    root = to_tree(linkage(X, "ward"))
    lab = -np.ones(n, int)
    nxt = [0]

    def walk(node):
        ids = np.asarray(node.pre_order())
        if node.is_leaf() or min(node.left.count, node.right.count) < min_size:
            lab[ids] = nxt[0]; nxt[0] += 1; return
        a = alpha * (len(ids) - 1) / (n - 1)
        if sigclust_p(X[ids], rng, sims) <= a:
            walk(node.left); walk(node.right)
        else:
            lab[ids] = nxt[0]; nxt[0] += 1
    walk(root)
    return lab
