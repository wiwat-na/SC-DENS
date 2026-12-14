"""SC-DENS prototype (pilot, proposal v1.2).

Pipeline
  1. random D/V split (rho = fraction to V, default 0.5)
  2. Discovery on D only: kNN density f_hat, graph = mutual kNN edges + Euclidean MST
     edges (MST only guarantees a single tree so that every pair of groups has a saddle);
     edge level = min(f_hat(i), f_hat(j)); Kruskal in decreasing level = superlevel-set
     hierarchy. A candidate split node is a merge of two components that both have
     >= min_size points. The maximum spanning tree is the max-bottleneck structure:
     the path between the two child modes in it is the maximum-bottleneck path and its
     bottleneck equals the merge level L.
  3. Geometry on a grid fixed from D: S = cells within radius r of that path, with
     f_hat(cell centre) <= (1+delta) L, inside the D-support (occupied cells dilated by
     one cell). A_k = cells holding the top-`core_frac` density points of child k,
     minus S and minus cells shared by both children.
  4. Freeze; open V. U_k, W counts; exact binomial upper tail; p_j = max(p_j1, p_j2).
  5. BY (primary), BH and unadjusted kept for ablation.
  6. Final partition by the parent-child rule.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree
from scipy.special import gammaln
from scipy.stats import binom


@dataclass
class Config:
    rho: float = 0.5            # fraction of data used for V
    lam: float = 1.5            # primary lambda
    q: float = 0.05
    k_rule: float = 0.4         # k = max(10, round(n_D ** k_rule))
    min_size_frac: float = 0.03 # min child size = max(15, frac * n_D)
    core_frac: float = 0.5
    delta: float = 0.25
    delta_lo: float | None = None  # if set, S keeps only cells with f_hat >= (1-delta_lo) L (two-sided band)
    h_mult: float = 1.0         # grid side = h_mult * median kNN radius on D
    r_mult: float = 1.0         # tube radius = r_mult * h


@dataclass
class Candidate:
    idx: int
    level: float
    child_pts: tuple            # (array, array) indices into D
    modes: tuple                # (int, int) D indices of child modes
    children: tuple             # (split idx or None, split idx or None)
    parent: int | None = None
    A: tuple = ()               # (set of cells, set of cells)
    S: set = field(default_factory=set)


def unit_ball_volume(d):
    return np.exp(d / 2 * np.log(np.pi) - gammaln(d / 2 + 1))


def knn_density(tree, n, k, d, X, self_included):
    kk = k + 1 if self_included else k
    r, _ = tree.query(X, k=kk)
    rk = r[:, -1]
    return k / (n * unit_ball_volume(d) * np.maximum(rk, 1e-300) ** d), rk


class UF:
    def __init__(self, n):
        self.p = np.arange(n)
        self.members = [[i] for i in range(n)]

    def find(self, a):
        root = a
        while self.p[root] != root:
            root = self.p[root]
        while self.p[a] != root:
            self.p[a], a = root, self.p[a]
        return root


def discover(D, cfg: Config):
    n, d = D.shape
    k = max(10, int(round(n ** cfg.k_rule)))
    min_size = max(15, int(np.ceil(cfg.min_size_frac * n)))
    tree = cKDTree(D)
    f, rk = knn_density(tree, n, k, d, D, self_included=True)
    _, nb = tree.query(D, k=k + 1)
    nb = nb[:, 1:]
    # mutual kNN edges
    is_nb = {}
    for i in range(n):
        for j in nb[i]:
            is_nb[(i, int(j))] = True
    edges = set()
    for (i, j) in is_nb:
        if (j, i) in is_nb and i < j:
            edges.add((i, j))
    # Euclidean MST edges (connectivity backbone)
    sq = (D**2).sum(1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * D @ D.T, 0))
    np.fill_diagonal(dist, 0)
    mst = minimum_spanning_tree(dist).tocoo()
    for i, j in zip(mst.row, mst.col):
        edges.add((min(i, j), max(i, j)))
    del dist
    E = np.array(sorted(edges))
    lev = np.minimum(f[E[:, 0]], f[E[:, 1]])
    order = np.argsort(-lev, kind="stable")

    uf = UF(n)
    mode = np.arange(n)                  # mode point per root
    last_split = [None] * n
    adj = [[] for _ in range(n)]         # max spanning tree adjacency
    cands: list[Candidate] = []
    for e in order:
        i, j = E[e]
        a, b = uf.find(i), uf.find(j)
        if a == b:
            continue
        adj[i].append(j); adj[j].append(i)
        sa, sb = len(uf.members[a]), len(uf.members[b])
        if sa >= min_size and sb >= min_size:
            c = Candidate(idx=len(cands), level=float(lev[e]),
                          child_pts=(np.array(uf.members[a]), np.array(uf.members[b])),
                          modes=(int(mode[a]), int(mode[b])),
                          children=(last_split[a], last_split[b]))
            for ch in c.children:
                if ch is not None:
                    cands[ch].parent = c.idx
            cands.append(c)
            new_last = c.idx
        else:
            new_last = last_split[a] if sa >= sb else last_split[b]
        if sa < sb:
            a, b = b, a
        uf.p[b] = a
        uf.members[a].extend(uf.members[b]); uf.members[b] = None
        mode[a] = mode[a] if f[mode[a]] >= f[mode[b]] else mode[b]
        last_split[a] = new_last
    return dict(f=f, rk=rk, k=k, min_size=min_size, tree=tree, adj=adj, cands=cands)


def tree_path(adj, s, t):
    prev = {s: -1}
    stack = [s]
    while stack:
        u = stack.pop()
        if u == t:
            break
        for v in adj[u]:
            if v not in prev:
                prev[v] = u
                stack.append(v)
    path = [t]
    while path[-1] != s:
        path.append(prev[path[-1]])
    return path[::-1]


class Grid:
    def __init__(self, D, h):
        self.h = h
        self.origin = D.min(0) - 3 * h
        self.d = D.shape[1]

    def cell(self, X):
        return np.floor((X - self.origin) / self.h).astype(np.int64)

    def centre(self, cells):
        return self.origin + (np.asarray(cells, float) + 0.5) * self.h


def build_geometry(D, disc, cfg: Config):
    n, d = D.shape
    f, tree, k = disc["f"], disc["tree"], disc["k"]
    h = cfg.h_mult * float(np.median(disc["rk"]))
    grid = Grid(D, h)
    occ = {tuple(c) for c in grid.cell(D)}
    support = set()
    offs1 = list(itertools.product((-1, 0, 1), repeat=d))
    for c in occ:
        for o in offs1:
            support.add(tuple(ci + oi for ci, oi in zip(c, o)))
    r = cfg.r_mult * h
    R = int(np.ceil(r / h)) + 1
    offs_tube = np.array(list(itertools.product(range(-R, R + 1), repeat=d)))
    dens_cache = {}

    def f_at_cells(cells):
        need = [c for c in cells if c not in dens_cache]
        if need:
            val, _ = knn_density(tree, n, k, d, grid.centre(need), self_included=False)
            for c, v in zip(need, val):
                dens_cache[c] = v
        return np.array([dens_cache[c] for c in cells])

    Dcells = grid.cell(D)
    for c in disc["cands"]:
        path = tree_path(disc["adj"], c.modes[0], c.modes[1])
        P = D[path]
        samples = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            m = max(1, int(np.ceil(np.linalg.norm(b - a) / (h / 4))))
            t = np.linspace(0, 1, m + 1)[1:, None]
            samples.append(a + t * (b - a))
        samples = np.vstack([np.atleast_2d(s) for s in samples])
        tube = set()
        base = grid.cell(samples)
        for sp, bc in zip(samples, base):
            cand_cells = bc + offs_tube
            ctr = grid.centre(cand_cells)
            ok = np.linalg.norm(ctr - sp, axis=1) <= r
            for cc in cand_cells[ok]:
                tube.add(tuple(cc))
        tube = [t for t in tube if t in support]
        if tube:
            fv = f_at_cells(tube)
            lo = 0.0 if cfg.delta_lo is None else (1 - cfg.delta_lo) * c.level
            S = {t for t, v in zip(tube, fv) if lo <= v <= (1 + cfg.delta) * c.level}
        else:
            S = set()
        A = []
        for pts in c.child_pts:
            thr = np.quantile(f[pts], 1 - cfg.core_frac)
            core = pts[f[pts] >= thr]
            A.append({tuple(x) for x in Dcells[core]})
        shared = A[0] & A[1]
        c.A = (A[0] - shared - S, A[1] - shared - S)
        c.S = S
    return grid


def certify(V, grid, cands, cfg: Config, lam=None):
    lam = cfg.lam if lam is None else lam
    vol = grid.h ** grid.d
    cnt = {}
    for c in map(tuple, grid.cell(V)):
        cnt[c] = cnt.get(c, 0) + 1
    out = []
    for c in cands:
        W = sum(cnt.get(x, 0) for x in c.S)
        s = len(c.S) * vol
        ps, ratios = [], []
        for Ak in c.A:
            U = sum(cnt.get(x, 0) for x in Ak)
            a = len(Ak) * vol
            M = U + W
            if M == 0 or a == 0 or s == 0:
                ps.append(1.0); ratios.append(np.nan); continue
            th0 = lam * a / (lam * a + s)
            ps.append(float(binom.sf(U - 1, M, th0)))
            ratios.append((U / a) / max(W / s, 1e-12) if W > 0 else np.inf)
        out.append(dict(p=max(ps), p1=ps[0], p2=ps[1],
                        ratio_hat=np.nanmin(ratios) if not all(np.isnan(ratios)) else np.nan,
                        nA1=len(c.A[0]), nA2=len(c.A[1]), nS=len(c.S)))
    return out


def by_reject(p, q, harmonic=True):
    p = np.asarray(p, float)
    m = len(p)
    if m == 0:
        return np.zeros(0, bool)
    Hm = np.sum(1.0 / np.arange(1, m + 1)) if harmonic else 1.0
    o = np.argsort(p)
    thr = q * np.arange(1, m + 1) / (m * Hm)
    ok = np.nonzero(p[o] <= thr)[0]
    rej = np.zeros(m, bool)
    if len(ok):
        rej[o[: ok.max() + 1]] = True
    return rej


def final_partition(cands, certified):
    """Parent-child rule: descend from the root split through certified splits only."""
    if not cands:
        return []
    roots = [c.idx for c in cands if c.parent is None]
    root = max(roots, key=lambda i: sum(len(p) for p in cands[i].child_pts))
    groups = []

    def walk(i, pts_if_stop):
        c = cands[i]
        if not certified[i]:
            groups.append(pts_if_stop)
            return
        for side in (0, 1):
            ch = c.children[side]
            if ch is None:
                groups.append(c.child_pts[side])
            else:
                walk(ch, c.child_pts[side])

    walk(root, np.concatenate(cands[root].child_pts))
    return groups


def run(X, cfg: Config, rng, lams=(1.5, 2.0)):
    n = len(X)
    perm = rng.permutation(n)
    nV = int(round(cfg.rho * n))
    Vi, Di = perm[:nV], perm[nV:]
    D, V = X[Di], X[Vi]
    disc = discover(D, cfg)
    grid = build_geometry(D, disc, cfg)
    res = {lam: certify(V, grid, disc["cands"], cfg, lam) for lam in lams}
    return dict(Di=Di, Vi=Vi, D=D, V=V, disc=disc, grid=grid, res=res)
