"""Experiments v3 (see ../PREREG_v3.md, frozen before running). Usage:
   python exp_v3.py E3 OUT.jsonl      matched-estimand decomposition on benchmark-v2 data sets
   python exp_v3.py E12 OUT.jsonl     boundary-null calibration with replication ids + least-favourable split null
   python exp_v3.py E4 OUT.jsonl      coverage / recall / ARI for SC1, SCXF and MC20
Resumable (skips (exp, scen, seed) already in OUT)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2", "code"), os.path.join(ROOT, "experiments", "code"),
                os.path.join(ROOT, "prototype", "code")]
from multiprocessing import Pool
import numpy as np
from scipy.stats import binom, norm
from sklearn.metrics import adjusted_rand_score
import scen_v2, bench_v2, multisplit as M
import baselines as B
from bench import recovered
from sc_dens import discover, build_geometry, by_reject, final_partition
from truth import cell_probs
import pilot

CFG = M.CFG
WIDE = tuple(np.geomspace(0.25, 64, 20))
# E3 / E4 cells: (v2 cell index, reps)
E3_CELLS = [(17, 200), (18, 200), (19, 200), (20, 200), (21, 200), (22, 200), (28, 200)]
E4_CELLS = [(17, 100), (18, 100), (19, 100), (20, 100), (21, 100), (22, 100)]
E12_SCEN = ["H1_aniso2d", "H3_noisebridge2d", "U2_gauss_bg2d", "U3_skew2d", "A1_2gauss2d_strong",
            "A3_3gauss2d_imbal", "H2_rings2d"]
E12_REPS, E12_SEED0 = 500, 9_000_000


# ------------------------------------------------------------------ helpers
def counts(grid, V):
    cnt = {}
    for c in map(tuple, grid.cell(V)):
        cnt[c] = cnt.get(c, 0) + 1
    return cnt


def pvals(cands, grid, cnt, lam, approx=False):
    """IUT p-values with exact binomial tails (approx=False) or the one-sided normal approximation."""
    vol = grid.h ** grid.d
    out = []
    for c in cands:
        W = sum(cnt.get(x, 0) for x in c.S); s = len(c.S) * vol
        ps = []
        for Ak in c.A:
            U = sum(cnt.get(x, 0) for x in Ak); a = len(Ak) * vol; Mk = U + W
            if Mk == 0 or a == 0 or s == 0:
                ps.append(1.0); continue
            th0 = lam * a / (lam * a + s)
            if approx:
                z = (U - Mk * th0) / np.sqrt(Mk * th0 * (1 - th0))
                ps.append(float(norm.sf(z)))
            else:
                ps.append(float(binom.sf(U - 1, Mk, th0)))
        out.append(max(ps))
    return np.array(out)


def struct_flags(cands, labD, K):
    """pilot.py definition of a structural (true) split."""
    st = []
    for c in cands:
        sets, cover = [], []
        for pts in c.child_pts:
            lp = labD[pts]; lp = lp[lp >= 0]
            sh = np.bincount(lp, minlength=max(K, 1)) / max(len(lp), 1)
            L = set(np.nonzero(sh >= 0.1)[0].tolist()); sets.append(L); cover.append(sh[list(L)].sum())
        st.append(bool(K > 1 and not (sets[0] & sets[1]) and min(cover) >= 0.9))
    return st


def lab_from(groups, idx_map, n):
    lab = -np.ones(n, int)
    for i, g in enumerate(groups):
        lab[idx_map[g]] = i
    return lab


# ------------------------------------------------------------------ E3: matched-estimand decomposition
VARIANTS = {  # name: (approx, lam, multiplicity, validation = 'half' | 'full')
    "V0_exact_l15_BY_half": (False, 1.5, "BY", "half"),
    "V1_normal_l15_BY_half": (True, 1.5, "BY", "half"),
    "V2_exact_l10_BY_half": (False, 1.0, "BY", "half"),
    "V3_exact_l15_unadj_half": (False, 1.5, "unadj", "half"),
    "V4_exact_l15_BY_full": (False, 1.5, "BY", "full"),
    "V5_normal_l10_unadj_full": (True, 1.0, "unadj", "full"),
}


def e3(job):
    ci, r = job
    blk, name, n, _ = bench_v2.CELLS[ci]
    seed = bench_v2.SEED0 + 100_000 * ci + r
    sc = scen_v2.scen()[name]
    X, lab = scen_v2.draw(sc["dist"], n, np.random.default_rng(seed))
    K = sc["K"]
    nV = int(round(CFG.rho * n))
    perm = np.random.default_rng([seed, 0]).permutation(n)       # split 0 of benchmark v2 (= SC1)
    Vi, Di = perm[:nV], perm[nV:]
    D, V = X[Di], X[Vi]
    disc = discover(D, CFG); grid = build_geometry(D, disc, CFG); cands = disc["cands"]
    Xf, _ = scen_v2.draw(sc["dist"], n, np.random.default_rng([seed, 999]))   # independent full-size validation sample
    cnt_half, cnt_full = counts(grid, V), counts(grid, Xf)
    st = struct_flags(cands, lab[Di], K)
    rec = dict(exp="E3", cell=ci, scen=name, n=n, seed=seed, K=K, m=len(cands), struct=st)
    for vn, (approx, lam, mult, val) in VARIANTS.items():
        p = pvals(cands, grid, cnt_half if val == "half" else cnt_full, lam, approx) if cands else np.zeros(0)
        rej = (by_reject(p, CFG.q) if mult == "BY" else p <= CFG.q) if len(p) else np.zeros(0, bool)
        groups = final_partition(cands, rej) if cands else []
        labh = lab_from(groups, Di, n)
        ok = bool(recovered(labh, lab, K)) if K > 1 else len(groups) <= 1
        rec[vn] = dict(p=[float(x) for x in p], rej=[bool(x) for x in rej], G=len(groups), rec=ok,
                       Kge2=len(groups) >= 2)
    return rec


# ------------------------------------------------------------------ E1 + E2: boundary calibration and least-favourable split null
def e12(job):
    name, r = job
    sc = pilot.scenarios()[name]; dist = sc["dist"]
    seed = E12_SEED0 + 100_000 * E12_SCEN.index(name) + r
    rng = np.random.default_rng(seed)
    X, _ = dist.sample(2000, rng)
    perm = rng.permutation(2000); nV = 1000
    Vi, Di = perm[:nV], perm[nV:]
    D, V = X[Di], X[Vi]
    disc = discover(D, CFG); grid = build_geometry(D, disc, CFG); cands = disc["cands"]
    vol = grid.h ** grid.d; cache = {}; cnt = counts(grid, V)
    sub, lf = [], []
    for c in cands:
        if not c.S or not c.A[0] or not c.A[1]:
            continue
        dS = cell_probs(dist, grid, c.S, cache) / (len(c.S) * vol)
        W = sum(cnt.get(x, 0) for x in c.S); s = len(c.S) * vol
        Rk, pk = [], []
        for A in c.A:
            Rk.append(cell_probs(dist, grid, A, cache) / (len(A) * vol) / dS)
            U = sum(cnt.get(x, 0) for x in A); a = len(A) * vol
            pk.append((U, a))
        # E1: each sub-null at its own boundary
        for (U, a), lamk in zip(pk, Rk):
            Mk = U + W
            if Mk == 0:
                continue
            th0 = lamk * a / (lamk * a + s)
            sub.append(float(binom.sf(U - 1, Mk, th0)))
        # E2: split null at lambda_j = min_k R_jk (weaker side on the boundary, other side >= boundary)
        lam = min(Rk); pp = []
        for (U, a) in pk:
            Mk = U + W
            pp.append(1.0 if Mk == 0 else float(binom.sf(U - 1, Mk, lam * a / (lam * a + s))))
        lf.append(dict(p=max(pp), ratio_other=float(max(Rk) / min(Rk))))
    p = np.array([x["p"] for x in lf])
    out = dict(exp="E12", scen=name, seed=seed, m=len(cands), sub_p=sub, lf=lf)
    for q in (0.05, 0.10):
        out[f"lf_BY_{q}"] = int(by_reject(p, q).sum()) if len(p) else 0
    return out


# ------------------------------------------------------------------ E4: coverage, per-component recall, ARI
def metrics(labh, lab, K, denom_idx):
    """labh: -1 = unassigned. denom_idx: points the method labels (all n for MC20, D for SC-DENS).
    Background points (lab = -1) are excluded from coverage and recall; ARI uses noise as its own label."""
    L, T = labh[denom_idx], lab[denom_idx]
    fg = T >= 0
    cov = float(np.mean(L[fg] >= 0))
    rec_c = []
    for k in range(K):
        idx = T == k
        if not idx.any():
            continue
        g = L[idx]; g = g[g >= 0]
        if len(g) == 0:
            rec_c.append(0.0); continue
        top = np.bincount(g).argmax()
        rec_c.append(float(np.mean(L[idx] == top)))
    ari = float(adjusted_rand_score(T, L))
    return dict(coverage=cov, min_recall=min(rec_c) if rec_c else 0.0, ari=ari)


def e4(job):
    ci, r = job
    blk, name, n, _ = bench_v2.CELLS[ci]
    seed = bench_v2.SEED0 + 100_000 * ci + r
    sc = scen_v2.scen()[name]
    X, lab = scen_v2.draw(sc["dist"], n, np.random.default_rng(seed))
    K = sc["K"]
    out = dict(exp="E4", cell=ci, scen=name, n=n, seed=seed, K=K)
    res = M.sc_all(X, seed, qs=(0.05,), B=1)      # B=1: SC1 and SCXF only (SCMS not needed)
    nV = int(round(CFG.rho * n))
    perm = np.random.default_rng([seed, 0]).permutation(n)
    Vi, Di = perm[:nV], perm[nV:]
    for rule in ("SC1", "SCXF"):
        v = res[(rule, 0.05)]
        labh = -np.ones(n, int)
        for i, g in enumerate(v["groups"]):
            labh[g] = i
        labelled = np.nonzero(labh >= 0)[0]
        # SC-DENS labels only the discovery half of the run that produced the partition
        dom = Vi if (len(labelled) and not np.isin(labelled, Di).all()) else Di
        if v["K"] < 2:                     # no certified split: the labelled sample is one group
            labh = -np.ones(n, int); labh[dom] = 0
        mtr = metrics(labh, lab, K, dom)
        out[rule] = dict(K=v["K"], rec=bool(recovered(labh, lab, K)), **mtr,
                         rec_cov50=bool(recovered(labh, lab, K)) and mtr["coverage"] >= 0.5)
    lh = B.modeclus(X, alpha=0.05, mults=WIDE)
    mtr = metrics(lh, lab, K, np.arange(n))
    out["MC20"] = dict(K=int(len(np.unique(lh[lh >= 0]))), rec=bool(recovered(lh, lab, K)), **mtr,
                       rec_cov50=bool(recovered(lh, lab, K)) and mtr["coverage"] >= 0.5)
    return out


if __name__ == "__main__":
    which, outp = sys.argv[1], sys.argv[2]
    maxjobs = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
    if which == "E3":
        f, jobs, key = e3, [(ci, r) for ci, R in E3_CELLS for r in range(R)], lambda j: (bench_v2.SEED0 + 100_000 * j[0] + j[1])
    elif which == "E4":
        f, jobs, key = e4, [(ci, r) for ci, R in E4_CELLS for r in range(R)], lambda j: (bench_v2.SEED0 + 100_000 * j[0] + j[1])
    else:
        f, jobs, key = e12, [(s, r) for r in range(E12_REPS) for s in E12_SCEN], lambda j: E12_SEED0 + 100_000 * E12_SCEN.index(j[0]) + j[1]
    done = set()
    if os.path.exists(outp):
        for l in open(outp):
            try:
                done.add(json.loads(l)["seed"])
            except Exception:
                pass
    jobs = [j for j in jobs if key(j) not in done][:maxjobs]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(f, jobs, chunksize=2):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
    print("done", len(jobs))
