"""Post-hoc addition to E2 (NOT pre-registered; reported as such): the limit of the least-favourable split null in
which the stronger side is an arbitrarily strong alternative, so p_j equals the weaker side's p-value at its own
boundary (lambda_j = min_k R_jk). Same data sets, seeds and splits as E2. Usage: python posthoc_e2_strong.py OUT.jsonl"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_v3 as X
import numpy as np
from scipy.stats import binom
from multiprocessing import Pool
from truth import cell_probs

def one(job):
    name, r = job
    sc = X.pilot.scenarios()[name]; dist = sc["dist"]
    seed = X.E12_SEED0 + 100_000 * X.E12_SCEN.index(name) + r
    rng = np.random.default_rng(seed)
    Xd, _ = dist.sample(2000, rng)
    perm = rng.permutation(2000); Vi, Di = perm[:1000], perm[1000:]
    D, V = Xd[Di], Xd[Vi]
    disc = X.discover(D, X.CFG); grid = X.build_geometry(D, disc, X.CFG); cands = disc["cands"]
    vol = grid.h ** grid.d; cache = {}; cnt = X.counts(grid, V); p = []
    for c in cands:
        if not c.S or not c.A[0] or not c.A[1]:
            continue
        dS = cell_probs(dist, grid, c.S, cache) / (len(c.S) * vol)
        W = sum(cnt.get(x, 0) for x in c.S); s = len(c.S) * vol
        R = [cell_probs(dist, grid, A, cache) / (len(A) * vol) / dS for A in c.A]
        k = int(np.argmin(R)); A = c.A[k]; lam = R[k]
        U = sum(cnt.get(x, 0) for x in A); a = len(A) * vol; M = U + W
        p.append(1.0 if M == 0 else float(binom.sf(U - 1, M, lam * a / (lam * a + s))))
    p = np.array(p)
    return dict(scen=name, seed=seed, m=len(p), **{f"BY_{q}": int(X.by_reject(p, q).sum()) if len(p) else 0 for q in (0.05, 0.10)})

if __name__ == "__main__":
    outp = sys.argv[1]
    done = {json.loads(l)["seed"] for l in open(outp)} if os.path.exists(outp) else set()
    jobs = [(s, r) for r in range(X.E12_REPS) for s in X.E12_SCEN if X.E12_SEED0 + 100_000 * X.E12_SCEN.index(s) + r not in done]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(one, jobs, chunksize=2):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
