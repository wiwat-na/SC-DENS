"""Calibration rerun v4 (see ../PREREG_v4.md). Corrects two deviations found by the draft-0.3 review:
 M1: E2 dropped candidates with an empty core/band before BY; here every candidate stays in the family (p=1).
 M2: E1 skipped sub-tests with M_k=0 (a V event) and the analysis picked one p among the remaining ones;
     here the sub-test is chosen from D alone (first testable candidate, side by a D-seeded coin), p=1 if M_k=0.
 Also records true regional ratios from midpoint integration with g=4 (frozen truth.py), g=16 and g=32
 sub-points per axis, as a numerical-error check of the boundary.
Same data sets, seeds and splits as v3 E12 (seeds 9,000,000+). Usage: python calib_v4.py OUT.jsonl [maxjobs]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, itertools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v3", "code"))
import exp_v3 as X
import numpy as np
from multiprocessing import Pool

GS = (4, 16, 32)


def cell_mass(dist, grid, cells, g, cache):
    need = [c for c in cells if c not in cache]
    if need:
        d, h = grid.d, grid.h
        sub = (np.array(list(itertools.product(range(g), repeat=d))) + 0.5) / g
        for i in range(0, len(need), 200):
            ch = need[i:i + 200]
            lo = grid.origin + np.asarray(ch, float) * h
            pts = (lo[:, None, :] + sub[None] * h).reshape(-1, d)
            val = dist.pdf(pts).reshape(len(ch), -1).mean(1) * h ** d
            for c, v in zip(ch, val):
                cache[c] = float(v)
    return sum(cache[c] for c in cells)


def one(job):
    name, r = job
    dist = X.pilot.scenarios()[name]["dist"]
    seed = X.E12_SEED0 + 100_000 * X.E12_SCEN.index(name) + r
    rng = np.random.default_rng(seed)
    Xd, _ = dist.sample(2000, rng)
    perm = rng.permutation(2000); Vi, Di = perm[:1000], perm[1000:]
    D, V = Xd[Di], Xd[Vi]
    disc = X.discover(D, X.CFG); grid = X.build_geometry(D, disc, X.CFG); cands = disc["cands"]
    vol = grid.h ** grid.d
    # ---- everything below up to 'cnt' uses D (and the known density) only
    caches = {g: {} for g in GS}
    C = []
    for j, c in enumerate(cands):
        valid = bool(c.S and c.A[0] and c.A[1])
        rec = dict(j=j, valid=valid)
        if valid:
            rec["s"] = len(c.S) * vol; rec["a"] = [len(A) * vol for A in c.A]
            for g in GS:
                dS = cell_mass(dist, grid, c.S, g, caches[g]) / rec["s"]
                rec[f"R{g}"] = [cell_mass(dist, grid, A, g, caches[g]) / (len(A) * vol) / dS for A in c.A]
        C.append(rec)
    first = next((x["j"] for x in C if x["valid"]), None)
    side = int(np.random.default_rng([seed, 1]).integers(2))
    # ---- now open V
    cnt = X.counts(grid, V)
    for x, c in zip(C, cands):
        if x["valid"]:
            x["W"] = sum(cnt.get(y, 0) for y in c.S)
            x["U"] = [sum(cnt.get(y, 0) for y in A) for A in c.A]
    return dict(scen=name, seed=seed, m=len(cands), m_valid=sum(x["valid"] for x in C), e1_j=first, e1_side=side,
                n_cells=len(caches[4]), cands=C)


if __name__ == "__main__":
    outp = sys.argv[1]
    maxjobs = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    done = {json.loads(l)["seed"] for l in open(outp)} if os.path.exists(outp) else set()
    jobs = [(s, r) for r in range(X.E12_REPS) for s in X.E12_SCEN
            if X.E12_SEED0 + 100_000 * X.E12_SCEN.index(s) + r not in done][:maxjobs]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(one, jobs, chunksize=2):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
    print("done", len(jobs))
