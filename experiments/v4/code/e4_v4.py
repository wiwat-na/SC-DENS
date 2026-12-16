"""E4 re-run for the draft-0.3 review (M5): same data sets, seeds and splits as v3 E4. Adds
 (i) full-sample coverage (SC-DENS: validation points count as unassigned),
 (ii) metrics on the common discovery subset D for SC1 and MC20 (MC20 run on all n, evaluated on D),
 (iii) ARI on foreground points only and on all points (background = its own label), as pre-registered vs v3 code.
Usage: python e4_v4.py OUT.jsonl [maxjobs]"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "v3", "code"))
import exp_v3 as X
import numpy as np
from sklearn.metrics import adjusted_rand_score
from multiprocessing import Pool


def mets(labh, lab, idx):
    L, T = labh[idx], lab[idx]; fg = T >= 0
    return dict(cov=float(np.mean(L[fg] >= 0)), ari_all=float(adjusted_rand_score(T, L)),
                ari_fg=float(adjusted_rand_score(T[fg], L[fg])) if fg.sum() > 1 else float("nan"))


def one(job):
    ci, r = job
    blk, name, n, _ = X.bench_v2.CELLS[ci]
    seed = X.bench_v2.SEED0 + 100_000 * ci + r
    sc = X.scen_v2.scen()[name]
    Xd, lab = X.scen_v2.draw(sc["dist"], n, np.random.default_rng(seed))
    res = X.M.sc_all(Xd, seed, qs=(0.05,), B=1)
    nV = int(round(X.CFG.rho * n))
    perm = np.random.default_rng([seed, 0]).permutation(n); Vi, Di = perm[:nV], perm[nV:]
    out = dict(cell=ci, scen=name, n=n, seed=seed, K=sc["K"])
    for rule in ("SC1", "SCXF"):
        v = res[(rule, 0.05)]; labh = -np.ones(n, int)
        for i, g in enumerate(v["groups"]):
            labh[g] = i
        labelled = np.nonzero(labh >= 0)[0]
        dom = Vi if (len(labelled) and not np.isin(labelled, Di).all()) else Di
        if v["K"] < 2:
            labh = -np.ones(n, int); labh[dom] = 0
        out[rule] = dict(K=v["K"], own=mets(labh, lab, dom), full=mets(labh, lab, np.arange(n)), D=mets(labh, lab, Di))
    lh = X.B.modeclus(Xd, alpha=0.05, mults=X.WIDE)
    out["MC20"] = dict(K=int(len(np.unique(lh[lh >= 0]))), own=mets(lh, lab, np.arange(n)), full=mets(lh, lab, np.arange(n)), D=mets(lh, lab, Di))
    return out


if __name__ == "__main__":
    outp = sys.argv[1]; maxjobs = int(sys.argv[2]) if len(sys.argv) > 2 else 10 ** 9
    done = {json.loads(l)["seed"] for l in open(outp)} if os.path.exists(outp) else set()
    jobs = [(ci, r) for ci, R in X.E4_CELLS for r in range(R) if X.bench_v2.SEED0 + 100_000 * ci + r not in done][:maxjobs]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(one, jobs, chunksize=1):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
    print("done", len(jobs))
