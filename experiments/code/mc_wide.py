"""MODECLUS with a wide radius grid (SAS: >= 20 radii over the useful range). Usage: python mc_wide.py N REPS SCEN[,..]|bench OUT [SEED0]"""
import json, sys
from multiprocessing import Pool
import numpy as np
import pilot, bench, baselines as B
MULTS = tuple(np.geomspace(0.25, 64, 20))     # neighbour count 0.25x .. 64x k0 (r grows as sqrt in 2D)

def one(job):
    name, seed, n = job
    sc = pilot.scenarios()[name]; X, lab = sc["dist"].sample(n, np.random.default_rng(seed))
    lh = B.modeclus(X, mults=MULTS)
    return dict(scen=name, seed=seed, n=n, K=int(len(np.unique(lh[lh >= 0]))), rec=bool(bench.recovered(lh, lab, sc["K"])))

if __name__ == "__main__":
    n, reps, names, outp = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4]
    if names == ["bench"]:
        names = bench.SCEN
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else {500: 5000000, 2000: 4000000, 10000: 6000000}[n]
    import os
    done = {(j["scen"], j["seed"]) for j in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    jobs = [(nm, seed0 + 100_000 * i + r, n) for r in range(reps) for i, nm in enumerate(names)]
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    with Pool(4) as p, open(outp, "a") as fh:
        for rec in p.imap_unordered(one, jobs):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
