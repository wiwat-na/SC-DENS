"""Sensitivity: SC-DENS vs MODECLUS across n and MODECLUS radius sets.
Usage: python sens_mc.py OUT.jsonl N REPS SEED0 SCEN[,SCEN..]
MODECLUS variants: r3 = radii for 0.5/1/2 x k0 neighbours (bench default, SAS: max over radii);
r1 = single radius (k0); r5 = 0.25..4 x k0 (more radii -> more selection)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys
from multiprocessing import Pool
import numpy as np
os.environ["BENCH_N"] = sys.argv[2]
import bench, pilot
import baselines as B

VAR = {"mc_r1": (1.0,), "mc_r3": (0.5, 1.0, 2.0), "mc_r5": (0.25, 0.5, 1.0, 2.0, 4.0)}


def one(job):
    name, seed, n = job
    sc = pilot.scenarios()[name]
    X, lab = sc["dist"].sample(n, np.random.default_rng(seed))
    r = pilot.one((name, n, seed, bench.OVER))
    out = dict(scen=name, seed=seed, n=n, K=sc["K"], kind=sc["kind"],
               scdens=dict(K=r["ngroups_1.5"], rec=r["recovered_1.5"]))
    for v, mults in VAR.items():
        lh = B.modeclus(X, mults=mults)
        out[v] = dict(K=int(len(np.unique(lh[lh >= 0]))), rec=bool(bench.recovered(lh, lab, sc["K"])))
    return out


if __name__ == "__main__":
    outp, n, reps, seed0, names = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")
    done = set()
    if os.path.exists(outp):
        done = {(j["scen"], j["seed"]) for j in map(json.loads, open(outp))}
    jobs = [(nm, seed0 + 100_000 * i + r, n) for r in range(reps) for i, nm in enumerate(names)]
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(one, jobs, chunksize=1):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
