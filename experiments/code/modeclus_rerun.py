"""Re-run MODECLUS (formula checked against SAS/STAT doc) on the exact datasets of an existing run.
Usage: python modeclus_rerun.py IN.jsonl OUT.jsonl MODE   (MODE = bench | sens)
bench: variants mc_sas (r3, no min size; new default) and mc_sas_join (r3, join clusters < 3% n)
sens : mc_r1, mc_r3, mc_r5 (no min size)"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys
from multiprocessing import Pool
import numpy as np
import pilot, bench
import baselines as B

VAR = {"bench": {"mc_sas": dict(), "mc_sas_join": dict(join_small=True)},
       "sens": {"mc_r1": dict(mults=(1.0,)), "mc_r3": dict(), "mc_r5": dict(mults=(0.25, 0.5, 1.0, 2.0, 4.0))}}


def one(job):
    name, seed, n, mode = job
    sc = pilot.scenarios()[name]
    X, lab = sc["dist"].sample(n, np.random.default_rng(seed))
    out = dict(scen=name, seed=seed, n=n)
    for v, kw in VAR[mode].items():
        lh = B.modeclus(X, **kw)
        out[v] = dict(K=int(len(np.unique(lh[lh >= 0]))), rec=bool(bench.recovered(lh, lab, sc["K"])),
                      noise=float(np.mean(lh < 0)))
    return out


if __name__ == "__main__":
    inp, outp, mode = sys.argv[1:4]
    done = {(j["scen"], j["seed"]) for j in map(json.loads, open(outp))} if os.path.exists(outp) else set()
    jobs = [(j["scen"], j["seed"], j.get("n", 2000), mode) for j in map(json.loads, open(inp))]
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(one, jobs, chunksize=4):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
