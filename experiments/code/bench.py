"""Baseline benchmark, d = 2. Usage: python bench.py OUT.jsonl REPS [SEED0]
Same data X per (scenario, seed) for every method. SC-DENS uses the frozen v1.3 config
(proposal v1.4, sec 07) through the prototype's pilot.one; baselines see all n points."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys, time
from multiprocessing import Pool
import numpy as np

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(_ROOT, "prototype", "code"))
import pilot
import baselines as B

FROZEN = json.load(open(os.path.join(_ROOT, "prototype", "frozen_config_v1.3.json")))["config"]
OVER = {k: v for k, v in FROZEN.items() if k not in ("lam", "q")}   # lam/q are fixed in pilot.one (1.5, BY .05)
SCEN = ["T1_gauss2d", "T2_uniform2d", "T3_t3_2d", "T4_gradient2d", "T5_crescent2d", "T7_densebridge2d",
        "U1_aniso_gauss2d", "U2_gauss_bg2d", "U3_skew2d",
        "A1_2gauss2d_strong", "A2_moons2d", "A3_3gauss2d_imbal", "A5_2gauss2d_moderate",
        "H1_aniso2d", "H2_rings2d", "H3_noisebridge2d", "H4_imbal20_2d", "H5_t3mix2d"]
N = int(os.environ.get("BENCH_N", 2000))


def recovered(lab_hat, lab_true, K):
    groups = [np.nonzero(lab_hat == g)[0] for g in np.unique(lab_hat[lab_hat >= 0])]
    if K == 1:
        return len(groups) <= 1
    if len(groups) != K:
        return False
    majs, purs = [], []
    for g in groups:
        lg = lab_true[g]; lg = lg[lg >= 0]
        cnt = np.bincount(lg, minlength=K) if len(lg) else np.ones(K)
        majs.append(cnt.argmax()); purs.append(cnt.max() / cnt.sum())
    return len(set(majs)) == K and min(purs) >= 0.9


def one(job):
    name, seed = job
    sc = pilot.scenarios()[name]
    K = sc["K"]
    X, lab = sc["dist"].sample(N, np.random.default_rng(seed))     # identical to pilot.one's draw
    t = time.time()
    r = pilot.one((name, N, seed, OVER))
    out = dict(scen=name, seed=seed, K=K, kind=sc["kind"],
               scdens=dict(K=r["ngroups_1.5"], rec=r["recovered_1.5"], m=r["m"],
                           any_cert=bool(any(r["rej_BY_1.5_0.05"])), sec=round(time.time() - t, 2)))
    meths = {"modeclus": lambda: B.modeclus(X),
             "hdbscan": lambda: B.hdbscan(X),
             "gao_ward": lambda: B.gao_ward(X, Kmax=5),
             "shc_sigclust": lambda: B.shc_sigclust(X, np.random.default_rng(seed + 7))}
    for mn, f in meths.items():
        t = time.time()
        try:
            lh = f()
            out[mn] = dict(K=int(len(np.unique(lh[lh >= 0]))), rec=bool(recovered(lh, lab, K)),
                           noise=float(np.mean(lh < 0)), sec=round(time.time() - t, 2))
        except Exception as e:
            out[mn] = dict(err=repr(e))
    return out


if __name__ == "__main__":
    outp, reps = sys.argv[1], int(sys.argv[2])
    seed0 = int(sys.argv[3]) if len(sys.argv) > 3 else 3_000_000
    r0 = int(sys.argv[4]) if len(sys.argv) > 4 else 0          # first rep index (chunked, resumable runs)
    done = set()
    if os.path.exists(outp):
        for l in open(outp):
            try:
                j = json.loads(l); done.add((j["scen"], j["seed"]))
            except Exception:
                pass
    jobs = [(nm, seed0 + 100_000 * i + r) for r in range(r0, reps) for i, nm in enumerate(SCEN)]
    jobs = [j for j in jobs if j not in done]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(one, jobs, chunksize=1):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
