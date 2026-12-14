"""Build the PROC MODECLUS check kit: scaled datasets (CSV) + our implementation's reference results.

Each dataset is rescaled by s = median distance to the k0-th nearest neighbour (k0 = max(10, round(n^0.4))),
so the 20 radii of our MC20 setting become fixed numbers r_i = mult_i^(1/d) and can be written once in
the .sas script (MODECLUS with a uniform kernel is scale-equivariant). Seeds are those of benchmark v2.
Usage: python make_kit.py OUTDIR"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree
_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path[:0] = [os.path.join(_ROOT, "experiments", "v2", "code"), os.path.join(_ROOT, "experiments", "code"),
                os.path.join(_ROOT, "prototype", "code")]
import scen_v2, bench_v2
import baselines as B

MULTS = np.geomspace(0.25, 64, 20)
# kit cell id, v2 cell index, scenario, n, reps, alphas
KIT = [("U1D_n50", 0, "N1_uniform1d", 50, 100, (0.05, 0.10)),
       ("U1D_n200", 2, "N1_uniform1d", 200, 100, (0.05, 0.10)),
       ("U1D_n1000", 4, "N1_uniform1d", 1000, 100, (0.05, 0.10)),
       ("A1_n500", 18, "A1_2gauss2d_strong", 500, 100, (0.05,)),
       ("H4_n2000", 22, "H4_imbal20_2d", 2000, 50, (0.05,)),
       ("T7_n2000", 28, "T7_densebridge2d", 2000, 50, (0.05,))]


def scaled(name, n, seed):
    sc = scen_v2.scen()[name]
    X, lab = scen_v2.draw(sc["dist"], n, np.random.default_rng(seed))
    k0 = max(10, int(round(n ** 0.4)))
    s = float(np.median(cKDTree(X).query(X, k=k0 + 1)[0][:, -1]))
    return X / s, lab, s


def ref(job):
    kit, ci, name, n, rep, alphas = job
    seed = bench_v2.SEED0 + 100_000 * ci + rep
    X, lab, s = scaled(name, n, seed)
    d = X.shape[1]
    rows = []
    for a in alphas:
        for i, m in enumerate(MULTS):
            r = float(m ** (1 / d))
            lh = B.modeclus_radius(X, r, a, None)
            rows.append(dict(cell=kit, rep=rep, seed=seed, alpha=a, r_index=i + 1, R=r,
                             K=int(len(np.unique(lh[lh >= 0]))), unassigned=int(np.sum(lh < 0))))
    return X, lab, s, rows


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(f"{out}/data", exist_ok=True); os.makedirs(f"{out}/reference", exist_ok=True)
    radii = {}
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    with Pool(4) as pool:
        for kit, ci, name, n, reps, alphas in KIT:
            if only and kit not in only:
                continue
            res = pool.map(ref, [(kit, ci, name, n, r, alphas) for r in range(reps)])
            d = res[0][0].shape[1]
            radii[kit] = [float(m ** (1 / d)) for m in MULTS]
            with open(f"{out}/data/{kit}.csv", "w") as fh:
                fh.write("rep,seed,obs," + ",".join(f"x{j + 1}" for j in range(d)) + ",true_label\n")
                for r, (X, lab, s, _) in enumerate(res):
                    seed = bench_v2.SEED0 + 100_000 * ci + r
                    for i, (x, l) in enumerate(zip(X, lab)):
                        fh.write(f"{r},{seed},{i + 1}," + ",".join(repr(float(v)) for v in x) + f",{int(l)}\n")
            with open(f"{out}/reference/ours_{kit}.csv", "w") as fh:
                fh.write("cell,rep,seed,alpha,r_index,R,K,unassigned\n")
                for _, _, _, rows in res:
                    for w in rows:
                        fh.write(",".join(str(w[k]) for k in ["cell", "rep", "seed", "alpha", "r_index", "R", "K", "unassigned"]) + "\n")
            print(kit, "done", flush=True)
    for kit, ci, name, n, reps, alphas in KIT:
        radii[kit] = [float(m ** (1 / (1 if kit.startswith("U1D") else 2))) for m in MULTS]
    json.dump(dict(mults=list(MULTS), radii=radii, cells=[k[:5] + (list(k[5]),) for k in KIT]),
              open(f"{out}/reference/radii.json", "w"), indent=1)
