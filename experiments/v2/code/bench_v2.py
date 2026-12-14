"""Pre-registered benchmark v2 runner (see ../PREREG_v2.md). Usage: python bench_v2.py OUT.jsonl CELLS
CELLS = comma list of cell ids from CELLS below, or 'all'. Resumable."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys
from multiprocessing import Pool
import numpy as np
import scen_v2, multisplit as M
import baselines as B
from bench import recovered

WIDE = tuple(np.geomspace(0.25, 64, 20))
# (cell id, scenario, n, reps) -- frozen in PREREG_v2.md
CELLS = []
for n in (50, 100, 200, 500, 1000): CELLS.append(("N1", "N1_uniform1d", n, 400))
for n in (100, 200, 500): CELLS.append(("N2", "N2_uniform2d", n, 400))
for n in (100, 200, 500): CELLS.append(("N3", "N3_gauss2d", n, 400))
for n in (200, 500): CELLS.append(("N4", "N4_cauchy2d", n, 400))
for n in (200, 500): CELLS.append(("N5", "N5_flattop2d", n, 400))
CELLS += [("M1", "M1_grid9_equal", 2700, 200), ("M2", "M2_grid9_unequal", 2700, 200)]
for n in (200, 500, 2000): CELLS.append(("P", "A1_2gauss2d_strong", n, 200))
CELLS += [("P", "A5_2gauss2d_moderate", 2000, 200), ("P", "H2_rings2d", 2000, 200), ("P", "H4_imbal20_2d", 2000, 200)]
for s in ["T1_gauss2d", "T2_uniform2d", "T3_t3_2d", "T4_gradient2d", "T5_crescent2d", "T7_densebridge2d",
          "U1_aniso_gauss2d", "U2_gauss_bg2d", "U3_skew2d"]:
    CELLS.append(("T", s, 2000, 200))
SEED0 = 7_000_000


def labels_from(groups, n):
    lab = -np.ones(n, int)
    for i, g in enumerate(groups):
        lab[g] = i
    return lab


def one(job):
    ci, (blk, name, n, reps), r = job
    seed = SEED0 + 100_000 * ci + r
    sc = scen_v2.scen()[name]
    X, lab = scen_v2.draw(sc["dist"], n, np.random.default_rng(seed))
    K = sc["K"]
    qs = (0.05, 0.10) if blk.startswith("N") else (0.05,)
    rec = dict(cell=ci, block=blk, scen=name, n=n, seed=seed, K=K)
    for (rule, q), v in M.sc_all(X, seed, qs=qs).items():
        rec[f"{rule}_{q}"] = dict(K=v["K"], rec=bool(recovered(labels_from(v["groups"], n), lab, K)))
    mcs = [("MC20", WIDE, q) for q in qs] + ([("MC3", (0.5, 1.0, 2.0), 0.05)] if blk != "T" else [])
    if blk == "T":
        mcs = []            # trap block re-checks SC-DENS variants only
    for nm, mults, q in mcs:
        lh = B.modeclus(X, alpha=q, mults=mults)
        rec[f"{nm}_{q}"] = dict(K=int(len(np.unique(lh[lh >= 0]))), rec=bool(recovered(lh, lab, K)))
    return rec


if __name__ == "__main__":
    outp, which = sys.argv[1], sys.argv[2]
    sel = range(len(CELLS)) if which == "all" else [i for i, c in enumerate(CELLS) if c[0] in which.split(",")]
    done = set()
    if os.path.exists(outp):
        for l in open(outp):
            try:
                j = json.loads(l); done.add((j["cell"], j["seed"]))
            except Exception:
                pass
    jobs = [(ci, CELLS[ci], r) for r in range(max(c[3] for c in CELLS)) for ci in sel if r < CELLS[ci][3]
            and (ci, SEED0 + 100_000 * ci + r) not in done]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(one, jobs, chunksize=2):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
