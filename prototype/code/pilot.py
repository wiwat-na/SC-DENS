"""Pilot runner. Usage: python pilot.py OUT.jsonl SCEN[,SCEN..] N REPS [SEED0] [CFG_JSON]"""
import json
import sys
from multiprocessing import Pool

import numpy as np

from sc_dens import Config, by_reject, final_partition, run
from scenarios import scenarios as _base
from heldout import heldout

def scenarios():
    return _base() | heldout()
from truth import true_ratio

LAMS = (1.5, 2.0)
PROCS = {"BY": lambda p, q: by_reject(p, q, True),
         "BH": lambda p, q: by_reject(p, q, False),
         "unadj": lambda p, q: np.asarray(p) <= q}


def one(args):
    name, n, seed = args[:3]
    over = args[3] if len(args) > 3 else {}
    sc = scenarios()[name]
    dist, K = sc["dist"], sc["K"]
    rng = np.random.default_rng(seed)
    X, lab = dist.sample(n, rng)
    cfg = Config(**over)
    out = run(X, cfg, rng, LAMS)
    cands = out["disc"]["cands"]
    labD = lab[out["Di"]]
    cache = {}
    tr = np.array([true_ratio(dist, out["grid"], c, cache) for c in cands])
    # structural truth: does the split separate two different true clusters?
    # a split is structural if the sets of true clusters holding >=10% of each child
    # are non-empty and disjoint, and each child is >=90% made of its own set
    struct = []
    for c in cands:
        sets, cover = [], []
        for pts in c.child_pts:
            lp = labD[pts]; lp = lp[lp >= 0]            # label -1 = background noise, ignored
            sh = np.bincount(lp, minlength=K) / max(len(lp), 1)
            L = set(np.nonzero(sh >= 0.1)[0].tolist())
            sets.append(L); cover.append(sh[list(L)].sum())
        struct.append(bool(K > 1 and not (sets[0] & sets[1]) and min(cover) >= 0.9))
    rec = dict(scen=name, n=n, seed=seed, cfg=over, m=len(cands), K=K,
               true_ratio=[None if np.isnan(t) else float(t) for t in tr], struct=struct)
    for lam in LAMS:
        ps = [r["p"] for r in out["res"][lam]]
        rec[f"p_{lam}"] = ps
        rec[f"ratio_hat_{lam}"] = [None if not np.isfinite(r["ratio_hat"]) else float(r["ratio_hat"]) for r in out["res"][lam]]
        for q in (0.01, 0.05, 0.10):
            for pn, proc in PROCS.items():
                rej = proc(ps, q) if ps else np.zeros(0, bool)
                key = f"{pn}_{lam}_{q}"
                rec["rej_" + key] = [bool(x) for x in rej]
                if pn == "BY" and q == 0.05:
                    groups = final_partition(cands, rej)
                    ok = False
                    if len(groups) == K or (K == 1 and len(groups) <= 1):
                        if K == 1:
                            ok = True
                        else:
                            majs, purs = [], []
                            for g in groups:
                                lg = labD[g]; lg = lg[lg >= 0]
                                cnt = np.bincount(lg, minlength=K) if len(lg) else np.ones(K)
                                majs.append(cnt.argmax()); purs.append(cnt.max() / cnt.sum())
                            ok = len(set(majs)) == K and min(purs) >= 0.9
                    rec[f"ngroups_{lam}"] = len(groups)
                    rec[f"recovered_{lam}"] = bool(ok)
    rec["geom"] = [(len(c.A[0]), len(c.A[1]), len(c.S)) for c in cands]
    return rec


if __name__ == "__main__":
    outp, names, n, reps = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4])
    seed0 = int(sys.argv[5]) if len(sys.argv) > 5 else 10_000   # pilot seeds; confirmatory seeds must differ
    over = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    jobs = [(nm, n, seed0 + 100_000 * i + r, over) for i, nm in enumerate(names) for r in range(reps)]
    with Pool(4) as pool, open(outp, "a") as fh:
        for rec in pool.imap_unordered(one, jobs, chunksize=4):
            fh.write(json.dumps(rec) + "\n")
