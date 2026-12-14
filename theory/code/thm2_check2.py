"""Theory check for Theorem 2 / 3. Exploratory seeds 500000+ (not pilot, not confirmatory).
Per structural candidate records counts, volumes and TRUE region masses, then computes
(i) observed BY certification, (ii) oracle conditional power at alpha=q/(m H_m) by
multinomial Monte Carlo, (iii) Theorem 2 lower bound, (iv) leading-order requirement.
Usage: python thm2_check.py OUT.json SCEN N REPS RHO
"""
import json, sys
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sc-dens-prototype", "code"))
import numpy as np
from multiprocessing import Pool
from scipy.stats import binom
from sc_dens import Config, run, by_reject
from scenarios import scenarios as _b
from heldout import heldout
import itertools, os
GSUB = int(os.environ.get("GSUB","0"))
from truth import cell_probs as _cp

def cell_probs(dist, grid, cells, cache):
    if not GSUB: return _cp(dist, grid, cells, cache)
    need=[c for c in cells if c not in cache]
    if need:
        d,h=grid.d,grid.h
        sub=(np.array(list(itertools.product(range(GSUB),repeat=d)))+0.5)/GSUB
        for i0 in range(0,len(need),200):
            ch=need[i0:i0+200]
            lo=grid.origin+np.asarray(ch,float)*h
            pts=(lo[:,None,:]+sub[None]*h).reshape(-1,d)
            val=dist.pdf(pts).reshape(len(ch),-1).mean(1)*h**d
            for c,v in zip(ch,val): cache[c]=v
    return sum(cache[c] for c in cells)

FROZEN = dict(rho=0.5, lam=1.5, q=0.05, k_rule=0.4, min_size_frac=0.03, core_frac=0.25,
              delta=0.25, delta_lo=0.25, h_mult=1.0, r_mult=3.0)
SC = _b() | heldout()


def hfun(x):
    return 1.0 if x <= 0 else x * np.log(x) - x + 1


def kl(x, p):
    x = np.clip(x, 1e-15, 1 - 1e-15); p = np.clip(p, 1e-15, 1 - 1e-15)
    return x * np.log(x / p) + (1 - x) * np.log((1 - x) / (1 - p))


def thm2_bound(N, pA, pS, a, s, lam, alpha):
    """Theorem 2 lower bound on conditional power (binomial-given-M form)."""
    tot = 0.0
    for k in range(2):
        pi = pA[k] + pS; th = pA[k] / pi; th0 = lam * a[k] / (lam * a[k] + s)
        if th <= th0: return 0.0
        best = 1.0
        for mk in np.unique(np.linspace(1, N * pi, 300).astype(int)):
            # smallest x in (th0, th) with mk*kl(x||th0) >= log(1/alpha)
            xs = np.linspace(th0, th, 400)[1:]
            ok = mk * kl(xs, th0) >= np.log(1 / alpha)
            if not ok.any(): continue
            x = xs[np.argmax(ok)]
            fail = np.exp(-N * kl(mk / N, pi)) + np.exp(-mk * kl(x, th))
            best = min(best, fail)
        tot += best
    return max(0.0, 1 - tot)


def one(args):
    name, n, seed, rho = args
    sc = SC[name]; dist = sc["dist"]
    cfg = Config(**(FROZEN | dict(rho=rho)))
    rng = np.random.default_rng(seed)
    X, lab = dist.sample(n, rng)
    out = run(X, cfg, rng, (1.5,))
    cands, grid, V = out["disc"]["cands"], out["grid"], out["V"]
    m = len(cands)
    vol = grid.h ** grid.d
    cnt = {}
    for c in map(tuple, grid.cell(V)):
        cnt[c] = cnt.get(c, 0) + 1
    ps = [r["p"] for r in out["res"][1.5]]
    rej = by_reject(ps, 0.05) if m else []
    labD = lab[out["Di"]]
    cache = {}
    recs = []
    for i, c in enumerate(cands):
        # structural split = children dominated by different true clusters
        K = sc["K"]; sets, cover = [], []
        for pts in c.child_pts:
            lp = labD[pts]; lp = lp[lp >= 0]
            sh = np.bincount(lp, minlength=K) / max(len(lp), 1)
            Ls = set(np.nonzero(sh >= 0.1)[0].tolist()); sets.append(Ls); cover.append(sh[list(Ls)].sum())
        struct = bool(K > 1 and not (sets[0] & sets[1]) and min(cover) >= 0.9)
        if not struct or not c.S or not c.A[0] or not c.A[1]:
            continue
        a = [len(A) * vol for A in c.A]; s = len(c.S) * vol
        pA = [cell_probs(dist, grid, A, cache) for A in c.A]
        pS = cell_probs(dist, grid, c.S, cache)
        U = [sum(cnt.get(x, 0) for x in A) for A in c.A]
        W = sum(cnt.get(x, 0) for x in c.S)
        recs.append(dict(m=m, a=a, s=s, pA=pA, pS=pS, U=U, W=W, N=len(V), cert=bool(rej[i]),
                         level=c.level, nS=len(c.S)))
    return dict(seed=seed, m=m, recs=recs)


def oracle_power(r, lam=1.5, q=0.05, B=int(os.environ.get("BMC","4000")), rng=None):
    m = r["m"]; alpha = q / (m * np.sum(1 / np.arange(1, m + 1)))
    N = r["N"]; probs = [r["pA"][0], r["pA"][1], r["pS"]]
    draws = rng.multinomial(N, probs + [1 - sum(probs)], size=B)
    p = []
    for k in range(2):
        U, W = draws[:, k], draws[:, 2]
        th0 = lam * r["a"][k] / (lam * r["a"][k] + r["s"])
        p.append(np.where(U + W > 0, binom.sf(U - 1, U + W, th0), 1.0))
    return float(np.mean(np.maximum(*p) <= alpha)), alpha


if __name__ == "__main__":
    outf, name, n, reps, rho = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    seeds = [int(os.environ.get("SEED0","500000")) + i for i in range(reps)]
    with Pool(4) as pool:
        res = pool.map(one, [(name, n, s, rho) for s in seeds])
    rng = np.random.default_rng(1)
    rows = []
    for rr in res:
        for r in rr["recs"]:
            op, alpha = oracle_power(r, rng=rng)
            kap = [r["pA"][k] / r["a"][k] / (r["pS"] / r["s"]) / 1.5 for k in range(2)]
            th0 = [1.5 * r["a"][k] / (1.5 * r["a"][k] + r["s"]) for k in range(2)]
            EW = r["N"] * r["pS"]
            lead = [EW * (kk - 1 - np.log(kk)) * t if kk > 1 else 0 for kk, t in zip(kap, th0)]
            rows.append(r | dict(oracle=op, alpha=alpha, kappa=kap, theta0=th0, EW=EW,
                                 lead=min(lead), logia=float(np.log(1 / alpha)),
                                 bound=thm2_bound(r["N"], r["pA"], r["pS"], r["a"], r["s"], 1.5, alpha)))
    recov = np.mean([any(r["cert"] for r in rr["recs"]) for rr in res])
    json.dump(dict(scen=name, n=n, rho=rho, reps=reps, end_to_end=recov, per_rep=[dict(seed=rr["seed"], m=rr["m"], found=len(rr["recs"])>0, cert=any(r["cert"] for r in rr["recs"])) for rr in res], rows=rows), open(outf, "w"))
    R = rows
    print(f"{name} n={n} rho={rho} reps={reps} structural cands={len(R)} end-to-end(any structural certified)={recov:.3f}")
    if R:
        f = lambda k: np.median([x[k] if not isinstance(x[k], list) else min(x[k]) for x in R])
        print(f"  observed cert={np.mean([x['cert'] for x in R]):.3f} oracle cond power={np.mean([x['oracle'] for x in R]):.3f} "
              f"Thm2 bound(mean)={np.mean([x['bound'] for x in R]):.3f}")
        print(f"  median: E[W]={f('EW'):.1f} kappa_min={f('kappa'):.2f} theta0_min={f('theta0'):.2f} "
              f"lead=E[W](k-1-logk)th0={f('lead'):.2f} log(1/alpha)={f('logia'):.2f} E[U]min={np.median([r['N']*min(r['pA']) for r in R]):.1f}")
