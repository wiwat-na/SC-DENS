"""Summaries for PREREG_v4. Usage: python analyze_v4.py calib_v4.jsonl OUT_summary.json > tables_v4.md"""
import json, sys, os
import numpy as np
from scipy.stats import beta, binom
_R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path[:0] = [os.path.join(_R, "sc-dens-prototype", "code"), os.path.join(_R, "prototype", "code")]  # workspace / repository
from sc_dens import by_reject
E = [json.loads(l) for l in open(sys.argv[1])]
def cp(x, n):
    lo = 0.0 if x == 0 else beta.ppf(.025, x, n - x + 1); hi = 1.0 if x == n else beta.ppf(.975, x + 1, n - x); return lo, hi
def cp_up(x, n): return 1.0 if x == n else float(beta.ppf(0.95, x + 1, n - x))
def pk(c, k, lam):
    U, W = c["U"][k], c["W"]; M = U + W
    if M == 0: return 1.0
    a, s = c["a"][k], c["s"]; return float(binom.sf(U - 1, M, lam * a / (lam * a + s)))
SC = ["H1_aniso2d", "H3_noisebridge2d", "U2_gauss_bg2d", "U3_skew2d", "A1_2gauss2d_strong", "A3_3gauss2d_imbal", "H2_rings2d"]
out = {}
# integration error
rel = {g: [] for g in (4, 16)}
for e in E:
    for c in e["cands"]:
        if c["valid"]:
            for g in (4, 16):
                rel[g] += [abs(x / y - 1) for x, y in zip(c[f"R{g}"], c["R32"])]
print("## Integration check: |R_g / R_32 - 1| over all core/band ratios\n")
for g in (4, 16):
    r = np.array(rel[g]); print(f"- g={g}: median {np.median(r):.2e}, 99th pct {np.percentile(r,99):.2e}, max {r.max():.2e} (n={len(r)})")
    out[f"int_g{g}"] = dict(median=float(np.median(r)), p99=float(np.percentile(r, 99)), max=float(r.max()))
print("\n## Family sizes\n")
d = [(e["m"], e["m_valid"]) for e in E]
print(f"- replications with m_valid < m: {sum(a != b for a, b in d)} of {len(d)}; candidates dropped in v3: {sum(a - b for a, b in d)}")
out["dropped"] = dict(reps=sum(a != b for a, b in d), cands=sum(a - b for a, b in d))
for G in (4, 32):
    tag = f"R{G}"
    print(f"\n## E1' boundary calibration, one D-chosen sub-test per rep, boundaries from g={G}\n")
    print("| scen | reps (all) | reps with testable cand | alpha | rate uncond. [CP 95%] | rate cond. [CP 95%] | M_k=0 |")
    print("|---|---|---|---|---|---|---|")
    for s in ["H1_aniso2d", "H3_noisebridge2d", "U2_gauss_bg2d", "U3_skew2d"]:
        rows = [e for e in E if e["scen"] == s]
        ps, mz = [], 0
        for e in rows:
            if e["e1_j"] is None: ps.append(1.0); continue
            c = e["cands"][e["e1_j"]]; k = e["e1_side"]
            if c["U"][k] + c["W"] == 0: mz += 1
            ps.append(pk(c, k, c[tag][k]))
        ps = np.array(ps); cond = np.array([e["e1_j"] is not None for e in rows])
        for a in (0.01, 0.05, 0.10):
            x = int((ps <= a).sum()); n = len(ps); lo, hi = cp(x, n)
            xc = int((ps[cond] <= a).sum()); nc = int(cond.sum()); lc, hc = cp(xc, nc)
            print(f"| {s} | {n} | {nc} | {a} | {x/n:.3f} [{lo:.3f}, {hi:.3f}] | {xc/nc:.3f} [{lc:.3f}, {hc:.3f}] | {mz} |")
            out[f"E1_{s}_{a}_g{G}"] = dict(n=n, nc=nc, rate=x / n, ci=[lo, hi], rate_c=xc / nc, ci_c=[lc, hc], pass_=hc <= a + 0.02)
    # E1'' all sub-tests, p=1 for M_k=0, cluster bootstrap
    rng = np.random.default_rng(20261216)
    print(f"\n### E1'' all sub-tests (p=1 if M_k=0), cluster bootstrap by rep, g={G}\n")
    print("| scen | # p | alpha | rate | bootstrap 95% |"); print("|---|---|---|---|---|")
    for s in ["H1_aniso2d", "H3_noisebridge2d", "U2_gauss_bg2d", "U3_skew2d"]:
        P = [np.array([pk(c, k, c[tag][k]) for c in e["cands"] if c["valid"] for k in (0, 1)]) for e in E if e["scen"] == s and e["m_valid"]]
        for a in (0.01, 0.05, 0.10):
            x = np.array([(p <= a).sum() for p in P], float); n = np.array([len(p) for p in P], float)
            Wm = rng.multinomial(len(P), np.ones(len(P)) / len(P), size=4000); bs = (Wm @ x) / (Wm @ n)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"| {s} | {int(n.sum())} | {a} | {x.sum()/n.sum():.3f} | [{lo:.3f}, {hi:.3f}] |")
            out[f"E1all_{s}_{a}_g{G}"] = dict(rate=x.sum() / n.sum(), boot=[lo, hi])
    for mode in ("split", "stress"):
        name = "E2' split-boundary configuration (both sides)" if mode == "split" else "E2'' conservative-envelope stress test (weaker side only; post hoc in v3)"
        print(f"\n## {name}, BY over all m candidates (p=1 if untestable), g={G}\n")
        print("| scen | reps | reps m>=1 | mean m | q | P(any rej.) uncond. [upper 95%] | cond. m_valid>=1 [upper 95%] | v3-style (drop untestable) |")
        print("|---|---|---|---|---|---|---|---|")
        for s in SC:
            rows = [e for e in E if e["scen"] == s]
            for q in (0.05, 0.10):
                full, drop, condv = [], [], []
                for e in rows:
                    p = []
                    for c in e["cands"]:
                        if not c["valid"]: p.append(np.nan); continue
                        lam = min(c[tag]); kw = int(np.argmin(c[tag]))
                        p.append(max(pk(c, 0, lam), pk(c, 1, lam)) if mode == "split" else pk(c, kw, lam))
                    p = np.array(p)
                    pf = np.where(np.isnan(p), 1.0, p); pd = p[~np.isnan(p)]
                    full.append(bool(by_reject(pf, q).any()) if len(pf) else False)
                    drop.append(bool(by_reject(pd, q).any()) if len(pd) else False)
                    condv.append(e["m_valid"] > 0)
                full, drop, condv = map(np.array, (full, drop, condv))
                n, x = len(full), int(full.sum()); nc = int(condv.sum()); xc = int(full[condv].sum())
                xd = int(drop[condv].sum())
                print(f"| {s} | {n} | {int(np.sum([e['m']>0 for e in rows]))} | {np.mean([e['m'] for e in rows]):.2f} | {q} | {x/n:.3f} [{cp_up(x,n):.3f}] | {xc/nc:.3f} [{cp_up(xc,nc):.3f}] | {xd/nc:.3f} [{cp_up(xd,nc):.3f}] |")
                out[f"E2{mode}_{s}_{q}_g{G}"] = dict(n=n, rate=x / n, up=cp_up(x, n), nc=nc, rate_c=xc / nc, up_c=cp_up(xc, nc), rate_drop=xd / nc, up_drop=cp_up(xd, nc))
json.dump(out, open(sys.argv[2], "w"), indent=1, default=float)
