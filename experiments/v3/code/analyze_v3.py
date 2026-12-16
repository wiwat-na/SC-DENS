"""Summaries for PREREG_v3 (E1-E4). Usage: python analyze_v3.py RESULTS_DIR [BENCH_V2.jsonl] > tables_v3.md"""
import json, sys, os
import numpy as np
from scipy.stats import beta, binomtest
R = sys.argv[1]
def cp(x, n, a=0.05):
    lo = 0.0 if x == 0 else beta.ppf(a / 2, x, n - x + 1); hi = 1.0 if x == n else beta.ppf(1 - a / 2, x + 1, n - x)
    return lo, hi
def cp_up(x, n): return 1.0 if x == n else float(beta.ppf(0.95, x + 1, n - x))
out = {}
# ---------------- E1 / E2
E = [json.loads(l) for l in open(f"{R}/e12.jsonl")]
rng = np.random.default_rng(20261215)
print("## E1 boundary calibration (sub-null at own boundary)\n")
print("| scen | reps with p | # p | alpha | rate | cluster-bootstrap 95% | one-per-rep rate [CP 95%] |")
print("|---|---|---|---|---|---|---|")
out["E1"] = {}
for s in ["H1_aniso2d", "H3_noisebridge2d", "U2_gauss_bg2d", "U3_skew2d"]:
    rows = [e for e in E if e["scen"] == s and e["sub_p"]]
    P = [np.array(e["sub_p"]) for e in rows]
    for a in (0.01, 0.05, 0.10):
        x = np.array([(p <= a).sum() for p in P], float); n = np.array([len(p) for p in P], float)
        W = rng.multinomial(len(P), np.ones(len(P)) / len(P), size=4000)
        bs = (W @ x) / (W @ n); lo, hi = np.percentile(bs, [2.5, 97.5])
        pick = [p[np.random.default_rng(e["seed"]).integers(len(p))] <= a for p, e in zip(P, rows)]
        k = int(np.sum(pick)); l2, h2 = cp(k, len(pick))
        print(f"| {s} | {len(P)} | {int(n.sum())} | {a} | {x.sum()/n.sum():.3f} | [{lo:.3f}, {hi:.3f}] | {k/len(pick):.3f} [{l2:.3f}, {h2:.3f}] |")
        out["E1"][f"{s}_{a}"] = dict(reps=len(P), n_p=int(n.sum()), rate=x.sum() / n.sum(), boot=[lo, hi], one=k / len(pick), one_ci=[l2, h2])
print("\n## E2 least-favourable split null (weaker side on boundary), BY over all candidates\n")
print("| scen | reps with >=1 cand | mean m | median ratio other/weaker | q | P(any rejection) | exact upper 95% |")
print("|---|---|---|---|---|---|---|")
out["E2"] = {}
for s in ["H1_aniso2d", "H3_noisebridge2d", "U2_gauss_bg2d", "U3_skew2d", "A1_2gauss2d_strong", "A3_3gauss2d_imbal", "H2_rings2d"]:
    rows = [e for e in E if e["scen"] == s and e["lf"]]
    ro = np.median([x["ratio_other"] for e in rows for x in e["lf"]])
    for q in (0.05, 0.10):
        k = sum(e[f"lf_BY_{q}"] > 0 for e in rows)
        print(f"| {s} | {len(rows)} | {np.mean([len(e['lf']) for e in rows]):.2f} | {ro:.2f} | {q} | {k/len(rows):.3f} | {cp_up(k, len(rows)):.3f} |")
        out["E2"][f"{s}_{q}"] = dict(reps=len(rows), m=np.mean([len(e['lf']) for e in rows]), ratio_other=ro, rate=k / len(rows), up=cp_up(k, len(rows)))
# ---------------- E3
V2F = sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, "..", "..", "v2", "results", "bench_v2.jsonl")
v2 = {r["seed"]: r for r in map(json.loads, open(V2F))}
E3 = [json.loads(l) for l in open(f"{R}/e3.jsonl")]
V = ["V0_exact_l15_BY_half", "V1_normal_l15_BY_half", "V2_exact_l10_BY_half", "V3_exact_l15_unadj_half", "V4_exact_l15_BY_full", "V5_normal_l10_unadj_full"]
print("\n## E3 matched-estimand decomposition (recovery; T7: P(K>=2)); [McNemar p vs V0]\n")
print("| cell | reps | " + " | ".join(v.split('_')[0] for v in V) + " | MC20 (v2) | V0 = SC1 check |")
print("|---|---|" + "---|" * (len(V) + 2))
out["E3"] = {}
for ci in sorted({e["cell"] for e in E3}):
    rows = sorted([e for e in E3 if e["cell"] == ci], key=lambda e: e["seed"])
    trap = rows[0]["K"] == 1
    val = lambda r, v: r[v]["Kge2"] if trap else r[v]["rec"]
    base = np.array([val(r, V[0]) for r in rows])
    cells = []
    res = {}
    for v in V:
        x = np.array([val(r, v) for r in rows])
        b01 = int((~base & x).sum()); b10 = int((base & ~x).sum())
        p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        cells.append(f"{x.mean():.3f}" + ("" if v == V[0] else f" [{p:.2g}]"))
        res[v] = dict(rate=x.mean(), up=b01, down=b10, p=p)
    mc = [v2[r["seed"]].get("MC20_0.05") for r in rows]
    mcr = np.mean([(m["K"] >= 2) if trap else m["rec"] for m in mc]) if all(mc) else float("nan")
    chk = np.mean([v2[r["seed"]]["SC1_0.05"]["rec"] == r[V[0]]["rec"] for r in rows])
    print(f"| {rows[0]['scen']} n={rows[0]['n']} | {len(rows)} | " + " | ".join(cells) + f" | {mcr:.3f} | {chk:.3f} |")
    out["E3"][f"{rows[0]['scen']}_{rows[0]['n']}"] = dict(reps=len(rows), mc20=mcr, check=chk, **res)
# ---------------- E4
E4 = [json.loads(l) for l in open(f"{R}/e4.jsonl")]
print("\n## E4 coverage-aware metrics (100 reps)\n")
print("| cell | method | rec (frozen) | rec & cov>=.5 | mean ARI | coverage given K>=2 | min recall given K>=2 | K>=2 | MC20 matches v2 |")
print("|---|---|---|---|---|---|---|---|---|")
out["E4"] = {}
for ci in sorted({e["cell"] for e in E4}):
    rows = [e for e in E4 if e["cell"] == ci]
    for m in ("SC1", "SCXF", "MC20"):
        k2 = [r[m] for r in rows if r[m]["K"] >= 2]
        cov = np.mean([x["coverage"] for x in k2]) if k2 else float("nan")
        mr = np.mean([x["min_recall"] for x in k2]) if k2 else float("nan")
        chk = np.mean([v2[r["seed"]][f"{m}_0.05"]["rec"] == r[m]["rec"] for r in rows])
        print(f"| {rows[0]['scen']} n={rows[0]['n']} | {m} | {np.mean([r[m]['rec'] for r in rows]):.2f} | {np.mean([r[m]['rec_cov50'] for r in rows]):.2f} | {np.mean([r[m]['ari'] for r in rows]):.2f} | {cov:.2f} | {mr:.2f} | {len(k2)/len(rows):.2f} | {chk:.2f} |")
        out["E4"][f"{rows[0]['scen']}_{rows[0]['n']}_{m}"] = dict(rec=np.mean([r[m]['rec'] for r in rows]), rec50=np.mean([r[m]['rec_cov50'] for r in rows]), ari=np.mean([r[m]['ari'] for r in rows]), cov=cov, minrec=mr, check=chk)
json.dump(out, open(f"{R}/summary_v3.json", "w"), indent=1, default=float)
# ---------------- post hoc (not pre-registered): E2 with an arbitrarily strong second side
ph = f"{R}/posthoc_e2_strong.jsonl"
if os.path.exists(ph):
    P = [json.loads(l) for l in open(ph)]
    print("\n## Post hoc (not pre-registered): split null, weaker side on boundary, stronger side arbitrarily strong\n")
    print("| scen | reps with >=1 cand | q | P(any rejection) | exact upper 95% |")
    print("|---|---|---|---|---|")
    out["E2_posthoc"] = {}
    for s in ["H1_aniso2d", "H3_noisebridge2d", "U2_gauss_bg2d", "U3_skew2d", "A1_2gauss2d_strong", "A3_3gauss2d_imbal", "H2_rings2d"]:
        rows = [e for e in P if e["scen"] == s and e["m"] > 0]
        for q in (0.05, 0.10):
            k = sum(e[f"BY_{q}"] > 0 for e in rows)
            print(f"| {s} | {len(rows)} | {q} | {k/len(rows):.3f} | {cp_up(k, len(rows)):.3f} |")
            out["E2_posthoc"][f"{s}_{q}"] = dict(reps=len(rows), rate=k / len(rows), up=cp_up(k, len(rows)))
    json.dump(out, open(f"{R}/summary_v3.json", "w"), indent=1, default=float)
