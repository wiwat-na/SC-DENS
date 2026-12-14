"""Summarise bench jsonl. Usage: python analyze_bench.py IN.jsonl OUT_PREFIX"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import beta, binomtest

M = ["scdens", "modeclus", "hdbscan", "gao_ward", "shc_sigclust"]
NAME = {"scdens": "SC-DENS", "modeclus": "MODECLUS", "hdbscan": "HDBSCAN", "gao_ward": "Gao-Ward SI", "shc_sigclust": "SHC/SigClust"}


def up95(k, n):
    return 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))


rows = [json.loads(l) for l in open(sys.argv[1])]
out = sys.argv[2]
recs = []
for r in rows:
    for m in M:
        if "err" in r[m]:
            continue
        recs.append(dict(scen=r["scen"], seed=r["seed"], kind=r["kind"], K=r["K"], method=m,
                         Khat=r[m]["K"], rec=r[m]["rec"], sec=r[m]["sec"]))
df = pd.DataFrame(recs)
errs = sum("err" in r[m] for r in rows for m in M)
lines = [f"# runs: {len(rows)} scenario-reps, method errors: {errs}\n"]
# traps: false-structure rate = P(Khat >= 2)
tr = df[df.kind == "trap"]
t = tr.assign(fs=tr.Khat >= 2).groupby(["scen", "method"]).fs.agg(["sum", "count"]).reset_index()
t["rate"] = t["sum"] / t["count"]; t["up95"] = [up95(a, b) for a, b in zip(t["sum"], t["count"])]
tw = t.pivot(index="scen", columns="method", values="rate")[M]
tu = t.pivot(index="scen", columns="method", values="up95")[M]
lines.append("## Traps (K = 1): P(K_hat >= 2), [upper 95%]\n")
lines.append("| scenario | " + " | ".join(NAME[m] for m in M) + " |")
lines.append("|---|" + "---|" * len(M))
for s in tw.index:
    lines.append(f"| {s} | " + " | ".join(f"{tw.loc[s, m]:.3f} [{tu.loc[s, m]:.3f}]" for m in M) + " |")
# alternatives: recovery
al = df[df.kind == "alt"]
a = al.groupby(["scen", "method"]).agg(rec=("rec", "mean"), Kmean=("Khat", "mean"), n=("rec", "size")).reset_index()
aw = a.pivot(index="scen", columns="method", values="rec")[M]
ak = a.pivot(index="scen", columns="method", values="Kmean")[M]
lines.append("\n## Alternatives: end-to-end recovery (mean K_hat)\n")
lines.append("| scenario | " + " | ".join(NAME[m] for m in M) + " |")
lines.append("|---|" + "---|" * len(M))
for s in aw.index:
    lines.append(f"| {s} | " + " | ".join(f"{aw.loc[s, m]:.2f} ({ak.loc[s, m]:.2f})" for m in M) + " |")
# paired SC-DENS vs MODECLUS (pre-specified secondary comparison), exact McNemar + Holm
lines.append("\n## Paired SC-DENS vs MODECLUS (correct outcome per rep: trap -> K_hat <= 1, alt -> recovered); exact McNemar, Holm over scenarios\n")
pv = df.pivot_table(index=["scen", "seed"], columns="method", values="rec").reset_index()
res = []
for s, g in pv.groupby("scen"):
    b = int(((g.scdens == 1) & (g.modeclus == 0)).sum()); c = int(((g.scdens == 0) & (g.modeclus == 1)).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    res.append([s, len(g), g.scdens.mean(), g.modeclus.mean(), b, c, p])
res = pd.DataFrame(res, columns=["scen", "n", "scdens", "modeclus", "sc_only", "mc_only", "p"])
o = np.argsort(res.p.values); m = len(res); adj = np.empty(m); run = 0
for i, j in enumerate(o):
    run = max(run, min(1, (m - i) * res.p.values[j])); adj[j] = run
res["p_holm"] = adj
lines.append("| scenario | reps | SC-DENS | MODECLUS | only SC-DENS correct | only MODECLUS correct | p (Holm) |")
lines.append("|---|---|---|---|---|---|---|")
for _, r in res.iterrows():
    lines.append(f"| {r.scen} | {r.n} | {r.scdens:.2f} | {r.modeclus:.2f} | {r.sc_only} | {r.mc_only} | {r.p_holm:.3g} |")
lines.append("\n## Mean runtime per dataset (s, 1 core)\n")
lines.append(" | ".join(f"{NAME[m]} {df[df.method == m].sec.mean():.2f}" for m in M))
open(out + ".md", "w").write("\n".join(lines) + "\n")
df.to_csv(out + "_long.csv", index=False)
print("\n".join(lines))
