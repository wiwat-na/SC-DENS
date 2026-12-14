"""Apply the frozen decision criteria of PREREG_v2.md. Usage: python analyze_v2.py IN.jsonl OUT.md"""
import json, sys
import numpy as np
from scipy.stats import beta, binomtest

rows = [json.loads(l) for l in open(sys.argv[1])]
SC = ["SC1", "SCXF", "SCMS"]


def up95(k, n): return 1.0 if k == n else float(beta.ppf(.975, k + 1, n - k))


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (len(ps) - i) * ps[j])); adj[j] = run
    return adj


cells = {}
for r in rows:
    cells.setdefault(r["cell"], []).append(r)
L = [f"# Benchmark v2 results (criteria from PREREG_v2.md)\n\nrows: {len(rows)}\n"]

# ---- null + many: FS
fs_rows, c1p = [], []
for ci in sorted(cells):
    g = cells[ci]; blk = g[0]["block"]
    if blk not in ("N1", "N2", "N3", "N4", "N5", "M1", "M2"):
        continue
    K = g[0]["K"]; qs = (0.05, 0.10) if blk.startswith("N") else (0.05,)
    for q in qs:
        ent = dict(cell=ci, scen=g[0]["scen"], n=g[0]["n"], q=q, reps=len(g))
        for m in SC + ["MC20"] + (["MC3"] if q == 0.05 else []):
            key = f"{m}_{q}"
            k = sum(r[key]["K"] > K for r in g)
            ent[m] = (k, k / len(g), up95(k, len(g)))
        k = ent["MC20"][0]
        ent["c1_p"] = binomtest(k, len(g), q, alternative="greater").pvalue
        fs_rows.append(ent)
adj = holm([e["c1_p"] for e in fs_rows])
for e, a in zip(fs_rows, adj):
    e["c1_adj"] = a; e["C1"] = a < .05
    for m in SC:
        e["C2_" + m] = e[m][2] <= e["q"] + .02
        e["C3_" + m] = e["C1"] and e["C2_" + m]
L.append("## Null and many-cluster blocks: FS (null: P(K_hat>=2); M: P(K_hat>9)), rate [upper 95%]\n")
L.append("| scenario | n | q | reps | SC1 | SCXF | SCMS | MC20 | MC3 | MC20 liberal? (Holm p) | SC wins (C3) |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for e in fs_rows:
    f = lambda m: f"{e[m][1]:.3f} [{e[m][2]:.3f}]" if m in e else "–"
    wins = ",".join(m for m in SC if e["C3_" + m]) or "–"
    L.append(f"| {e['scen']} | {e['n']} | {e['q']} | {e['reps']} | {f('SC1')} | {f('SCXF')} | {f('SCMS')} | {f('MC20')} | {f('MC3')} | {'YES' if e['C1'] else 'no'} ({e['c1_adj']:.3g}) | {wins} |")

# ---- recovery in M and P
pw, c4p = [], []
for ci in sorted(cells):
    g = cells[ci]; blk = g[0]["block"]
    if blk not in ("P", "M1", "M2"):
        continue
    ent = dict(cell=ci, scen=g[0]["scen"], n=g[0]["n"], reps=len(g), blk=blk)
    for m in SC + ["MC20", "MC3"]:
        ent[m] = np.mean([r[f"{m}_0.05"]["rec"] for r in g])
    if blk == "P":
        for m in SC:
            b = sum(r[f"{m}_0.05"]["rec"] and not r["MC20_0.05"]["rec"] for r in g)
            c = sum(r["MC20_0.05"]["rec"] and not r[f"{m}_0.05"]["rec"] for r in g)
            ent["mc_" + m] = (b, c)
            p = binomtest(b, b + c, .5, alternative="greater").pvalue if b + c else 1.0
            c4p.append((ent, m, p))
    pw.append(ent)
adj4 = holm([p for _, _, p in c4p])
for (ent, m, p), a in zip(c4p, adj4):
    ent["C4_" + m] = (a < .05, a)
L.append("\n## Recovery (q = .05)\n")
L.append("| scenario | n | reps | SC1 | SCXF | SCMS | MC20 | MC3 | SC>MC20 (C4, Holm p) |")
L.append("|---|---|---|---|---|---|---|---|---|")
for e in pw:
    c4 = ", ".join(f"{m} {e['mc_' + m][0]}/{e['mc_' + m][1]} p={e['C4_' + m][1]:.2g}" for m in SC if "C4_" + m in e) or "descriptive"
    L.append(f"| {e['scen']} | {e['n']} | {e['reps']} | {e['SC1']:.2f} | {e['SCXF']:.2f} | {e['SCMS']:.2f} | {e['MC20']:.2f} | {e['MC3']:.2f} | {c4} |")

# ---- traps
L.append("\n## Trap re-check of SC variants (n = 2000, q = .05): P(K_hat >= 2) [upper 95%]\n")
L.append("| trap | reps | SC1 | SCXF | SCMS |\n|---|---|---|---|---|")
trap_ok = {m: True for m in SC}
for ci in sorted(cells):
    g = cells[ci]
    if g[0]["block"] != "T":
        continue
    cs = []
    for m in SC:
        k = sum(r[f"{m}_0.05"]["K"] >= 2 for r in g); u = up95(k, len(g)); trap_ok[m] &= u <= .07
        cs.append(f"{k / len(g):.3f} [{u:.3f}]")
    L.append(f"| {g[0]['scen']} | {len(g)} | " + " | ".join(cs) + " |")

# ---- decisions
win_scen = set()
for e in fs_rows:
    if any(e["C3_" + m] for m in SC):
        win_scen.add(e["scen"].split("_")[0])
for e in pw:
    if any(e.get("C4_" + m, (False,))[0] for m in SC):
        win_scen.add(e["scen"].split("_")[0])
L.append("\n## Decisions\n")
L.append(f"- C5: scenarios where an SC rule wins against MC20: {sorted(win_scen) or 'none'} -> "
         + ("keep Pattern Recognition" if len(win_scen) >= 2 else "recommend applied-statistics journal (e.g. CSDA)"))
pcells = [e for e in pw if e["blk"] == "P"]
for m in ("SCXF", "SCMS"):
    null_ok = all(e["C2_" + m] for e in fs_rows if e["scen"].startswith("N"))
    gain = np.mean([e[m] for e in pcells]) - np.mean([e["SC1"] for e in pcells])
    worst = min(e[m] - e["SC1"] for e in pcells)
    ok = null_ok and trap_ok[m] and gain >= .05 and worst >= -.05
    L.append(f"- C6 {m}: null valid {null_ok}, traps <= .07 {trap_ok[m]}, mean power gain {gain:+.3f}, worst cell {worst:+.3f} -> {'ADOPT' if ok else 'do not adopt'}")
open(sys.argv[2], "w").write("\n".join(L) + "\n")
print("\n".join(L))
