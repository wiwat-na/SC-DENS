"""Summary of e4_v4.jsonl. Usage: python analyze_e4_v4.py e4_v4.jsonl > tables_e4_v4.md"""
import json, sys, numpy as np
E = [json.loads(l) for l in open(sys.argv[1])]
print("| cell | method | K>=2 | cov own [given K>=2] | cov full sample [given K>=2] | cov on D [given K>=2] | ARI fg own | ARI all own | ARI fg full | ARI fg on D |")
print("|---|---|---|---|---|---|---|---|---|---|")
for ci in sorted({e["cell"] for e in E}):
    rows = [e for e in E if e["cell"] == ci]
    for m in ("SC1", "SCXF", "MC20"):
        k2 = [r[m] for r in rows if r[m]["K"] >= 2]
        g = lambda key, f: np.nanmean([x[key][f] for x in k2]) if k2 else float("nan")
        a = lambda key, f: np.nanmean([r[m][key][f] for r in rows])
        Dc = "n/a" if m == "SCXF" else f"{g('D','cov'):.2f}"
        Da = "n/a" if m == "SCXF" else f"{a('D','ari_fg'):.2f}"
        print(f"| {rows[0]['scen']} n={rows[0]['n']} | {m} | {len(k2)/len(rows):.2f} | {g('own','cov'):.2f} | {g('full','cov'):.2f} | {Dc} | {a('own','ari_fg'):.2f} | {a('own','ari_all'):.2f} | {a('full','ari_fg'):.2f} | {Da} |")
