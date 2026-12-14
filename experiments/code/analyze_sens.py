"""Usage: python analyze_sens.py sens_n500.jsonl sens_n2000.jsonl sens_n10000.jsonl > table.md"""
import json, sys
import numpy as np
from scipy.stats import beta
M = ["scdens", "mc_r1", "mc_r3", "mc_r5"]
print("| n | scenario | reps | " + " | ".join(M) + " |\n|---|---|---|" + "---|" * len(M))
for f in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f)]
    for s in sorted({r["scen"] for r in rows}):
        g = [r for r in rows if r["scen"] == s]
        cells = []
        for m in M:
            if g[0]["kind"] == "trap":
                k = sum(r[m]["K"] >= 2 for r in g); up = beta.ppf(.975, k + 1, len(g) - k)
                cells.append(f"FS {k / len(g):.3f} [{up:.3f}]")
            else:
                cells.append(f"rec {np.mean([r[m]['rec'] for r in g]):.2f}")
        print(f"| {g[0]['n']} | {s} | {len(g)} | " + " | ".join(cells) + " |")
