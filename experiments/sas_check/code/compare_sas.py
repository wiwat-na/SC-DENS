"""Compare PROC MODECLUS output (out/outsum_*.csv) with our implementation (reference/ours_*.csv).
Usage: python compare_sas.py KIT_DIR   (KIT_DIR contains out/ and reference/)"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import beta

kit = sys.argv[1]
R = json.load(open(f"{kit}/reference/radii.json"))
NULL = ("U1D",)
def up95(k, n): return 1.0 if k == n else float(beta.ppf(.975, k + 1, n - k))

rows = []
for f in sorted(glob.glob(f"{kit}/out/outsum_*.csv")):
    b = os.path.basename(f)[len("outsum_"):-4]; cell, tag = b.rsplit("_", 1); a = 0.05 if tag == "a05" else 0.10
    s = pd.read_csv(f); s.columns = [c.strip().lower() for c in s.columns]
    ours = pd.read_csv(f"{kit}/reference/ours_{cell}.csv"); ours = ours[np.isclose(ours.alpha, a)]
    reps = sorted(ours.rep.unique()); radii = np.array(R["radii"][cell])
    # SAS writes a row only when > 1 cluster remains after JOIN; absent = at most 1 cluster
    s["r_index"] = [int(np.argmin(np.abs(radii - r))) + 1 for r in s["_r_"]]
    for meth in sorted(s["_method_"].unique()):
        sm = s[s["_method_"] == meth]
        kmap = {(int(a_), int(b_)): max(int(c_), 1) for a_, b_, c_ in zip(sm["rep"], sm["r_index"], sm["_nclus_"])}
        sas_k = {(rep, i): kmap.get((rep, i), 1) for rep in reps for i in range(1, 21)}
        our_k = {(int(r.rep), int(r.r_index)): max(int(r.K), 1) for r in ours.itertuples()}
        agree = np.mean([sas_k[k] == our_k[k] for k in our_k])
        sas_max = np.array([max(sas_k[(rep, i)] for i in range(1, 21)) for rep in reps])
        our_max = np.array([max(our_k[(rep, i)] for i in range(1, 21)) for rep in reps])
        if cell.startswith(NULL):
            k1, k2 = int((sas_max >= 2).sum()), int((our_max >= 2).sum())
            stat = f"FS SAS {k1/len(reps):.3f} [up95 {up95(k1, len(reps)):.3f}] vs ours {k2/len(reps):.3f}"
        else:
            stat = f"K>=2 SAS {np.mean(sas_max >= 2):.2f} vs ours {np.mean(our_max >= 2):.2f}; K==2 SAS {np.mean(sas_max == 2):.2f} vs ours {np.mean(our_max == 2):.2f}"
        rows.append(f"| {cell} | {a} | METHOD={meth} | {len(reps)} | {stat} | {agree:.3f} | {np.mean(sas_max == our_max):.3f} |")
print("| cell | alpha | SAS method | reps | result (max over 20 radii) | agreement per (rep, radius) | agreement of max K |")
print("|---|---|---|---|---|---|---|")
print("\n".join(rows))
v = f"{kit}/out/sas_version.csv"
if os.path.exists(v):
    print("\nSAS:", open(v).read().strip().splitlines()[-1])
