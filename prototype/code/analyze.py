"""Summarise pilot jsonl files into a table (csv + markdown)."""
import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta


def cp_upper(x, n, conf=0.95):          # one-sided Clopper-Pearson upper bound
    return 1.0 if x == n else float(beta.ppf(conf, x + 1, n - x))


def summarise(recs, lam, proc, q, tol=0.02):
    fdp, fdp_lo, fdp_hi, anyc, alt_n, alt_rej, st_n, st_rej, rec_ok, ms, R_tot = ([] for _ in range(11))
    for r in recs:
        tr = [np.nan if t is None else t for t in r["true_ratio"]]
        rej = r[f"rej_{proc}_{lam}_{q}"]
        null = [not (t > lam) for t in tr]              # nan (untestable) counts as null
        border = [abs(t / lam - 1) < tol if np.isfinite(t) else False for t in tr]
        R = sum(rej)
        Vf = sum(a and b for a, b in zip(rej, null))
        Vlo = sum(a and b and not c for a, b, c in zip(rej, null, border))
        Vhi = sum(a and (b or c) for a, b, c in zip(rej, null, border))
        fdp.append(Vf / max(R, 1)); fdp_lo.append(Vlo / max(R, 1)); fdp_hi.append(Vhi / max(R, 1))
        anyc.append(R > 0); R_tot.append(R)
        alt_n.append(sum(not x for x in null)); alt_rej.append(sum(a and not b for a, b in zip(rej, null)))
        st_n.append(sum(r["struct"])); st_rej.append(sum(a and b for a, b in zip(rej, r["struct"])))
        ms.append(r["m"])
        if f"recovered_{lam}" in r:
            rec_ok.append(r[f"recovered_{lam}"])
    N = len(recs)
    fdp = np.array(fdp)
    se = fdp.std(ddof=1) / np.sqrt(N) if N > 1 else np.nan
    K = recs[0]["K"]
    out = dict(reps=N, mean_m=np.mean(ms), mean_R=np.mean(R_tot),
               FDR=fdp.mean(), FDR_up95=fdp.mean() + 1.645 * se,
               FDR_sens_lo=np.mean(fdp_lo), FDR_sens_hi=np.mean(fdp_hi),
               any_cert=np.mean(anyc), any_cert_up95=cp_upper(int(np.sum(anyc)), N),
               alt_cands_per_rep=np.mean(alt_n),
               cond_power=(np.sum(alt_rej) / np.sum(alt_n)) if np.sum(alt_n) else np.nan,
               struct_power=(np.sum(st_rej) / np.sum(st_n)) if np.sum(st_n) else np.nan,
               struct_found=(np.sum(st_n) / (N * (K - 1))) if K > 1 else np.nan,
               recovery=np.mean(rec_ok) if (rec_ok and proc == "BY" and q == 0.05) else np.nan)
    return out


if __name__ == "__main__":
    files = sys.argv[1:] or glob.glob("out/*.jsonl")
    recs = [json.loads(l) for f in files for l in open(f)]
    df = pd.DataFrame(recs)
    rows = []
    for (sc, n), g in df.groupby(["scen", "n"]):
        rr = g.to_dict("records")
        for lam in (1.5, 2.0):
            for proc in ("BY", "BH", "unadj"):
                for q in (0.01, 0.05, 0.10):
                    rows.append(dict(scen=sc, n=n, lam=lam, proc=proc, q=q, **summarise(rr, lam, proc, q)))
    res = pd.DataFrame(rows)
    res.to_csv("out/summary_all.csv", index=False)
    main = res[(res.lam == 1.5) & (res.proc == "BY") & (res.q == 0.05)]
    cols = ["scen", "n", "reps", "mean_m", "FDR", "FDR_up95", "any_cert", "any_cert_up95",
            "alt_cands_per_rep", "cond_power", "struct_found", "struct_power", "recovery"]
    pd.set_option("display.width", 250)
    print(main[cols].round(3).to_string(index=False))
