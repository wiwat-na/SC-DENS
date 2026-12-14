"""V8 re-analysis: pilot struct definition, 600 reps, rep-level bootstrap CIs."""
import json, glob, sys, numpy as np
def kl(x,p): return x*np.log(x/p)+(1-x)*np.log((1-x)/(1-p))
B=2000; rng=np.random.default_rng(7)
def boot_ci(per_rep_vals, stat):
    n=len(per_rep_vals); idx=rng.integers(0,n,(B,n))
    bs=[stat([per_rep_vals[i] for i in row]) for row in idx]
    return np.percentile(bs,[2.5,97.5])
files=sorted(glob.glob(sys.argv[1]+"/out_*.json"))
data={}
for f in files:
    J=json.load(open(f)); data[(J["scen"][:2],J["rho"])]=J
print("scen rho | e2e [95%CI] | found | cond cert | oracle LB (MC se) | cert-oracle [CI] | Gamma med | A | B")
calib=[]
for key in sorted(data):
    J=data[key]; R=J["rows"]
    seeds=[p["seed"] for p in J["per_rep"]]
    byseed={s:[] for s in seeds}
    for r in R:
        G=[];A=[];Bb=[]
        for k in range(2):
            pi=r["pA"][k]+r["pS"]; th=r["pA"][k]/pi; th0=r["theta0"][k]; kap=r["kappa"][k]
            G.append(r["N"]*pi*kl(th,th0) if th>th0 else 0.0)
            A.append(r["EW"]*(kap-1-np.log(kap)) if kap>1 else 0); Bb.append(r["N"]*r["pA"][k]*(np.log(kap)-1+1/kap) if kap>1 else 0)
        kk=int(np.argmin(G)); r["G"]=G[kk]; r["A"]=A[kk]; r["B"]=Bb[kk]
        calib.append((key[0],key[1],r["G"]/r["logia"] if min(r["kappa"])>1 else -1,r["cert"],r["oracle"]))
    # attach rows to reps by order: rows don't carry seed; rebuild via counts
    e2e=np.array([p["cert"] for p in J["per_rep"]],float)
    found=np.mean([p["found"] for p in J["per_rep"]])
    lo,hi=boot_ci(list(e2e),np.mean)
    c=np.array([r["cert"] for r in R],float); o=np.array([r["oracle"] for r in R]); 
    d=c-o; dse=d.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else np.nan
    mcse=np.sqrt(np.mean(o*(1-o)/20000)/len(o)) if len(o) else np.nan
    md=lambda k: np.median([r[k] for r in R]) if R else np.nan
    J["e2e_vec"]=e2e
    print(f"{key[0]} {key[1]:.1f} | {e2e.mean():.3f} [{lo:.3f},{hi:.3f}] | {found:.3f} | {c.mean() if len(c) else np.nan:.3f} | {o.mean() if len(o) else np.nan:.3f} ({mcse:.4f}) | {d.mean() if len(d) else np.nan:+.3f} [{d.mean()-1.96*dse:+.3f},{d.mean()+1.96*dse:+.3f}] | {md('G'):.2f} | {md('A'):.2f} | {md('B'):.2f}")
print("\npaired e2e difference vs rho=0.5 (same seeds), bootstrap 95% CI")
for sc in sorted({k[0] for k in data}):
    base=data.get((sc,0.5))
    if base is None: continue
    for rho in sorted({k[1] for k in data if k[0]==sc}):
        if rho==0.5: continue
        v=data[(sc,rho)]["e2e_vec"]-base["e2e_vec"]
        lo,hi=boot_ci(list(v),np.mean); print(f"  {sc} rho={rho:.1f}: {v.mean():+.3f} [{lo:+.3f},{hi:+.3f}]")
print("\nGamma/log(mH/q) calibration (kappa>1), all scen/rho pooled; Wilson-ish normal CI")
g=np.array([x[2] for x in calib]); c=np.array([x[3] for x in calib],float); o=np.array([x[4] for x in calib])
ok=g>=0; g,c,o=g[ok],c[ok],o[ok]
edges=[0,0.5,0.75,1,1.25,1.5,2,3,5,1e9]
for a,b in zip(edges[:-1],edges[1:]):
    s=(g>=a)&(g<b)
    if s.sum():
        p=c[s].mean(); se=np.sqrt(p*(1-p)/s.sum())
        print(f"  [{a:.2f},{b if b<1e8 else np.inf:.2f}) cert={p:.3f} ±{1.96*se:.3f} oracleLB={o[s].mean():.3f} n={s.sum()}")
print("\nper-scenario calibration")
for sc in ["A1","A4","H4"]:
    sel=[x for x in calib if x[0]==sc and x[2]>=0]
    gg=np.array([x[2] for x in sel]); cc=np.array([x[3] for x in sel],float)
    row=[]
    for a,b in [(0,1),(1,2),(2,1e9)]:
        s=(gg>=a)&(gg<b); row.append(f"[{a},{b if b<1e8 else 'inf'}): {cc[s].mean():.3f} (n={s.sum()})" if s.sum() else f"[{a},{b}): -")
    print(" ",sc," | ".join(row))
d_all=np.array([x[3]-x[4] for x in calib if x[2]>=0],float)
print(f"\npooled cert - oracleLB = {d_all.mean():+.4f} ± {1.96*d_all.std(ddof=1)/np.sqrt(len(d_all)):.4f} (n={len(d_all)})")
