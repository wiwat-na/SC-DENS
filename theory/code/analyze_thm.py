import json, glob, numpy as np
def kl(x,p): return x*np.log(x/p)+(1-x)*np.log((1-x)/(1-p))
rows=[]; summ=[]
for f in sorted(glob.glob("out_*.json")):
    J=json.load(open(f))
    for r in J["rows"]:
        G=[];B=[];A=[]
        for k in range(2):
            pi=r["pA"][k]+r["pS"]; th=r["pA"][k]/pi; th0=r["theta0"][k]; kap=r["kappa"][k]
            G.append(r["N"]*pi*kl(th,th0) if th>th0 else 0.0)
            A.append(r["EW"]*(kap-1-np.log(kap)) if kap>1 else 0); B.append(r["N"]*r["pA"][k]*(np.log(kap)-1+1/kap) if kap>1 else 0)
        rows.append(dict(scen=J["scen"],n=J["n"],rho=J["rho"],Gamma=min(G),A=A[np.argmin(G)],B=B[np.argmin(G)],
                         la=r["logia"],lap=np.log(np.sum(1/np.arange(1,r["m"]+1))/0.05),cert=r["cert"],oracle=r["oracle"],bound=r["bound"]))
    R=[x for x in rows if x["scen"]==J["scen"] and x["rho"]==J["rho"] and x["n"]==J["n"]]
    md=lambda k: np.median([x[k] for x in R]) if R else np.nan
    summ.append((J["scen"][:3],J["n"],J["rho"],J["end_to_end"],np.mean([x["cert"] for x in R]) if R else np.nan,
                 np.mean([x["oracle"] for x in R]) if R else np.nan,np.mean([x["bound"] for x in R]) if R else np.nan,
                 md("Gamma"),md("A"),md("B"),md("la"),len(R)))
print("scen n rho e2e cert oracle bound | med Gamma, Ew-branch, EU-branch, log(mH/q), ncand")
for s in summ: print("%s %5d %.1f %.3f %.3f %.3f %.3f | %6.2f %6.2f %6.2f %5.2f %d"%s)
rows2=[x for x in rows if x["Gamma"]>0]; print("excluded kappa<=1 rows:",len(rows)-len(rows2))
g=np.array([x["Gamma"]/x["la"] for x in rows2]); c=np.array([x["cert"] for x in rows2]); o=np.array([x["oracle"] for x in rows2])
print("\nGamma/log(mH_m/q) bin -> observed cert rate, oracle, count")
edges=[0,0.5,0.75,1,1.25,1.5,2,3,5,1e9]
for lo,hi in zip(edges[:-1],edges[1:]):
    s=(g>=lo)&(g<hi)
    if s.sum(): print(f"  [{lo:4.2f},{hi:5.2f}) cert={c[s].mean():.3f} oracle={o[s].mean():.3f} n={s.sum()}")
json.dump(rows,open("rows_all.json","w"))
