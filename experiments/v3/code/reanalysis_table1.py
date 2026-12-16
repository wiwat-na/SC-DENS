"""Draft 0.3 re-analysis of Table 2 (confirmatory): regional FDR, exact bound on P(any false certification), semantic split rate.
Usage: python reanalysis_table1.py heldout_n2000.jsonl orig_n2000.jsonl (outputs of prototype/code/pilot.py)"""
import json,sys,numpy as np
from scipy.stats import beta
def cp_up(x,n,a=0.05): return 1.0 if x==n else float(beta.ppf(1-a,x+1,n-x))
def eb_up(x,n,d=0.05):  # Maurer-Pontil empirical Bernstein, one-sided
    x=np.asarray(x,float); v=x.var(ddof=1) if n>1 else 0
    return x.mean()+np.sqrt(2*v*np.log(2/d)/n)+7*np.log(2/d)/(3*(n-1))
out={}
for fn in sys.argv[1:]:
    rows=[json.loads(l) for l in open(fn)]
    sc={}
    for r in rows: sc.setdefault(r['scen'],[]).append(r)
    for s,rs in sorted(sc.items()):
        n=len(rs); fdp=[];anyf=0;cert=0;sem=0;alt_n=0;alt_r=0;rec=0
        for r in rs:
            rej=np.array(r['rej_BY_1.5_0.05'],bool); st=np.array(r['struct'],bool)
            tr=np.array([np.nan if t is None else t for t in r['true_ratio']],float)
            null=~(tr>1.5)
            R=rej.sum(); V=(rej&null).sum() if len(rej) else 0
            fdp.append(V/max(R,1)); anyf+= V>0; cert+=R>0
            sem += (rej & ~st).sum()>0 if len(rej) else 0
            alt_n+=(~null).sum(); alt_r+=(rej&~null).sum(); rec+=r['recovered_1.5']
        fdp=np.array(fdp); m=fdp.mean()
        out[s]=dict(n=n,FDR=m,anyfalse=int(anyf),up_any=cp_up(anyf,n),eb=eb_up(fdp,n),cert=cert/n,certup=cp_up(cert,n),sem=sem/n,semup=cp_up(sem,n),sem_x=int(sem),power=alt_r/alt_n if alt_n else None,rec=rec/n)
        print(f"{s:22s} n={n} FDR={m:.4f} anyfalse={anyf} CPup={cp_up(anyf,n):.4f} EB={eb_up(fdp,n):.4f} cert={cert/n:.3f} [{cp_up(cert,n):.4f}] sem={sem}/{n} [{cp_up(sem,n):.3f}] pow={alt_r/alt_n if alt_n else float('nan'):.3f} rec={rec/n:.3f}")
json.dump(out,open('t1_reanalysis.json','w'),indent=1)
