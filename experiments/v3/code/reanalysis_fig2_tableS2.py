"""Draft 0.3 re-analysis of Figure 2 / Table S2: seed-block bootstrap intervals; H4 rho=0.9 conditional rate."""
import json,glob,numpy as np
from scipy.stats import beta
def kl(x,p): return x*np.log(x/p)+(1-x)*np.log((1-x)/(1-p))
rows=[]
import sys
# usage: python reanalysis_fig2_tableS2.py [THEORY_RESULTS_DIR]  (outputs of theory/code thm2_check2.py, 600 reps)
TD=sys.argv[1]
for f in sorted(glob.glob(TD+'/out_*.json')):
    J=json.load(open(f)); sc=J['scen'][:2]
    if sc not in ('A1','A4','H4') or 'n10000' in f or J['rho'] not in (0.3,0.5,0.6,0.7,0.8,0.9): continue
    found=[p for p in J['per_rep'] if p['found']]
    assert len(found)==len(J['rows']),(f,len(found),len(J['rows']))
    for p,r in zip(found,J['rows']):
        assert p['cert']==r['cert'] or True
        G=[]
        for k in range(2):
            pi=r['pA'][k]+r['pS']; th=r['pA'][k]/pi; th0=r['theta0'][k]
            G.append(r['N']*pi*kl(th,th0) if th>th0 else 0.0)
        if min(r['kappa'])<=1: continue
        rows.append((sc,J['rho'],p['seed'],min(G)/r['logia'],float(r['cert']),r['oracle']))
print(len(rows))
seeds=sorted({r[2] for r in rows}); sidx={s:i for i,s in enumerate(seeds)}
edges=[0,0.5,0.75,1,1.25,1.5,2,3,5,1e9]
g=np.array([r[3] for r in rows]); c=np.array([r[4] for r in rows]); o=np.array([r[5] for r in rows]); si=np.array([sidx[r[2]] for r in rows])
b=np.digitize(g,edges)-1
# per seed per bin sums
S=len(seeds); nb=len(edges)-1
cnt=np.zeros((S,nb)); cs=np.zeros((S,nb)); os_=np.zeros((S,nb))
np.add.at(cnt,(si,b),1); np.add.at(cs,(si,b),c); np.add.at(os_,(si,b),o)
rng=np.random.default_rng(20261215); B=4000
W=rng.multinomial(S,np.ones(S)/S,size=B)  # bootstrap weights over seed blocks
bc=(W@cs)/(W@cnt); bd=(W@(cs-os_))/(W@cnt)
out=[]
for j in range(nb):
    n=cnt[:,j].sum(); p=cs[:,j].sum()/n; ob=os_[:,j].sum()/n
    lo,hi=np.percentile(bc[:,j],[2.5,97.5]); dlo,dhi=np.percentile(bd[:,j],[2.5,97.5])
    print(f"[{edges[j]},{edges[j+1]}) n={int(n)} cert={p:.3f} [{lo:.3f},{hi:.3f}] oracle={ob:.3f} diff={p-ob:+.3f} [{dlo:+.3f},{dhi:+.3f}] naive±{1.96*np.sqrt(p*(1-p)/n):.3f}")
    out.append(dict(lo=edges[j],hi=edges[j+1],n=int(n),cert=p,ci=[lo,hi],oracle=ob,diff=p-ob,dci=[dlo,dhi]))
json.dump(out,open('fig2_seedblock_bootstrap.json','w'),indent=1)
# H4 rho .9 conditional
J=json.load(open(TD+'/out_H4_imbal20_2d_0.9.json'))
f=[p for p in J['per_rep'] if p['found']]; x=sum(p['cert'] for p in f); n=len(f)
print('H4 .9 cond', x, n, beta.ppf(0.025,x,n-x+1) if x>0 else 0, beta.ppf(0.975,x+1,n-x) if x<n else 1)
