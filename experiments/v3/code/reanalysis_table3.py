"""Draft 0.3 re-analysis of Table 4 (baselines): rates of SC-DENS on the same 100 data sets as MC20, paired exact McNemar with Holm."""
import json,numpy as np
from scipy.stats import binomtest
import sys
# usage: python reanalysis_table3.py BENCH_N2000.jsonl MC_WIDE_BENCH.jsonl  (outputs of experiments/code/bench.py and mc_wide.py)
f_sc, f_mc = sys.argv[1], sys.argv[2]
sc={ (r['scen'],r['seed']):r for r in map(json.loads,open(f_sc))}
mc={ (r['scen'],r['seed']):r for r in map(json.loads,open(f_mc))}
res={}
for scen in sorted({k[0] for k in mc}):
    keys=sorted(k for k in mc if k[0]==scen)
    kind=sc[keys[0]]['kind']
    ok=lambda r: (r['K']<=1) if kind=='trap' else r['rec']
    a=np.array([ok(sc[k]['scdens']) for k in keys]); b=np.array([ok(mc[k]) for k in keys])
    allsc=[ok(r['scdens']) for k,r in sc.items() if k[0]==scen]
    n10=int((a&~b).sum()); n01=int((~a&b).sum())
    p=binomtest(n10,n10+n01,0.5).pvalue if n10+n01 else 1.0
    res[scen]=dict(kind=kind,n=len(keys),sc_sub=a.mean(),mc=b.mean(),sc_all=np.mean(allsc),n_all=len(allsc),n10=n10,n01=n01,p=p)
ps=sorted(res,key=lambda s:res[s]['p']); m=len(ps); run=0
for i,s in enumerate(ps):
    run=max(run,min(1,(m-i)*res[s]['p'])); res[s]['holm']=run
for s,v in res.items():
    rate=lambda x: 1-x if v['kind']=='trap' else x
    print(f"{s:22s} {v['kind']} n={v['n']} SCsub={rate(v['sc_sub']):.3f} SCall={rate(v['sc_all']):.3f}({v['n_all']}) MC20={rate(v['mc']):.3f} onlySC={v['n10']} onlyMC={v['n01']} holm={v['holm']:.3g}")
json.dump(res,open('t3_reanalysis.json','w'),indent=1)
