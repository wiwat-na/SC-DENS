"""Table S5: every cell of the pre-registered benchmark v2 with exact bounds. Usage: python make_ledger.py BENCH_V2.jsonl OUT.tex"""
import json,sys,numpy as np
from scipy.stats import beta
import os
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","..",".."))
sys.path[:0]=[os.path.join(ROOT,"experiments","v2","code"),os.path.join(ROOT,"experiments","code"),os.path.join(ROOT,"prototype","code")]
import bench_v2
rows=[json.loads(l) for l in open(sys.argv[1])]
def up(x,n): return 1.0 if x==n else beta.ppf(0.95,x+1,n-x)
lines=[]
for ci,(blk,name,n,reps) in enumerate(bench_v2.CELLS):
    rs=[r for r in rows if r['cell']==ci]; K=rs[0]['K']
    keys=[k for k in ['SC1','SCXF','SCMS','MC20','MC3'] ]
    for q in ((0.05,0.1) if blk.startswith('N') else (0.05,)):
        vals=[]
        for k in keys:
            kk=f"{k}_{q}"
            if kk not in rs[0]: vals.append('--'); continue
            if K==1: x=sum(r[kk]['K']>=2 for r in rs); vals.append(f"{x/len(rs):.3f} [{up(x,len(rs)):.3f}]")
            elif blk.startswith('M'): x=sum(r[kk]['K']>9 for r in rs); y=np.mean([r[kk]['rec'] for r in rs]); vals.append(f"{y:.2f} / {x/len(rs):.3f}")
            else: vals.append(f"{np.mean([r[kk]['rec'] for r in rs]):.3f}")
        lines.append(f"{ci+1} & {name.split('_')[0]} & {n} & {len(rs)} & {q:g} & "+" & ".join(vals)+r" \\")
open(sys.argv[2],'w').write("\n".join(lines)); print("\n".join(lines))
