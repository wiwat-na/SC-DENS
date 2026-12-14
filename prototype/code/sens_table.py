import json,glob,sys,pandas as pd
from analyze import summarise
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.jsonl')):
    R=[json.loads(l) for l in open(f)]
    for sc in sorted(set(r['scen'] for r in R)):
        rr=[r for r in R if r['scen']==sc]
        if len(rr)<100: continue
        s=summarise(rr,1.5,'BY',0.05)
        rows.append(dict(cfg=f.split('/')[-1][:-6],scen=sc[:3],reps=len(rr),FDR=round(s['FDR'],3),anyc=round(s['any_cert'],3),anyc_up=round(s['any_cert_up95'],3),power=round(s['struct_power'],3) if s['struct_power']==s['struct_power'] else None,rec=round(s['recovery'],3)))
df=pd.DataFrame(rows); pd.set_option('display.width',250)
print(df.pivot(index='cfg',columns='scen',values=['anyc','power','rec']).to_string()); print(df.FDR.max())
df.to_csv(sys.argv[1]+'/table.csv',index=False)
