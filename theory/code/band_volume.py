"""Saddle-band volume: exact (true density, oracle geometry) vs quadratic-saddle formula."""
import numpy as np
def V2(R):
    R=np.asarray(R,float); out=2*(R*np.sqrt(R**2+1)+np.arcsinh(R))
    big=R>1; Rb=R[big]; out[big]-=2*(Rb*np.sqrt(Rb**2-1)-np.arccosh(Rb)); return out
def V3(R):
    R=np.asarray(R,float); return 4*np.pi/3*((R**2+1)**1.5-1-np.clip(R**2-1,0,None)**1.5)
def run(d, delta=0.25, sep=4.0, rs=(0.25,0.5,0.75,1.0,1.5,2.0,3.0), ng=None):
    ng = ng or (1600 if d==2 else 260)
    lo,hi=-1.0,5.0; w=3.2
    ax=np.linspace(lo,hi,ng); ay=np.linspace(-w,w,ng if d==2 else ng)
    dx=(hi-lo)/(ng-1); dy=2*w/(ng-1)
    out=[]
    if d==2:
        X,Y=np.meshgrid(ax,ay,indexing='ij'); R2=Y**2
    else:
        X,Y,Z=np.meshgrid(ax,ay,ay,indexing='ij'); R2=Y**2+Z**2
    f=0.5*(np.exp(-0.5*(X**2+R2))+np.exp(-0.5*((X-sep)**2+R2)))
    L=0.5*2*np.exp(-0.5*(sep/2)**2)
    band=(f>=(1-delta)*L)&(f<=(1+delta)*L)
    # distance to the segment [0,sep] on the x axis
    xc=np.clip(X,0,sep); dist=np.sqrt((X-xc)**2+R2)
    a=(sep/2)**2-1; b=1.0
    for r in rs:
        S=band&(dist<=r)
        vol=S.sum()*dx*dy*(dy if d==3 else 1)
        mass_ratio=(f[S].mean()/L) if S.any() else np.nan
        rdel=np.sqrt(2*delta/b)
        if d==2: quad=2*delta/np.sqrt(a*b)*V2([r/rdel])[0]
        else: quad=np.sqrt(2*delta/a)*(2*delta/b)*V3([r/rdel])[0]
        out.append((r, vol, quad, mass_ratio))
    return out
for d in (2,3):
    print(f"d={d}: r, vol(S) exact, quadratic model, mean f on S / L")
    for r,v,qd,mr in run(d): print(f"  r={r:4.2f}  exact={v:7.4f}  quad={qd:7.4f}  ratio={mr:5.3f}")
