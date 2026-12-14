"""WORKLOG 125, exploratory, calibration seed 202 only: a non-spiking twin of the memory. Same codes, same replay schedule, same wiring density and the same covariance
rule as the model, but a perfect random EC LV target per fact instead of the spiking hippocampus. Usage: twin.py DIR_WITH_CODES NOISE,NOISE,..."""
import json, sys, subprocess, numpy as np
d=sys.argv[1]; NE,NL,K=12005,7203,200; ETA=.1
def load(c,q): q=json.load(open(f"{d}/{q}")); return json.load(open(f"{d}/{c}")),q["codes"],np.array(q["labels"])
def B(codes): 
    X=np.zeros((len(codes),NE),np.float32)
    for a,c in enumerate(codes): X[a,c]=1
    return X
def run(data,sched,noise,r):
    C,Q,l=data; X=B(C); Q=B(Q); P=len(C)
    T=(r.random((P,NL))<.3).astype(np.float32); pre=r.integers(0,NE,(NL,K)); w=np.ones((NL,K),np.float32)
    mx=X[sched[0]].copy(); my=T[sched[0]].copy()
    for p in sched:
        ex,ey=X[p]-mx,T[p]-my
        w=np.clip(w+ETA*(ex-ex.mean())[pre]*(ey-ey.mean())[:,None],.1,1.9); mx+=.1*(X[p]-mx); my+=.1*(T[p]-my)
    D=np.stack([(w*q[pre]).sum(1) for q in Q]); D=D+noise*r.standard_normal(D.shape)
    D=D-D.mean(0); Tc=T-T.mean(0); D-=D.mean(1,keepdims=True); Tc=Tc-Tc.mean(1,keepdims=True)
    S=(D@Tc.T)/(np.linalg.norm(D,axis=1)[:,None]*np.linalg.norm(Tc,axis=1)); a=S.argmax(1)
    return a,l,np.sort(S,1)
f10=load("p91_codes_f10_s202.json","p91_probes_f10_s202.json"); pr=load("p111_codes_s202.json","p111_probes_s202.json"); f20=load("p112_codes_f20_s202.json","p112_probes_f20_s202.json")
sch=lambda hi,lo:[int(v) for v in subprocess.check_output([sys.executable,"out/em/p114_sched.py","202",str(hi),str(lo)],text=True).split(",")]
I=[int(v) for v in subprocess.check_output([sys.executable,"out/em/p114_sched.py","202","--sets"],text=True).split()[1].split(",")]
rr=lambda n,k:[p for _ in range(k) for p in range(n)]
def rec(data,s,noise,n=3,sub=None):
    o=[]
    for i in range(n):
        a,l,_=run(data,s,noise,np.random.default_rng(i)); m=np.isin(l,sub) if sub is not None else l>=0; o.append((a[m]==l[m]).mean())
    return np.mean(o)
oth=[p for p in range(10) if p not in I]
for noise in [float(v) for v in sys.argv[2].split(",")]:
    e,u=sch(2,2),sch(6,1)
    print(f"noise {noise:g}: 10 facts rounds 1/2/4/8 "+" ".join(f"{rec(f10,rr(10,k),noise):.2f}" for k in (1,2,4,8))+f" | 20 events, important {rec(f10,e,noise,6,I):.2f} -> {rec(f10,u,noise,6,I):.2f}, others {rec(f10,e,noise,6,oth):.2f} -> {rec(f10,u,noise,6,oth):.2f}"
      f" | pairs 8 rounds {rec(pr,rr(10,8),noise):.2f} | 20 facts 8 rounds {rec(f20,rr(20,8),noise):.2f}",flush=True)
