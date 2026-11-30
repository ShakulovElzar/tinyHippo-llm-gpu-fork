"""WORKLOG §63 offline (exploratory): what can the covariance rule reach with a perfect teacher?
Real CA1 spikes (N48g12) for split-half reliability and the batch estimate; surrogate CA1 for long training."""
import sys,h5py,numpy as np
W=[(300,420),(600,720)]
def wincounts(f,k):
    g=f[k];t=g['spk_times'][:];s=g['spk_senders'][:]-int(g.attrs['gid_first']);n=int(g.attrs['n_cells'])
    return np.stack([[np.bincount(s[(t>=b*1000+a)&(t<b*1000+e)],minlength=n) for a,e in W] for b in range(24)]).astype(float)
def contrast(X,lab,y):
    X=X/X.mean(1,keepdims=True); G=np.stack([X[:,lab==k].mean(1) for k in range(3)],1); G/=G.mean(0)
    return np.mean([G[i,y[i]]-np.delete(G[i],y[i]).mean() for i in range(len(y))])*100
def train(C,y,pre,post,lab,n,blocks,eta,teach,rng,alpha=.1,run=True,lo=.1,hi=1.9,center=True):
    """sequential local rule; run=True uses running-mean deviations, normalised x"""
    w=np.ones(len(pre));mx=my=None
    for b in blocks:
        for k in range(2):
            x=C[b,k]; yy=rng.poisson(np.where(lab==y[b],teach[0]/2,teach[1]/2)).astype(float)
            if mx is None: mx,my=x.copy(),np.full(n,(teach[0]+2*teach[1])/6)
            ex=x-mx;ey=yy-my
            if center: ex=ex-ex.mean();ey=ey-ey.mean()
            w=np.clip(w+eta*ex[pre]*ey[post],lo,hi)
            mx+=alpha*(x-mx);my+=alpha*(yy-my)
    return w
def rep(C,y,w,pre,post,lab,hg,n,te):
    dr=np.stack([np.bincount(post,w*C[b].sum(0)[pre],minlength=n) for b in te])
    return f"share {(w*(hg[pre]==lab[post])).sum()/w.sum():.2f} heldout {contrast(dr,lab,y[te]):+.1f}%"
if __name__=='__main__':
  for s in (202,303,404):
    with h5py.File(f'out/em/gpu/N48g12_s{s}.h5') as f: C=wincounts(f,'ca1_pyr')
    with h5py.File(f'out/em/gpu/M51g12_s{s}.h5') as f:
        g=f['stc_lv'];pre=g['pre_gid'][:]-int(f['ca1_pyr'].attrs['gid_first']);post=g['post_gid'][:]-int(f['ec_lv'].attrs['gid_first']);G=int(f.attrs['n_groups']);n=int(f['ec_lv'].attrs['n_cells'])
    y=np.arange(24)%3;lab=np.arange(n)%3;hg=np.arange(C.shape[2])%G%3
    B=C.sum(1); D3=np.stack([B[y==p].mean(0) for p in range(3)])
    # cell-level reliability of pattern preference: split half by cycles
    h1=np.stack([B[(y==p)&(np.arange(24)<12)].mean(0) for p in range(3)]);h2=np.stack([B[(y==p)&(np.arange(24)>=12)].mean(0) for p in range(3)])
    z=lambda a:a-a.mean(0); rr=np.corrcoef((z(h1)-z(h1).mean(1,keepdims=True)).ravel(),(z(h2)-z(h2).mean(1,keepdims=True)).ravel())[0,1]
    same=np.mean(np.bincount(hg,D3.argmax(0)==hg)/np.bincount(hg))
    # batch estimator (no forgetting), perfect noiseless teacher, top-10 of 30 inputs kept strong
    out=[]
    for tr,te in ((np.arange(12),np.arange(12,24)),):
        X=B[tr]; X=X/X.mean(1,keepdims=True); mu=np.stack([X[y[tr]==p].mean(0) for p in range(3)]); ex=mu-mu.mean(0)
        sc=ex[lab[post],pre]
        o=np.lexsort((-sc,post)); rank=np.empty(len(sc),int); start=np.searchsorted(post[o],np.arange(n)); rank[o]=np.arange(len(o))-start[post[o]]
        out.append('batch top10: '+rep(C,y,np.where(rank<10,1.9,.1),pre,post,lab,hg,n,te))
    print(s,f"cell pref split-half r {rr:.3f}; best pattern = home pattern on {same:.2f} of cells;",*out)
    # long training: surrogate CA1 = group x pattern mean, residual SD from data
    mean_c=B.mean(0); gm=np.stack([B[y==p].mean(0) for p in range(3)])/np.maximum(mean_c,1e-9)
    # per-home-group gain
    gg=np.array([[ (B[y==p][:,np.arange(len(hg))%G==k].mean()/B[:,np.arange(len(hg))%G==k].mean()) for k in range(G)] for p in range(3)])
    sd=np.sqrt(np.mean([B[y==p].var(0,ddof=1).mean() for p in range(3)]))
    rng=np.random.default_rng(1)
    for nb in (12,24,48,96,192):
        yy=np.arange(nb+24)%3
        mu=gg[yy][:,np.arange(len(hg))%G]*mean_c
        Cs=np.clip(mu/2+rng.normal(0,sd/np.sqrt(2),(nb+24,len(hg))),0,None)
        Cs=np.stack([Cs,np.clip(mu/2+rng.normal(0,sd/np.sqrt(2),(nb+24,len(hg))),0,None)],1)
        r=[]
        for eta in (.02,.05,.1,.2):
            w=train(Cs,yy,pre,post,lab,n,range(nb),eta,(4,0),rng)
            r.append(f"eta {eta} "+rep(Cs,yy,w,pre,post,lab,hg,n,np.arange(nb,nb+24)))
        print('   surrogate',nb,'blocks:',' | '.join(r),flush=True)
