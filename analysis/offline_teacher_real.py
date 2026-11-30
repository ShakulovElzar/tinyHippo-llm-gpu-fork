"""WORKLOG §63 offline (exploratory): the covariance rule on real CA1 spikes, 12 training and 12 held-out blocks,
with EC LV own spikes or a perfect teacher as the post signal."""
import sys,h5py,numpy as np
W=[(300,420),(600,720)]
def wincounts(f,k):
    g=f[k];t=g['spk_times'][:];s=g['spk_senders'][:]-int(g.attrs['gid_first']);n=int(g.attrs['n_cells'])
    return np.stack([[np.bincount(s[(t>=b*1000+a)&(t<b*1000+e)],minlength=n) for a,e in W] for b in range(24)]).astype(float)
def contrast(X,lab,y):
    X=X/X.mean(1,keepdims=True); G=np.stack([X[:,lab==k].mean(1) for k in range(3)],1); G/=G.mean(0)
    return np.mean([G[i,y[i]]-np.delete(G[i],y[i]).mean() for i in range(len(y))])*100
for s in (202,303,404):
    with h5py.File(f'out/em/gpu/N48g12_s{s}.h5') as f: C=wincounts(f,'ca1_pyr'); L=wincounts(f,'ec_lv')
    with h5py.File(f'out/em/gpu/M51g12_s{s}.h5') as f:
        g=f['stc_lv'];pre=g['pre_gid'][:]-int(f['ca1_pyr'].attrs['gid_first']);post=g['post_gid'][:]-int(f['ec_lv'].attrs['gid_first']);G=int(f.attrs['n_groups'])
    y=np.arange(24)%3;n=L.shape[2];lab=np.arange(n)%3;hg=np.arange(C.shape[2])%G%3
    rng=np.random.default_rng(0)
    def T(own,oth): return rng.poisson(np.where(lab[None,None,:]==y[:,None,None],own,oth)+np.zeros((24,2,1)))
    for nm,Y in (('self (real LV spikes)',L),('teacher 2:0.3',T(1.0,.15)),('teacher 4:0',T(2.0,0.))):
      for eta in (0.1,0.3,1.0):
       for wmax in (1.9,):
        w=np.ones(len(pre));mx=my=None
        for b in range(12):
            for k in range(2):
                x,yy=C[b,k],Y[b,k]
                if mx is None: mx,my=x.copy(),yy.astype(float).copy()
                ex=x-mx;ey=yy-my;ex=ex-ex.mean();ey=ey-ey.mean()
                w=np.clip(w+eta*ex[pre]*ey[post],.1,wmax);mx+=.1*(x-mx);my+=.1*(yy-my)
        dr=np.stack([np.bincount(post,w*C[b].sum(0)[pre],minlength=n) for b in range(24)])
        rows=post*3+hg[pre]; lw=np.bincount(rows,w,minlength=n*3).reshape(n,3).argmax(1)
        l=lw if nm[0]=='s' else lab
        print(s,f"{nm:22s} eta {eta} own share {(w*(hg[pre]==l[post])).sum()/w.sum():.3f} heldout drive contrast {contrast(dr[12:],l,y[12:]):+.1f}% mean w {w.mean():.2f}",flush=True)
