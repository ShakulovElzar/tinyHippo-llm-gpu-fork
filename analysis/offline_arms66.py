# exploratory: the §65 rule (perfect teacher) on a surrogate with each arm's measured gains and noise; 1% CA1->EC LV wiring of L48
import sys,h5py,numpy as np
sys.path.insert(0,'analysis')  # run from the repo root
import offline_reliability as O
from decode_v2 import features
from score_contrast_lv import own
from offline_teacher import wincounts
for s in (202,303):
    with h5py.File(f'out/em/L48_s{s}.h5') as f:
        g=f['stc_lv'];pre=g['pre_gid'][:]-int(f['ca1_pyr'].attrs['gid_first']);post=g['post_gid'][:]-int(f['ec_lv'].attrs['gid_first'])
    O.NLV=min(3000,int(post.max())+1);k=post<O.NLV;pr,po=pre[k],post[k]
    for a in ('N45','k1','k2','k3','k4'):
        p=f'out/em/{a}_s{s}.h5'
        with h5py.File(p) as f: B=wincounts(f,'ca1_pyr').sum(1);G=int(f.attrs['n_groups'])
        C0,y0,P=features(p,'ca1_pyr');hg=np.arange(B.shape[1])%G%3
        ct=float(own(C0,hg,y0,P).split('%')[0])
        y=np.arange(192)%3
        C=O.surrogate(B,G,y,np.random.default_rng(7),1,1)
        Sr=O.split_r(O.surrogate(B,G,np.arange(24)%3,np.random.default_rng(8),1,1),np.arange(24)%3)
        best={n:0 for n in O.BLOCKS}
        for e in O.ETAS:
            for n,v in O.learn(C,y,pr,po,hg,e,np.random.default_rng(1),O.BLOCKS).items(): best[n]=max(best[n],v)
        print(f's{s} {a} contrast {ct:.1f} surr r {Sr:.2f}',' '.join(f'{n}:{v:.2f}/{ct*(1.5*v-.5):.1f}%' for n,v in best.items()),flush=True)
