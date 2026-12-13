"""Do two facts stored in the same place in two nights get the same EC LV pattern? Nights of §104 and §111 (other facts, same seed). Usage (repository root): place_check.py SEED ..."""
import sys; sys.path.insert(0, "analysis")
import h5py,numpy as np
from score_reinstate import counts
def T(p):
    with h5py.File(p) as f:
        U=int(f["lii_lv"].attrs["learn_until"]); y=np.asarray(f.attrs["epoch_pattern"])[:U]; A=counts(f,"ec_lv",(30,50))[:U]
        same=(np.array_equal(f["lii_lv/pre_gid"][:1000],G[0]) if G else G.append(f["lii_lv/pre_gid"][:1000]))
        h=np.arange(U)
        return np.stack([A[(y==k)&(h<U//2)].mean(0) for k in range(10)]),np.stack([A[(y==k)&(h>=U//2)].mean(0) for k in range(10)]),np.stack([A[y==k].mean(0) for k in range(10)]),same
for s in sys.argv[1:]:
    G=[]; a1,a2,a,_=T(f"out/em/p104_f10_s{s}.h5"); b1,b2,b,same=T(f"out/em/p111_s{s}.h5")
    m=(a.mean(0)+b.mean(0))/2
    def C(x,y): 
        c=np.corrcoef(x-m,y-m)[:10,10:]; d=np.eye(10,dtype=bool); return c[d].mean(),c[~d].mean()
    print(s,"same synapses",same,"| same fact, two halves of a night r %.2f (other facts %.2f)"%C(a1,a2),"| another fact in the SAME place r %.2f, in another place %.2f"%C(a,b))
