import h5py,numpy as np,sys,os
sys.path.insert(0,"analysis")
from score_reinstate import counts,match
for path in sys.argv[1:]:
    f=h5py.File(path);a=f["lii_lv"].attrs;L,U=int(a["lesion_at"]),int(a["learn_until"]);y=np.asarray(f.attrs["epoch_pattern"]);P=int(f.attrs["n_patterns"])
    arm,pr,lab=f["lii_lv/arm_of_epoch"][:],f["ec_cue_codes/probe_of_epoch"][:],f["ec_cue_codes/label"][:]
    A,B=counts(f,"ec_lv",(30,50)),counts(f,"ec_lv",(0,120));T=np.stack([A[:U][y[:U]==p].mean(0) for p in range(P)])
    for k,n in ((0,"M"),(1,"N")):
        te=np.flatnonzero((np.arange(len(arm))>=L)&(arm==k)&(pr>=0));l=lab[pr[te]]
        base=B[te[l<0]].mean(0);R=np.stack([B[te[l==p]].mean(0) for p in range(P)])
        S=match(np.vstack([R-base]),T); one=match(B[te],T)[l>=0]
        sp=B[te].sum(1).mean()
        print(os.path.basename(path),n,f"one question {np.mean(one.argmax(1)==l[l>=0]):.2f} | mean over the 2-3 questions of a fact {np.mean(S.argmax(1)==np.arange(P)):.2f} | EC LV spikes per probe {sp:.0f}")
