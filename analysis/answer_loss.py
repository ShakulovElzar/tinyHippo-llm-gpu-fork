#!/usr/bin/env python3
"""WORKLOG 106: where is the answer lost between EC LII and EC LV? Recall from the real EC LII spikes of one question: through the learned part of the
weights only (w - 1), through the whole weights (with the random wiring), with a threshold, and the spiking EC LV. Usage: answer_loss.py (seeds in the code)"""
import sys; sys.path.insert(0,'analysis')
import h5py,numpy as np
from score_reinstate import counts,match
from relearn import learn
P=10
for s in (606,707):
    f=h5py.File(f'out/em/p105_s{s}_q.h5'); g=h5py.File(f'out/em/p105_s{s}.h5'); U=80; y=np.asarray(f.attrs["epoch_pattern"])[:U]; arm=f["lii_lv/arm_of_epoch"][:]
    pr,lab=f["ec_cue_codes/probe_of_epoch"][:],f["ec_cue_codes/label"][:]; X,B,A=counts(f,"ec_lii",(0,120)),counts(f,"ec_lv",(0,120)),counts(f,"ec_lv",(30,50))[:U]
    W=[w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]; te=np.flatnonzero((arm==W.index("M"))&(pr>=0)); l=lab[pr[te]]; q=l>=0
    i=g["lii_lv/pre_gid"][:].astype(int)-int(g["ec_lii"].attrs["gid_first"]); j=g["lii_lv/post_gid"][:].astype(int)-int(g["ec_lv"].attrs["gid_first"]); n=A.shape[1]; T=np.stack([A[y==c].mean(0) for c in range(P)])
    rec=lambda D:np.mean((match(D,T).argmax(1)==l)[q]); thr=lambda D,v:np.maximum(D-np.quantile(D,v),0)
    for e in (.1,.3,1.,3.):
        w=learn(g,(30,50),e)[-1]; d=np.stack([np.bincount(j,(w-1)*X[t][i],n) for t in te]); b=np.stack([np.bincount(j,w*X[t][i],n) for t in te])
        print(s,f"eta {e}: learned part only {rec(d):.2f} | with the baseline part {rec(b):.2f} | and a threshold (top 50% / 20% drive) {rec(thr(b,.5)):.2f} {rec(thr(b,.8)):.2f} | sd of drive: learned {d.std(1).mean():.2f}, baseline {(b-d).std(1).mean():.2f}")
    print(s,"spiking EC LV",round(rec(B[te]),2))
