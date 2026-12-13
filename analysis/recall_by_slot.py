#!/usr/bin/env python3
"""WORKLOG 106 check: recall per fact (slot) over the 10-fact runs of 103 and 105. Row "cells labelled" = cells whose FIRST code is the fact
(the model gives a shared cell to one of its codes at random). Usage: recall_by_slot.py RUN_q.h5 ..."""
import sys,os,re,json; sys.path.insert(0,'analysis')
import h5py,numpy as np
from score_reinstate import counts,match
R=[];N=[];S=[];C=[]
for path in sys.argv[1:]:
    s=re.search(r'_s(\d+)_q',path).group(1); fam='p105' if 'p105' in path else 'p103'
    c=json.load(open(f'out/em/p105_codes_s{s}.json' if fam=='p105' else f'out/em/p85_codes_f10_s{s}.json'))
    lab0=np.full(1000,-1)
    for p,x in enumerate(c):
        x=np.array(x); lab0[x[lab0[x]<0]]=p
    with h5py.File(path) as f:
        U,P=int(f["lii_lv"].attrs["learn_until"]),int(f.attrs["n_patterns"]); y=f.attrs["epoch_pattern"]
        W=[w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]; arm=f["lii_lv/arm_of_epoch"][:]
        pr,lab=f["ec_cue_codes/probe_of_epoch"][:],f["ec_cue_codes/label"][:]
        A,B=counts(f,"ec_lv",(30,50)),counts(f,"ec_lv",(0,120)); X=counts(f,"ec_lii",(0,120))
    T=np.stack([A[:U][y[:U]==p].mean(0) for p in range(P)]); o={}
    for k,w in enumerate(W):
        te=np.flatnonzero(arm==k); l=lab[pr[te]]; a=match(B[te],T).argmax(1); o[w]=[np.mean(a[l==p]==p) for p in range(P)]
    R.append(o['M']);N.append(o['N']);S.append([X[:U][y[:U]==p].mean() for p in range(P)]); C.append([(lab0==p).sum() for p in range(P)])
R,N,S,C=map(np.array,(R,N,S,C))
from scipy.stats import spearmanr
print("slot               ",*range(10),sep='\t')
for n,v in (("cells labelled",C),("EC LII sp/cell sleep",S),("recall M",R),("recall N",N)): print(n.ljust(20),*np.round(v.mean(0),2),sep='\t')
r=[spearmanr(c,m)[0] for c,m in zip(C,R-N)]; print("Spearman cells vs recall M-N per run:",np.round(r,2),"mean",np.round(np.mean(r),2))
