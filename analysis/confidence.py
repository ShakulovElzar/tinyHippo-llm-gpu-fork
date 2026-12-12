#!/usr/bin/env python3
"""WORKLOG §98 (plan task 4, step 9): candidate confidence signals for "do not remember", arm M, sleep templates.
Each signal uses only the probe block, the templates and the sleep blocks (no probe labels, no other probes):
  gap_batch  best - second correlation after centring over the probe blocks (score_t4.py, the current one)
  gap / best the same gap / the best correlation, centred on the mean sleep template instead of the probe batch
  in_best    EC LII spikes of the probe on the cells of the best fact's sleep EC LII pattern (input side; not a memory test)
  rate       EC LV spikes of the probe block
  gap_fix / best_fix  centred on a fixed baseline: the mean response to the off-topic probes (a probe never counts in its own
             baseline). This readout works for one question at a time, after one calibration block set.
Prints AUC question vs off-topic, recall@1 of each centring, for arms M and N. Usage: confidence.py RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match
from score_t4 import auc
u = lambda Z: Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
c = lambda Z: Z - Z.mean(1, keepdims=True)
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        a = f["lii_lv"].attrs; L, U = int(a["lesion_at"]), int(a["learn_until"]); W = [w.split(":")[0] for w in a["arms"].split(",")]
        y, P = np.asarray(f.attrs["epoch_pattern"]), int(f.attrs["n_patterns"])
        arm, probe, lab = f["lii_lv/arm_of_epoch"][:], f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
        A, B, X = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120)), counts(f, "ec_lii", (0, 120))
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(P)]); TX = np.stack([X[:U][y[:U] == p].mean(0) for p in range(P)])
    for k, n in enumerate(W):
        te = np.flatnonzero((np.arange(len(arm)) >= L) & (arm == k) & (probe >= 0)); l = lab[probe[te]]; q = l >= 0
        Sb = match(B[te], T)
        S = u(c(B[te])) @ u(c(T - T.mean(0))).T
        off = np.flatnonzero(~q); Bt = B[te]
        base = np.stack([Bt[off[off != i]].mean(0) for i in range(len(te))])
        Sf = u(c(Bt - base)) @ u(c(T - T.mean(0))).T
        g = lambda S: np.sort(S, 1)[:, -1] - np.sort(S, 1)[:, -2]
        sig = dict(gap_batch=g(Sb), gap=g(S), best=S.max(1), best_batch=Sb.max(1), gap_fix=g(Sf), best_fix=Sf.max(1), rate=B[te].sum(1),
                   in_best=(u(c(X[te])) @ u(c(TX)).T).max(1))
        print(f"{os.path.basename(path)} {n}: recall@1 batch {np.mean(Sb[q].argmax(1) == l[q]):.2f} single {np.mean(S[q].argmax(1) == l[q]):.2f} fixed {np.mean(Sf[q].argmax(1) == l[q]):.2f} | AUC "
              + ", ".join(f"{m} {auc(v[q], v[~q]):.2f}" for m, v in sig.items()))
