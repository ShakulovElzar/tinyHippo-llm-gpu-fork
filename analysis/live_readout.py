#!/usr/bin/env python3
"""Plan task 8, step 2: readout for ONE question at a time. The answers to K presentations are added up; the baseline is the mean response to
reference questions about nothing stored (the off-topic probes; a probe never counts in its own baseline). Compared with the batch mean.
Confidence = best correlation, AUC of questions against off-topic probes. Usage: live_readout.py RUN_q.h5 ...  (8 repeats, with off-topic probes)"""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, unit
from score_t4 import auc
out = {}
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        U, P = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_patterns"]); y = np.asarray(f.attrs["epoch_pattern"])
        W = [w.split(":")[0] for w in f["lii_lv"].attrs["arms"].split(",")]; arm = f["lii_lv/arm_of_epoch"][:]
        pr, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]; A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(P)]); T = unit(T - T.mean(0))
    for w in ("M", "N"):
        te = np.flatnonzero((arm == W.index(w)) & (pr >= 0)); nq = len(te) // 8; Z = B[te].reshape(8, nq, -1); l = lab[pr[te]].reshape(8, nq)[0]; q = l >= 0
        off = np.flatnonzero(~q)
        for K in (1, 4, 8):
            R = []
            for s in range(0, 8, K):
                S = Z[s:s + K].mean(0); ref = np.stack([Z[0][off[off != i]].mean(0) for i in range(nq)])      # reference questions asked once
                b, x = unit(S - S.mean(0)) @ T.T, unit(S - ref) @ T.T
                srt = np.sort(x, 1); R.append([np.mean(b.argmax(1)[q] == l[q]), np.mean(x.argmax(1)[q] == l[q]), auc(x.max(1)[q], x.max(1)[~q]), auc((srt[:, -1] - srt[:, -2])[q], (srt[:, -1] - srt[:, -2])[~q])])
            out.setdefault((w, K), []).append(np.mean(R, 0))
for (w, K), v in out.items():
    m = np.mean(v, 0); print(f"{w}, {K} presentations ({len(v)} runs): recall batch {m[0]:.2f}, one question {m[1]:.2f} | AUC best correlation {m[2]:.2f}, gap {m[3]:.2f} | one question per run " + " ".join(f"{r[1]:.2f}" for r in v))
