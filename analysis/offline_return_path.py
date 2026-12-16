#!/usr/bin/env python3
"""WORKLOG §99, offline: can CA1 -> EC LII be learned in wake, without slot labels? Real wake spikes, split by presentation.
Each EC LII cell gets K random CA1 inputs. Weights = covariance of pre (CA1 0-120 ms) and post (EC LII 0-120 ms) over the odd
presentations. Test: the CA1 spikes of the even presentations drive EC LII; the top 10% cells are the predicted pattern.
Reported: the share of the predicted cells that lie in the fact's code, over the share expected by chance (enrichment); fact chosen by
the best code overlap, centred over facts (accuracy); the same with shuffled fact labels of the weights' post side (null).
Usage: offline_return_path.py [--k K] RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
args = sys.argv[1:]; K = 50
if args[0] == "--k": K, args = int(args[1]), args[2:]
W1 = (0, 120)   # CA1 window; --win A,B (WORKLOG 143) reads only the first CA1 wave
if args[0] == "--win": W1, args = tuple(float(v) for v in args[1].split(",")), args[2:]
for path in args:
    with h5py.File(path) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]
        C1, X = counts(f, "ca1_pyr", W1)[:U], counts(f, "ec_lii", (0, 120))[:U]
        code = np.zeros((P, X.shape[1]), bool)
        for p in range(P): code[p, f[f"ec_codes/{p}"][:]] = True
    rep = np.arange(U) // P; tr, te = np.flatnonzero(rep % 2 == 1), np.flatnonzero(rep % 2 == 0)
    rng = np.random.default_rng(0); n = X.shape[1]
    src = np.stack([rng.choice(C1.shape[1], K, replace=False) for _ in range(n)])
    def test(post):
        pre = C1[tr] - C1[tr].mean(0); po = post - post.mean(0)
        W = np.stack([pre[:, src[j]].T @ po[:, j] for j in range(n)])
        D = np.stack([((C1[t] - C1[tr].mean(0))[src] * W).sum(1) for t in te])
        top = np.argsort(-D, 1)[:, : n // 10]
        hit = np.stack([code[:, t].mean(1) for t in top]) / code.mean(1)      # enrichment of each code in each test block
        own = hit[np.arange(len(te)), y[te]]
        return own.mean(), (hit - hit.mean(0)).argmax(1) == y[te]
    e, a = test(X[tr]); s = rng.permutation(len(tr)); e0, a0 = test(X[tr][s])
    print(f"{os.path.basename(path)} F {P}: enrichment of the own code {e:.2f} (shuffled {e0:.2f}, best possible {1 / code.mean():.2f}), accuracy {a.mean():.2f} (shuffled {a0.mean():.2f}, chance {1 / P:.2f})")
