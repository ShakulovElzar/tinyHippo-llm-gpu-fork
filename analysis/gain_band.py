#!/usr/bin/env python3
"""WORKLOG 120: what another CA1 -> EC LII gain in sleep does to EC LII, and the offline test of the cause.
  gain_band.py show CODES.json RUN.h5 ...                per run: own cells per event (share of the code), foreign share of the firing cells, spikes per firing cell
  gain_band.py own CODES.json RUN.h5 OUT.h5              learn again without the spikes of foreign cells
  gain_band.py thin CODES.json RUN.h5 OUT.h5 WEAK.h5     learn again with own cells taken out at random, per event down to their number in the run WEAK.h5
  gain_band.py both CODES.json RUN.h5 OUT.h5 WEAK.h5     the same for own and for foreign cells
Learning = the rule of the run (analysis/relearn.py); OUT.h5 is a copy with the new last weights, for cortex_probe.py."""
import json, os, shutil, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relearn import learn
from score_reinstate import counts


def load(path, codes):
    """EC LII spike counts per sleep event in the learning window, and which cells are in the code of the fact of each event"""
    with h5py.File(path) as f:
        U = int(f["lii_lv"].attrs["learn_until"]); X = counts(f, "ec_lii", tuple(f["lii_lv"].attrs["win_pre"])); y = np.asarray(f.attrs["epoch_pattern"])[:U]
    own = np.zeros((U, X.shape[1]), bool)
    for e, p in enumerate(y): own[e, codes[p]] = True
    return X, own


mode, codes = sys.argv[1], json.load(open(sys.argv[2]))
if mode == "show":
    for path in sys.argv[3:]:
        X, own = load(path, codes); X = X[:len(own)]; on = X > 0; n = np.maximum(on.sum(1), 1)
        print(f"{os.path.basename(path)}: own cells per event {(on & own).sum(1).mean():.0f} = {((on & own).sum(1) / own.sum(1)).mean():.2f} of the code | foreign share of the firing cells {((on & ~own).sum(1) / n).mean():.2f} | "
              f"spikes per firing cell {(X.sum(1) / n).mean():.2f} | chance foreign share {1 - own.mean():.2f}")
else:
    src, dst = sys.argv[3:5]; X, own = load(src, codes); U = len(own)
    if mode == "own":
        X[:U][~own] = 0
    else:
        W, _ = load(sys.argv[5], codes); r = np.random.default_rng(0)
        for e in range(U):
            for c in (own[e], ~own[e])[:2 if mode == "both" else 1]:
                on = np.flatnonzero((X[e] > 0) & c); k = len(on) - int(((W[e] > 0) & c).sum())
                if k > 0: X[e, r.choice(on, k, replace=False)] = 0
    with h5py.File(src) as f:
        w = learn(f, f["lii_lv"].attrs["win_post"], every=False)[-1]; assert np.abs(w - f["lii_lv/w_M"][:]).max() < 1e-3   # control: unchanged spikes give the saved weights
        w = learn(f, f["lii_lv"].attrs["win_post"], every=False, X=X)[-1]
    shutil.copy(src, dst)
    with h5py.File(dst, "a") as f: f["lii_lv/w_M"][...] = w
    print(f"{os.path.basename(dst)}: {mode}, mean |w - 1| {np.abs(w - 1).mean():.3f}")
