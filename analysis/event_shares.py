#!/usr/bin/env python3
"""WORKLOG 128/129: what the sleep events of a night look like. Per run: share of the fact's EC LII code cells that fire (own), share of the other cells that fire (leak),
and how alike two events are (Pearson r over the cells, mean over event pairs): same fact / different facts, in EC LII (window win_pre) and in EC LV (30-50 ms).
Usage: event_shares.py CODES.json RUN.h5 ...   one line per run: name own leak r_lii_same r_lii_other r_lv_same r_lv_other"""
import json, os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts

codes = json.load(open(sys.argv[1]))
for path in sys.argv[2:]:
    with h5py.File(path) as f:
        U = int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]
        X, L = counts(f, "ec_lii", tuple(f["lii_lv"].attrs["win_pre"]))[:U], counts(f, "ec_lv", (30, 50))[:U]
    own = np.zeros(X.shape, bool)
    for e, p in enumerate(y): own[e, codes[p]] = True
    on = X > 0; same = y[:, None] == y; off = ~np.eye(U, dtype=bool); v = []
    for a in (X, L):
        with np.errstate(invalid="ignore", divide="ignore"): r = np.corrcoef(a.astype(np.float32))
        v += [np.nanmean(r[same & off]), np.nanmean(r[~same])]
    print(os.path.basename(path), f"{(on & own).sum() / own.sum():.4f} {(on & ~own).sum() / (~own).sum():.4f}", " ".join(f"{x:.3f}" for x in v), flush=True)
