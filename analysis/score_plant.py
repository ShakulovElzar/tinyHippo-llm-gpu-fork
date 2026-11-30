#!/usr/bin/env python3
"""§63 scorer: planted CA1 -> EC LV weights (O) against the label-shuffled control (S). Usage: O.h5:S.h5 [...]

Per run and stage: LOO recall (decode_identity.loo_acc), permutation p (block labels, 2000), home-group
own - other contrast (%), SWR-window spikes per cell and block, Hz.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_identity as D  # noqa: E402
import h5py  # noqa: E402
from decode_v2 import features  # noqa: E402
from score_contrast_lv import own  # noqa: E402


def run(path, stage):
    F, y, P = features(path, stage)
    with h5py.File(path) as f:
        G = int(f.attrs["n_groups"])
    r, p = D.perm_p(lambda s: D.loo_acc(F, s, P), y, np.random.default_rng(0), 2000)
    return r, p, own(F, np.arange(F.shape[1]) % G % P, y, P), F.mean() / 0.24


for pr in sys.argv[1:]:
    for path in pr.split(":"):
        print(os.path.basename(path))
        for st in ("ca1_pyr", "ec_lv", "mpfc"):
            r, p, c, hz = run(path, st)
            print(f"  {st:8s} recall {r:.2f} (p {p:.4f})  contrast {c}  {hz:.1f} Hz", flush=True)
