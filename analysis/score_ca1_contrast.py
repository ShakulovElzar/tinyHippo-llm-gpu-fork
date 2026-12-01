#!/usr/bin/env python3
"""CA3 and CA1 pattern contrast and CA1 reliability (WORKLOG §66). Usage: score_ca1_contrast.py RUN.h5 [...]

Contrast as in score_contrast_lv.own. CA3 home groups are contiguous blocks; CA1 home group = index mod n_groups.
r = split-half correlation of CA1 per-cell pattern preference (first against second half of the blocks, as in §65).
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_v2 import features  # noqa: E402
from offline_reliability import split_r  # noqa: E402
from score_contrast_lv import own  # noqa: E402

for p in sys.argv[1:]:
    with h5py.File(p) as f:
        G = int(f.attrs["n_groups"])
    out = os.path.basename(p)
    for pop in ("ca3_sup", "ca3_deep", "ca1_pyr"):
        C, y, P = features(p, pop)
        n = C.shape[1]
        hg = (np.arange(n) % G if pop == "ca1_pyr" else np.arange(n) * G // n) % P
        out += f" | {pop} {own(C, hg, y, P)} spikes/window-pair {C.mean():.2f}"
    print(f"{out} | CA1 r {split_r(C[:, None, :], y):.2f} active {(C > 0).mean():.2f} ({len(y)} blocks)", flush=True)
