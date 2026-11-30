#!/usr/bin/env python3
"""Per-memory mPFC and EC LV home-group z (mean over the memory's blocks) and recall (night report, §62).

    per_memory.py RUN.h5
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from score_chain import stage  # noqa: E402
from llm.backends.tinyhippo import decode_table  # noqa: E402

for p in sys.argv[1:]:
    f = h5py.File(p, "r")
    P = int(f.attrs["n_patterns"])
    for st in ("ec_lv", "mpfc"):
        z, _, y, _ = stage(f, st)
        m = np.array([z[np.asarray(y) == q].mean() for q in range(P)])
        T = decode_table(p, st)
        print(f"{os.path.basename(p)} {st}: memories with z > 0: {(m > 0).sum()}/{P}; mean recall {np.trace(T) / P:.2f} "
              f"(chance {1 / P:.2f}); z per memory " + " ".join(f"{x:+.2f}" for x in m))
