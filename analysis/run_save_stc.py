#!/usr/bin/env python3
"""Run replay_scaled.main(FLAGS...) and save the STC hook state next to the HDF5 (--out-hdf5 X.h5 -> X.stc.npz):
w (final), w_perm (permanent part, only with --stc-eltp-tau), w_init, plastic, ltp_done, struct_done. WORKLOG §72."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import replay_scaled as R  # noqa: E402

R.main(sys.argv[1:])
h = R.last_run.stc_hook
out = sys.argv[sys.argv.index("--out-hdf5") + 1].replace(".h5", ".stc.npz")
np.savez(out, w=np.asarray(h.w, float), w_perm=np.asarray(getattr(h, "w_perm", np.full(len(h.w), np.nan)), float),
         w_init=float(h.w_init), plastic=np.asarray(h.plastic), ltp_done=np.asarray(h.ltp_done),
         struct_done=np.asarray(h.struct_done))
print("saved", out)
