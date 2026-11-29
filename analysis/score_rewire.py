#!/usr/bin/env python3
"""Input purity of CA1 -> EC LV after rewiring (WORKLOG §54).

    score_rewire.py RUN.h5 [RUN2.h5 ...]      (runs with --lv-pool-k)

Each EC LV cell's preferred pattern = the pattern whose blocks give it the most spikes in the
SWR windows (activity, all blocks; not from dw, so the measure is not circular).
purity = fraction of the cell's active CA1 inputs (weight > 0) whose CA1 pattern (home group
mod P) is the preferred one; chance 1/P. Reported at the build (w_init) and at the end (w_final),
for all cells and for the half of cells with the strongest preference.
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_identity as D  # noqa: E402


def score(path):
    f = h5py.File(path, "r")
    P, nb, ep = int(f.attrs["n_patterns"]), int(f.attrs["n_epochs"]), float(f.attrs["epoch_ms"])
    G = f["ca3_sup/group_ids"].shape[0]
    c1 = f["ca1_pyr"]
    n1, g1 = int(c1.attrs["n_cells"]), int(c1.attrs["gid_first"])
    pat1 = (c1["home_group"][:] if "home_group" in c1 else np.arange(n1) % G) % P
    lv = f["ec_lv"]
    nlv, glv = int(lv.attrs["n_cells"]), int(lv.attrs["gid_first"])
    y = np.asarray(D.schedule(f, nb, P))
    X, _ = D.binned(lv["spk_times"][:], lv["spk_senders"][:], glv, nlv, nb, ep)
    R = np.stack([X.sum(2)[y == q].mean(0) for q in range(P)], 1)        # (nlv, P)
    pref = R.argmax(1)
    strength = (R.max(1) - R.mean(1)) / (R.mean(1) + 1e-9)
    strong = strength >= np.median(strength)
    s = f["stc_lv"]
    pre, post = s["pre_gid"][:] - g1, s["post_gid"][:] - glv
    own = pat1[pre] == pref[post]

    def purity(w, cells):
        act = w > 0
        n_own = np.bincount(post[act & own], minlength=nlv)
        n_all = np.bincount(post[act], minlength=nlv)
        ok = cells & (n_all > 0)
        return float(np.mean(n_own[ok] / n_all[ok]))

    w0, w1 = s["w_init"][:], s["w_final"][:]
    swaps = s["rewire_swaps"][:].sum() if "rewire_swaps" in s else 0
    allc = np.ones(nlv, bool)
    print(f"{path}: purity all {purity(w0, allc):.3f} -> {purity(w1, allc):.3f}, "
          f"strong-preference half {purity(w0, strong):.3f} -> {purity(w1, strong):.3f} "
          f"(chance {1 / P:.3f}); swaps {swaps}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        score(p)
