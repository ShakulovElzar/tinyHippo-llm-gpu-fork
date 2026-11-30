#!/usr/bin/env python3
"""Where the pattern contrast is lost at CA1 -> EC LV (WORKLOG §63, exploratory). Usage: M.h5:N.h5 [...]

Contrast = own - other pattern in % of the mean, +- SEM over blocks. The drive onto EC LV is linear
(weights x CA1 spikes), with CA1 spikes from the twin N, so M's learned weights are not tested on M's activity.
Cell labels come from the weights and the CA1 home groups; oracle = own inputs 2 x w_init, others 0.1 x.
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_v2 import features  # noqa: E402


def own(X, lab, y, P):
    X = X / X.mean(1, keepdims=True)
    G = np.stack([X[:, lab == k].mean(1) for k in range(P)], 1)
    G = G / G.mean(0, keepdims=True)                 # fixed group offsets
    c = np.array([G[i, y[i]] - np.delete(G[i], y[i]).mean() for i in range(len(y))]) * 100
    return f"{c.mean():+5.1f}%±{c.std(ddof=1) / len(c) ** .5:.1f}"


def main(pairs):
    for pr in pairs:
        M, N = pr.split(":")
        C, y, P = features(N, "ca1_pyr")
        L, _, _ = features(N, "ec_lv")
        LM, _, _ = features(M, "ec_lv")
        with h5py.File(M) as f:
            g, G = f["stc_lv"], int(f.attrs["n_groups"])
            hg = np.arange(C.shape[1]) % G % P
            pre = g["pre_gid"][:] - int(f["ca1_pyr"].attrs["gid_first"])
            post = g["post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
            wi, wf = g["w_init"][:], g["w_final"][:]
        n = L.shape[1]
        lab = lambda w: np.bincount(post * P + hg[pre], w, minlength=n * P).reshape(n, P).argmax(1)
        drv = lambda w: np.stack([np.bincount(post, w * C[k][pre], minlength=n) for k in range(len(y))])
        share = lambda w, l: (w * (hg[pre] == l[post])).sum() / w.sum()
        lo = np.arange(n) % G % P
        wo = np.where(hg[pre] == lo[post], 2.0 * wi, 0.1 * wi)
        li, ll = lab(wi), lab(wf)
        print(f"{os.path.basename(M)}: CA1 {own(C, hg, y, P)} | drive init {own(drv(wi), li, y, P)} (own share "
              f"{share(wi, li):.2f}), learned {own(drv(wf), ll, y, P)} ({share(wf, ll):.2f}), oracle "
              f"{own(drv(wo), lo, y, P)} ({share(wo, lo):.2f}) | EC LV spikes N {own(L, li, y, P)} M {own(LM, ll, y, P)}")


if __name__ == "__main__":
    main(sys.argv[1:])
