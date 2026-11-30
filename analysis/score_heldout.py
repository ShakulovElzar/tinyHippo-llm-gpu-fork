#!/usr/bin/env python3
"""Held-out mPFC dw-label z (night report 2026-11-30). Usage: score_heldout.py M.h5:N.h5 [...]

Labels from blocks 0..h-1 only (EC LV preferred pattern from activity, dw of EC LV -> mPFC weights
after epoch h); z on blocks h.. in M and N, same labels. Also prints the registered (circular) version.
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_identity as D  # noqa: E402
from recall_thin import signflip  # noqa: E402


def counts(f, key, nb, ep):
    g = f[key]
    X, _ = D.binned(g["spk_times"][:], g["spk_senders"][:], int(g.attrs["gid_first"]), int(g.attrs["n_cells"]), nb, ep)
    return X.sum(2)


def gz(c, lab, y, lo, P):
    cc = c[lo:]
    M = np.stack([cc[:, lab == k].mean(1) if (lab == k).any() else np.zeros(len(cc)) for k in range(P)], 1)
    z = (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-12)
    return float(np.mean([z[i, y[lo:][i]] for i in range(len(z))]))


def pair(m, n):
    L, N = h5py.File(m, "r"), h5py.File(n, "r")
    nb, P, ep = int(L.attrs["n_epochs"]), int(L.attrs["n_patterns"]), float(L.attrs["epoch_ms"])
    h = nb // 2
    y = np.asarray(D.schedule(L, nb, P))
    assert np.array_equal(y, np.asarray(D.schedule(N, nb, P)))
    clv, cpf = counts(L, "ec_lv", nb, ep), counts(L, "mpfc", nb, ep)
    npf = counts(N, "mpfc", nb, ep)
    a = L["mpfc_assoc"]
    pre = a["pre_gid"][:] - int(L["ec_lv"].attrs["gid_first"])
    post = a["post_gid"][:] - int(L["mpfc"].attrs["gid_first"])
    ew = L["epoch_weights/eclv_mpfc"][:]
    assert np.allclose(ew[-1], a["w_final"][:]), "epoch_weights are not in mpfc_assoc order"

    def label(blocks, w):
        act = clv[:blocks]
        yy = y[:blocks]
        pref = np.stack([act[yy == k].mean(0) for k in range(P)], 1).argmax(1)
        dw = w - a["w_init_arr"][:]
        S, C = np.zeros((cpf.shape[1], P)), np.zeros((cpf.shape[1], P))
        np.add.at(S, (post, pref[pre]), dw)
        np.add.at(C, (post, pref[pre]), 1)
        return np.argmax(np.where(C > 0, S / np.maximum(C, 1), -np.inf), 1)

    out = {}
    for name, lab in (("heldout", label(h, ew[h - 1])), ("circular", label(nb, ew[-1]))):
        out[name] = (gz(cpf, lab, y, h, P), gz(npf, lab, y, h, P))
    return out


if __name__ == "__main__":
    res = {"heldout": [], "circular": []}
    for pr in sys.argv[1:]:
        m, n = pr.split(":")
        r = pair(m, n)
        print(f"{os.path.basename(m)}: " + "  ".join(f"{k} M {v[0]:+.3f} N {v[1]:+.3f} d {v[0] - v[1]:+.3f}" for k, v in r.items()))
        for k, v in r.items():
            res[k].append(v[0] - v[1])
    for k, d in res.items():
        print(f"{k}: mean M - N {np.mean(d):+.3f}, positive {sum(x > 0 for x in d)}/{len(d)}, sign-flip p {signflip(d):.4f}")
