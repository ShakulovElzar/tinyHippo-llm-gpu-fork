#!/usr/bin/env python3
"""WORKLOG §146: does the CA1 -> EC LII path the model learned in wake (--ca1-ec-cov-eta) carry the fact?
Held-out presentations (epochs from ca1_ec_cov.until to lii_lv.learn_until): the first-wave CA1 spike counts (win_pre of the
learning, 0-30 ms) times the model's own CA1 -> EC LII weights give the drive of each EC LII cell; the top 10% cells are the
predicted pattern. Same enrichment and accuracy as offline_return_path.py (fact = best code overlap, centred over facts).
Control: the same with the build weights w0 (no learning). Also: share of weights at the floor (x0.1) and ceiling (x1.5).
Usage: score_ca1_ec_learned.py RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts

for path in sys.argv[1:]:
    with h5py.File(path) as f:
        g = f["ca1_ec_cov"]
        P, L = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"]); T = int(g.attrs["until"])
        y = np.asarray(f.attrs["epoch_pattern"])
        C1 = counts(f, "ca1_pyr", tuple(g.attrs["win_pre"]))
        pre = g["pre_gid"][:] - int(f["ca1_pyr"].attrs["gid_first"]); post = g["post_gid"][:] - int(f["ec_lii"].attrs["gid_first"])
        w, w0, wi = g["w"][:].astype(float), g["w0"][:].astype(float), float(g.attrs["w_init"])
        n = int(f["ec_lii"].attrs["n_cells"])
        code = np.zeros((P, n), bool)
        for p in range(P): code[p, f[f"ec_codes/{p}"][:]] = True
    te = np.arange(T, L)

    def test(wt):
        D = np.stack([np.bincount(post, weights=wt * C1[t, pre], minlength=n) for t in te])
        top = np.argsort(-D, 1)[:, : n // 10]
        hit = np.stack([code[:, t].mean(1) for t in top]) / code.mean(1)
        return hit[np.arange(len(te)), y[te]].mean(), ((hit - hit.mean(0)).argmax(1) == y[te]).mean()

    (e, a), (e0, a0) = test(w), test(w0)
    print(f"{os.path.basename(path)} F {P}: learned on {T} epochs, tested on {len(te)}; accuracy {a:.2f} "
          f"(build weights {a0:.2f}, chance {1 / P:.2f}); enrichment {e:.2f} (build {e0:.2f}, best {1 / code.mean():.2f}); "
          f"w/w_init mean {w.mean() / wi:.2f}, at floor {(w <= 0.1 * wi + 1e-6).mean():.2f}, at ceiling {(w >= 1.5 * wi - 1e-6).mean():.2f}")
