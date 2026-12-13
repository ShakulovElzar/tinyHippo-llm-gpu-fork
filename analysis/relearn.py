#!/usr/bin/env python3
"""WORKLOG 106: learn the EC LII -> EC LV weights again from the recorded spikes of a sleep run, with another learning window of EC LV and/or
another learning rate.
Exact, not a model: the synapses are silent during sleep (WORKLOG 67), so the weights do not change the spikes that teach them.
Control: with the window of the run itself the saved weights must come out again.  Usage: relearn.py RUN.h5 OUT.h5 FROM_MS TO_MS [ETA]"""
import os, shutil, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts


def learn(f, win_post, eta=None, every=True, X=None):
    """Weights after every event, or (every=False) only the last ones, as one row. X: other EC LII spike counts than the recorded ones (WORKLOG 120)."""
    g = f["lii_lv"]; U = int(g.attrs["learn_until"]); eta = float(g.attrs["eta"]) if eta is None else eta
    X = counts(f, "ec_lii", tuple(g.attrs["win_pre"])) if X is None else X
    Y = counts(f, "ec_lv", tuple(win_post))
    i = g["pre_gid"][:].astype(np.int64) - int(f["ec_lii"].attrs["gid_first"]); j = g["post_gid"][:].astype(np.int64) - int(f["ec_lv"].attrs["gid_first"])
    w, mx, my, out = np.ones(len(i)), X[0].astype(float), Y[0].astype(float), []
    for x, y in zip(X[:U].astype(float), Y[:U].astype(float)):
        ex, ey = x - mx, y - my
        w = np.clip(w + eta * (ex - ex.mean())[i] * (ey - ey.mean())[j], 0.1, 1.9)
        mx += 0.1 * (x - mx); my += 0.1 * (y - my); out = [*out, w] if every else [w]
    return np.array(out)


if __name__ == "__main__":
    src, dst, a, b = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    with h5py.File(src) as f:
        own = learn(f, f["lii_lv"].attrs["win_post"]); err = np.abs(own[-1] - f["lii_lv/w_M"][:]).max()
        print(f"control, window of the run: largest difference to the saved weights {err:.2e}"); assert err < 1e-3
        eta = float(sys.argv[5]) if len(sys.argv) > 5 else float(f["lii_lv"].attrs["eta"]); W = learn(f, (a, b), eta)
    shutil.copy(src, dst)
    with h5py.File(dst, "a") as f:
        f["lii_lv/w_M"][...] = W[-1]; f["epoch_weights/lii_lv_M"][...] = W; f["lii_lv"].attrs["win_post"] = [a, b]; f["lii_lv"].attrs["eta"] = eta
    print(f"{dst}: learned with EC LV {a:g}-{b:g} ms, eta {eta:g}, at the limits {np.mean((W[-1] < 0.11) | (W[-1] > 1.89)):.2f}, mean |w - 1| {np.abs(W[-1] - 1).mean():.3f} (run itself {np.abs(own[-1] - 1).mean():.3f})")
