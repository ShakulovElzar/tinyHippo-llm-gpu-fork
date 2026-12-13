#!/usr/bin/env python3
"""WORKLOG 123: synaptic tagging and capture on EC LII -> EC LV, learned again from the recorded spikes of a sleep run (the synapses are silent in sleep, so this is
exact, as in relearn.py). The same steps as LIILVHook.learn with --lii-lv-eltp-tau in replay_scaled.py: the change of a synapse decays, only a captured one stays.
  relearn_stc.py check RUN.h5 ...                          runs that were simulated with STC: the saved weights must come out again
  relearn_stc.py RUN.h5 OUT.h5 TAU_MS PRP_THRESHOLD GAP_MS  a copy of RUN with the weights GAP_MS after the last sleep event (threshold 0 = capture blocked)"""
import os, shutil, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts

TAG_TAU = 2000.0


def learn(f, tau, thr, gap):
    """Weights `gap` ms after the last learning event, and which synapses are captured. PRP level 1 for every fact."""
    g = f["lii_lv"]; U, eta, T = int(g.attrs["learn_until"]), float(g.attrs["eta"]), float(f.attrs["epoch_ms"])
    X, Y = counts(f, "ec_lii", tuple(g.attrs["win_pre"])), counts(f, "ec_lv", tuple(g.attrs["win_post"]))
    i = g["pre_gid"][:].astype(np.int64) - int(f["ec_lii"].attrs["gid_first"]); j = g["post_gid"][:].astype(np.int64) - int(f["ec_lv"].attrs["gid_first"])
    w, done, tag_t, prp, mx, my = np.ones(len(i)), np.zeros(len(i), bool), np.full(len(i), -1e18), np.zeros(Y.shape[1]), X[0].copy(), Y[0].copy()
    for e in range(U):
        x, y, t = X[e], Y[e], e * T
        if e: w[~done] = 1 + (w[~done] - 1) * np.exp(-T / tau)
        old = w; ex, ey = x - mx, y - my
        w = np.clip(w + eta * (ex - ex.mean())[i] * (ey - ey.mean())[j], 0.1, 1.9)
        mx += 0.1 * (x - mx); my += 0.1 * (y - my)
        tag_t[(w > old) & (x[i] > 0) & (y[j] > 0)] = t
        prp[y > 0] += 1
        if thr > 0: done |= (t - tag_t <= TAG_TAU) & (prp[j] >= thr)
    w[~done] = 1 + (w[~done] - 1) * np.exp(-gap / tau)
    return w, done


if __name__ == "__main__":
    if sys.argv[1] == "check":
        for p in sys.argv[2:]:
            with h5py.File(p) as f:
                a = f["lii_lv"].attrs; gap = (int(a["lesion_at"]) - int(a["learn_until"]) + 1) * float(f.attrs["epoch_ms"]) - float(f.attrs["swr_fwd_start"])
                w, done = learn(f, a["eltp_tau"], a["prp_threshold"], gap); saved = f["lii_lv/ltp_M"][:].astype(bool)
                print(f"{os.path.basename(p)}: largest weight difference {np.abs(w - f['lii_lv/w_M'][:]).max():.1e}, gap {gap:.0f} ms, captured {done.sum()} (saved {saved.sum()}, different {(done != saved).sum()})")
    else:
        src, dst = sys.argv[1:3]; tau, thr, gap = map(float, sys.argv[3:6])
        with h5py.File(src) as f: w, done = learn(f, tau, thr, gap); full = np.abs(f["lii_lv/w_M"][:] - 1).mean()
        shutil.copy(src, dst)
        with h5py.File(dst, "a") as f: f["lii_lv/w_M"][...] = w; f["lii_lv"].attrs.update(eltp_tau=tau, prp_threshold=thr)
        print(f"{os.path.basename(dst)}: captured {done.mean():.3f} of the synapses, mean |w - 1| {np.abs(w - 1).mean():.4f} (without decay {full:.4f})")
