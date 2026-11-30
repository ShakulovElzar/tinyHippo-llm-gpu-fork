#!/usr/bin/env python3
"""WORKLOG §65 offline (exploratory): how reliable must a CA1 cell be for the covariance rule to reach share 0.63?

Surrogate CA1 as in offline_teacher.py: per cell and block, mean x home-group gain (measured) plus Gaussian residuals of
the measured SD. Two knobs: gain x g (pattern contrast) and residual SD x q (noise). Perfect teacher, rule as in the model
(running means alpha 0.1, population-centred, clip 0.1..1.9). Reports own share after n blocks, best eta, and the mean
split-half r that the surrogate cells would show over 12 + 12 blocks (measured: 0.11 / 0.12 / 0.06).
Usage: offline_reliability.py SEED...
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline_teacher import wincounts  # noqa: E402

NLV = 3000        # EC LV cells used (subsample, speed)
ETAS = (0.02, 0.05, 0.1, 0.2)
BLOCKS = (24, 48, 96, 192)


def load(s):
    with h5py.File(f"out/em/gpu/N48g12_s{s}.h5") as f:
        B = wincounts(f, "ca1_pyr").sum(1)
        G = int(f.attrs["n_groups"])
    with h5py.File(f"out/em/gpu/M51g12_s{s}.h5") as f:
        g = f["stc_lv"]
        pre = g["pre_gid"][:] - int(f["ca1_pyr"].attrs["gid_first"])
        post = g["post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
    k = post < NLV
    return B, G, pre[k], post[k]


def surrogate(B, G, y, rng, g, q):
    """Counts (blocks x 2 windows x cells) for schedule y."""
    yb = np.arange(len(B)) % 3
    hg = np.arange(B.shape[1]) % G
    m = B.mean(0)
    gain = np.array([[B[yb == p][:, hg == k].mean() / B[:, hg == k].mean() for k in range(G)] for p in range(3)])
    gain = 1 + g * (gain - 1)
    sd = q * np.sqrt(np.mean([B[yb == p].var(0, ddof=1).mean() for p in range(3)]))
    mu = gain[y][:, hg] * m
    return np.stack([np.clip(mu / 2 + rng.normal(0, sd / np.sqrt(2), mu.shape), 0, None) for _ in range(2)], 1).astype(np.float32)


def split_r(C, y):
    B = C.sum(1)
    h = len(y) // 2
    pref = [np.stack([B[:h][y[:h] == p].mean(0) for p in range(3)]), np.stack([B[h:][y[h:] == p].mean(0) for p in range(3)])]
    d = [(a - a.mean(0)) - (a - a.mean(0)).mean(1, keepdims=True) for a in pref]
    return np.corrcoef(d[0].ravel(), d[1].ravel())[0, 1]


def learn(C, y, pre, post, hg3, eta, rng, marks):
    n = NLV
    lab = np.arange(n) % 3
    own = hg3[pre] == lab[post]
    w = np.ones(len(pre))
    mx = my = None
    out = {}
    for b in range(len(y)):
        for k in range(2):
            x = C[b, k]
            t = rng.poisson(np.where(lab == y[b], 2.0, 0.0)).astype(float)
            if mx is None:
                mx, my = x.astype(float).copy(), np.full(n, 2 / 3)
            ex, et = x - mx, t - my
            ex, et = ex - ex.mean(), et - et.mean()
            w = np.clip(w + eta * ex[pre] * et[post], 0.1, 1.9)
            mx += 0.1 * (x - mx)
            my += 0.1 * (t - my)
        if b + 1 in marks:
            out[b + 1] = (w * own).sum() / w.sum()
    return out


def main(seeds):
    for s in seeds:
        B, G, pre, post = load(s)
        hg3 = np.arange(B.shape[1]) % G % 3
        for g, q in ((1, 1), (1, .5), (1, .25), (2, 1), (3, 1), (2, .5), (3, .5)):
            rng = np.random.default_rng(7)
            y24 = np.arange(24) % 3
            r = split_r(surrogate(B, G, y24, rng, g, q), y24)
            y = np.arange(max(BLOCKS)) % 3
            C = surrogate(B, G, y, rng, g, q)
            best = {n: 0 for n in BLOCKS}
            for eta in ETAS:
                for n, v in learn(C, y, pre, post, hg3, eta, np.random.default_rng(1), BLOCKS).items():
                    best[n] = max(best[n], v)
            print(f"s{s} contrast x{g} noise x{q}: split-half r {r:.2f} | own share " +
                  "  ".join(f"{n} bl {best[n]:.2f}" for n in BLOCKS), flush=True)
            del C


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]])
