#!/usr/bin/env python3
"""Recall decoder v3 (night report 2026-11-30): cycle-centred features, leave one cycle out.

    decode_v3.py [--stage ec_lv|mpfc|both] [--perm 1000] RUN.h5 [RUN2.h5 ...]

Blocks form cycles of P consecutive blocks (each pattern once). Per cycle, each cell's mean over
the cycle is subtracted (removes slow drift). Then as decode_table (v1): per block, centre over
cells and scale to unit length; nearest centroid by correlation. Leave one cycle out. Null: labels
permuted within each cycle. Also prints the drift diagnostic: mean correlation of raw block vectors
at lag 1 and at lag P.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_v2 import features  # noqa: E402


def unit(F):
    F = F - F.mean(1, keepdims=True)
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)


def prepare(F, y, P):
    nc = len(y) // P
    F, y = F[:nc * P], y[:nc * P]
    cyc = np.repeat(np.arange(nc), P)
    for c in range(nc):
        if sorted(y[cyc == c]) != list(range(P)):
            raise SystemExit("schedule is not cyclic: each cycle must hold every pattern once")
    G = F.reshape(nc, P, -1)
    G = (G - G.mean(1, keepdims=True)).reshape(nc * P, -1)
    return unit(G), y, cyc


def recall(U, y, cyc, P):
    right = 0
    for c in np.unique(cyc):
        tr, te = cyc != c, np.flatnonzero(cyc == c)
        cen = np.stack([U[tr & (y == q)].mean(0) for q in range(P)])
        cen = cen - cen.mean(1, keepdims=True)
        cen /= np.linalg.norm(cen, axis=1, keepdims=True) + 1e-12
        right += int(np.sum(np.argmax(U[te] @ cen.T, 1) == y[te]))
    return right / len(y)


def drift(F, P):
    U = unit(F)
    lag = lambda k: float(np.mean(np.sum(U[:-k] * U[k:], 1)))
    return lag(1), lag(P)


def score(path, stage, n_perm, rng):
    F, y, P = features(path, stage)
    U, yc, cyc = prepare(F, y, P)
    real = recall(U, yc, cyc, P)
    null = []
    for _ in range(n_perm):
        yp = yc.copy()
        for c in np.unique(cyc):
            m = cyc == c
            yp[m] = rng.permutation(yp[m])
        null.append(recall(U, yp, cyc, P))
    null = np.array(null)
    p = (np.sum(null >= real) + 1) / (n_perm + 1)
    return real, 1 / P, p, drift(F, P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="both")
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    stages = ("ec_lv", "mpfc") if a.stage == "both" else (a.stage,)
    for path in a.runs:
        out = []
        for st in stages:
            real, chance, p, (l1, lP) = score(path, st, a.perm, np.random.default_rng(0))
            out.append(f"{st} {real:.2f} (chance {chance:.2f}, p {p:.3f}; lag1 {l1:.3f} lagP {lP:.3f})")
        print(f"{os.path.basename(path)}: " + "  ".join(out), flush=True)


if __name__ == "__main__":
    main()
