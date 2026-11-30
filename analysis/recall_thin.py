#!/usr/bin/env python3
"""v1 recall (decode_table's decoder) of learning (M) against its twin (N), with rate matching.

    recall_thin.py M.h5:N.h5 [...]       (night report 2026-11-30, experiment Y)

The arm with more spikes in the SWR windows of a stage is thinned (binomial, per cell and block) to the
other arm's total count, 50 draws; recall is the mean over draws. Prints raw and rate-matched recall per
pair, and over pairs the mean M - N with a one-sided exact sign-flip p (M > N).
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_v2 import features  # noqa: E402

DRAWS = 50


def recall(F, y, P):
    """Mean diagonal of the LOO nearest-centroid table, as llm/backends/tinyhippo.decode_table."""
    F = F - F.mean(1, keepdims=True)
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    T = np.zeros((P, P))
    for i in range(len(y)):
        rest = np.arange(len(y)) != i
        cen = np.stack([F[rest & (y == c)].mean(0) for c in range(P)])
        cen = cen - cen.mean(1, keepdims=True)
        T[y[i], int(np.argmax(cen @ F[i] / (np.linalg.norm(cen, axis=1) + 1e-12)))] += 1
    return float(np.trace(T / T.sum(1, keepdims=True)) / P)


def thin(F, p, rng, y, P):
    if p >= 1:
        return recall(F, y, P)
    return float(np.mean([recall(rng.binomial(F.astype(int), p).astype(float), y, P) for _ in range(DRAWS)]))


def signflip(d):
    d = np.asarray(d)
    null = [np.mean(d * s) for s in itertools.product((1, -1), repeat=len(d))]
    return float(np.mean(np.array(null) >= d.mean() - 1e-12))


def main(pairs):
    for st in ("ec_lv", "mpfc"):
        raw, mat = [], []
        for pr in pairs:
            m, n = pr.split(":")
            (Fm, y, P), (Fn, yn, _) = features(m, st), features(n, st)
            rng = np.random.default_rng(0)
            r = Fn.sum() / Fm.sum()
            rm, rn = recall(Fm, y, P), recall(Fn, yn, P)
            tm, tn = thin(Fm, r, rng, y, P), thin(Fn, 1 / r, rng, yn, P)
            raw.append(rm - rn)
            mat.append(tm - tn)
            print(f"{st} {os.path.basename(m)}: raw M {rm:.2f} N {rn:.2f}  rate-matched M {tm:.2f} N {tn:.2f}  spikes N/M {r:.2f}")
        for lab, d in (("raw", raw), ("rate-matched", mat)):
            print(f"{st} {lab}: mean M - N {np.mean(d):+.3f}, positive {sum(x > 0 for x in d)}/{len(d)}, sign-flip p {signflip(d):.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
