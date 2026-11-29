#!/usr/bin/env python3
"""Recall decoder v2 (WORKLOG §61): leave one block out, cell selection inside each training fold.

    decode_v2.py [--stage ec_lv|mpfc|both] [--perm 1000] RUN.h5 [RUN2.h5 ...]

Features: per-block SWR-window spike counts per cell (as llm/backends/tinyhippo.decode_table).
For each left-out block, on the training blocks only: one-way ANOVA F per cell across patterns,
keep the top 10% of cells, z-score them with the training mean and SD, nearest centroid by
correlation. Null: block labels permuted and the whole procedure repeated.
Prints recall (fraction of blocks decoded right), chance 1/P, and the permutation p.
"""
import argparse
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_identity as D  # noqa: E402

FRAC = 0.10


def features(path, stage):
    with h5py.File(path, "r") as f:
        nb, P, ep = int(f.attrs["n_epochs"]), int(f.attrs["n_patterns"]), float(f.attrs["epoch_ms"])
        y = np.asarray(D.schedule(f, nb, P))
        g = f[stage]
        X, _ = D.binned(g["spk_times"][:], g["spk_senders"][:], int(g.attrs["gid_first"]),
                        int(g.attrs["n_cells"]), nb, ep)
    return X.sum(2).astype(np.float64), y, P


def recall(F, y, P, frac=FRAC):
    nb, n = F.shape
    k = max(1, int(round(frac * n)))
    right = 0
    for i in range(nb):
        tr = np.arange(nb) != i
        A, a = F[tr], y[tr]
        onehot = (a[:, None] == np.arange(P)[None, :]).astype(float)        # (nb-1, P)
        cnt = onehot.sum(0)
        ok = cnt > 0
        mu = (onehot.T @ A)[ok] / cnt[ok, None]                             # (P_ok, n)
        g = A.mean(0)
        between = (cnt[ok, None] * (mu - g) ** 2).sum(0) / max(ok.sum() - 1, 1)
        resid = A - (onehot[:, ok] @ mu)
        within = (resid ** 2).sum(0) / max(len(a) - ok.sum(), 1)
        Fstat = np.where(within > 0, between / np.maximum(within, 1e-12), 0.0)
        top = np.argsort(-Fstat, kind="stable")[:k]
        m, s = A[:, top].mean(0), A[:, top].std(0) + 1e-9
        cen = (mu[:, top] - m) / s
        x = (F[i, top] - m) / s
        cen = cen - cen.mean(1, keepdims=True)
        x = x - x.mean()
        r = cen @ x / (np.linalg.norm(cen, axis=1) * np.linalg.norm(x) + 1e-12)
        right += int(np.flatnonzero(ok)[np.argmax(r)] == y[i])
    return right / nb


def score(path, stage, n_perm, rng):
    F, y, P = features(path, stage)
    real = recall(F, y, P)
    null = np.array([recall(F, rng.permutation(y), P) for _ in range(n_perm)])
    p = (np.sum(null >= real) + 1) / (n_perm + 1)
    return real, 1 / P, p, null.mean()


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
            real, chance, p, nm = score(path, st, a.perm, np.random.default_rng(0))
            out.append(f"{st} {real:.2f} (chance {chance:.2f}, null mean {nm:.2f}, p {p:.3f})")
        print(f"{os.path.basename(path)}: " + "  ".join(out), flush=True)


if __name__ == "__main__":
    main()
