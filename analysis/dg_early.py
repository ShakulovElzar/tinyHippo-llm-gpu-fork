#!/usr/bin/env python3
"""WORKLOG 130 B, exploratory after the pilot: when does the DG carry the fact? Per 10 ms from 100 ms before the event: active share of EC LII, DG, CA3 SUP; then decoding and S (see dg_separation.py)
in short windows. Usage: dg_early.py RUN.h5 ..."""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts
from decode_identity import loo_acc
for path in sys.argv[1:]:
    with h5py.File(path) as f:
        P, U = int(f.attrs["n_patterns"]), int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]; rep = np.arange(U) // P
        print(os.path.basename(path), "active share per 10 ms, -50 ... +120 ms")
        for k in ("ec_lii", "dg_gc", "ca3_sup"): print(f"  {k}: " + " ".join(f"{(counts(f, k, (t, t + 10))[:U] > 0).mean():.2f}" for t in range(-50, 120, 10)))
        for k in ("ec_lii", "dg_gc", "ca3_sup"):
            for w in ((-100, 0), (0, 10), (0, 20), (0, 30), (0, 50), (50, 120)):
                C = counts(f, k, w)[:U]; m = [np.stack([C[(y == p) & (rep % 2 == h)].mean(0) for p in range(P)]) for h in (0, 1)]; m = [v - v.mean(0) for v in m]
                R = np.array([[np.corrcoef(m[0][a], m[1][b])[0, 1] for b in range(P)] for a in range(P)]); own = np.diag(R).mean(); par = np.mean([R[a, a // 2 * 2 + 1 - a % 2] for a in range(P)])
                print(f"  {k} {w[0]}-{w[1]} ms: decoding {loo_acc(C, y, P):.2f} | active {(C > 0).mean():.3f} | r own {own:+.3f}, partner {par:+.3f}, S {par / own if own > .02 else float('nan'):.2f}")
        for k, w, q in (("ec_lii", (0, 30), .10), ("dg_gc", (0, 30), .03), ("ca3_sup", (0, 30), .10)):      # raw overlap, nothing removed: the share q of most active cells
            C = counts(f, k, w)[:U]; n = C.shape[1]; jit = np.random.default_rng(0).random(n) * 1e-6
            top = [[set(np.argsort(-(C[(y == p) & (rep % 2 == h)].mean(0) + jit))[: int(q * n)]) for p in range(P)] for h in (0, 1)]
            O = np.array([[len(top[0][a] & top[1][b]) for b in range(P)] for a in range(P)]) / int(q * n); pa = np.arange(P) // 2 * 2 + 1 - np.arange(P) % 2; oth = np.ones((P, P), bool); oth[np.arange(P), np.arange(P)] = oth[np.arange(P), pa] = False
            print(f"  {k} {w[0]}-{w[1]} ms, {q:.0%} most active cells, odd against even blocks: overlap with itself {np.diag(O).mean():.2f}, similar fact {O[np.arange(P), pa].mean():.2f}, other facts {O[oth].mean():.2f}, chance {q:.2f}")
