#!/usr/bin/env python3
"""WORKLOG §75: does STC capture on CA1 -> EC LII change the memory after the cut?
Per seed: M - N in arm C (capture) and arm B (blocked), D = (M - N)_C - (M - N)_B, §68 validity, L at the cut, captures;
§68 run (STC off) as a descriptive third column. Then the pre-registered rules on D (exact sign-flip, bootstrap CI).
Usage: score_p75.py [SEED ...]   (default 606 ... 1313; files out/em/p75_{C,B}_sSEED.h5 and out/em/p68_sSEED.h5)"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import run, signflip  # noqa: E402

seeds = sys.argv[1:] or ["606", "707", "808", "909", "1010", "1111", "1212", "1313"]


def mn(r):
    acc = {v["arm"]: v["acc"] for v in r.values() if isinstance(v, dict)}
    return acc["M"] - acc["N"], acc


def hz(r):
    return [v for k, v in r.items() if k.endswith("Hz f0.5")]


D, rows = [], []
print("seed | arm | teacher | sleep teacher | EC LII | EC LV Hz | M | N | S | M - N | L | captured")
for s in seeds:
    d = {}
    for a, p in (("C", f"out/em/p75_C_s{s}.h5"), ("B", f"out/em/p75_B_s{s}.h5"), ("68", f"out/em/p68_s{s}.h5")):
        r = run(p, verbose=True)
        x, acc = mn(r)
        d[a] = x
        L = cap = np.nan
        with h5py.File(p) as f:
            if "stc" in f and a != "68":
                w = f["stc/w_final"][:]
                L, cap = float(np.mean(np.abs(w - 0.3)) / 0.3), int(f["stc/ltp_mask"][:].sum())
        h = hz(r)
        print(f"{s} | {a} | {r['teacher']:.2f} | {r.get('sleep_teacher', np.nan):.2f} | {r['ec_lii']:.2f} | "
              f"{min(h):.1f}-{max(h):.1f} | {acc['M']:.2f} | {acc['N']:.2f} | {acc['S']:.2f} | {x:+.2f} | {L:.3f} | {cap}")
    D.append(d["C"] - d["B"])
    rows.append(d)
D = np.array(D)
rng = np.random.default_rng(0)
lo, hi = np.percentile(rng.choice(D, (10000, len(D))).mean(1), [2.5, 97.5])
p = signflip(D)
print(f"\nD = (M-N)_C - (M-N)_B: mean {D.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], positive {(D > 0).sum()}/{len(D)}, "
      f"sign-flip p {p:.4f}")
for a in ("C", "B", "68"):
    v = np.array([r[a] for r in rows])
    print(f"M - N arm {a}: mean {v.mean():+.3f}, positive {(v > 0).sum()}/{len(v)}, sign-flip p {signflip(v):.4f}")
if D.mean() >= 0.10 and p < 0.01:
    print("VERDICT: capture helps memory")
elif D.mean() <= -0.10 and p < 0.01:
    print("VERDICT: capture hurts memory")
else:
    print("VERDICT: no effect shown" + (", bounded (CI inside +-0.15)" if lo > -0.15 and hi < 0.15 else ""))
