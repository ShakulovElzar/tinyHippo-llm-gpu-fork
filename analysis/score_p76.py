#!/usr/bin/env python3
"""WORKLOG §76 scorer: is the learned EC LII -> EC LV trace necessary? RUN.h5 [...]

Arms (score_reinstate.py, f 0.5 + 0.25 pooled): M learned, N no learning, A = M with the 5% most-changed synapses set
back to 1, R = M with a random 5% set back to 1. Primary: R - A over runs, exact one-sided sign-flip p.
Validity: M - N >= 0.20 with p < 0.01, teacher LOO >= 0.6, EC LII decode >= 0.9, EC LV 0.5-20 Hz (each on >= 6/8 runs).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recall_thin import signflip  # noqa: E402
from score_reinstate import run  # noqa: E402


def arm(r, a, field="acc"):
    v = [v for v in r.values() if isinstance(v, dict) and v["arm"] == a]
    return v[0][field] if v else np.nan


def hz(r, a):
    return [v for k, v in r.items() if k.startswith(a + ":") and k.endswith("Hz f0.5")][0]


def diff(name, d, rng):
    lo, hi = np.percentile(rng.choice(d, (10000, len(d))).mean(1), [2.5, 97.5])
    print(f"{name}: mean {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], positive {(d > 0).sum()}/{len(d)}, "
          f"sign-flip p {signflip(d):.4f}")
    return d.mean(), signflip(d)


if __name__ == "__main__":
    res, mp = [], []
    print("run: teacher  EC LII  | M  N  A  R (EC LV, f 0.5 + 0.25) | f0 M A R | Hz M N A R | mPFC M N A R")
    for p in sys.argv[1:]:
        r, m = run(p, verbose=True), run(p, "mpfc", (40, 70), False)
        res.append(r)
        mp.append(m)
        print(f"{os.path.basename(p)}: {r['teacher']:.2f}  {r['ec_lii']:.2f}  | "
              + "  ".join(f"{arm(r, a):.2f}" for a in "MNAR") + " | "
              + "  ".join(f"{arm(r, a, 'f0'):.2f}" for a in "MAR") + " | "
              + "  ".join(f"{hz(r, a):.1f}" for a in "MNAR") + " | "
              + "  ".join(f"{arm(m, a):.2f}" for a in "MNAR"), flush=True)
    if len(res) > 1:
        rng = np.random.default_rng(0)
        g = lambda a, rr=res: np.array([arm(r, a) for r in rr])
        print("\nPrimary")
        ra, ra_p = diff("R - A", g("R") - g("A"), rng)
        print("Validity")
        mn, mn_p = diff("M - N", g("M") - g("N"), rng)
        n = len(res)
        print(f"teacher LOO >= 0.6: {sum(r['teacher'] >= 0.6 for r in res)}/{n}; "
              f"EC LII decode >= 0.9: {sum(r['ec_lii'] >= 0.9 for r in res)}/{n}; "
              f"EC LV 0.5-20 Hz in M and N: {sum(all(0.5 <= hz(r, a) <= 20 for a in 'MN') for r in res)}/{n}")
        print("Descriptive")
        diff("M - R", g("M") - g("R"), rng)
        diff("A - N", g("A") - g("N"), rng)
        diff("mPFC R - A", g("R", mp) - g("A", mp), rng)
        verdict = ("trace necessary" if ra >= 0.20 and ra_p < 0.01 else
                   "not necessary at 5%" if ra < 0.10 else "partial")
        valid = mn >= 0.20 and mn_p < 0.01
        print(f"\nVerdict: {verdict}; validity M - N rule {'met' if valid else 'NOT met'} "
              f"(check the per-run validity counts above: each needs >= 6/8)")
