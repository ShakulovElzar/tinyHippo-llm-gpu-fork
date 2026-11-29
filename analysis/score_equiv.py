#!/usr/bin/env python3
"""Per-stage CPU/GPU equivalence over seed pairs (WORKLOG §58).

    score_equiv.py CPU_s202.h5:GPU_s202.h5 CPU_s303.h5:GPU_s303.h5 ...

Per stage: identity z (score_chain.stage, mean over blocks) per run; d = z_GPU - z_CPU per pair;
mean d with a bootstrap 95% CI over pairs; two-sided sign test; margin = SD of the CPU z values.
Verdict as pre-registered in §58. Descriptive: per-block group contrast
(own-pattern groups - other groups) / all, pooled over blocks and seeds, KS test GPU against CPU.
"""
import os
import sys

import h5py
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_chain import STAGES, stage  # noqa: E402


def run(path):
    f = h5py.File(path, "r")
    P = int(f.attrs["n_patterns"])
    z, con = {}, {}
    for key in STAGES:
        zb, M, sch, _ = stage(f, key)
        own = np.arange(M.shape[1]) % P == np.asarray(sch)[:, None]
        m_own = np.nanmean(np.where(own, M, np.nan), 1)
        m_oth = np.nanmean(np.where(~own, M, np.nan), 1)
        con[key] = (m_own - m_oth) / (M.mean(1) + 1e-12)
        z[key] = float(zb.mean())
    return z, con


def verdict(d, margin):
    rng = np.random.default_rng(0)
    boot = rng.choice(d, (10_000, len(d))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    same = max((d > 0).sum(), (d < 0).sum())
    p_sign = stats.binomtest(int(same), len(d)).pvalue
    if -margin < lo and hi < margin:
        v = "equivalent"
    elif (lo > 0 or hi < 0) and abs(d.mean()) > margin or same == len(d):
        v = "NOT equivalent"
    else:
        v = "undecided"
    return lo, hi, same, p_sign, v


def main(pairs):
    runs = [(run(c), run(g)) for c, g in (p.split(":") for p in pairs)]
    n = len(runs)
    print(f"{n} seed pairs")
    print(f"{'stage':8s} {'CPU z':>16s} {'GPU z':>16s} {'mean d [95% CI]':>24s} {'margin':>7s} "
          f"{'sign':>9s} verdict      contrast KS p")
    first = first_ne = None
    for key in STAGES:
        zc = np.array([c[0][key] for c, _ in runs])
        zg = np.array([g[0][key] for _, g in runs])
        d = zg - zc
        margin = zc.std(ddof=1)
        lo, hi, same, p_sign, v = verdict(d, margin)
        cc = np.concatenate([c[1][key] for c, _ in runs])
        cg = np.concatenate([g[1][key] for _, g in runs])
        ks = stats.ks_2samp(cc, cg).pvalue
        if first is None and v != "equivalent":
            first = key
        if first_ne is None and v == "NOT equivalent":
            first_ne = key
        print(f"{key:8s} {zc.mean():+.3f} ± {zc.std(ddof=1):.3f} {zg.mean():+.3f} ± {zg.std(ddof=1):.3f} "
              f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] {margin:7.3f} {same}/{n} p{p_sign:.2f} "
              f"{v:12s} {cc.mean():+.3f}/{cg.mean():+.3f} p {ks:.3g}")
        print(f"{'':8s} d per pair: " + " ".join(f"{x:+.2f}" for x in d))
    print(f"first stage not shown equivalent: {first or 'none'}; "
          f"first stage NOT equivalent: {first_ne or 'none'}")


if __name__ == "__main__":
    main(sys.argv[1:])
