#!/usr/bin/env python3
"""Replay rho in every block, not only the first. RUN.h5 [...]

The stats/rho_fwd and stats/rho_rev attrs (and the run summary) score only the first block's SWR windows (absolute
300-420 / 600-720 ms). This scores each block's windows the same way (Spearman rho of CA3 SUP group index vs mean spike
time, SWR window only, only the block's own pattern groups g = p, p + P, ...) and reports the median and how many blocks pass |rho| > 0.5 with the expected sign.
"""
import sys

import h5py
import numpy as np
from scipy.stats import spearmanr

for p in sys.argv[1:]:
    with h5py.File(p) as f:
        if "ca3_sup" not in f or "spk_times" not in f["ca3_sup"]:
            print(p, "no CA3 SUP spikes"); continue
        g = f["ca3_sup"]; G = int(f.attrs["n_groups"]); E = float(f.attrs["epoch_ms"]); nb = int(f.attrs["n_epochs"])
        ids = g["group_ids"][:]; t, s = g["spk_times"][:], g["spk_senders"][:]
        P = int(f.attrs.get("n_patterns", 1)); y = np.asarray(f.attrs.get("epoch_pattern", np.zeros(nb, int)))
        st = dict(f["stats"].attrs) if "stats" in f else {}
        wins = {nm: (float(f.attrs[f"swr_{nm}_start"]), float(f.attrs[f"swr_{nm}_stop"])) for nm in ("fwd", "rev")}
    gl = np.full(max(int(s.max()), int(ids.max())) + 1, -1)
    for k in range(G):
        gl[ids[k]] = k
    line = [f"{p.split('/')[-1]} ({nb} blocks):"]
    for nm, sign in (("fwd", 1), ("rev", -1)):
        a, b = wins[nm]
        if b > E:
            continue
        r = []
        for e in range(nb):
            m = (t >= e * E + a) & (t <= e * E + b)
            k = gl[s[m]]
            grp = list(range(int(y[e]) % P, G, P))
            mt = [t[m][k == j].mean() for j in grp if np.any(k == j)]
            gi = [i for i, j in enumerate(grp) if np.any(k == j)]
            r.append(spearmanr(gi, mt)[0] if len(mt) >= 3 else np.nan)
        r = np.array(r)
        line.append(f"{nm}: block 1 {r[0]:+.2f} (attr {st.get('rho_' + nm, np.nan):+.2f}), median {np.nanmedian(r):+.2f}, "
                    f"pass {np.sum(sign * r > 0.5)}/{nb}")
    print("  ".join(line))
