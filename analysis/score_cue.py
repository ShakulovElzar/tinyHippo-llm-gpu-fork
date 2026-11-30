#!/usr/bin/env python3
"""§64 scorer: recall from a partial cue. Usage: RUN.h5 [...]

Nearest-centroid decoder (as decode_identity.loo_acc) trained on the full-cue blocks, tested on the cue blocks,
per cue fraction. Stage "ec_lii uncued" uses only the EC LII cells that got no pattern drive in that test block:
above chance = the network reactivates the rest of the pattern. p: test labels permuted (5000).
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decode_v2 import features  # noqa: E402


def decode(F, y, P, train, test, keep=None):
    norm = lambda X: (lambda Z: Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12))(X - X.mean(1, keepdims=True))
    out = []
    for i in test:
        k = slice(None) if keep is None else keep[i]
        X = norm(F[:, k][np.r_[train, i]])
        cen = norm(np.stack([X[:-1][y[train] == p].mean(0) for p in range(P)]))
        out.append(int(np.argmax(cen @ X[-1])))
    return np.array(out)


def pval(pred, lab, rng, n=5000):
    obs = np.mean(pred == lab)
    null = np.array([np.mean(pred == rng.permutation(lab)) for _ in range(n)])
    return obs, (np.sum(null >= obs - 1e-12) + 1) / (n + 1)


def main(paths):
    for path in paths:
        with h5py.File(path) as f:
            frac, mask = f["cue/frac"][:], f["cue/mask"][:].astype(bool)
        print(os.path.basename(path))
        rng = np.random.default_rng(0)
        full = np.flatnonzero(frac == 1.0)
        for name, stage in (("ec_lii", "ec_lii"), ("ec_lii uncued", "ec_lii"), ("ca3_sup", "ca3_sup"),
                            ("ca1_pyr", "ca1_pyr"), ("ec_lv", "ec_lv"), ("mpfc", "mpfc")):
            F, y, P = features(path, stage)
            keep = ~mask if "uncued" in name else None
            row = []
            groups = [(f"f {fr:g}", frac == fr) for fr in sorted(set(frac[frac < 1]), reverse=True)]
            groups.append(("f 0.5+0.25", (frac == 0.5) | (frac == 0.25)))
            for lab, sel in groups:
                te = np.flatnonzero(sel)
                if len(te):
                    r, p = pval(decode(F, y, P, full, te, keep), y[te], rng)
                    row.append(f"{lab}: {r:.2f} (p {p:.3f}, n {len(te)})")
            print(f"  {name:14s} " + "  ".join(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
