#!/usr/bin/env python3
"""WORKLOG 102: does cortex_probe.py give the same answers as the whole network? CPU against CPU, on the §89 B runs (ring cues).
For each run the cues of its blocks after the cut are asked again on the cortex alone (same cue, same arm, new Poisson noise) and
scored with the sleep template. Usage (repo root): check_cortex_probe.py TMP_DIR RUN.h5 [...]"""
import os, sys
import h5py
import numpy as np
from scipy.stats import ttest_1samp
sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "analysis")]
import cortex_probe, replay_scaled as R
from score_reinstate import counts, match

rows = []
for path in sys.argv[2:]:
    seed = int(path.split("_s")[-1].split(".")[0])
    with h5py.File(path) as f:
        L, U, P = int(f["lii_lv"].attrs["lesion_at"]), int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_patterns"])
        y, arm, mask = f.attrs["epoch_pattern"], f["lii_lv/arm_of_epoch"][:], f["cue/mask"][:]
        A, B2, B5 = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lii", (0, 120)), counts(f, "ec_lv", (0, 120))
    flags = open("hpc/flags/p67.flags").read().split() + f"--post-lesion-arms M:4,N:4 --seed {seed} --cortex-seed {seed} --threads 3".split()
    a = cortex_probe.settings(flags)
    centers = R.assign_place_fields(mask.shape[1], np.random.default_rng(seed + 13))
    te = np.arange(L, len(arm))
    gains = np.stack([R.place_field_gain(centers, y[e] / P, a.place_field_sigma) * mask[e] for e in te])
    out = os.path.join(sys.argv[1], "c_" + os.path.basename(path))
    so = os.dup(1); os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    cortex_probe.ask(path, out, a, gains, y[te])
    sys.stdout.flush(); os.dup2(so, 1)
    with h5py.File(out) as f:
        C2, C5 = counts(f, "ec_lii", (0, 120)), counts(f, "ec_lv", (0, 120))
    T = np.stack([A[:U][y[:U] == p].mean(0) for p in range(P)])
    r = []
    for k in (0, 1):
        m = np.flatnonzero(arm[te] == k)
        full, cort = te[m], U + k * len(te) + m
        acc = [float(np.mean(match(X, T).argmax(1) == y[te[m]])) for X in (B5[full], C5[cort])]
        rr = np.mean([np.corrcoef(B5[i], C5[j])[0, 1] for i, j in zip(full, cort)])
        r += [B2[full].mean() / .12, C2[cort].mean() / .12, B5[full].mean() / .12, C5[cort].mean() / .12, *acc, rr]
    rows.append(r)
    print(f"{os.path.basename(path)} " + " | ".join(f"{n}: EC LII {r[o]:.2f} / {r[o+1]:.2f} Hz, EC LV {r[o+2]:.2f} / {r[o+3]:.2f} Hz, recall {r[o+4]:.2f} / {r[o+5]:.2f}, "
          f"cell r {r[o+6]:.2f}" for n, o in (("M", 0), ("N", 7))), flush=True)
X = np.array(rows)
for n, o in (("M", 0), ("N", 7)):
    for q, i in (("EC LII Hz", 0), ("EC LV Hz", 2), ("recall", 4)):
        d = X[:, o + i + 1] - X[:, o + i]
        print(f"{n} {q}: whole {X[:, o+i].mean():.3f}, cortex alone {X[:, o+i+1].mean():.3f}, difference {d.mean():+.3f} "
              f"(95% CI half-width {1.96 * d.std(ddof=1) / len(d) ** .5:.3f}, p {ttest_1samp(d, 0).pvalue:.2f}, n {len(d)})")
