#!/usr/bin/env python3
"""WORKLOG §81: does a per-pattern modulator on EC LII -> EC LV capture make the high pattern better remembered after the
cut? Files out/em/{PREFIX}_{C,B}_sSEED.h5. Per seed and arm: accuracy per true pattern (cue fractions > 0, the §67 match),
Delta = [M(h) - mean M(low)] - [N(h) - mean N(low)], D = Delta_C - Delta_B; captures per EC LV cell label.
Usage: score_p81.py [--sleep-ref] [--prefix P] [--pilot] [SEED ...]   (h = seed position % 3 in the default list; --pilot: seed 202, h 0)"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match, signflip  # noqa: E402
from decode_identity import loo_acc  # noqa: E402

SEEDS = ["606", "707", "808", "909", "1010", "1111", "1212", "1313"]


def per_pattern(path):
    with h5py.File(path) as f:
        a = f["lii_lv"].attrs
        L, U, W = int(a["lesion_at"]), int(a["learn_until"]), [w.split(":")[0] for w in a["arms"].split(",")]
        y, P, G = np.asarray(f.attrs["epoch_pattern"]), int(f.attrs["n_patterns"]), int(f.attrs["n_groups"])
        arm, frac = f["lii_lv/arm_of_epoch"][:], f["cue/frac"][:]
        A, B = counts(f, "ec_lv", (30, 50)), counts(f, "ec_lv", (0, 120))
        hz = counts(f, "ec_lv", (0, 120)).mean(1) / 0.12
        w = f["lii_lv/w_M"][:].astype(float)
        post = f["lii_lv/post_gid"][:] - int(f["ec_lv"].attrs["gid_first"])
        cap = f["lii_lv/ltp_M"][:].astype(bool) if "ltp_M" in f["lii_lv"] else np.zeros(len(w), bool)
    tm = np.arange(U) if SLEEP_REF else np.arange(U, L)   # --sleep-ref: template from the sleep (teaching) blocks, §88
    T = np.stack([A[tm][y[tm] == p].mean(0) for p in range(P)])
    out = dict(teacher=loo_acc(A[:L], y[:L], P), L=float(np.mean(np.abs(w - 1))))
    lab = post % G % P
    out["cap_share"] = [float(cap[lab == p].mean()) for p in range(P)]
    out["n_cap"] = int(cap.sum())
    for k, n in enumerate(W):
        te = np.flatnonzero((np.arange(len(y)) >= L) & (arm == k) & (frac > 0))
        pr = match(B[te], T).argmax(1)
        out[n] = np.array([np.mean(pr[y[te] == p] == p) for p in range(P)])
        out[n + " Hz"] = float(hz[te].mean())
    return out


def delta(r, h):
    lo = [p for p in range(len(r["M"])) if p != h]
    return (r["M"][h] - r["M"][lo].mean()) - (r["N"][h] - r["N"][lo].mean())


args = sys.argv[1:]
prefix, pilot = "p81", False
SLEEP_REF = "--sleep-ref" in args
args = [a for a in args if a != "--sleep-ref"]
if args[:1] == ["--prefix"]:
    prefix, args = args[1], args[2:]
if args[:1] == ["--pilot"]:
    pilot, args = True, args[1:]
seeds = ["202"] if pilot else (args or SEEDS)
DC, DB, DD = [], [], []
print("seed | h | arm | teacher | M per pattern | N per pattern | M - N | Delta | L | captures | capture share per label | Hz M/N")
for i, s in enumerate(seeds):
    h = 0 if pilot else SEEDS.index(s) % 3 if s in SEEDS else i % 3
    d = {}
    for a in "CB":
        r = per_pattern(f"out/em/{prefix}_{a}_s{s}.h5")
        d[a] = delta(r, h)
        print(f"{s} | {h} | {a} | {r['teacher']:.2f} | {np.round(r['M'], 2)} | {np.round(r['N'], 2)} | "
              f"{r['M'].mean() - r['N'].mean():+.2f} | {d[a]:+.2f} | {r['L']:.3f} | {r['n_cap']} | "
              f"{np.round(r['cap_share'], 3)} | {r['M Hz']:.1f}/{r['N Hz']:.1f}")
    DC.append(d["C"]); DB.append(d["B"]); DD.append(d["C"] - d["B"])
if len(seeds) > 1:
    rng = np.random.default_rng(0)
    for name, v in (("Delta_C", DC), ("Delta_B", DB), ("D", DD)):
        v = np.array(v)
        lo, hi = np.percentile(rng.choice(v, (10000, len(v))).mean(1), [2.5, 97.5])
        print(f"{name}: mean {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], positive {(v > 0).sum()}/{len(v)}, "
              f"sign-flip p {signflip(v):.4f}")
    dc, dd = np.array(DC), np.array(DD)
    pc, pd = signflip(dc), signflip(dd)
    lo, hi = np.percentile(np.random.default_rng(0).choice(dc, (10000, len(dc))).mean(1), [2.5, 97.5])
    if dc.mean() >= 0.15 and pc < 0.01 and dd.mean() >= 0.15 and pd < 0.01:
        print("VERDICT: the modulator gates memory through capture")
    elif dc.mean() >= 0.15 and pc < 0.01:
        print("VERDICT: the high fact is better, link to capture not shown")
    else:
        print("VERDICT: no effect shown" + (", bounded" if lo > -0.15 and hi < 0.15 else ""))
