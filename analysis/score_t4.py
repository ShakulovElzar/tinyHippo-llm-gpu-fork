#!/usr/bin/env python3
"""WORKLOG §89 (plan task 4, steps 6-7): recall from the cortex after the cut, cued by question codes.
Templates per fact: EC LV 30-50 ms in the sleep blocks (primary, §89) or, with --wake, in the wake blocks before the cut. A probe block
(EC LV 0-120 ms) is matched to the templates after centring over the probe blocks of the same arm (batch readout).
Answer = best fact; confidence = best - second correlation. Per arm: recall@1 over question probes, AUC of the
confidence between question and off-topic probes, and with --thr T: recall (answered and right) and false recall
(off-topic probes answered). --calibrate prints the threshold that maximises recall - false recall in arm M.
--win A,B: template window in ms (default 30,50; WORKLOG 106).
Usage: score_t4.py [--win A,B] [--wake] [--calibrate | --thr T] RUN.h5 [...]"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_reinstate import counts, match  # noqa: E402


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def run(path, thr=None, wake=False, win=(30, 50)):
    with h5py.File(path) as f:
        a = f["lii_lv"].attrs
        L, U, W = int(a["lesion_at"]), int(a["learn_until"]), [w.split(":")[0] for w in a["arms"].split(",")]
        y, P = np.asarray(f.attrs["epoch_pattern"]), int(f.attrs["n_patterns"])
        arm = f["lii_lv/arm_of_epoch"][:]
        probe, lab = f["ec_cue_codes/probe_of_epoch"][:], f["ec_cue_codes/label"][:]
        A, B = counts(f, "ec_lv", win), counts(f, "ec_lv", (0, 120))
    tm = np.arange(U, L) if wake else np.arange(U)
    T = np.stack([A[tm][y[tm] == p].mean(0) for p in range(P)])
    out = {}
    for k, n in enumerate(W):
        te = np.flatnonzero((np.arange(len(arm)) >= L) & (arm == k) & (probe >= 0))
        S = match(B[te], T)
        srt = np.sort(S, 1)
        pred, gap, l = S.argmax(1), srt[:, -1] - srt[:, -2], lab[probe[te]]
        q = l >= 0
        r = dict(recall1=float(np.mean(pred[q] == l[q])), auc=auc(gap[q], gap[~q]), n_q=int(q.sum()),
                 n_off=int((~q).sum()), gap_q=float(gap[q].mean()), gap_off=float(gap[~q].mean()) if (~q).any() else np.nan,
                 hz=float(B[te].sum(1).mean() / B.shape[1] / 0.12))
        r["best_thr"] = max(sorted(gap), key=lambda t: np.mean((gap[q] >= t) & (pred[q] == l[q])) - np.mean(gap[~q] >= t))
        if thr is not None:
            ans = gap >= thr
            r["recall_thr"] = float(np.mean(ans[q] & (pred[q] == l[q])))
            r["false_recall"] = float(np.mean(ans[~q])) if (~q).any() else np.nan
        out[n] = r
    return out


if __name__ == "__main__":
    args, thr = sys.argv[1:], None
    win = (30, 50)
    if args[:1] == ["--win"]:
        win, args = tuple(float(v) for v in args[1].split(",")), args[2:]
    wake, cal = "--wake" in args, "--calibrate" in args
    args = [a for a in args if a not in ("--wake", "--calibrate")]
    if args[:1] == ["--thr"]:
        thr, args = float(args[1]), args[2:]
    for p in args:
        for n, r in run(p, thr, wake, win).items():
            print(f"{os.path.basename(p)} {n}: recall@1 {r['recall1']:.2f} ({r['n_q']} probes), confidence AUC "
                  f"question vs off-topic {r['auc']:.2f} (gap {r['gap_q']:.3f} / {r['gap_off']:.3f}), EC LV {r['hz']:.1f} Hz"
                  + (f", thr {thr}: recall {r['recall_thr']:.2f}, false recall {r['false_recall']:.2f}" if thr is not None else "") + (f", best threshold {r['best_thr']:.4f}" if cal else ""))
