#!/usr/bin/env python3
"""WORKLOG 124, reported without a rule: both seed sets together (16 seeds), recall per important fact, and the graded margin (right fact - mean of the other nine).
Usage (repository root): importance_16.py   reads out/em/p114_sets.txt and out/em/p119_imp{22,61}_sSEED_q.h5"""
import sys
from pathlib import Path
import h5py, numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "analysis"))
from score_reinstate import counts, unit
from score_p114 import recall, signflip


def margin(path):
    """margin per fact with learning, questions read against the mean off-topic answer"""
    with h5py.File(path) as f:
        U = int(f["lii_lv"].attrs["learn_until"]); y = np.asarray(f.attrs["epoch_pattern"])[:U]; arm = f["lii_lv/arm_of_epoch"][:]; pr = f["ec_cue_codes/probe_of_epoch"][:]
        A, B = counts(f, "ec_lv", (30, 50))[:U], counts(f, "ec_lv", (0, 120)); lab = f["ec_cue_codes/label"][:]
    T = np.stack([A[y == p].mean(0) for p in range(10)]); te = (np.arange(len(pr)) >= U) & (arm == 0) & (pr >= 0); Q, l = B[te], lab[pr[te]]; on = l >= 0
    s = unit(Q[on] - Q[~on].mean(0)) @ unit(T - T.mean(0)).T; l = l[on]; own = s[np.arange(len(l)), l]; m = own - (s.sum(1) - own) / 9
    return np.array([m[l == p].mean() for p in range(10)])


D, F = [], []
for line in open(ROOT / "out/em/p114_sets.txt"):
    s, I, O = line.split(); I, O = ([int(v) for v in x.split(",")] for x in (I, O))
    if s == "202": continue
    e, u = (ROOT / f"out/em/p119_imp{k}_s{s}_q.h5" for k in ("22", "61")); re, ru, me, mu = recall(e), recall(u), margin(e), margin(u)
    D.append([ru["M"][I].mean() - re["M"][I].mean(), ru["M"][O].mean() - re["M"][O].mean(), ru["M"][O].mean() - ru["N"][O].mean(), mu[I].mean() - me[I].mean(), mu[O].mean() - me[O].mean()])
    F += [(re["M"][i], ru["M"][i]) for i in I]; print(s, "important facts:", ", ".join(f"{i}: {re['M'][i]:.2f} -> {ru['M'][i]:.2f}" for i in I), f"| margin {D[-1][3]:+.3f}")
D, F = np.array(D), np.array(F)
for name, sel in (("first 8 seeds (119)", slice(0, 8)), ("new 8 seeds (124)", slice(8, 16)), ("all 16 seeds", slice(0, 16))):
    for k, n in enumerate(("important, recall, uneven - equal", "others, recall, uneven - equal", "others, recall, learning - no learning", "important, margin, uneven - equal", "others, margin, uneven - equal")):
        d = D[sel, k]; print(f"{name} | {n}: {d.mean():+.3f}, above 0 on {(d > 0).sum()}/{len(d)}, p {signflip(d):.5f}")
c = F[:, 1] - F[:, 0]; print(f"important facts one by one: better {(c > 0).sum()}, same {(c == 0).sum()}, worse {(c < 0).sum()} of {len(c)}; recall {F[:, 0].mean():.2f} -> {F[:, 1].mean():.2f}; below 0.5: {(F[:, 0] < .5).sum()} -> {(F[:, 1] < .5).sum()}")
print(f"facts at 0.85 or more in the equal night: {(F[:, 0] >= .85).sum()}, mean change {c[F[:, 0] >= .85].mean():+.2f}; the others: mean change {c[F[:, 0] < .85].mean():+.2f}")
