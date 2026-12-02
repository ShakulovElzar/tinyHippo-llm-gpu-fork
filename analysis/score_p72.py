#!/usr/bin/env python3
"""WORKLOG §72 scorer: lasting CA1 -> EC LII weight change and replay per arm. Usage: score_p72.py SEED [SEED ...]
Reads out/em/p72_{A0,A1,B0,B1}_sSEED.{h5,stc.npz}. L = mean |w_settled - w_init| / w_init over plastic synapses.
w_settled is the weight after all E-LTP has decayed: w for captured synapses (they do not decay), w_perm for the
others (decay arms); w itself in no-decay arms (every change is permanent). w_perm of a captured synapse is NOT used:
it stores the pre-clip value at capture (can exceed the ceiling) and is never read again by the model."""
import os
import subprocess
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))


def lasting(npz):
    d = np.load(npz)
    w = np.where(d["ltp_done"], d["w"], d["w_perm"]) if np.isfinite(d["w_perm"]).all() else d["w"]
    p = d["plastic"]
    return float(np.mean(np.abs(w[p] - d["w_init"])) / d["w_init"]), float(np.mean(np.abs(d["w"][p] - d["w_init"])) / d["w_init"]), int(d["ltp_done"].sum())


def replay(h5):
    out = subprocess.run([sys.executable, os.path.join(here, "replay_all_blocks.py"), h5], capture_output=True, text=True).stdout
    med = [float(x.split("median ")[1].split(",")[0]) for x in out.split("  ") if "median" in x]
    return med


for s in sys.argv[1:]:
    r = {}
    for a in ("A0", "A1", "B0", "B1"):
        f = f"out/em/p72_{a}_s{s}"
        if os.path.exists(f + ".stc.npz"):
            r[a] = lasting(f + ".stc.npz") + (replay(f + ".h5"),)
    for a, (L, tot, nltp, rep) in r.items():
        print(f"s{s} {a}: lasting L {L:.4f}  total change {tot:.4f}  L-LTP synapses {nltp:,}  replay median fwd / rev {rep}")
    if "B0" in r and "B1" in r:
        q = r["B1"][0] / max(r["B0"][0], 1e-12)
        d = max(abs(x - y) for x, y in zip(r["B0"][3], r["B1"][3])) if r["B0"][3] and r["B1"][3] else np.nan
        print(f"s{s} decay arms: L(B1)/L(B0) {q:.3f} (rule <= 0.2)  replay median difference {d:.2f} (rule <= 0.1)")
    if "A0" in r and "A1" in r:
        print(f"s{s} no-decay arms (descriptive): L(A1)/L(A0) {r['A1'][0] / max(r['A0'][0], 1e-12):.3f}")
