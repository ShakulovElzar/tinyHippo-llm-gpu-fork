#!/usr/bin/env python3
"""Count the connections the model sends to NEST GPU, then stop before Calibrate.

Runs replay_scaled.py with the given flags (use --backend nestgpu). When the backend submits the connection arrays,
prints the total and, per neuron population, the range of connection indices that target it, against 2^24
(NEST GPU reads delays wrongly beyond 2^24 connections: gpu_spike/conn_readback_repro.py).
Usage: count_conns.py REPLAY_SCALED_FLAGS...
"""
import os
import runpy
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import simbackend_nestgpu as B  # noqa: E402

LIMIT = 2 ** 24


def report(src, tgt, w, d):
    n = len(src)
    print(f"[count] total connections {n:,}  (2^24 = {LIMIT:,}; beyond: {max(0, n - LIMIT):,})", flush=True)
    for g in B._S.groups:
        if g.kind != "neuron":
            continue
        idx = np.flatnonzero((tgt >= g.i0) & (tgt < g.i0 + g.n))
        if len(idx):
            print(f"[count] targets GPU {g.i0}..{g.i0 + g.n - 1} ({g.model}, n {g.n:,}): {len(idx):,} conns, "
                  f"indices {idx.min():,}..{idx.max():,}, beyond 2^24: {int(np.sum(idx >= LIMIT)):,}", flush=True)
    raise SystemExit(0)


B._connect_arrays = report
sys.argv = ["replay_scaled.py"] + sys.argv[1:]
runpy.run_path(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "replay_scaled.py"),
               run_name="__main__")
