#!/usr/bin/env python3
"""Build the model on NEST GPU, compare every GPU connection with the host registry, then stop.

For each target population: the GPU connections from the model's sources (cue slots dropped) are read back and the
(source, target, delay) multiset is compared with what the backend asked for (as simbackend_nestgpu._map_rows does,
but counting mismatches instead of stopping). Prints the number of connections, how many differ, and the first few
differing delays. No simulation runs.
Usage: check_model_conns.py REPLAY_SCALED_FLAGS...   (use --backend nestgpu)
"""
import os
import runpy
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import simbackend_nestgpu as B  # noqa: E402

_orig_build = B._build


def check():
    _orig_build()
    reg, S = B._S.conns, B._S
    total = bad_total = 0
    print(f"[check] total host connections {len(reg.src):,}", flush=True)
    for g in S.groups:
        if g.kind != "neuron":
            continue
        t0, t1 = g.i0, g.i0 + g.n - 1
        block = np.flatnonzero((reg.tgt >= t0) & (reg.tgt <= t1))
        if not len(block):
            continue
        srcs = np.unique(reg.src[block])
        ids = B._gpu_conns(B._runs(srcs), [(t0, t1)])
        s, t, d, _w = B._gpu_status(ids)
        keep = np.isin(s, srcs)
        s, t, d = s[keep], t[keep], d[keep]
        ds = np.rint(d / S.dt).astype(np.int64)
        dr = np.rint(B._gpu_delays(reg.src[block], reg.d[block]) / S.dt).astype(np.int64)
        if len(s) != len(block):
            print(f"[check] GPU {t0}..{t1} n {g.n:,}: COUNT differs host {len(block):,} GPU {len(s):,}", flush=True)
            continue
        o_g, o_r = np.lexsort((ds, t, s)), np.lexsort((dr, reg.tgt[block], reg.src[block]))
        diff = ((s[o_g] != reg.src[block][o_r]) | (t[o_g] != reg.tgt[block][o_r]) | (ds[o_g] != dr[o_r]))
        nb = int(diff.sum())
        total += len(block); bad_total += nb
        extra = ""
        if nb:
            i = np.flatnonzero(diff)[:3]
            extra = "  e.g. host (src, tgt, delay steps) / GPU: " + "; ".join(
                f"({reg.src[block][o_r][k]}, {reg.tgt[block][o_r][k]}, {dr[o_r][k]}) / ({s[o_g][k]}, {t[o_g][k]}, {ds[o_g][k]})"
                for k in i)
        print(f"[check] GPU {t0}..{t1} n {g.n:,}: {len(block):,} conns, {nb:,} differ "
              f"(host delays: {len(np.unique(dr)):,} distinct){extra}", flush=True)
    print(f"[check] SUMMARY {bad_total:,} of {total:,} connections differ", flush=True)
    raise SystemExit(0)


B._build = check
sys.argv = ["replay_scaled.py"] + sys.argv[1:]
runpy.run_path(os.path.join(ROOT, "replay_scaled.py"), run_name="__main__")
