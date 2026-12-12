#!/usr/bin/env python3
"""WORKLOG 102: which connections the NEST GPU block bug changes, computed on the host. No GPU, no simulation.
NEST GPU 2.0.0 stores connections in blocks of 2^24. When one ConnectGroupGroup call continues into the next block, that part
reads its weights and delays from the start of the call's arrays again (connect.h, setConnectionWeights / setConnectionDelays).
The model is built with a stand-in `nestgpu` module up to the network build; the bug is then applied to the host connection list.
Usage (repo root): block_bug_damage.py REPLAY_SCALED_FLAGS... (with --backend nestgpu); env as for the run (GEN_POOL, CUE_SLOTS)."""
import os, runpy, sys, types
import numpy as np
BLOCK = 1 << 24
n_nodes = [0]
class Seq:
    def __init__(s, i0, n): s.i0, s.n = i0, n
def create(model, n=1, *a):
    s = Seq(n_nodes[0], int(n)); n_nodes[0] += int(n); return s
class Any(dict):
    def __missing__(s, k): return 0
class Lib:
    def __getattr__(s, k): return lambda *a, **kw: 0
fake = types.ModuleType("nestgpu")
fake.Create, fake.NodeSeq, fake._nestgpu, fake.GetErrorCode = create, Seq, Lib(), lambda: 0
fake.distribution_dict, fake.conn_rule_name = Any(), ["one_to_one", "all_to_all"]
fake.__getattr__ = lambda k: (lambda *a, **kw: 0)
sys.modules["nestgpu"] = fake
sys.path.insert(0, os.getcwd())
import simbackend_nestgpu as B
def report():
    S, reg = B._S, B._S.conns
    neu = [g for g in S.groups if g.kind == "neuron"]
    S.is_gen = np.ones(n_nodes[0] + 1, bool)
    for g in neu: S.is_gen[g.i0:g.i0 + g.n] = False
    reg.merge()
    cue = B.CUE_SLOTS * sum(g.n for g in neu)          # these connections are made first, with one scalar weight (no array, no error)
    n = len(reg.src); k = np.arange(n, dtype=np.int64); chunk0 = k // B.CONNECT_CHUNK * B.CONNECT_CHUNK
    block0 = (cue + k) // BLOCK * BLOCK - cue
    got = np.where(block0 > chunk0, chunk0 + k - block0, k); del chunk0, block0
    d = np.rint(B._gpu_delays(reg.src, reg.d) / S.dt).astype(np.int32)
    hit = got != k; bw = hit & (np.abs(reg.w[got] - reg.w) > 1e-6); bd = hit & (d[got] != d)
    print(f"DAMAGE cue slots {B.CUE_SLOTS}: {n:,} connections, {hit.sum():,} read from the wrong place, wrong weight {bw.sum():,} ({bw.mean():.1%}), wrong delay {bd.sum():,} ({bd.mean():.1%})")
    names = {g.i0: f"N{i}({g.n})" for i, g in enumerate(neu)}; st = np.array([g.i0 for g in neu]); en = np.array([g.i0 + g.n for g in neu])
    def lab(x):
        i = np.searchsorted(st, x, side="right") - 1; ok = (i >= 0) & (x < en[np.maximum(i, 0)]); return np.where(ok, i, -1)
    o = np.argsort(st); ls, lt = lab(reg.src), lab(reg.tgt)
    print("DAMAGE populations", {i: g.n for i, g in enumerate(neu)})
    print("DAMAGE pre -> post |      conns | wrong w | wrong d | mean w asked -> got | sign flips")
    code = (ls + 1) * 100 + lt
    for c in np.unique(code[hit]):
        m = code == c; mh = m & hit
        print(f"DAMAGE {c // 100 - 1:3d} -> {c % 100:3d} | {m.sum():10,} | {bw[m].mean():6.1%} | {bd[m].mean():6.1%} | {reg.w[m].mean():8.4f} -> {reg.w[got[m]].mean():8.4f} | {np.sum(np.sign(reg.w[got[mh]]) != np.sign(reg.w[mh])):,}", flush=True)
    sys.exit(0)
B._build = report
sys.argv = ["replay_scaled.py"] + sys.argv[1:]
runpy.run_path("replay_scaled.py", run_name="__main__")
