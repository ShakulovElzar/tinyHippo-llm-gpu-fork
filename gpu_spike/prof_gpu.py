"""Where the NEST GPU time goes: runs replay_scaled.py, stops at the start of block 3 and times variants of the same built network.
Usage: python3 gpu_spike/prof_gpu.py (from the repo root) <replay_scaled.py arguments>"""
import os, runpy, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np
import simbackend_nestgpu as B
orig, calls = B.Simulate, [0]
def timed(ng, name, n, ms):
    t = time.perf_counter()
    for _ in range(n): ng.Simulate(ms)
    d = time.perf_counter() - t
    print(f"PROF {name}: {n} x {ms} ms: {1000 * d / (n * ms):.2f} ms per model ms", flush=True)
def sim(t_ms):
    S = B._S
    if S.built and S.now_ms >= 1000:
        ng = B._lib()
        gens = [g for g in S.groups if g.kind in ("poisson", "sine")]; neu = [g for g in S.groups if g.kind == "neuron"]
        print("PROF groups:", {k: sum(g.kind == k for g in S.groups) for k in {g.kind for g in S.groups}}, "neurons", sum(g.n for g in neu),
              "generator nodes used", sum(g.n for g in gens), "GPU nodes", S.n_gpu_nodes, "connections", len(S.conns.src), flush=True)
        c = np.bincount(S.conns.src[S.is_gen[S.conns.src]] if len(S.is_gen) > S.conns.src.max() else [0])
        print("PROF generator connections", int(c.sum()), "max per generator", int(c.max()), flush=True)
        t = time.perf_counter(); orig(50.0); print(f"PROF backend Simulate 50 ms: {1000 * (time.perf_counter() - t) / 50:.2f} ms per model ms", flush=True)
        timed(ng, "bare, 1 ms calls", 50, 1.0); timed(ng, "bare, 10 ms calls", 5, 10.0); timed(ng, "bare, 50 ms call", 1, 50.0); timed(ng, "bare, 0.1 ms calls", 50, 0.1)
        ng.SetVerbosityLevel(5); ng.Simulate(50.0); ng.SetVerbosityLevel(0)
        for g in gens: B._write_rate(g.i0, g.n, np.zeros(g.n))
        ng.Simulate(20.0); timed(ng, "all generators 0 Hz, 1 ms calls", 50, 1.0); timed(ng, "all generators 0 Hz, 50 ms call", 1, 50.0)
        for g in neu: B._set_nodes(g, np.arange(g.n), {"I_e": -1000.0})
        ng.Simulate(20.0); timed(ng, "0 Hz and all cells silent, 1 ms calls", 50, 1.0); timed(ng, "0 Hz and all cells silent, 50 ms call", 1, 50.0)
        sys.exit(0)
    return orig(t_ms)
B.Simulate = sim
sys.argv = ["replay_scaled.py"] + sys.argv[1:]
runpy.run_path("replay_scaled.py", run_name="__main__")
