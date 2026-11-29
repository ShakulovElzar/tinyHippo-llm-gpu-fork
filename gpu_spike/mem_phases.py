#!/usr/bin/env python3
"""GPU memory after each build step (WORKLOG §58). Runs replay_scaled.py with the NEST GPU backend and
prints nvidia-smi used memory before and after Connect, before and after Calibrate,
and after each Simulate call that ends a block.

    python3 gpu_spike/mem_phases.py <replay_scaled.py args, with --backend nestgpu>
"""
import os
import runpy
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import simbackend_nestgpu as G  # noqa: E402


def used(tag):
    mb = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True, text=True).stdout.split()[0]
    print(f"[mem] {tag}: {mb} MB", flush=True)


ng = G._lib()
orig_cal = ng.Calibrate


def calibrate(*a, **k):
    used("before Calibrate (after ActivateRecSpikeTimes)")
    r = orig_cal(*a, **k)
    used("after Calibrate")
    return r


ng.Calibrate = calibrate

orig_conn, orig_sim = G._connect_arrays, G.Simulate


def conn(*a, **k):
    used("before Connect (after Create)")
    r = orig_conn(*a, **k)
    used("after Connect")
    return r


def sim(t_ms):
    r = orig_sim(t_ms)
    if t_ms >= 100:
        used(f"after Simulate({t_ms:g} ms)")
    return r


G._connect_arrays, G.Simulate = conn, sim
sys.argv = ["replay_scaled.py"] + sys.argv[1:]
used("start")
runpy.run_path("replay_scaled.py", run_name="__main__")
used("end")
print(f"[mem] stats: {G._S.stats}, GPU nodes {G._S.n_gpu_nodes}", flush=True)
