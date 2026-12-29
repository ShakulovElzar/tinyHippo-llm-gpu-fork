#!/usr/bin/env python3
"""Run one night of the live memory backend on the GPU box: gpu_night.py REPLAY_SCALED_FLAGS... --out-hdf5 OUT.h5
Copies the fact and code files there, runs replay_scaled.py on NEST GPU and brings back only what learning needs (spikes of EC LII and EC LV, synapses)
and a small sample of the spikes of all regions for the web page (night_sample.py).
TINYHIPPO_GPU_HOST: ssh name of the box; TINYHIPPO_GPU_DIR: copy of this repository there. Waits for ~/gpu.lock on the box, so it never runs next to a queue job (out/em/gpu_queue.sh):
at most an hour, then the night fails, and so does a simulation of more than an hour. TINYHIPPO_NIGHT_ERASE=1 (the web page): nothing of the night stays on the box, the facts are in
night.h5 too. Without it the box keeps the full file."""
import os
import shlex
import socket
import subprocess
import sys
from pathlib import Path

HOST, DIR = os.environ.get("TINYHIPPO_GPU_HOST", "tinyhippo-gpu"), os.environ.get("TINYHIPPO_GPU_DIR", "th-104")
ENV = "TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=280000"
SLIM = """
import h5py, sys
with h5py.File(sys.argv[1]) as f, h5py.File(sys.argv[2], "w") as h:
    h.attrs.update(dict(f.attrs))
    for k, names in (("ec_lii", ("spk_times", "spk_senders")), ("ec_lv", ("spk_times", "spk_senders")), ("lii_lv", ("pre_gid", "post_gid", "w_M"))):
        g = h.create_group(k); g.attrs.update(dict(f[k].attrs))
        for d in names: g.create_dataset(d, data=f[k][d][:], compression="gzip", shuffle=True)
"""


SSH = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4"]
WAIT = 3600                 # seconds: for the GPU lock, and for the simulation


def ssh(cmd, timeout=600, **kw):
    return subprocess.run(["ssh", *SSH, HOST, cmd], check=True, timeout=timeout, **kw)


def scp(src, dst):
    subprocess.run(["scp", "-q", *SSH, src, dst], check=True, timeout=1800)


def main(args):
    out = Path(args[-1]); work = f"{DIR}/out/live/{socket.gethostname().split('.')[0]}_{out.parent.name}"      # two computers never share a folder
    erase = os.environ.get("TINYHIPPO_NIGHT_ERASE") == "1"
    ssh(f"rm -rf {work} && mkdir -p {work}" if erase else f"mkdir -p {work}")
    try:
        night(args[:-1] + ["night.h5"], out, work)
    finally:
        if erase:
            try:
                ssh(f"rm -rf {work}", timeout=60)
            except subprocess.SubprocessError as e:      # the next night removes it
                print(f"the files of the night stay on the box for now: {e}", file=sys.stderr)


def night(args, out, work):
    for flag in ("--ec-memories", "--ec-codes"):
        i = len(args) - args[::-1].index(flag)          # the last one counts, as in argparse
        src = Path(args[i]); args[i] = src.name
        scp(str(src), f"{HOST}:{work}/{src.name}")
    ssh(f"cd {work} && rm -f night.h5 slim.h5 && {ENV} flock -w {WAIT} ~/gpu.lock timeout -k 30 {WAIT} python3 -u ../../../replay_scaled.py --backend nestgpu {shlex.join(args)} && python3 -c {shlex.quote(SLIM)} night.h5 slim.h5", timeout=2 * WAIT + 600)
    scp(f"{HOST}:{work}/slim.h5", str(out))
    try:                                                 # only for the web page: a sample of the spikes of all regions; the memory does not need it
        ssh(f"cd {work} && rm -f brain.h5 && python3 - night.h5 brain.h5", input=(Path(__file__).with_name("night_sample.py")).read_bytes())
        scp(f"{HOST}:{work}/brain.h5", f"{out.with_suffix('')}_brain.h5")
    except subprocess.SubprocessError as e:
        print(f"no sample of the regions: {e}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1:])
