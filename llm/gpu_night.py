#!/usr/bin/env python3
"""Run one night of the live memory backend on the GPU box: gpu_night.py REPLAY_SCALED_FLAGS... --out-hdf5 OUT.h5
Copies the fact and code files there, runs replay_scaled.py on NEST GPU and brings back only what learning needs (spikes of EC LII and EC LV, synapses).
TINYHIPPO_GPU_HOST: ssh name of the box; TINYHIPPO_GPU_DIR: copy of this repository there. Starts nothing while another simulation runs on the box."""
import os
import shlex
import subprocess
import sys
from pathlib import Path

HOST, DIR = os.environ.get("TINYHIPPO_GPU_HOST", "tinyhippo-gpu"), os.environ.get("TINYHIPPO_GPU_DIR", "th-104")
ENV = "TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=140000"
SLIM = """
import h5py, sys
with h5py.File(sys.argv[1]) as f, h5py.File(sys.argv[2], "w") as h:
    h.attrs.update(dict(f.attrs))
    for k, names in (("ec_lii", ("spk_times", "spk_senders")), ("ec_lv", ("spk_times", "spk_senders")), ("lii_lv", ("pre_gid", "post_gid", "w_M"))):
        g = h.create_group(k); g.attrs.update(dict(f[k].attrs))
        for d in names: g.create_dataset(d, data=f[k][d][:], compression="gzip", shuffle=True)
"""


def ssh(cmd, **kw):
    return subprocess.run(["ssh", HOST, cmd], check=True, **kw)


def main(args):
    busy = subprocess.run(["ssh", HOST, "pgrep -f '[r]eplay_scaled.py|[c]ortex_probe.py|[_]queue.sh'"], capture_output=True, text=True)
    if busy.returncode != 1:
        sys.exit(f"the GPU box is busy or cannot be reached: {busy.stdout} {busy.stderr}")
    out, work = Path(args[-1]), f"{DIR}/out/live"
    args = args[:-1] + ["night.h5"]
    ssh(f"mkdir -p {work}")
    for flag in ("--ec-memories", "--ec-codes"):
        i = len(args) - args[::-1].index(flag)          # the last one counts, as in argparse
        src = Path(args[i]); args[i] = src.name
        subprocess.run(["scp", "-q", str(src), f"{HOST}:{work}/{src.name}"], check=True)
    ssh(f"cd {work} && rm -f night.h5 slim.h5 && {ENV} python3 -u ../../replay_scaled.py --backend nestgpu {shlex.join(args)} && python3 -c {shlex.quote(SLIM)} night.h5 slim.h5")
    subprocess.run(["scp", "-q", f"{HOST}:{work}/slim.h5", str(out)], check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
