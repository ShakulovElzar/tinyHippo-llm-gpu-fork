#!/usr/bin/env python3
"""A night of the bot on the GPU box itself: night_box.py REPLAY_SCALED_FLAGS... --out-hdf5 OUT.h5
Runs replay_scaled.py on NEST GPU under ~/gpu.lock and keeps only what learning needs, as llm/gpu_night.py does over ssh.
The same limits: an hour for the lock, an hour for the simulation; then the night fails."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm.gpu_night import ENV, SLIM, WAIT  # noqa: E402


def main(args):
    out = Path(args[-1]); full = out.with_name(out.stem + "_full.h5")
    env = {**os.environ, **dict(x.split("=", 1) for x in ENV.split())}
    try:
        subprocess.run(["flock", "-w", str(WAIT), os.path.expanduser("~/gpu.lock"), "timeout", "-k", "30", str(WAIT), sys.executable, "-u",
                        str(ROOT / "replay_scaled.py"), "--backend", "nestgpu", *args[:-1], str(full)], cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, "-c", SLIM, str(full), str(out)], check=True, timeout=600)
    finally:
        full.unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1:])
