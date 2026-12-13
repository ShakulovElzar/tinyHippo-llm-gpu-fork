#!/usr/bin/env python3
"""Design check without a simulation: build a night with another number of replays per fact from the recorded sleep events of a finished run, learn the
EC LII -> EC LV weights from it (relearn.py) and write a file for cortex_probe.py. Events of a fact are drawn at random without repeats, in mixed order.
Usage: resample_night.py RUN.h5 OUT.h5 N0,N1,... [RNG_SEED]   (events per fact, at most as many as were recorded)"""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relearn import learn
n = [int(v) for v in sys.argv[3].split(",")]; r = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 0)
with h5py.File(sys.argv[1]) as f, h5py.File(sys.argv[2], "w") as h:
    U, T, y = int(f["lii_lv"].attrs["learn_until"]), float(f.attrs["epoch_ms"]), np.asarray(f.attrs["epoch_pattern"])
    ev = r.permutation(np.concatenate([r.choice(np.flatnonzero(y[:U] == p), k, replace=False) for p, k in enumerate(n)]))
    h.attrs.update(dict(f.attrs)); h.attrs.update(n_epochs=len(ev), epoch_pattern=y[ev])
    for k in ("ec_lii", "ec_lv"):
        g = h.create_group(k); g.attrs.update(dict(f[k].attrs)); t, s = f[k]["spk_times"][:], f[k]["spk_senders"][:]; e = np.floor(t / T).astype(int)
        ix = [np.flatnonzero(e == b) for b in ev]
        g["spk_times"] = np.concatenate([t[i] - b * T + a * T for a, (b, i) in enumerate(zip(ev, ix))]); g["spk_senders"] = np.concatenate([s[i] for i in ix])
    g = h.create_group("lii_lv"); g.attrs.update(dict(f["lii_lv"].attrs)); g.attrs.update({a: len(ev) for a in ("learn_until", "sleep_until", "lesion_at")})
    g["pre_gid"], g["post_gid"] = f["lii_lv/pre_gid"][:], f["lii_lv/post_gid"][:]
    g["w_M"] = learn(h, g.attrs["win_post"], every=False)[-1].astype(np.float32)
print(f"{sys.argv[2]}: {len(ev)} events, per fact {n}")
