#!/usr/bin/env python3
"""WORKLOG 109 (plan task 8, step 3): join sleep nights of one network, run one after another, into one learning file for cortex_probe.py.
The EC LII -> EC LV synapses are silent in sleep, so the weights of all nights together follow exactly from the recorded spikes (relearn.py).
The nights share --seed, --cortex-seed, --n-patterns and --n-groups; checked here: the synapses are the same (their order in the files may differ). Usage: join_nights.py [--final] OUT.h5 NIGHT1.h5 NIGHT2.h5 ...  (--final, for the live memory: without the weights after every event and the spikes that nothing reads later)"""
import os, sys
import h5py, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from relearn import learn

KEYS = ("ec_lii", "ec_lv")
SEEN = (-15, 135)          # ms from the start of the replay: --final keeps only these spikes, a third of all. Learning reads 0-120, the sleep patterns 30-50, the page /inside all of it


def join(nights, out, every=True):
    spk, syn, pattern, t0 = {(k, d): [] for k in KEYS for d in ("spk_times", "spk_senders")}, None, [], 0.0
    for path in nights:
        with h5py.File(path) as f:
            U, T = int(f["lii_lv"].attrs["learn_until"]), float(f.attrs["epoch_ms"])
            for k in KEYS:
                t = f[k]["spk_times"][:].astype(float); ok = t < U * T      # float: the times of file 50 no longer fit into float32
                if not every:
                    ms = t % T - float(f.attrs["swr_fwd_start"]); ok &= (ms >= SEEN[0]) & (ms < SEEN[1])
                spk[k, "spk_times"].append(t[ok] + t0); spk[k, "spk_senders"].append(f[k]["spk_senders"][:][ok].astype(np.int64) - int(f[k].attrs["gid_first"]))
            now = [f["lii_lv"][g][:].astype(np.int64) - int(f[k].attrs["gid_first"]) for g, k in (("pre_gid", "ec_lii"), ("post_gid", "ec_lv"))]
            syn = syn or now                 # only of the first night: 23 MB each
            pattern += list(f.attrs["epoch_pattern"][:U]); t0 += U * T
            assert np.array_equal(*(np.sort(i * 10**6 + j) for i, j in (syn, now))), f"{path}: not the same cortex as in the first night"
    with h5py.File(nights[0]) as f, h5py.File(out, "w", libver="latest") as h:      # latest: the older format allows only 64 KB for an attribute, epoch_pattern passes it after about 40 nights
        h.attrs.update(dict(f.attrs)); h.attrs.update(n_epochs=len(pattern), epoch_pattern=np.array(pattern), n_nights=len(nights))
        for k in KEYS:
            g = h.create_group(k); g.attrs.update(dict(f[k].attrs)); g.attrs["gid_first"] = 0
            for d in ("spk_times", "spk_senders"):
                g.create_dataset(d, data=np.concatenate(spk.pop((k, d))), compression="gzip")
        g = h.create_group("lii_lv"); g.attrs.update(dict(f["lii_lv"].attrs))
        g.attrs.update({a: len(pattern) for a in ("learn_until", "sleep_until", "lesion_at")})
        g["pre_gid"], g["post_gid"] = syn
        W = learn(h, g.attrs["win_post"], every=every).astype(np.float32)
        g["w_M"] = W[-1]
        if every:
            h.create_dataset("epoch_weights/lii_lv_M", data=W, compression="gzip")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--final"]
    join(args[1:], args[0], every="--final" not in sys.argv); print(f"{args[0]}: {len(args) - 1} nights joined")
