#!/usr/bin/env python3
"""A small sample of the spikes of all regions in the sleep events of one night, for the page tg_bot/viz (only for the eyes). usage: night_sample.py NIGHT.h5 OUT.h5
About 700 cells per region: the same number from each home group where a region has groups (20 of 35 groups, 16 of 42 = 672 cells). Window: WIN ms of every event (the replay starts at 300 ms).
Runs on the GPU box right after the night (llm/gpu_night.py), because the full file stays there. Needs only h5py and numpy."""
import sys

import h5py
import numpy as np

WIN, STEP = (285, 435), 2
N = 700


def sample(src: str, dst: str, codes: list | None = None) -> None:
    """codes: cells of the fact in every place, for a file without them (the short night file on the Mac; it has only the cortex, the rest is skipped)."""
    with h5py.File(src) as f, h5py.File(dst, "w") as h:
        U, G, T = int(f["lii_lv"].attrs["learn_until"]), int(f.attrs["n_groups"]), float(f.attrs["epoch_ms"])
        P = int(f.attrs["n_patterns"]); y = np.asarray(f.attrs["epoch_pattern"][:U]); h.attrs.update(pattern=y, n_groups=G, win=WIN, step=STEP)
        first, size = {}, {}
        for name, key in (("dg", "dg_gc"), ("ca3", "ca3_sup"), ("ca1", "ca1_pyr"), ("lii", "ec_lii"), ("lv", "ec_lv")):
            if key not in f:
                continue
            g = f[key]; first[name] = int(g.attrs["gid_first"]); size[name] = int(g.attrs["n_cells"])
            t = g["spk_times"][:]; e = (t // T).astype(int); q = t - e * T; ok = (e < U) & (q >= WIN[0]) & (q < WIN[1])
            e, q, s = e[ok], q[ok] - WIN[0], g["spk_senders"][:][ok].astype(int) - first[name]
            if name == "ca3":
                home = np.zeros(size[name], int)
                for i, r in enumerate(g["group_ids"][:]):
                    home[r - first[name]] = i
            else:
                home = np.arange(size[name]) % G if name in ("ca1", "lv") else np.zeros(size[name], int)
            rng = np.random.default_rng(0)
            if name in ("dg", "lii"):
                cells = np.sort(rng.choice(size[name], N, replace=False))
            else:                                    # the same number from every group, group after group
                cells = np.concatenate([np.sort(rng.choice(np.flatnonzero(home == i), N // G, replace=False)) for i in range(G)])
            pos = np.full(size[name], -1); pos[cells] = np.arange(len(cells)); m = pos[s] >= 0
            o = h.create_group(name); o.attrs["n_cells"] = size[name]; o["cells"], o["home"] = cells, home[cells]
            for k, v, d in (("event", e[m], "u2"), ("ms", q[m], "u1"), ("cell", pos[s][m], "u2")):
                o.create_dataset(k, data=v.astype(d), compression="gzip")
            # all cells of the region: spikes per 100 cells and STEP ms, the fact's own cells and the others, mean over the events of a fact
            own = np.zeros((int(y.max()) + 1, size[name]), bool)
            for p in np.unique(y):
                if name in ("ca3", "ca1"):
                    own[p] = home % P == p           # a fact replays every P-th group: p, p + P, p + 2P ... (replay_scaled.py, `patterns`)
                elif name == "lii":
                    own[p, codes[p] if codes else f[f"ec_codes/{p}"][:]] = True
                elif name == "lv":                   # the group that answers this fact in the learning window
                    w = (y[e] == p) & (q >= 330 - WIN[0]) & (q < 350 - WIN[0]); own[p] = home == np.bincount(home[s[w]], minlength=G).argmax()
            curve = np.zeros((len(own), 2, (WIN[1] - WIN[0]) // STEP)); np.add.at(curve, (y[e], (~own[y[e], s]).astype(int), (q // STEP).astype(int)), 1)
            n = np.stack([own.sum(1), (~own).sum(1)], 1) * np.maximum(np.bincount(y, minlength=len(own)), 1)[:, None]
            o["curve"] = (100 * curve / np.maximum(n, 1)[:, :, None]).astype("f4"); o["own"] = own[:, cells]


if __name__ == "__main__":
    sample(*sys.argv[1:3])
