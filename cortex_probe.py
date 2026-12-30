#!/usr/bin/env python3
"""WORKLOG 102: ask the questions after the cut on the cortex alone, with the weights of a finished learning run.

After the cut nothing from the hippocampus reaches EC LII or EC LV, and EC LII -> EC LV is one-way and fixed. So a question
block needs only these two populations (19k cells at 12%), not the whole network (137k cells, 59 M synapses). The cells come
from the same builders and --cortex-seed as in the learning run, the synapses and learned weights from its HDF5.
Each arm is its own copy of EC LV, so all arms see the same EC LII spikes.

The learning run needs only its sleep blocks: --lesion-at U --cue-from U --n-swr U (U = --sleep-until). Then:
  cortex_probe.py LEARNED.h5 OUT.h5 [--repeats K] <the flags of the learning run, with --ec-cue-codes and --post-lesion-arms>
OUT.h5 = the sleep blocks of LEARNED.h5, then the question blocks (all questions of arm 1, of arm 2, ...), so score_t4.py and
confidence.py read it unchanged. K = how many times each question is asked (new input noise each time). Arms: M (learned), N (no learning), Dr (M after r rounds of sleep; needs --save-epoch-weights)."""
import sys
import time
import types

import h5py
import numpy as np

import replay_scaled as R
import simbackend as sim

DELAY_LII_LV = 2.0   # build_ec_lv's delay_eclii


def main(learned, out, flags):
    K = 1
    if flags[0] == "--repeats":
        K, flags = int(flags[1]), flags[2:]
    a = settings(flags)
    with h5py.File(learned) as f:
        gains = np.zeros((len(a.ec_cue_data["codes"]), int(f["ec_lii"].attrs["n_cells"])))
    for g, code in zip(gains, a.ec_cue_data["codes"]):
        g[np.asarray(code, dtype=int)] = 1.0
    ask(learned, out, a, np.tile(gains, (K, 1)), a.ec_cue_data["labels"] * K)


def settings(flags):
    """Parse and check the flags as a normal run does. setup_run also sets the cell heterogeneity and the cortex seed."""
    parser = R.build_parser()
    a = parser.parse_args(flags)
    sim.use(a.backend)
    R.setup_run(a, parser, types.SimpleNamespace())
    return a


def ask(learned, out, a, gains, labels):
    """gains: drive of each EC LII cell (0..1) per question; labels: the fact each question asks for, -1 = off-topic."""
    seed, arms = a.seed if a.seed is not None else 42, a.arms
    with h5py.File(learned) as f:
        g = f["lii_lv"]
        U, T, P = int(g.attrs["learn_until"]), float(f.attrs["epoch_ms"]), int(f.attrs["n_patterns"])
        on, off = float(f.attrs["swr_fwd_start"]), float(f.attrs["swr_fwd_stop"])
        n = {k: int(f[k].attrs["n_cells"]) for k in ("ec_lii", "ec_lv")}
        pre, post = (g[k][:].astype(np.int64) - int(f[p].attrs["gid_first"]) for k, p in (("pre_gid", "ec_lii"), ("post_gid", "ec_lv")))
        rel = {"M": g["w_M"][:].astype(float), "N": np.ones(len(pre))}
        rel.update({x: f["epoch_weights/lii_lv_M"][int(x[1:]) * P - 1].astype(float) for x, _ in arms if x[0] == "D"})
        spikes = {}
        for k in n:
            t, s = f[k]["spk_times"][:], f[k]["spk_senders"][:].astype(np.int64) - int(f[k].attrs["gid_first"])
            spikes[k] = [(t[t < U * T], s[t < U * T])]
        pattern = f.attrs["epoch_pattern"][:U]

    sim.ResetKernel()
    sim.SetKernelStatus({"resolution": 0.1, "local_num_threads": a.threads or 1, "rng_seed": seed + 102})
    cut = sim.Create("izhikevich", 1, params={"I_e": -20.0})        # never fires: the cut CA1, and CA3 as a dead end
    ec = R.build_ec_lii(cut, None, n["ec_lii"], K_ca1_ec=1)
    g2 = np.asarray(ec.population.tolist(), dtype=np.int64)
    lvs = []
    for x, w in arms:
        lv = R.build_ec_lv(cut, ec.population, cut, N_ec_lv=n["ec_lv"], K_ca1_lv=1, K_eclii_lv=1, w_eclii_lv=0.0, K_lv_ca3=1,
                           w_lv_ca3=0.0, ie_shift=a.ec_lv_ie_shift)
        g5 = np.asarray(lv.population.tolist(), dtype=np.int64)
        sim.Connect(g2[pre], g5[post], "one_to_one", {"synapse_model": "static_synapse", "weight": w * rel[x],
                                                      "delay": np.full(len(pre), DELAY_LII_LV)})
        lvs.append(lv)
    # one generator per EC LII cell, as in make_place_field_drive; its rate is set for the event window of each question
    gens = sim.Create("poisson_generator", n["ec_lii"])
    sim.Connect(gens, ec.population, "one_to_one", {"weight": float(a.ec_pattern_weight), "delay": 1.0})
    t0 = time.perf_counter()
    for gain in gains:
        sim.Simulate(on)
        sim.SetStatus(gens, "rate", (a.ec_pattern_base_rate + gain * a.ec_pattern_peak_rate).tolist())
        sim.Simulate(off - on)
        sim.SetStatus(gens, "rate", [0.0] * n["ec_lii"])
        sim.Simulate(T - off)
    print(f"cortex_probe: {len(gains)} questions x {len(arms)} arms in {time.perf_counter() - t0:.1f} s")

    for k, (x, _) in enumerate(arms):
        for key, m in (("ec_lii", ec), ("ec_lv", lvs[k])):
            ev = sim.GetStatus(m.spike_rec, "events")[0]
            spikes[key].append((np.asarray(ev["times"]) + (U + k * len(gains)) * T,
                                np.asarray(ev["senders"], dtype=np.int64) - int(m.population.tolist()[0])))
    N = U + len(arms) * len(gains)
    with h5py.File(learned) as f, h5py.File(out, "w", libver="latest") as h:      # latest: epoch_pattern of many nights is an attribute of more than 64 KB
        h.attrs.update(dict(f.attrs))
        h.attrs.update(n_epochs=N, epoch_pattern=np.concatenate([pattern, np.resize(np.arange(P), N - U)]), cortex_probe=True)
        for key in n:
            q = h.create_group(key)
            q.attrs.update(dict(f[key].attrs))
            q.attrs["gid_first"] = 0
            for d, i in (("spk_times", 0), ("spk_senders", 1)):
                q.create_dataset(d, data=np.concatenate([s[i] for s in spikes[key]]), compression="gzip")
        q = h.create_group("lii_lv")
        q.attrs.update(dict(f["lii_lv"].attrs))
        q.attrs.update(lesion_at=U, arms=a.post_lesion_arms)
        q.create_dataset("arm_of_epoch", data=np.r_[np.full(U, -1), np.repeat(np.arange(len(arms)), len(gains))])
        q = h.create_group("ec_cue_codes")
        q.create_dataset("label", data=np.asarray(labels, dtype=np.int32))
        q.create_dataset("probe_of_epoch", data=np.r_[np.full(U, -1), np.tile(np.arange(len(gains)), len(arms))])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
