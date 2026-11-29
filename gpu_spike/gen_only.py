"""Run replay_scaled with every neuron -> neuron Connect skipped, so each population
is driven by its generators only. Compare population rates between backends.

    python gpu_spike/gen_only.py -- <replay_scaled flags>
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import simbackend as sim

argv = sys.argv[sys.argv.index("--") + 1:]
neuron_ranges = []


def ids_of(x):
    if isinstance(x, (int, np.integer)):
        return [int(x)]
    return x.tolist() if hasattr(x, "tolist") else list(x)


def is_neuron(x):
    ids = ids_of(x)
    return len(ids) > 0 and all(any(a <= i <= b for a, b in neuron_ranges) for i in (ids[0], ids[-1]))


def patch():
    create, connect = sim.Create, sim.Connect

    def Create(model, n=1, params=None, **kw):
        nc = create(model, n, params=params, **kw)
        if model == "izhikevich":
            ids = nc.tolist()
            neuron_ranges.append((ids[0], ids[-1]))
        return nc

    def Connect(pre, post, *a, **kw):
        if is_neuron(pre) and is_neuron(post):
            return None
        return connect(pre, post, *a, **kw)
    sim.Create, sim.Connect = Create, Connect


orig_use = sim.use
sim.use = lambda name: (orig_use(name), patch())
import replay_scaled  # noqa: E402
replay_scaled.main(argv)
