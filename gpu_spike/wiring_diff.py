"""Build-and-run replay_scaled through a wrapper that records every Create, then
dump per (source group, target group) connection count / mean weight / mean delay.

    python gpu_spike/wiring_diff.py OUT.json -- <replay_scaled flags>
Groups are numbered by Create order, which is the same on both backends.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import simbackend as sim

out_path = sys.argv[1]
argv = sys.argv[sys.argv.index("--") + 1:]
groups = []
_create = None


def wrap_create():
    global _create
    _create = sim.Create

    def Create(model, n=1, params=None, **kw):
        nc = _create(model, n, params=params, **kw)
        ids = nc.tolist()
        groups.append({"k": len(groups), "model": model, "n": int(n), "first": int(ids[0])})
        return nc
    sim.Create = Create


orig_use = sim.use


def use(name):
    orig_use(name)
    wrap_create()


sim.use = use
import replay_scaled  # noqa: E402
replay_scaled.main(argv)

firsts = np.array([g["first"] for g in groups])
order = np.argsort(firsts)
c = sim.GetConnections()
src = np.asarray(c.get("source"), np.int64)
tgt = np.asarray(c.get("target"), np.int64)
w = np.asarray(c.get("weight"), float)
d = np.asarray(c.get("delay"), float)


def gidx(ids):
    pos = np.searchsorted(firsts[order], ids, side="right") - 1
    return order[pos]


gs, gt = gidx(src), gidx(tgt)
keep = np.array([groups[k]["model"] not in ("spike_recorder", "multimeter") for k in gt])
gs, gt, w, d = gs[keep], gt[keep], w[keep], d[keep]
key = gs * 100000 + gt
res = []
for k in np.unique(key):
    m = key == k
    res.append({"src": int(k // 100000), "tgt": int(k % 100000), "n": int(m.sum()),
                "w_mean": float(w[m].mean()), "w_sd": float(w[m].std()),
                "d_mean": float(d[m].mean()), "d_sd": float(d[m].std())})
json.dump({"groups": groups, "pairs": res}, open(out_path, "w"))
print("WIRING", len(groups), "groups", len(res), "pairs", int(keep.sum()), "conns")
