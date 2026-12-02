#!/usr/bin/env python3
"""Audit: are the synapse handles that the plasticity hooks cache still the synapses they were fetched for?

Runs replay_scaled.main(FLAGS...) in this process, then for every hook compares the live source / target of each cached
SynapseCollection with the GIDs the hook recorded, and the hook's host weight mirror with the weights in NEST.
On CPU NEST a SynapseCollection holds connection positions; later Connect calls and the sort at the first Simulate can
move them (WORKLOG §67 amendment). A mismatch means the hook reads and writes other synapses.
Usage: check_hooks.py FLAGS...   (pass --out-hdf5 to keep the file away from the default path)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import replay_scaled as R  # noqa: E402


def gids(pop):
    return np.asarray(pop.tolist(), dtype=np.int64)


def check(name, conns, src, tgt, w=None):
    if conns is None or len(conns) == 0:
        print(f"HOOK {name:30s} empty")
        return
    s, t = np.asarray(conns.get("source")), np.asarray(conns.get("target"))
    live_w = np.asarray(conns.get("weight"), dtype=float)
    ok_s, ok_t = np.mean(s == src), np.mean(t == tgt)
    dw = "" if w is None else f"  |w mirror - NEST| max {np.max(np.abs(np.asarray(w, float) - live_w)):.4g}"
    flag = "OK " if ok_s == 1 and ok_t == 1 else "BAD"
    print(f"HOOK {name:30s} {flag} n {len(s):,}  source match {ok_s:.4f}  target match {ok_t:.4f}{dw}", flush=True)


# Record the first result of every get_conns_between(pre, post) call (build-time caches, including ones the code no
# longer keeps, such as the pre-§71 CA1 -> EC LV lesion cache) and check them after the run as well.
_first = {}
_orig = R.get_conns_between


def _rec(pre, post):
    out = _orig(pre, post)
    key = (int(pre.tolist()[0]), int(post.tolist()[0]))
    if key not in _first and len(out[0]):
        _first[key] = (out[0], np.asarray(out[1]).copy(), np.asarray(out[2]).copy())
    return out


R.get_conns_between = _rec
R.main(sys.argv[1:])
names = {}
for nm in ("PYR", "CA3_SUP"):
    if nm in R.last_run.net:
        names[int(R.last_run.net[nm].tolist()[0])] = nm
for nm in ("ec_module", "eclv_module", "mpfc_module"):
    m = getattr(R.last_run, nm, None)
    if m is not None:
        names[int(m.population.tolist()[0])] = nm.replace("_module", "")
for (a, b), (c, s0, t0) in _first.items():
    check(f"first {names.get(a, a)}->{names.get(b, b)}"[:30], c, s0, t0)
run = R.last_run
for nm in ("stc_hook", "stc_lv_hook"):
    h = getattr(run, nm, None)
    if h is not None:
        check(nm, h.conns, h.pre_ids, h.post_ids_g, h.w)
if getattr(run, "mpfc_assoc_hook", None) is not None:
    h = run.mpfc_assoc_hook
    check("mpfc_assoc", h.conns, gids(run.eclv_module.population)[h.pre_idx], gids(run.mpfc_module.population)[h.post_idx], h.w)
if getattr(run, "mpfc_rec_hook", None) is not None:
    h, p = run.mpfc_rec_hook, gids(run.mpfc_module.population)
    check("mpfc_rec", h.conns, p[h.pre_idx], p[h.post_idx], h.w)
if getattr(run, "schaffer_hook", None) is not None:
    h = run.schaffer_hook
    check("schaffer", h.conns, h.pre_g, h.post_g, h.w)
    lw = np.asarray(h.conns.get("weight"), dtype=float)
    print(f"     schaffer: CA1-incoming weights < 0 (inhibitory) now {np.sum(lw < 0):,}; off-mask synapses {np.sum(~h.mask):,}; "
          f"off-mask weights equal to w_min 0.001: {np.sum(np.isclose(lw[~h.mask], 0.001)):,}", flush=True)
if getattr(run, "lii_lv_hook", None) is not None:
    h = run.lii_lv_hook
    check("lii_lv", h.conns, h.pre, h.post)
if getattr(run, "neurogenesis_hook", None) is not None:
    ec = gids(run.ec_module.population)
    for k, c in enumerate(run.neurogenesis_hook.cohorts or []):
        g = gids(c.gc)
        s = np.asarray(c.in_conns.get("source")); t = np.asarray(c.in_conns.get("target"))
        print(f"HOOK cohort{k:<8d} {'OK ' if np.all(t == g[c.post_idx]) and np.all(s[c.pp_mask] == ec[c.pre_idx[c.pp_mask]]) else 'BAD'} "
              f"n {len(s):,}  target match {np.mean(t == g[c.post_idx]):.4f}  "
              f"EC source match {np.mean(s[c.pp_mask] == ec[c.pre_idx[c.pp_mask]]):.4f}", flush=True)
