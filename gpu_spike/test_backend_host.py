#!/usr/bin/env python3
"""WORKLOG 102: checks of simbackend_nestgpu.py without a GPU. A stand-in library keeps the connections (with the block bug of
NEST GPU 2.0.0), the generator rates and made-up spikes. The options must not change what each cell receives or what is recorded.
Usage (repo root): python gpu_spike/test_backend_host.py"""
import ctypes, os, sys, types
import numpy as np
sys.path.insert(0, os.getcwd())
BLOCK = 1000


class Lib:
    """node groups, connections, rates, time; `drive` = input (rate x weight) per target cell and step"""
    def __init__(s):
        s.n, s.groups, s.src, s.tgt, s.w, s.d, s.rate, s.drive, s.rec, s.keep = 0, [], [], [], [], [], {}, [], {}, []

    def create(s, model, n=1):
        s.groups.append((s.n, n)); s.n += n
        return types.SimpleNamespace(i0=s.n - n, n=n)

    def connect(s, src, tgt, w, d):
        k0 = len(s.src); k = np.arange(len(src))
        block0 = (k0 + k) // BLOCK * BLOCK - k0                    # the bug: a later block reads from the start of the arrays
        got = np.where(block0 > 0, k - block0, k)
        s.src += list(src); s.tgt += list(tgt); s.w += list(np.asarray(w)[got]); s.d += list(np.asarray(d)[got])


def make(B, share, npool, slots, buggy_split):
    L = Lib(); F = types.ModuleType("nestgpu"); spec = {}
    arr = lambda p, n, t: np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(t)), (n,)).copy()
    N = types.SimpleNamespace()
    def cgg(s, ns, t, nt): L.connect(arr(s, ns, ctypes.c_int32), arr(t, nt, ctypes.c_int32), arr(spec["weight_array"], ns, ctypes.c_float), arr(spec["delay_array"], ns, ctypes.c_float))
    N.NESTGPU_ConnectGroupGroup = cgg
    def scal(i0, n, name, v):
        if name.value == b"rate": L.rate.update({i: v.value for i in range(i0, i0 + n)})
    def distr(i0, n, name):
        if name.value == b"rate": L.rate.update(zip(range(i0, i0 + n), arr(spec["array_pt"], n, ctypes.c_float)))
    N.NESTGPU_SetNeuronScalParam, N.NESTGPU_SetNeuronScalParamDistr = scal, distr
    N.NESTGPU_SetNeuronScalVar = N.NESTGPU_SetNeuronScalVarDistr = lambda *a: 0
    def spikes(i0, n, n_pp, t_ppp):
        assert (i0, n) in L.groups and (i0, n) in L.rec               # NEST GPU: only whole groups
        pops = [g for g in B._S.groups if g.kind == "neuron"]
        c, t = np.zeros(n, np.int32), [np.zeros(1, np.float32)] * n
        for j, p in enumerate(pops):
            if i0 <= p.i0 < i0 + n:
                r = np.random.default_rng([j, B._S.step])             # same made-up spikes per population in every setting
                for i in range(p.n):
                    c[p.i0 - i0 + i] = m = r.integers(0, 4); t[p.i0 - i0 + i] = r.random(max(m, 1)).astype(np.float32)
        P = (ctypes.POINTER(ctypes.c_float) * n)(*[x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for x in t])
        L.keep += [c, t, P]
        n_pp[0] = c.ctypes.data_as(F.c_int_p); t_ppp[0] = ctypes.cast(P, F.c_float_pp)
    N.NESTGPU_GetRecSpikeTimes = spikes
    F._nestgpu = N
    F.c_int_p, F.c_float_p = ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_float)
    F.c_int_pp, F.c_float_pp = ctypes.POINTER(F.c_int_p), ctypes.POINTER(F.c_float_p); F.c_float_ppp = ctypes.POINTER(F.c_float_pp)
    F.Create, F.GetErrorCode = L.create, lambda: 0
    F.NodeSeq = lambda i0, n: types.SimpleNamespace(i0=i0, n=n)
    F.Connect = lambda a, b, c, s: L.connect([a.i0] * b.n, range(b.i0, b.i0 + b.n), [s["weight"]] * b.n, [s["delay"]] * b.n)
    F.ActivateRecSpikeTimes = lambda q, m: L.rec.update({(q.i0, q.n): m})
    F.SetSynSpecFloatPtParam = F.SetDistributionFloatPtParam = lambda k, v: spec.update({k: v})
    F.distribution_dict, F.conn_rule_name = {"array": 1}, ["one_to_one"]
    def simulate(ms):
        if not hasattr(L, "a"): L.a = [np.array(x) for x in (L.src, L.tgt, L.w)]
        r = np.array([L.rate.get(i, 0.0) for i in range(L.n)])
        x = np.bincount(L.a[1], weights=r[L.a[0]] * L.a[2], minlength=L.n)
        L.drive.append((ms, x))
    F.Simulate = simulate
    for k in ("SetKernelStatus", "ConnSpecInit", "SetConnSpecParam", "SynSpecInit", "SetDistributionIntParam", "Calibrate", "SetTimeResolution", "SetRandomSeed"):
        setattr(F, k, lambda *a, **kw: 0)
    B._ng, B._S = F, B._State()
    B.GEN_SHARE, B.GEN_POOL, B.NEURON_POOL, B.CUE_SLOTS, B.CONNECT_CHUNK = share, 400, npool, slots, 300
    B.CONN_BLOCK = 10**9 if buggy_split else BLOCK
    return L


def net(B, L):
    """two populations, 6 equal pattern drives (two overlap), one other drive, one rhythm, a rate change during the run"""
    rng = np.random.default_rng(1)
    B.SetKernelStatus({"resolution": 0.1, "rng_seed": 1})
    P, Q = B.Create("izhikevich", 40), B.Create("izhikevich", 25)
    rec = [B.Create("spike_recorder") for _ in "PQ"]
    for p, r in zip((P, Q), rec): B.Connect(p, r)
    for k in range(6):
        g = B.Create("poisson_generator", 40, params={"start": 10.0 * k, "stop": 10.0 * k + (15.0 if k == 2 else 5.0)})
        B.SetStatus(g, "rate", (rng.random(40) * 800).tolist())
        B.Connect(g, P, "one_to_one", {"weight": 1.5, "delay": 1.0})
    bg = B.Create("poisson_generator", 40, params={"rate": 33.0}); B.Connect(bg, P, "one_to_one", {"weight": 0.7, "delay": 1.5})
    s = B.Create("sinusoidal_poisson_generator", 25, params={"rate": 50.0, "amplitude": 40.0, "frequency": 8.0, "phase": 0.0})
    B.Connect(s, Q, "one_to_one", {"weight": 0.3, "delay": 1.0})
    src, tgt = rng.integers(0, 40, 2600), rng.integers(0, 25, 2600)
    p, q = np.array(P.tolist()), np.array(Q.tolist())
    B.Connect(p[src], q[tgt], "one_to_one", {"synapse_model": "static_synapse", "weight": rng.random(2600), "delay": np.round(rng.integers(1, 40, 2600) * .1, 1)})
    B.Simulate(30.0)
    B.SetStatus(bg, {"rate": 77.0})
    B.Simulate(40.0)
    out = {}
    pops = [g for g in B._S.groups if g.kind == "neuron"]
    step = [np.repeat(x[None, :], int(round(ms * 10)), 0) for ms, x in L.drive]
    D = np.concatenate(step)
    out["drive"] = [np.round(D[:, g.i0:g.i0 + g.n], 2) for g in pops]
    out["spikes"] = [(np.asarray(e["senders"]) - g.first_id, np.asarray(e["times"])) for g, e in zip(pops, (B.GetStatus(r, "events")[0] for r in rec))]
    reg = B._S.conns; on = reg.on_gpu
    c0 = len(L.src) - int(on.sum())
    out["conns_ok"] = np.array_equal(L.w[c0:], reg.w[on]) and np.allclose(L.d[c0:], B._gpu_delays(reg.src[on], reg.d[on])) and np.array_equal(L.src[c0:], reg.src[on])
    out["groups"] = len(L.groups)
    return out


if __name__ == "__main__":
    import simbackend_nestgpu as B
    ref = None
    for share, npool, slots in ((False, 0, 3), (False, 0, 0), (True, 0, 0), (False, 200, 0), (True, 200, 0), (True, 200, 3)):
        o = net(B, make(B, share, npool, slots, False)); ref = ref or o
        same = [all(np.array_equal(a, b) for a, b in zip(o["drive"], ref["drive"])),
                all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(o["spikes"], ref["spikes"]))]
        print(f"share {int(share)} neuron pool {npool:3d} cue slots {slots}: weights and delays right {o['conns_ok']}, input per cell and step equal {same[0]}, "
              f"recorded spikes equal {same[1]}, {o['groups']} node groups, {sum(len(x[0]) for x in o['spikes'])} spikes")
        assert o["conns_ok"] and all(same)
    o = net(B, make(B, False, 0, 0, True))
    print(f"control, calls not split at the block end: weights and delays right {o['conns_ok']} (must be False)")
    assert not o["conns_ok"]
    print("OK")
