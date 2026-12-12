"""NEST GPU implementation of the simbackend API (S1).

`simbackend.use("nestgpu")` replaces the PyNEST pass-through functions with the
ones below. Model code keeps calling `sim.Create`, `sim.Connect`, ... with the
PyNEST arguments it uses with CPU NEST. This module translates those calls to
NEST GPU and hides five NEST GPU limits (RESULTS_llm_gpu.md §1):

1. No `sinusoidal_poisson_generator`, and generator `start`/`stop` do not work.
   Every generator is a NEST GPU `poisson_generator` with rate 0. The backend
   writes its rate before each piece of simulation: `Simulate()` runs in pieces
   that end at every start/stop time, and in 1 ms pieces while a sinusoidal
   drive is on (rate sampled at the middle of the piece).
2. No `Create`/`Connect` after the network is built (`Calibrate`). A mid-run
   Poisson cue (cortical recall, G2) uses a spare generator ("cue slot") that
   is wired to every cell of each population with weight 0 when the network is
   built. The cue sets that slot's weights onto the cued cells and its rate
   for the cue window.
3. No `pairwise_bernoulli`, and `GetConnections` does not work before
   `Calibrate`. The backend draws every connection itself (numpy) and keeps a
   host copy of all of them (source, target, weight, delay). `GetConnections`
   and `GetStatus` on connections read that copy; `SetStatus` writes it and,
   after the build, the GPU.
4. Spike recording must be switched on before the build and is read by
   draining. Every neuron is recorded; spike recorders filter the host store.
5. No kernel reset: one network per process.
6. A Poisson input whose delay is longer than the `Simulate` piece is lost
   (delay 1.5 ms in 1 ms pieces: 80% lost; spikes between neurons are not
   affected; gpu_spike/drive_equiv.py). Every generator connection therefore
   runs with a 1-step delay on the GPU, and the generator's rate schedule is
   shifted later by (model delay - 1 step). For a Poisson source the input is
   the same. The host copy keeps the model's delay. All connections of one
   generator must share one delay.

Not bit-identical to CPU NEST (different random streams and integration
order). Compare results as distributions over seeds (joint plan §6, D2).

Known differences from CPU NEST, by design:
- `GetConnections` does not return mid-run cue connections.
- Neuron ids follow NEST GPU order (generators get ids too), so they differ
  from a CPU run. Cell positions come from each population's first id, as the
  analysis already requires.
- Multimeters are accepted but record nothing (the model never reads them).
- `spike_generator` is refused: NEST GPU loses its spikes when `Simulate` runs
  in pieces (RESULTS_llm_gpu.md §1). Use the default `--rhythm-gen`.
"""

import ctypes
import heapq
import os
from types import SimpleNamespace

import numpy as np

_ng = None            # the nestgpu module, imported on first use

# Spare cue generators per population, their delay, and spike buffer settings.
CUE_SLOTS = int(os.environ.get("TINYHIPPO_GPU_CUE_SLOTS", "3"))
CUE_DELAY = 1.0
# WORKLOG 101 (opt-in): one GPU generator set for all Poisson drives with the same targets, weights and delays (_share_generators).
GEN_SHARE = os.environ.get("TINYHIPPO_GPU_GEN_SHARE", "0") == "1"
REC_MAX_SPIKES = int(os.environ.get("TINYHIPPO_GPU_REC_MAX", "1000"))
DRAIN_MS = float(os.environ.get("TINYHIPPO_GPU_DRAIN_MS", "200"))
# Opt-in: generators share NEST GPU node groups of this many nodes (0 = one group per Create, the default).
# NEST GPU has a cap on node groups; CA3 mode makes about 24 generator Creates per block (WORKLOG 69).
GEN_POOL = int(os.environ.get("TINYHIPPO_GPU_GEN_POOL", "0"))
# WORKLOG 102 (opt-in): the same for neurons. NEST GPU starts 2 kernels per node group in every step.
NEURON_POOL = int(os.environ.get("TINYHIPPO_GPU_NEURON_POOL", "0"))
SINE_CHUNK_STEPS = 10          # 1 ms at dt = 0.1 ms; shorter pieces lose Poisson spikes
MAX_QUERY_PAIRS = 20_000_000   # GetSeqSeqConnections scratch: 24 B per (source, target) pair (480 MB)
CONNECT_CHUNK = 10_000_000
CONN_BLOCK = 1 << 24           # NEST GPU connection block: no Connect call may cross a multiple of it, see _connect_arrays

DEVICE_ID_BASE = 10_000_000_000   # ids of host-only objects (recorders, multimeters, cues)

_NEST_IZH_DEFAULTS = {"a": 0.02, "b": 0.2, "c": -65.0, "d": 8.0, "V_th": 30.0,
                      "I_e": 0.0, "V_m": -65.0, "U_m": -13.0}
_IZH_PARAMS = {"a": "a", "b": "b", "c": "c", "d": "d", "V_th": "V_th", "I_e": "I_e"}
_IZH_VARS = {"V_m": "V_m", "U_m": "u"}
_GEN_KEYS = {"rate", "start", "stop", "origin"}
_SINE_KEYS = _GEN_KEYS | {"amplitude", "frequency", "phase", "individual_spike_trains"}


def _lib():
    global _ng
    if _ng is None:
        import nestgpu
        _ng = nestgpu
        # Simulate() runs in 1 ms pieces: without this every piece prints 4 lines.
        nestgpu.SetKernelStatus("verbosity_level", 0)
        nestgpu.SetKernelStatus("print_time", False)
        # 16-byte connections: 32-bit node index. The default 12-byte type has 20 bits
        # (at most 1,048,576 nodes), and 12% with 24 blocks makes more generators.
        nestgpu.SetKernelStatus("conn_struct_type", 1)
    return _ng


def _cstr(s):
    return ctypes.create_string_buffer(s.encode())


def _check():
    ng = _lib()
    if ng.GetErrorCode() != 0:
        raise RuntimeError(ng.GetErrorMessage())


# ---------------------------------------------------------------------------
# Kernel state
# ---------------------------------------------------------------------------

class _State:
    def __init__(self):
        self.dt = 0.1
        self.seed = 12345
        self.threads = 1
        self.rng = np.random.default_rng(self.seed)
        self.step = 0                 # simulated steps so far
        self.built = False            # True after Calibrate()
        self.groups = []              # every Create() call, in id order
        self.starts = []              # first id of each group, sorted
        self.next_device_id = DEVICE_ID_BASE
        self.n_gpu_nodes = 0
        self.pool_i0, self.pool_left, self.pool_chunks = 0, 0, []   # GEN_POOL
        self.npool_i0, self.npool_left, self.npool_chunks = 0, 0, []   # NEURON_POOL
        self.n_gpu_conns = 0          # connections made in NEST GPU so far
        self.conns = _Registry()
        self.is_gen = None            # per GPU node: is a generator (set at build)
        self.heap = []                # (step, seq, group) generator boundaries
        self.heap_seq = 0
        self.next_drain = 0
        self.stats = {"pieces": 0, "short_sine_pieces": 0, "empty_conn_queries": 0}

    @property
    def now_ms(self):
        return self.step * self.dt


def _to_steps(ms):
    return int(np.rint(float(ms) / _S.dt))


# ---------------------------------------------------------------------------
# Parameters: the subset of nest.random / nest.math the model uses
# ---------------------------------------------------------------------------

class _Param:
    def draw(self, n):
        raise NotImplementedError


class _Uniform(_Param):
    def __init__(self, min=0.0, max=1.0):
        self.lo, self.hi = float(min), float(max)

    def draw(self, n):
        return _S.rng.uniform(self.lo, self.hi, n)


class _Normal(_Param):
    def __init__(self, mean=0.0, std=1.0):
        self.mean, self.std = float(mean), float(std)

    def draw(self, n):
        return _S.rng.normal(self.mean, self.std, n)


class _Clip(_Param):
    def __init__(self, par, value, fn):
        self.par, self.value, self.fn = par, value, fn

    def draw(self, n):
        v = self.value.draw(n) if isinstance(self.value, _Param) else float(self.value)
        return self.fn(self.par.draw(n), v)


random = SimpleNamespace(uniform=_Uniform, normal=_Normal)
math = SimpleNamespace(max=lambda a, b: _Clip(a, b, np.maximum),
                       min=lambda a, b: _Clip(a, b, np.minimum))


def _values(v, n):
    """Scalar, sequence or Parameter -> float array of length n."""
    if isinstance(v, _Param):
        return np.asarray(v.draw(n), dtype=np.float64)
    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 0:
        return np.full(n, float(a))
    a = a.reshape(-1)
    if len(a) != n:
        raise ValueError(f"expected {n} values, got {len(a)}")
    return a


# ---------------------------------------------------------------------------
# Node groups (one per Create call)
# ---------------------------------------------------------------------------

class _Group:
    """kind: neuron, poisson, sine, recorder, multimeter, cue, slot."""

    def __init__(self, kind, model, n, first_id, i0=None):
        self.kind, self.model, self.n = kind, model, int(n)
        self.first_id, self.i0 = int(first_id), i0
        self.p = {}                   # host copy of parameters (arrays of length n)

    @property
    def last_id(self):
        return self.first_id + self.n - 1


class _GenGroup(_Group):
    """A poisson or sinusoidal generator group whose rate the backend drives."""

    def __init__(self, kind, model, n, first_id, i0):
        super().__init__(kind, model, n, first_id, i0)
        self.p.update(rate=np.zeros(n), start=np.zeros(n), stop=np.full(n, np.inf),
                      origin=np.zeros(n))
        if kind == "sine":
            self.p.update(amplitude=np.zeros(n), frequency=np.zeros(n), phase=np.zeros(n))
        self.last = None              # last rate array written to the GPU
        self.lead, self.followers = self, []   # GEN_SHARE: the group that drives for this one
        self.shift = np.zeros(n, np.int64)     # model delay - 1 step, per generator
        self.delay_set = np.zeros(n, bool)
        self._cells = None            # see one_or_all()

    def one_or_all(self):
        """WORKLOG 101: slice(0, 1) if all generators of the group have the same parameters (one value is enough), else all.
        _schedule() clears it after a parameter change."""
        if self._cells is None:
            same = all(np.all(v == v[0]) for v in (*self.p.values(), self.shift))
            self._cells = slice(0, 1) if same else slice(None)
        return self._cells

    def window_steps(self):
        """Steps during which each generator drives, in GPU (shifted) time."""
        c = self.one_or_all()
        origin, shift = self.p["origin"][c], self.shift[c]
        start = np.rint((origin + self.p["start"][c]) / _S.dt) + shift
        stop = origin + self.p["stop"][c]
        stop = np.where(np.isfinite(stop), np.rint(stop / _S.dt) + shift, np.inf)
        return start, stop

    def boundaries(self):
        start, stop = self.window_steps()
        b = np.unique(np.concatenate([start, stop[np.isfinite(stop)]]))
        return [int(s) for s in b]

    def sine_on(self, step):
        if self.kind != "sine":
            return False
        start, stop = self.window_steps()
        return bool(np.any((start <= step) & (step < stop) & (self.p["amplitude"][self.one_or_all()] != 0)))

    def rates(self, s0, s1):
        return sum((f._own_rates(s0, s1) for f in self.followers), self._own_rates(s0, s1))

    def _own_rates(self, s0, s1):
        start, stop = self.window_steps()
        c = self.one_or_all()
        on = (start <= s0) & (s0 < stop)
        r = self.p["rate"][c]
        if self.kind == "sine":
            t_mid = (0.5 * (s0 + s1) - self.shift[c]) * _S.dt
            r = r + self.p["amplitude"][c] * np.sin(
                2.0 * np.pi * self.p["frequency"][c] * t_mid / 1000.0
                + np.deg2rad(self.p["phase"][c]))
            r = np.maximum(r, 0.0)
        return np.broadcast_to(np.where(on, r, 0.0), self.n)


class _CueGroup(_Group):
    """A poisson_generator created after the build: becomes a cue on a slot."""


class _Slot:
    """A spare poisson_generator wired (weight 0) to every cell of one population."""

    def __init__(self, pop, i0):
        self.pop, self.i0 = pop, i0
        self.segments = []            # (start_step, stop_step, rate, local_targets, weight)
        self.conn_ids = None          # GPU connection id per target cell, by local index
        self.current = None           # segment whose weights are on the GPU
        self.last = None
        self.dirty = False

    def busy(self, s0, s1, margin):
        return any(not (s1 + margin <= a or s0 >= b + margin) for a, b, *_ in self.segments)

    def boundaries_of(self, seg):
        out = [seg[0]]
        if np.isfinite(seg[1]):
            out.append(int(seg[1]))
        return out


def _new_group(kind, model, n):
    ng = _lib()
    if kind in ("poisson", "sine") and GEN_POOL > 0:
        if _S.pool_left < int(n):                # new chunk of rate-0 generators
            size = max(GEN_POOL, int(n))
            seq = ng.Create("poisson_generator", size)
            _check()
            _S.pool_i0, _S.pool_left = seq.i0, size
            _S.pool_chunks.append((seq.i0, size))
            _S.n_gpu_nodes = max(_S.n_gpu_nodes, seq.i0 + size)
        i0 = _S.pool_i0
        _S.pool_i0 += int(n)
        _S.pool_left -= int(n)
        g = _GenGroup(kind, model, n, i0 + 1, i0)
    elif kind == "neuron" and NEURON_POOL > 0:
        if _S.npool_left < int(n):               # new chunk of neurons; the ones never used stay silent at rest
            size = max(NEURON_POOL, int(n))
            seq = ng.Create("izhikevich_het", size)
            _check()
            _S.npool_i0, _S.npool_left = seq.i0, size
            _S.npool_chunks.append((seq.i0, size))
            _S.n_gpu_nodes = max(_S.n_gpu_nodes, seq.i0 + size)
        i0 = _S.npool_i0
        _S.npool_i0 += int(n)
        _S.npool_left -= int(n)
        g = _Group(kind, model, n, i0 + 1, i0)
    elif kind in ("neuron", "poisson", "sine"):
        gpu_model = "izhikevich_het" if kind == "neuron" else "poisson_generator"
        seq = ng.Create(gpu_model, int(n))
        _check()
        i0 = seq.i0
        first = i0 + 1
        _S.n_gpu_nodes = max(_S.n_gpu_nodes, i0 + int(n))
        g = (_Group if kind == "neuron" else _GenGroup)(kind, model, n, first, i0)
    else:
        first = _S.next_device_id
        _S.next_device_id += int(n)
        g = (_CueGroup if kind == "cue" else _Group)(kind, model, n, first)
    pos = int(np.searchsorted(_S.starts, g.first_id))
    _S.starts.insert(pos, g.first_id)
    _S.groups.insert(pos, g)
    return g


def _split(ids):
    """ids (NEST-style) -> list of (group, local index array, position array)."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        return []
    gi = np.searchsorted(np.asarray(_S.starts, dtype=np.int64), ids, side="right") - 1
    out = []
    for k in np.unique(gi):
        if k < 0:
            raise ValueError("unknown node id")
        g = _S.groups[k]
        pos = np.flatnonzero(gi == k)
        loc = ids[pos] - g.first_id
        if np.any(loc >= g.n):
            raise ValueError("unknown node id")
        out.append((g, loc, pos))
    return out


def _runs(sorted_idx, gap=1):
    """Sorted unique ints -> list of (first, last) runs; gaps below `gap` are merged."""
    if len(sorted_idx) == 0:
        return []
    cut = np.flatnonzero(np.diff(sorted_idx) > gap) + 1
    return [(int(r[0]), int(r[-1])) for r in np.split(sorted_idx, cut)]


# ---------------------------------------------------------------------------
# NodeCollection / SynapseCollection
# ---------------------------------------------------------------------------

def _ids(x):
    if isinstance(x, NodeCollection):
        return x._ids
    if isinstance(x, (int, np.integer)):
        return np.array([int(x)], dtype=np.int64)
    return np.asarray(list(x), dtype=np.int64).reshape(-1)


class NodeCollection:
    def __init__(self, data=None):
        self._ids = np.zeros(0, np.int64) if data is None else _ids(data).copy()

    def __len__(self):
        return len(self._ids)

    def __iter__(self):
        for i in self._ids:
            yield NodeCollection([int(i)])

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return NodeCollection([int(self._ids[k])])
        if isinstance(k, slice):
            return NodeCollection(self._ids[k])
        return NodeCollection(self._ids[np.asarray(k)])

    def __add__(self, other):
        return NodeCollection(np.concatenate([self._ids, _ids(other)]))

    def __eq__(self, other):
        return isinstance(other, NodeCollection) and np.array_equal(self._ids, other._ids)

    __hash__ = object.__hash__

    def __contains__(self, i):
        return int(i) in set(self._ids.tolist())

    def __repr__(self):
        if len(self._ids) == 0:
            return "NodeCollection(<empty>)"
        return f"NodeCollection(ids={self._ids[0]}..{self._ids[-1]}, n={len(self._ids)})"

    def tolist(self):
        return self._ids.tolist()

    @property
    def global_id(self):
        return int(self._ids[0]) if len(self._ids) == 1 else tuple(self._ids.tolist())

    def get(self, *keys, output=""):
        if not keys:
            v = GetStatus(self)
            return v[0] if len(self) == 1 else v
        if len(keys) == 1 and isinstance(keys[0], str):
            v = GetStatus(self, keys[0])
            return v[0] if len(self) == 1 else v
        names = keys[0] if len(keys) == 1 else keys
        return {k: self.get(k) for k in names}

    def set(self, params=None, **kw):
        SetStatus(self, params if params is not None else kw)


class SynapseCollection:
    """Rows of the host connection registry."""

    def __init__(self, data=None):
        self._rows = (np.zeros(0, np.int64) if data is None
                      else np.asarray(list(data) if not isinstance(data, np.ndarray) else data,
                                      dtype=np.int64).reshape(-1))

    @property
    def _datum(self):
        return self._rows

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, k):
        if isinstance(k, (int, np.integer)):
            return SynapseCollection(self._rows[[k]])
        return SynapseCollection(self._rows[k])

    def get(self, keys=None, output=""):
        if keys is None:
            keys = ("source", "target", "weight", "delay")
        if isinstance(keys, str):
            return GetStatus(self, keys)
        return {k: GetStatus(self, k) for k in keys}

    def set(self, params=None, **kw):
        SetStatus(self, params if params is not None else kw)


# ---------------------------------------------------------------------------
# Connection registry (host copy of every model connection)
# ---------------------------------------------------------------------------

class _Registry:
    def __init__(self):
        self._chunks = []
        self.src = np.zeros(0, np.int32)   # GPU node index
        self.tgt = np.zeros(0, np.int32)
        self.w = np.zeros(0, np.float32)
        self.d = np.zeros(0, np.float32)
        self.gpu_id = None                 # GPU connection id per row (-1 = not mapped yet)

    def add(self, src, tgt, w, d):
        self._chunks.append((src.astype(np.int32), tgt.astype(np.int32),
                             w.astype(np.float32), d.astype(np.float32)))

    def merge(self):
        if self._chunks:
            parts = [(self.src, self.tgt, self.w, self.d)] + self._chunks
            self.src, self.tgt, self.w, self.d = (np.concatenate(c) for c in zip(*parts))
            self._chunks = []

    def __len__(self):
        return len(self.src) + sum(len(c[0]) for c in self._chunks)


def _select(arr, gpu_idx):
    """Boolean mask: arr in gpu_idx (sorted unique)."""
    if len(gpu_idx) == 0:
        return np.zeros(len(arr), bool)
    if gpu_idx[-1] - gpu_idx[0] + 1 == len(gpu_idx):
        return (arr >= gpu_idx[0]) & (arr <= gpu_idx[-1])
    return np.isin(arr, gpu_idx)


def _gpu_idx(x):
    """Node collection -> sorted unique GPU indices (raises on host-only nodes)."""
    ids = np.unique(_ids(x))
    for g, _loc, _pos in _split(ids):
        if g.i0 is None:
            raise ValueError(f"{g.model} has no connections on the GPU backend")
    return ids - 1


def GetConnections(source=None, target=None, synapse_model=None, synapse_label=None):
    if synapse_label is not None:
        raise NotImplementedError("synapse_label")
    if synapse_model not in (None, "static_synapse"):
        return SynapseCollection()
    reg = _S.conns
    reg.merge()
    mask = np.ones(len(reg.src), bool)
    if source is not None:
        mask &= _select(reg.src, _gpu_idx(source))
    if target is not None:
        mask &= _select(reg.tgt, _gpu_idx(target))
    return SynapseCollection(np.flatnonzero(mask))


def _gpu_conns(src_runs, tgt_runs):
    """GPU connection ids from source runs to target runs, chunked."""
    ng = _lib()
    lib = ng._nestgpu
    parts = []
    for t0, t1 in tgt_runs:
        n_t = t1 - t0 + 1
        step = max(1, MAX_QUERY_PAIRS // n_t)
        for s0, s1 in src_runs:
            for a in range(s0, s1 + 1, step):
                n_s = min(step, s1 + 1 - a)
                n = ctypes.c_int64(0)
                ptr = lib.NESTGPU_GetSeqSeqConnections(a, n_s, t0, n_t, -1, ctypes.byref(n))
                _check()
                if n.value:
                    parts.append(np.ctypeslib.as_array(ptr, shape=(n.value,)).copy())
                else:            # NEST GPU does not free its n_s*n_t*24 B scratch on an empty result
                    _S.stats["empty_conn_queries"] += 1
    return np.concatenate(parts) if parts else np.zeros(0, np.int64)


def _gpu_status(ids):
    ng = _lib()
    n = len(ids)
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    src = np.empty(n, np.int32)
    tgt = np.empty(n, np.int32)
    port = np.empty(n, np.int32)
    grp = np.empty(n, np.int32)
    d = np.empty(n, np.float32)
    w = np.empty(n, np.float32)
    ng.NESTGPU_GetConnectionStatus(
        ids.ctypes.data_as(ng.c_int64_p), n,
        src.ctypes.data_as(ng.c_int_p), tgt.ctypes.data_as(ng.c_int_p),
        port.ctypes.data_as(ng.c_int_p), grp.ctypes.data_as(ng.c_int_p),
        d.ctypes.data_as(ng.c_float_p), w.ctypes.data_as(ng.c_float_p))
    _check()
    return src, tgt, d, w


def _map_rows(rows):
    """GPU connection ids for registry rows (found by source, target, delay)."""
    reg = _S.conns
    if not reg.on_gpu[rows].all():
        raise NotImplementedError("weights of a shared generator (TINYHIPPO_GPU_GEN_SHARE=1)")
    need = rows[reg.gpu_id[rows] < 0]
    if need.size:
        tgt_set = np.unique(reg.tgt[need])
        # One target range per population; every unmapped row onto that range is
        # mapped at once. Sources are queried as exact runs (gap=1): every queried
        # source has a connection onto the range, so no query is empty (an empty
        # GetSeqSeqConnections leaks its GPU scratch). Cue slots are dropped below.
        ranges = [(int(tgt_set[pos].min()), int(tgt_set[pos].max()))
                  for _g, _loc, pos in _split(tgt_set + 1)]
        for t0, t1 in ranges:
            block = np.flatnonzero((reg.tgt >= t0) & (reg.tgt <= t1) & (reg.gpu_id < 0) & reg.on_gpu)
            srcs = np.unique(reg.src[block])
            ids = _gpu_conns(_runs(srcs), [(t0, t1)])
            s, t, d, _w = _gpu_status(ids)
            keep = np.isin(s, srcs)          # drop cue-slot connections
            ids, s, t, d = ids[keep], s[keep], t[keep], d[keep]
            if len(ids) != len(block):
                raise RuntimeError(f"connection map: {len(block)} host rows, "
                                   f"{len(ids)} GPU connections for targets {t0}..{t1}")
            ds = np.rint(d / _S.dt).astype(np.int64)
            dr = np.rint(_gpu_delays(reg.src[block], reg.d[block]) / _S.dt).astype(np.int64)
            o_gpu = np.lexsort((ds, t, s))
            o_reg = np.lexsort((dr, reg.tgt[block], reg.src[block]))
            if not (np.array_equal(s[o_gpu], reg.src[block][o_reg])
                    and np.array_equal(t[o_gpu], reg.tgt[block][o_reg])
                    and np.array_equal(ds[o_gpu], dr[o_reg])):
                raise RuntimeError("connection map: host and GPU connections differ")
            reg.gpu_id[block[o_reg]] = ids[o_gpu]
    return reg.gpu_id[rows]


def _write_weights(gpu_ids, w):
    ng = _lib()
    lib = ng._nestgpu
    gpu_ids = np.ascontiguousarray(gpu_ids, dtype=np.int64)
    if len(gpu_ids) == 0:
        return
    w = np.asarray(w, dtype=np.float32)
    if w.ndim == 0 or np.all(w == w.flat[0]):
        lib.NESTGPU_SetConnectionFloatParam(gpu_ids.ctypes.data_as(ng.c_int64_p), len(gpu_ids),
                                            ctypes.c_float(float(w.flat[0])), _cstr("weight"))
    else:
        vals = np.ascontiguousarray(w)
        ng.SetDistributionIntParam("distr_idx", ng.distribution_dict["array"])
        ng.SetDistributionIntParam("vect_size", 1)
        ng.SetDistributionFloatPtParam("array_pt", vals.ctypes.data_as(ctypes.c_void_p))
        lib.NESTGPU_SetConnectionFloatParamDistr(gpu_ids.ctypes.data_as(ng.c_int64_p),
                                                 len(gpu_ids), _cstr("weight"))
    _check()


# ---------------------------------------------------------------------------
# Kernel API
# ---------------------------------------------------------------------------

_KERNEL_IGNORED = {"local_num_threads", "print_time", "overwrite_files", "data_path",
                   "data_prefix", "total_num_virtual_procs"}


def version():
    return "nestgpu"


def ResetKernel():
    global _S
    if _S.groups or _S.built:
        raise RuntimeError("NEST GPU has no kernel reset: run each network in its own process")
    _S = _State()


def SetKernelStatus(params):
    ng = _lib()
    for k, v in dict(params).items():
        if k == "resolution":
            if _S.groups:
                raise RuntimeError("set the resolution before creating nodes")
            _S.dt = float(v)
            ng.SetTimeResolution(_S.dt)
        elif k == "rng_seed":
            _S.seed = int(v)
            _S.rng = np.random.default_rng(_S.seed)
            ng.SetRandomSeed(_S.seed)
        elif k == "local_num_threads":
            _S.threads = int(v)
        elif k in _KERNEL_IGNORED:
            pass
        else:
            raise KeyError(f"unknown kernel parameter {k!r} on the GPU backend")


def GetKernelStatus(keys=None):
    st = {"resolution": _S.dt, "rng_seed": _S.seed, "local_num_threads": _S.threads,
          "total_num_virtual_procs": 1, "num_processes": 1,
          "biological_time": _S.now_ms, "network_size": _S.n_gpu_nodes,
          "num_connections": len(_S.conns)}
    if keys is None:
        return st
    if isinstance(keys, str):
        return st[keys]
    return [st[k] for k in keys]


_MODELS = ("izhikevich", "poisson_generator", "sinusoidal_poisson_generator",
           "spike_recorder", "multimeter")


def Models(*args, **kwargs):
    return _MODELS


def node_models():
    return _MODELS


# ---------------------------------------------------------------------------
# Create / SetStatus / GetStatus
# ---------------------------------------------------------------------------

_KIND = {"izhikevich": "neuron", "poisson_generator": "poisson",
         "sinusoidal_poisson_generator": "sine", "spike_recorder": "recorder",
         "multimeter": "multimeter"}


def _param_dict(params, n):
    if params is None:
        return {}
    if isinstance(params, dict):
        return params
    params = list(params)
    if len(params) != n:
        raise ValueError("one parameter dict per node expected")
    keys = set().union(*(p.keys() for p in params))
    return {k: [p[k] for p in params] for k in keys}


def Create(model, n=1, params=None, positions=None):
    if positions is not None:
        raise NotImplementedError("spatial nodes")
    if model not in _KIND:
        raise NotImplementedError(f"model {model!r} on the GPU backend"
                                  + (" (use the default --rhythm-gen)"
                                     if model == "spike_generator" else ""))
    kind = _KIND[model]
    n = int(n)
    if _S.built and kind in ("poisson", "sine"):
        kind = "cue"
    elif _S.built and kind != "recorder":
        raise RuntimeError(f"NEST GPU cannot create {model} after the first Simulate")
    g = _new_group(kind, model, n)
    if kind == "neuron":
        _set_nodes(g, np.arange(n), dict(_NEST_IZH_DEFAULTS))
    elif kind in ("recorder", "multimeter"):
        g.sources = np.zeros(0, np.int64)
        g.t0 = _S.step
        g.p = {}
    elif kind == "cue":
        g.p = {"rate": np.zeros(n), "start": np.zeros(n), "stop": np.full(n, np.inf),
               "origin": np.zeros(n)}
    elif kind in ("poisson", "sine"):
        _schedule(g)
    p = _param_dict(params, n)
    if p:
        _set_nodes(g, np.arange(n), p)
    return NodeCollection(np.arange(g.first_id, g.first_id + n))


def _set_neuron(g, loc, key, vals):
    ng = _lib()
    lib = ng._nestgpu
    if key in _IZH_PARAMS:
        name, setter = _IZH_PARAMS[key], lib.NESTGPU_SetNeuronScalParamDistr
        scal = lib.NESTGPU_SetNeuronScalParam
    elif key in _IZH_VARS:
        name, setter = _IZH_VARS[key], lib.NESTGPU_SetNeuronScalVarDistr
        scal = lib.NESTGPU_SetNeuronScalVar
    elif key == "consistent_integration" and bool(np.all(vals)):
        return
    else:
        raise NotImplementedError(f"izhikevich parameter {key!r} on the GPU backend")
    arr = g.p.setdefault(key, np.zeros(g.n))
    arr[loc] = vals
    order = np.argsort(loc, kind="stable")
    loc, vals = loc[order], np.asarray(vals, dtype=np.float64)[order]
    for a, b in _runs(loc):
        v = vals[np.searchsorted(loc, a):np.searchsorted(loc, b) + 1]
        if np.all(v == v[0]):
            scal(g.i0 + a, b - a + 1, _cstr(name), ctypes.c_float(float(v[0])))
        else:
            buf = np.ascontiguousarray(v, dtype=np.float32)
            ng.SetDistributionIntParam("distr_idx", ng.distribution_dict["array"])
            ng.SetDistributionFloatPtParam("array_pt", buf.ctypes.data_as(ctypes.c_void_p))
            setter(g.i0 + a, b - a + 1, _cstr(name))
        _check()


def _set_nodes(g, loc, params):
    n = len(loc)
    if g.kind == "neuron":
        for k, v in params.items():
            _set_neuron(g, loc, k, _values(v, n))
    elif g.kind in ("poisson", "sine", "cue"):
        allowed = _SINE_KEYS if g.model == "sinusoidal_poisson_generator" else _GEN_KEYS
        for k, v in params.items():
            if k not in allowed:
                raise NotImplementedError(f"{g.model} parameter {k!r} on the GPU backend")
            if k == "individual_spike_trains":
                if not bool(np.all(v)):
                    raise NotImplementedError("individual_spike_trains=False")
                continue
            if g.kind == "cue" and _S.built and getattr(g, "connected", False):
                raise RuntimeError("cannot change a mid-run cue after it is connected")
            g.p[k][loc] = _values(v, n)
        if g.kind != "cue":
            _schedule(g)
    elif g.kind == "recorder":
        for k, v in params.items():
            if k == "n_events" and int(np.asarray(v).flat[0]) == 0:
                g.t0 = _S.step
            elif k in ("record_to", "label", "time_in_steps") or k in ("start", "stop", "origin"):
                g.p[k] = v
            else:
                raise NotImplementedError(f"spike_recorder parameter {k!r}")
    elif g.kind == "multimeter":
        g.p.update(params)


def SetStatus(nodes, params, val=None):
    if isinstance(nodes, SynapseCollection):
        return _set_conns(nodes, params, val)
    ids = _ids(nodes)
    if val is not None:
        params = {params: val}
    if isinstance(params, (list, tuple)):
        if len(params) != len(ids):
            raise ValueError("SetStatus: one dict per node expected")
        params = _param_dict(params, len(ids))
    for g, loc, pos in _split(ids):
        sub = {}
        for k, v in params.items():
            if isinstance(v, _Param) or np.ndim(v) == 0:
                sub[k] = v
            else:
                sub[k] = np.asarray(v, dtype=object if k == "spike_times" else None)[pos]
        _set_nodes(g, loc, sub)


def _set_conns(conns, params, val):
    if val is not None:
        params = {params: val}
    reg = _S.conns
    reg.merge()
    rows = conns._rows
    for k, v in params.items():
        if k != "weight":
            raise NotImplementedError(f"connection parameter {k!r} on the GPU backend")
        w = _values(v, len(rows)).astype(np.float32)
        reg.w[rows] = w
        if _S.built:
            _write_weights(_map_rows(rows), w)


def _events(g):
    """spike_recorder events from the host spike store."""
    srcs = np.unique(g.sources)
    t_from = g.t0 * _S.dt
    senders, times = [], []
    for pg, loc, _pos in _split(srcs):
        if pg.kind != "neuron" or not hasattr(pg, "spikes"):
            continue
        _merge_spikes(pg)
        s_loc, t = pg.spikes
        m = np.isin(s_loc, loc) & (t > t_from)
        senders.append(s_loc[m].astype(np.int64) + pg.first_id)
        times.append(t[m])
    if not senders:
        return {"senders": np.zeros(0, np.int64), "times": np.zeros(0)}
    s, t = np.concatenate(senders), np.concatenate(times)
    o = np.argsort(t, kind="stable")
    return {"senders": s[o], "times": t[o]}


def _node_value(g, loc, key):
    if key == "global_id":
        return [int(g.first_id + i) for i in loc]
    if key == "model":
        return [g.model] * len(loc)
    if g.kind == "recorder":
        if key == "events":
            return [_events(g)]
        if key == "n_events":
            return [len(_events(g)["times"])]
        return [g.p.get(key)]
    if g.kind == "multimeter":
        raise NotImplementedError("multimeter data on the GPU backend")
    if key in g.p:
        return list(np.asarray(g.p[key])[loc])
    if g.kind == "neuron" and key in _IZH_VARS:
        ng = _lib()
        return [float(ng.GetStatus(int(g.i0 + i), _IZH_VARS[key])) for i in loc]
    raise NotImplementedError(f"GetStatus {key!r} for {g.model} on the GPU backend")


def GetStatus(nodes, keys=None, output=""):
    if isinstance(nodes, SynapseCollection):
        return _get_conns(nodes, keys)
    ids = _ids(nodes)
    if keys is None:
        raise NotImplementedError("GetStatus without keys on the GPU backend")
    single = isinstance(keys, str)
    names = [keys] if single else list(keys)
    out = [None] * len(ids)
    for g, loc, pos in _split(ids):
        cols = [_node_value(g, loc, k) for k in names]
        for j, p in enumerate(pos):
            out[p] = cols[0][j] if single else tuple(c[j] for c in cols)
    return tuple(out)


def _get_conns(conns, key):
    reg = _S.conns
    reg.merge()
    rows = conns._rows
    if key == "weight":
        return reg.w[rows].astype(np.float64)
    if key == "delay":
        return reg.d[rows].astype(np.float64)
    if key == "source":
        return reg.src[rows].astype(np.int64) + 1
    if key == "target":
        return reg.tgt[rows].astype(np.int64) + 1
    if key == "synapse_model":
        return np.array(["static_synapse"] * len(rows))
    if isinstance(key, (list, tuple)):
        return [_get_conns(conns, k) for k in key]
    raise NotImplementedError(f"connection parameter {key!r} on the GPU backend")


# ---------------------------------------------------------------------------
# Connect
# ---------------------------------------------------------------------------

def _rule(conn_spec):
    if conn_spec is None:
        return "all_to_all", {}
    if isinstance(conn_spec, str):
        return conn_spec, {}
    spec = dict(conn_spec)
    return spec.pop("rule"), spec


def _pairs(pre, post, rule, spec):
    """Expand a connection rule into (source, target) GPU index arrays."""
    rng = _S.rng
    n_pre, n_post = len(pre), len(post)
    autapses = spec.pop("allow_autapses", True)
    multapses = spec.pop("allow_multapses", True)
    if rule == "one_to_one":
        if n_pre != n_post:
            raise ValueError("one_to_one needs equal sizes")
        src, tgt = pre, post
    elif rule == "all_to_all":
        src, tgt = np.tile(pre, n_post), np.repeat(post, n_pre)
    elif rule == "fixed_indegree":
        k = int(spec.pop("indegree"))
        if multapses:
            src = pre[rng.integers(0, n_pre, (n_post, k))]
        else:
            if k > n_pre:
                raise ValueError("indegree larger than the source population")
            src = np.stack([pre[rng.choice(n_pre, k, replace=False)] for _ in range(n_post)])
        tgt = np.repeat(post[:, None], k, axis=1)
        if not autapses:
            for _ in range(1000):
                bad = src == tgt
                if not bad.any():
                    break
                src[bad] = pre[rng.integers(0, n_pre, int(bad.sum()))]
            else:
                raise RuntimeError("could not avoid autapses")
            if not multapses:
                raise NotImplementedError("allow_autapses=False with allow_multapses=False")
        src, tgt = src.reshape(-1), tgt.reshape(-1)
    elif rule == "pairwise_bernoulli":
        p = float(spec.pop("p"))
        if n_pre * n_post <= 50_000_000:
            m = rng.random((n_post, n_pre)) < p
            ti, si = np.nonzero(m)
        else:
            si_l, ti_l = [], []
            for j in range(n_post):
                s = np.flatnonzero(rng.random(n_pre) < p)
                si_l.append(s)
                ti_l.append(np.full(len(s), j))
            si, ti = np.concatenate(si_l), np.concatenate(ti_l)
        src, tgt = pre[si], post[ti]
        if not autapses:
            keep = src != tgt
            src, tgt = src[keep], tgt[keep]
    else:
        raise NotImplementedError(f"connection rule {rule!r} on the GPU backend")
    if spec:
        raise NotImplementedError(f"conn_spec keys {sorted(spec)} on the GPU backend")
    return np.asarray(src, np.int64), np.asarray(tgt, np.int64)


def _syn_values(syn_spec, n, rule, n_pre, n_post):
    syn = {} if syn_spec is None else ({"synapse_model": syn_spec}
                                       if isinstance(syn_spec, str) else dict(syn_spec))
    model = syn.pop("synapse_model", "static_synapse")
    if model != "static_synapse":
        raise NotImplementedError(f"synapse model {model!r} on the GPU backend")
    if int(syn.pop("receptor_type", 0)) != 0:
        raise NotImplementedError("receptor_type on the GPU backend")
    out = {}
    for k in ("weight", "delay"):
        v = syn.pop(k, 1.0)
        if not isinstance(v, _Param) and np.ndim(v) == 2:
            a = np.asarray(v, dtype=np.float64)
            if rule == "all_to_all" and a.shape == (n_post, n_pre):
                v = a.reshape(-1)          # same order as _pairs: target-major
            elif rule == "fixed_indegree" and a.shape[0] == n_post:
                v = a.reshape(-1)
            else:
                raise ValueError(f"{k} array shape {a.shape} for rule {rule}")
        out[k] = _values(v, n)
    if syn:
        raise NotImplementedError(f"syn_spec keys {sorted(syn)} on the GPU backend")
    steps = np.maximum(np.rint(out["delay"] / _S.dt), 1)
    out["delay"] = steps * _S.dt
    return out["weight"], out["delay"]


def _note_gen_delay(g, src, d):
    """Record each generator's delay (limit 6 in the module docstring)."""
    m = (src >= g.i0) & (src < g.i0 + g.n)
    loc = (src[m] - g.i0).astype(np.int64)
    steps = np.rint(d[m] / _S.dt).astype(np.int64)
    shift = steps - 1
    clash = g.delay_set[loc] & (g.shift[loc] != shift)
    order = np.argsort(loc, kind="stable")
    ls, ss = loc[order], shift[order]
    if clash.any() or np.any((np.diff(ls) == 0) & (np.diff(ss) != 0)):
        raise NotImplementedError(f"{g.model}: one generator with several delays on the GPU backend")
    g.shift[loc] = shift
    g.delay_set[loc] = True


def _gpu_delays(src, d):
    """Delays as built on the GPU: 1 step for every generator connection."""
    return np.where(_S.is_gen[src], np.float32(_S.dt), d).astype(np.float32)


def Connect(pre, post, conn_spec=None, syn_spec=None, return_synapsecollection=False):
    pre_ids, post_ids = _ids(pre), _ids(post)
    if len(pre_ids) == 0 or len(post_ids) == 0:
        return None
    pre_g, post_g = _split(pre_ids), _split(post_ids)
    if len(post_g) == 1 and post_g[0][0].kind == "recorder":
        rec = post_g[0][0]
        rec.sources = np.concatenate([rec.sources, pre_ids])
        return None
    if len(pre_g) == 1 and pre_g[0][0].kind == "multimeter":
        mm = pre_g[0][0]
        mm.sources = np.concatenate([mm.sources, post_ids])
        return None
    if any(g.kind == "cue" for g, _l, _p in pre_g):
        return _connect_cue(pre_g, post_ids, conn_spec, syn_spec)
    for g, _l, _p in pre_g + post_g:
        if g.i0 is None:
            raise NotImplementedError(f"Connect with {g.model} on the GPU backend")
    if _S.built:
        raise RuntimeError("NEST GPU cannot connect after the first Simulate")
    rule, spec = _rule(conn_spec)
    pre_idx, post_idx = pre_ids - 1, post_ids - 1
    src, tgt = _pairs(pre_idx, post_idx, rule, spec)
    w, d = _syn_values(syn_spec, len(src), rule, len(pre_idx), len(post_idx))
    for g, _l, _p in pre_g:
        if isinstance(g, _GenGroup):
            _note_gen_delay(g, src, d)
    _S.conns.add(src, tgt, w, d)
    if return_synapsecollection:
        raise NotImplementedError("return_synapsecollection")
    return None


# ---------------------------------------------------------------------------
# Mid-run cues on spare generators
# ---------------------------------------------------------------------------

def _connect_cue(pre_g, post_ids, conn_spec, syn_spec):
    if len(pre_g) != 1:
        raise NotImplementedError("one cue generator group per Connect")
    cue = pre_g[0][0]
    rule, spec = _rule(conn_spec)
    if spec:
        raise NotImplementedError(f"cue conn_spec {spec}")
    if rule == "one_to_one":
        if cue.n != len(post_ids):
            raise ValueError("one_to_one needs equal sizes")
    elif not (rule == "all_to_all" and cue.n == 1):
        raise NotImplementedError(f"mid-run cue with rule {rule!r}")
    syn = dict(syn_spec or {})
    if syn.pop("synapse_model", "static_synapse") != "static_synapse":
        raise NotImplementedError("mid-run cue synapse model")
    w = syn.pop("weight", 1.0)
    d = float(syn.pop("delay", 1.0))
    if syn or np.ndim(w) != 0 or isinstance(w, _Param):
        raise NotImplementedError("mid-run cue needs a scalar weight and delay")
    if abs(d - CUE_DELAY) > 1e-9:
        raise NotImplementedError(f"mid-run cue delay must be {CUE_DELAY} ms (got {d})")
    for k in ("rate", "start", "stop", "origin"):
        if not np.all(cue.p[k] == cue.p[k][0]):
            raise NotImplementedError(f"mid-run cue with per-generator {k}")
    rate = float(cue.p["rate"][0])
    o = float(cue.p["origin"][0])
    shift = _to_steps(CUE_DELAY) - 1             # limit 6: slots run with a 1-step delay
    s0 = max(_to_steps(o + cue.p["start"][0]), _S.step) + shift
    stop = o + cue.p["stop"][0]
    s1 = _to_steps(stop) + shift if np.isfinite(stop) else np.inf
    margin = _to_steps(CUE_DELAY) + SINE_CHUNK_STEPS
    cue.connected = True
    for pop, loc, _pos in _split(post_ids):
        if pop.kind != "neuron":
            raise NotImplementedError("mid-run cue onto a non-neuron")
        slot = next((sl for sl in pop.slots if not sl.busy(s0, s1, margin)), None)
        if slot is None:
            raise RuntimeError(f"no free cue slot on {pop.model} ids {pop.first_id}.."
                               f"{pop.last_id}: raise TINYHIPPO_GPU_CUE_SLOTS (now {CUE_SLOTS})")
        seg = (s0, s1, rate, np.unique(loc), float(w))
        slot.segments.append(seg)
        for b in slot.boundaries_of(seg):
            _push(b, slot)
    return None


def _slot_ids(slot):
    if slot.conn_ids is None:
        pop = slot.pop
        ids = _gpu_conns([(slot.i0, slot.i0)], [(pop.i0, pop.i0 + pop.n - 1)])
        _s, t, _d, _w = _gpu_status(ids)
        if len(ids) != pop.n:
            raise RuntimeError("cue slot: wrong number of connections")
        slot.conn_ids = ids[np.argsort(t - pop.i0)]
    return slot.conn_ids


def _apply_slot(slot, s0):
    seg = next((g for g in slot.segments if g[0] <= s0 < g[1]), None)
    if seg is not None and seg is not slot.current:
        ids = _slot_ids(slot)
        if slot.current is not None:
            _write_weights(ids[slot.current[3]], 0.0)
        _write_weights(ids[seg[3]], seg[4])
        slot.current = seg
    rate = seg[2] if seg is not None else 0.0
    if slot.last != rate:
        _write_rate(slot.i0, 1, np.array([rate]))
        slot.last = rate


# ---------------------------------------------------------------------------
# Build and simulate
# ---------------------------------------------------------------------------

def _push(step, obj):
    if step >= _S.step or not _S.built:
        heapq.heappush(_S.heap, (int(step), _S.heap_seq, obj))
        _S.heap_seq += 1


def _schedule(g):
    g._cells = None
    for b in g.boundaries():
        _push(b, g.lead)
    g.lead.dirty = True


def _write_rate(i0, n, r):
    ng = _lib()
    lib = ng._nestgpu
    r = np.asarray(r, dtype=np.float32)
    if np.all(r == r[0]):
        lib.NESTGPU_SetNeuronScalParam(i0, n, _cstr("rate"), ctypes.c_float(float(r[0])))
    else:
        buf = np.ascontiguousarray(r)
        ng.SetDistributionIntParam("distr_idx", ng.distribution_dict["array"])
        ng.SetDistributionFloatPtParam("array_pt", buf.ctypes.data_as(ctypes.c_void_p))
        lib.NESTGPU_SetNeuronScalParamDistr(i0, n, _cstr("rate"))
    _check()


def _connect_arrays(src, tgt, w, d):
    """WORKLOG 102: NEST GPU 2.0.0 keeps connections in blocks of 2^24. When one Connect call continues in the next block, that
    part gets the weights and delays from the start of the arrays. So a call ends where the block ends."""
    ng = _lib()
    lib = ng._nestgpu
    a = 0
    while a < len(src):
        b = min(a + CONNECT_CHUNK, len(src), a + CONN_BLOCK - _S.n_gpu_conns % CONN_BLOCK)
        sl = slice(a, b)
        s = np.ascontiguousarray(src[sl], dtype=np.int32)
        t = np.ascontiguousarray(tgt[sl], dtype=np.int32)
        ww = np.ascontiguousarray(w[sl], dtype=np.float32)
        dd = np.ascontiguousarray(d[sl], dtype=np.float32)
        ng.ConnSpecInit()
        ng.SetConnSpecParam("rule", ng.conn_rule_name.index("one_to_one"))
        ng.SynSpecInit()
        ng.SetSynSpecFloatPtParam("weight_array", ww.ctypes.data_as(ctypes.c_void_p))
        ng.SetSynSpecFloatPtParam("delay_array", dd.ctypes.data_as(ctypes.c_void_p))
        lib.NESTGPU_ConnectGroupGroup(ctypes.c_void_p(s.ctypes.data), len(s),
                                      ctypes.c_void_p(t.ctypes.data), len(t))
        _check()
        _S.n_gpu_conns += b - a
        a = b


def _share_generators(reg):
    """WORKLOG 101: Poisson groups with the same targets, weights and delays (e.g. the pattern drive of every block) become one
    GPU group that fires at the sum of their rates. A sum of independent Poisson trains is a Poisson train, so each cell gets
    the same input statistics; the random numbers differ. Returns the mask of registry rows that exist on the GPU."""
    on_gpu, leads, n_shared = np.ones(len(reg.src), bool), {}, 0
    rows = np.flatnonzero(_S.is_gen[reg.src])
    rows = rows[np.argsort(reg.src[rows], kind="stable")]
    src = reg.src[rows]
    for g in _S.groups:
        if g.kind != "poisson":
            continue
        mine = rows[np.searchsorted(src, g.i0):np.searchsorted(src, g.i0 + g.n)]
        key = (g.n, (reg.src[mine] - g.i0).tobytes(), reg.tgt[mine].tobytes(), reg.w[mine].tobytes(), reg.d[mine].tobytes())
        lead = leads.setdefault(key, g)
        if lead is not g:
            g.lead = lead
            lead.followers.append(g)
            on_gpu[mine] = False
            n_shared += 1
    print(f"  [nestgpu] shared generators: {n_shared} groups driven by {len(leads)}, "
          f"{int((~on_gpu).sum()):,} of {len(rows):,} generator connections dropped")
    return on_gpu


def _build():
    ng = _lib()
    neurons = [g for g in _S.groups if g.kind == "neuron"]
    for pop in neurons:                       # spare generators for mid-run cues
        pop.slots = []
        for _ in range(CUE_SLOTS):
            seq = ng.Create("poisson_generator", 1)
            _check()
            ng.Connect(seq, ng.NodeSeq(pop.i0, pop.n), {"rule": "all_to_all"},
                       {"weight": 0.0, "delay": _S.dt})     # limit 6: 1-step delay
            _check()
            _S.n_gpu_conns += pop.n
            pop.slots.append(_Slot(pop, seq.i0))
            _S.n_gpu_nodes = max(_S.n_gpu_nodes, seq.i0 + 1)
    _S.is_gen = np.zeros(_S.n_gpu_nodes, bool)
    for a, size in _S.pool_chunks:
        _S.is_gen[a:a + size] = True
    for g in _S.groups:
        if isinstance(g, _GenGroup):
            _S.is_gen[g.i0:g.i0 + g.n] = True
    reg = _S.conns
    reg.merge()
    reg.on_gpu = _share_generators(reg) if GEN_SHARE else np.ones(len(reg.src), bool)
    k = reg.on_gpu if GEN_SHARE else slice(None)
    _connect_arrays(reg.src[k], reg.tgt[k], reg.w[k], _gpu_delays(reg.src[k], reg.d[k]))
    for i0, n, _pops in _rec_units():
        ng.ActivateRecSpikeTimes(ng.NodeSeq(i0, n), REC_MAX_SPIKES)
        _check()
    for pop in neurons:
        # WORKLOG 77: NEST GPU messages name the GPU index; this maps it to the backend ids in the HDF5
        print(f"  [nestgpu] neuron ids {pop.first_id}..{pop.first_id + pop.n - 1} = GPU {pop.i0}..{pop.i0 + pop.n - 1}")
        pop.spike_parts = []
        pop.spikes = (np.zeros(0, np.int32), np.zeros(0))
    ng.Calibrate()
    _check()
    reg.gpu_id = np.full(len(reg.src), -1, np.int64)
    _S.built = True
    _S.next_drain = _S.step + _to_steps(DRAIN_MS)
    _S.heap = []                     # generator delays are known now: reschedule
    for g in _S.groups:
        if g.kind in ("poisson", "sine"):
            _schedule(g)


def _rec_units():
    """NEST GPU records spikes per node group: (first node, size, populations in it, in node order)."""
    pops = [g for g in _S.groups if g.kind == "neuron"]
    units = _S.npool_chunks or [(p.i0, p.n) for p in pops]
    return [(i0, n, [p for p in pops if i0 <= p.i0 < i0 + n]) for i0, n in units]


def _drain():
    ng = _lib()
    lib = ng._nestgpu
    for i0, n, pops in _rec_units():
        n_pp = (ng.c_int_p * 1)()
        t_ppp = (ng.c_float_pp * 1)()
        lib.NESTGPU_GetRecSpikeTimes(i0, n, ctypes.cast(n_pp, ng.c_int_pp),
                                     ctypes.cast(t_ppp, ng.c_float_ppp))
        _check()
        counts = np.ctypeslib.as_array(n_pp[0], shape=(n,)).copy()
        idx = np.flatnonzero(counts)
        if idx.size == 0:
            continue
        ptrs = np.ctypeslib.as_array(ctypes.cast(t_ppp[0], ctypes.POINTER(ctypes.c_uint64)), shape=(n,))
        times = np.frombuffer(b"".join(map(ctypes.string_at, ptrs[idx].tolist(), (4 * counts[idx]).tolist())),
                              dtype=np.float32).astype(np.float64)
        first = np.concatenate([[0], np.cumsum(counts)])
        for pop in pops:
            a, b = pop.i0 - i0, pop.i0 - i0 + pop.n
            c = counts[a:b]
            if c.max(initial=0) >= REC_MAX_SPIKES:
                raise RuntimeError(f"spike buffer full on {pop.model} ids {pop.first_id}..: "
                                   f"lower TINYHIPPO_GPU_DRAIN_MS or raise TINYHIPPO_GPU_REC_MAX")
            if c.any():
                pop.spike_parts.append((np.repeat(np.arange(pop.n, dtype=np.int32), c), times[first[a]:first[b]]))
    _S.next_drain = _S.step + _to_steps(DRAIN_MS)


def _merge_spikes(pop):
    if pop.spike_parts:
        parts = [pop.spikes] + pop.spike_parts
        pop.spikes = (np.concatenate([p[0] for p in parts]),
                      np.concatenate([p[1] for p in parts]))
        pop.spike_parts = []


def Simulate(t_ms):
    ng = _lib()
    if not _S.built:
        _build()
    target = _S.step + _to_steps(t_ms)
    gens = [g for g in _S.groups if g.kind in ("poisson", "sine") and g.lead is g]
    sines = [g for g in gens if g.kind == "sine"]
    while _S.step < target:
        s0 = _S.step
        while _S.heap and _S.heap[0][0] <= s0:
            _st, _sq, obj = heapq.heappop(_S.heap)
            obj.dirty = True
        on = [g for g in sines if g.sine_on(s0)]
        nxt = _S.heap[0][0] if _S.heap else target
        s1 = min(target, nxt, _S.next_drain)
        if on:
            s1 = min(s1, s0 + SINE_CHUNK_STEPS)
            if s1 - s0 < SINE_CHUNK_STEPS:
                _S.stats["short_sine_pieces"] += 1
        for g in gens:
            if g.dirty or g in on:
                r = g.rates(s0, s1)
                if g.last is None or not np.array_equal(r, g.last):
                    _write_rate(g.i0, g.n, r)
                    g.last = r
                g.dirty = False
        for pop in _S.groups:
            if pop.kind == "neuron":
                for slot in pop.slots:
                    if slot.dirty:
                        _apply_slot(slot, s0)
                        slot.dirty = False
        ng.Simulate((s1 - s0) * _S.dt)
        _check()
        _S.stats["pieces"] += 1
        _S.step = s1
        if _S.step >= _S.next_drain:
            _drain()
    _drain()


_S = _State()

API = ("version", "NodeCollection", "SynapseCollection", "random", "math",
       "ResetKernel", "SetKernelStatus", "GetKernelStatus", "Models", "node_models",
       "Create", "Connect", "GetConnections", "SetStatus", "GetStatus", "Simulate")
