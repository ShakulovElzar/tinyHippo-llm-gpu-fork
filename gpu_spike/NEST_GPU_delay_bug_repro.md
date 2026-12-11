# NEST GPU: connection delays are wrong when a network has more than 2^24 connections

**Environment.** NEST GPU 2.0.0 (built from source), CUDA 12.4, driver 621.47, RTX 4060 Ti 16 GB, Python 3.10.

## Minimal reproduction (no model code)

The script below creates N `izhikevich` nodes and M random (source, target)
connections with random weights and delays (1.0–5.9 ms, dt 0.1 ms) through `ConnectGroupGroup` with the `one_to_one`
rule and `weight_array` / `delay_array`, in calls of 10 M connections. After `Calibrate` it reads every connection
back with `GetConnectionStatus` and compares the (source, target, delay) multisets.

```
python3 conn_readback_repro.py N M [SEED] [CONN_STRUCT_TYPE] [ids|seqseq] [bysource]
```

| N nodes | M connections | wrong delays |
|---|---|---|
| 100,000 | 16,000,000 | 0 |
| 100,000 | 16,777,216 (2^24) | 0 |
| 100,000 | **16,777,217** | **1** |
| 100,000 | 20,000,000 | 3,158,151 (15.8%) |
| 2,000,000 | 10,000,000 | 0 |
| 2,000,000 | 20,000,000 | 15.8% |
| 3,300,000 | 60,000,000 | 31.6% |

- The threshold is the number of connections (exactly 2^24), not the number of nodes.
- Sources and targets read back correctly; only delays are wrong.
- Same result with `conn_struct_type` 0 and 1, with ids taken from `GetSeqSeqConnections` (`seqseq`) or 0..M−1
  (`ids`), and when reading back in chunks of 1 M ids (`READ_CHUNK=1e6`).
- With the delay set by the source (`bysource`: delay = 10 + source mod 50 steps), the read-back delay does not match
  the read-back source of the same connection, so the error is inside the stored key, not a reordering of the readback.
  Wrong connections are spread evenly over all connection ids.
- Not checked: whether the simulation uses the wrong delays (only the read-back is tested).

### Script `conn_readback_repro.py`

```python
#!/usr/bin/env python3
"""Minimal NEST GPU check: do the connections read back equal the ones requested?

Creates N izhikevich nodes, connects M random (source, target) pairs with random weights and delays through
ConnectGroupGroup with one_to_one arrays (as simbackend_nestgpu does), calibrates, reads every connection back with
GetConnectionStatus and compares the (source, target, delay) multisets.
Usage: conn_readback_repro.py N M [SEED] [CONN_STRUCT_TYPE] [ids|seqseq]
"""
import ctypes
import os
import sys

import numpy as np
import nestgpu as ng

N, M = int(float(sys.argv[1])), int(float(sys.argv[2]))
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
cst = int(sys.argv[4]) if len(sys.argv) > 4 else 1
CHUNK = 10_000_000
dt = 0.1

ng.SetKernelStatus("verbosity_level", 0)
ng.SetKernelStatus("conn_struct_type", cst)
ng.SetTimeResolution(dt)
lib = ng._nestgpu
rng = np.random.default_rng(seed)

ng.Create("izhikevich", N)
src = rng.integers(0, N, M).astype(np.int32)
tgt = rng.integers(0, N, M).astype(np.int32)
w = rng.uniform(0.1, 1.0, M).astype(np.float32)
d_steps = rng.integers(10, 60, M)                       # 1.0 .. 5.9 ms
if "bysource" in sys.argv:                              # delay fixed by source: a wrong delay is visible per connection id
    d_steps = 10 + src.astype(np.int64) % 50
d = (d_steps * dt).astype(np.float32)

for a in range(0, M, CHUNK):
    sl = slice(a, a + CHUNK)
    s = np.ascontiguousarray(src[sl]); t = np.ascontiguousarray(tgt[sl])
    ww = np.ascontiguousarray(w[sl]); dd = np.ascontiguousarray(d[sl])
    ng.ConnSpecInit()
    ng.SetConnSpecParam("rule", ng.conn_rule_name.index("one_to_one"))
    ng.SynSpecInit()
    ng.SetSynSpecFloatPtParam("weight_array", ww.ctypes.data_as(ctypes.c_void_p))
    ng.SetSynSpecFloatPtParam("delay_array", dd.ctypes.data_as(ctypes.c_void_p))
    lib.NESTGPU_ConnectGroupGroup(ctypes.c_void_p(s.ctypes.data), len(s), ctypes.c_void_p(t.ctypes.data), len(t))
ng.Calibrate()

n_conn = ng.GetNConnections() if hasattr(ng, "GetNConnections") else M
if len(sys.argv) > 5 and sys.argv[5] == "seqseq":   # ids as the backend gets them: GetSeqSeqConnections per target range
    parts, step = [], max(1, 20_000_000 // N)
    for t0 in range(0, N, step):
        n = ctypes.c_int64(0)
        ptr = lib.NESTGPU_GetSeqSeqConnections(0, N, t0, min(step, N - t0), -1, ctypes.byref(n))
        if n.value:
            parts.append(np.ctypeslib.as_array(ptr, shape=(n.value,)).copy())
    ids = np.concatenate(parts).astype(np.int64)
    print(f"seqseq: {len(ids):,} ids, min {ids.min():,} max {ids.max():,}, unique {len(np.unique(ids)):,}")
else:
    ids = np.arange(M, dtype=np.int64)
gs = np.empty(M, np.int32); gt = np.empty(M, np.int32); gp = np.empty(M, np.int32); gg = np.empty(M, np.int32)
gd = np.empty(M, np.float32); gw = np.empty(M, np.float32)
RB = int(float(os.environ.get("READ_CHUNK", "0"))) or M   # ids per GetConnectionStatus call
for a in range(0, M, RB):
    b = min(M, a + RB)
    ng.NESTGPU_GetConnectionStatus(ids[a:b].ctypes.data_as(ng.c_int64_p), b - a,
                                   gs[a:b].ctypes.data_as(ng.c_int_p), gt[a:b].ctypes.data_as(ng.c_int_p),
                                   gp[a:b].ctypes.data_as(ng.c_int_p), gg[a:b].ctypes.data_as(ng.c_int_p),
                                   gd[a:b].ctypes.data_as(ng.c_float_p), gw[a:b].ctypes.data_as(ng.c_float_p))
gds = np.rint(gd / dt).astype(np.int64)
o_req = np.lexsort((d_steps, tgt, src)); o_gpu = np.lexsort((gds, gt, gs))
ok_s = np.mean(gs[o_gpu] == src[o_req]); ok_t = np.mean(gt[o_gpu] == tgt[o_req]); ok_d = np.mean(gds[o_gpu] == d_steps[o_req])
bad = not (ok_s == 1 and ok_t == 1 and ok_d == 1)
print(f"N {N:,} M {M:,} conn_struct_type {cst} n_conn {n_conn}: source {ok_s:.6f} target {ok_t:.6f} "
      f"delay {ok_d:.6f} -> {'DIFFER' if bad else 'OK'}", flush=True)
if "bysource" in sys.argv:
    wrong = np.flatnonzero(gds != 10 + gs.astype(np.int64) % 50)
    print(f"bysource: {len(wrong):,} wrong delays; connection ids {wrong.min() if len(wrong) else '-'}.."
          f"{wrong.max() if len(wrong) else '-'}; per 1M ids: "
          + " ".join(str(int(c)) for c in np.bincount(wrong // 1_000_000, minlength=(M + 999_999) // 1_000_000)))
    exp = 10 + gs.astype(np.int64) % 50
    for v in np.unique(exp[wrong])[:60]:
        m = wrong[exp[wrong] == v]
        print(f"  expected delay {v} steps: {len(m):,} wrong of {int(np.sum(exp == v)):,}; read back as "
              f"{dict(zip(*np.unique(gds[m], return_counts=True)))}")
if bad:
    o_g, o_r = gs[o_gpu], src[o_req]
    i = int(np.flatnonzero((o_g != o_r) | (gt[o_gpu] != tgt[o_req]) | (gds[o_gpu] != d_steps[o_req]))[0])
    print(f"first mismatch at sorted row {i}: requested ({o_r[i]}, {tgt[o_req][i]}, {d_steps[o_req][i]}) "
          f"got ({o_g[i]}, {gt[o_gpu][i]}, {gds[o_gpu][i]})")
    print(f"max requested source {src.max():,}, max read-back source {gs.max():,}; "
          f"max requested target {tgt.max():,}, max read-back target {gt.max():,}")
sys.exit(1 if bad else 0)
```

## Effect on the tinyHippo model at 12% (seed 606, `hpc/flags/p67.flags`)

A second script builds the model on NEST GPU and compares every GPU connection with
the host copy, per target population (no simulation).

| | `--dg-scale 1` | `--dg-scale 11` |
|---|---|---|
| connections | 59.4 M | 83.8 M |
| wrong delays | 73,779 (0.12%), all onto CA1 PYR | more than 4.3 M (about 5%): CA1 PYR 425,090; DG granule cells 3,597,500 (14% of their inputs); one more population 271,066 |

Errors show only where delays differ between connections (CA1 PYR inputs with heterogeneity, DG with
`--dg-delay-jitter 4`). This explains the host/GPU map failure at `--dg-scale 11` (WORKLOG §74d). It is likely, but not
shown, that it also causes the runaway at `--dg-scale 12` (§77).
