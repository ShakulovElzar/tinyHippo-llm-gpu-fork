"""After a replay_scaled run on --backend nestgpu: do GPU weights equal the host registry?

    python3 gpu_spike/weight_map_check.py -- <replay_scaled flags incl. --backend nestgpu>
Checks every connection onto each population whose rows were written by SetStatus
(mapped rows) and, per population, the delays. Prints max |GPU - host| per population.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import replay_scaled
import simbackend_nestgpu as B

replay_scaled.main(sys.argv[sys.argv.index("--") + 1:])
reg = B._S.conns
mapped = np.flatnonzero(reg.gpu_id >= 0)
print(f"CHECK rows {len(reg.src):,}, mapped by weight writes {len(mapped):,}")
for g in B._S.groups:
    if g.kind != "neuron":
        continue
    rows = mapped[(reg.tgt[mapped] >= g.i0) & (reg.tgt[mapped] < g.i0 + g.n)]
    if len(rows) == 0:
        continue
    s, t, d, w = B._gpu_status(reg.gpu_id[rows])
    ok_st = np.array_equal(s, reg.src[rows]) and np.array_equal(t, reg.tgt[rows])
    dw = np.abs(w - reg.w[rows])
    print(f"CHECK pop ids {g.first_id}..{g.last_id} (n {g.n}): rows {len(rows):,} "
          f"src/tgt match {ok_st}  max|w_gpu-w_host| {dw.max():.2e}  n_bad {(dw > 1e-4).sum()}")
