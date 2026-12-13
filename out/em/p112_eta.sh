#!/bin/bash
# §112 diagnosis, Mac: the F 20 night of SEED (12%, DG 1%) learned again at each ETA from the recorded spikes, questions twice on the cortex alone: p112_eta.sh SEED ETA...
s=$1; shift; PY=.venv/bin/python; F=20; U=160
for eta in "$@"; do o=out/em/p112_eta${eta}_s$s
$PY - $s $o.h5 $eta <<'P' || exit 1
import shutil, sys; sys.path.insert(0, "analysis"); import h5py, numpy as np; from relearn import learn
s, o, eta = sys.argv[1], sys.argv[2], float(sys.argv[3]); shutil.copy(f"out/em/p112_f20_r8_s{s}_l.h5", o)
with h5py.File(o, "a") as f:
    g = f["lii_lv"]; err = np.abs(learn(f, g.attrs["win_post"], every=False)[-1] - g["w_M"][:]).max(); assert err < 1e-3, err
    g["w_M"][...] = learn(f, g.attrs["win_post"], eta, every=False)[-1]; g.attrs["eta"] = eta
P
$PY cortex_probe.py $o.h5 ${o}_q.h5 --repeats 2 $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 1 --n-patterns $F --n-groups 70 --schaffer-k 250 --ec-memories llm/bench/mem_t6_20.json --sleep-until $U \
 --lii-lv-learn-until $U --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p112_codes_f20_s$s.json --seed $s --cortex-seed $s --post-lesion-arms M:4,N:4 \
 --ec-cue-codes out/em/p112_probes_f20_s$s.json > ${o}_q.log 2>&1 || { tail -3 ${o}_q.log; exit 1; }
$PY analysis/score_t4.py ${o}_q.h5
done
