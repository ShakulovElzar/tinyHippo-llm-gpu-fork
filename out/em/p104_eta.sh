#!/bin/bash
# §104 secondary, Mac: the §104 nights (F 10, 12%, DG 1%) learned again at ETA from the recorded spikes, questions 4 times on the cortex alone (CPU), and the same
# at 0.1, so both arms come from the same machine: p104_eta.sh ETA SEED
eta=$1; s=$2; o=out/em/p104_eta${eta}_s$s; PY=.venv/bin/python
$PY - $s $o.h5 $eta <<'P' || exit 1
import shutil, sys; sys.path.insert(0, "analysis"); import h5py, numpy as np; from relearn import learn
s, o, eta = sys.argv[1], sys.argv[2], float(sys.argv[3]); shutil.copy(f"out/em/p104_f10_s{s}_l.h5", o)
with h5py.File(o, "a") as f:
    g = f["lii_lv"]; err = np.abs(learn(f, g.attrs["win_post"], every=False)[-1] - g["w_M"][:]).max(); assert err < 1e-3, err
    g["w_M"][...] = learn(f, g.attrs["win_post"], eta, every=False)[-1]; g.attrs["eta"] = eta
P
$PY cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 1 --n-patterns 10 --ec-memories out/nous/mem10.json --sleep-until 80 --lii-lv-learn-until 80 --lesion-at 80 --cue-from 80 \
 --n-swr 80 --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p91_codes_f10_s$s.json --seed $s --cortex-seed $s --post-lesion-arms M:4,N:4 --ec-cue-codes out/em/p91_probes_f10_s$s.json > ${o}_q.log 2>&1 || { tail -3 ${o}_q.log; exit 1; }
$PY analysis/score_t4.py ${o}_q.h5
