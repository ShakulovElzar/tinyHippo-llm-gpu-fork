#!/bin/bash
# §122 secondary: the night of F SEED learned again at ETA from the recorded spikes (analysis/relearn.py rule), questions on the cortex alone (GPU, same as the main runs): p122_eta.sh F SEED [ETA]
cd ~/th-104 || exit 1
F=$1; s=$2; e=${3:-0.5}; U=$((F*8)); G=$((F*7/2)); K=$((500*35/G)); r=out/em/p122_f${F}_s$s; o=out/em/p122_eta${e}_f${F}_s$s
python3 - $r.h5 $o.h5 $e <<'P' || { echo "p122 eta F$F $s relearn FAILED"; exit 1; }
import shutil, sys; sys.path.insert(0, "analysis"); import h5py, numpy as np; from relearn import learn
src, dst, eta = sys.argv[1], sys.argv[2], float(sys.argv[3]); shutil.copy(src, dst)
with h5py.File(dst, "a") as f:
    g = f["lii_lv"]; err = np.abs(learn(f, g.attrs["win_post"], every=False)[-1] - g["w_M"][:]).max(); assert err < 1e-3, err
    g["w_M"][...] = learn(f, g.attrs["win_post"], eta, every=False)[-1]; g.attrs["eta"] = eta
print(f"control error {err:.1e}, relearned at eta {eta}")
P
export TINYHIPPO_GPU_GEN_POOL=0 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=100000
A="--backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 12 --n-patterns $F --n-groups $G --schaffer-k $K --ec-memories llm/bench/mem_t6_$F.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p122_codes_f${F}_s$s.json --seed $s --cortex-seed $s"
python3 -u cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $A --post-lesion-arms M:4,N:4 --ec-cue-codes out/em/p122_probes_f${F}_s$s.json > ${o}_q.log 2>&1 \
 || { echo "p122 eta F$F $s questions FAILED"; tail -3 ${o}_q.log; exit 1; }
rm -f $o.h5; echo "p122 eta$e F$F $s: $(date +%H:%M)"; python3 -u analysis/score_t4.py ${o}_q.h5
