#!/bin/bash
# §133: a §119 forget run (two nights, 12%, true DG) learned again at ETA from its spikes, then the questions as in §119 (GPU): p133_one.sh SEED ETA
cd ~/th-104 || exit 1
s=$1; e=$2; U=170; r=out/em/p119_forget_s$s; o=out/em/p133_e${e}_s$s
W=$(python3 -c "import h5py; print(*h5py.File('$r.h5')['lii_lv'].attrs['win_post'])")
python3 analysis/relearn.py $r.h5 $o.h5 $W $e | tail -2 || { echo "p133 $s $e relearn FAILED"; exit 1; }
export TINYHIPPO_GPU_GEN_POOL=0 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=100000
A="--backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 12 --n-patterns 10 --ec-memories out/nous/mem10.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p91_codes_f10_s$s.json --save-epoch-weights --seed $s --cortex-seed $s --sleep-schedule $(python3 out/em/p103_sched.py $s 5 20)"
python3 -u cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $A --post-lesion-arms D3:4,M:4,N:4 --ec-cue-codes out/em/p91_probes_f10_s$s.json > ${o}_q.log 2>&1 \
 || { echo "p133 $s $e questions FAILED"; tail -3 ${o}_q.log; exit 1; }
rm -f $o.h5; echo "p133 $s eta $e: $(date +%H:%M)"
