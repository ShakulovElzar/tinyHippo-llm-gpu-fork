#!/bin/bash
# §114, 12% (DG 1%), GPU box, one run at a time: p114_one.sh SEED HI LO: 2 important facts HI times, 8 others LO times: 6 1 = uneven, 2 2 = equal night, both 20 sleep events
cd ~/th-104 || exit 1
export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=140000
s=$1; U=$((2*$2+8*$3)); o=out/em/p114_r$2$3_s$s
A="--backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 1 --n-patterns 10 --ec-memories out/nous/mem10.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p91_codes_f10_s$s.json --save-epoch-weights --seed $s --cortex-seed $s \
 --sleep-schedule $(python3 out/em/p114_sched.py $s $2 $3)"
python3 -u replay_scaled.py $A --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1 || { echo "p114 $* FAILED"; tail -3 $o.log; exit 1; }
TINYHIPPO_GPU_GEN_POOL=0 TINYHIPPO_GPU_NEURON_POOL=100000 python3 -u cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $A --post-lesion-arms M:4,N:4 --ec-cue-codes out/em/p91_probes_f10_s$s.json > ${o}_q.log 2>&1 \
 || { echo "p114 $* questions FAILED"; tail -3 ${o}_q.log; exit 1; }
echo "p114 $*: $(grep -a 'Total wall' $o.log) $(grep -a 'cortex_probe:' ${o}_q.log) $(date +%H:%M)"
