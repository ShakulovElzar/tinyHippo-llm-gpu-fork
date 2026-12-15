#!/bin/bash
# §138: §122 with 16 rounds of sleep instead of 8, GPU box, one run at a time: p138_one.sh F SEED
cd ~/th-104 || exit 1
export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=280000
F=$1; s=$2; U=$((F*16)); G=$((F*7/2)); K=$((500*35/G)); o=out/em/p138_f${F}_s$s
A="--backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 12 --n-patterns $F --n-groups $G --schaffer-k $K --ec-memories llm/bench/mem_t6_$F.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p122_codes_f${F}_s$s.json --save-epoch-weights --seed $s --cortex-seed $s"
python3 -u replay_scaled.py $A --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1 || { echo "p138 F$F $s FAILED"; tail -3 $o.log; exit 1; }
[ $(grep -ac "maximum number of recorded spike times" $o.log) = 0 ] || { echo "p138 F$F $s RUNAWAY (spike overflow)"; exit 1; }
TINYHIPPO_GPU_GEN_POOL=0 TINYHIPPO_GPU_NEURON_POOL=100000 python3 -u cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $A --post-lesion-arms D1:4,D2:4,D4:4,D8:4,M:4,N:4 --ec-cue-codes out/em/p122_probes_f${F}_s$s.json > ${o}_q.log 2>&1 \
 || { echo "p138 F$F $s questions FAILED"; tail -3 ${o}_q.log; exit 1; }
echo "p138 F$F G$G K$K $s: $(grep -a 'Total wall' $o.log) $(date +%H:%M)"; python3 -u analysis/score_t4.py ${o}_q.h5
