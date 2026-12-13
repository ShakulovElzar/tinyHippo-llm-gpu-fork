#!/bin/bash
# §115 = §104 with the true 12% DG: p115_one.sh F SEED ; "check F SEED" = build only, every connection read back and compared
# Sleep blocks on the whole network, then every question 4 times on the cortex alone. ONE RUN AT A TIME, only after the owner's OK (CLAUDE.local.md).
cd ~/th-104 || exit 1
export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=280000
C=0; [ "$1" = check ] && C=1 && shift
F=$1; s=$2; U=$((8*F)); o=out/em/p115_f${F}_s$s; D="D1:4,D2:4,D4:4,M:4,N:4"
A="--backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 12 --n-patterns $F --ec-memories out/nous/mem$F.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p91_codes_f${F}_s$s.json --save-epoch-weights --seed $s --cortex-seed $s"
[ $C = 1 ] && { python3 -u gpu_spike/check_model_conns.py $A --post-lesion-arms M:4,N:4 > out/em/p115_check.log 2>&1; grep -a "check\|rror" out/em/p115_check.log; grep -q "SUMMARY 0 of" out/em/p115_check.log; exit; }
python3 -u replay_scaled.py $A --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1 || { echo "p115 F$F $s FAILED"; tail -3 $o.log; exit 1; }
[ $(grep -ac "maximum number of recorded spike times" $o.log) = 0 ] || { echo "p115 F$F $s RUNAWAY (spike overflow)"; exit 1; }
TINYHIPPO_GPU_GEN_POOL=0 TINYHIPPO_GPU_NEURON_POOL=100000 python3 -u cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $A --post-lesion-arms $D --ec-cue-codes out/em/p91_probes_f${F}_s$s.json > ${o}_q.log 2>&1 \
 || { echo "p115 F$F $s questions FAILED"; tail -3 ${o}_q.log; exit 1; }
echo "p115 F$F $s: $(grep -a 'Total wall' $o.log) $(grep -a 'cortex_probe:' ${o}_q.log) $(date +%H:%M)"; python3 -u analysis/sleep_loo.py $o.h5; python3 -u analysis/score_t4.py ${o}_q.h5
