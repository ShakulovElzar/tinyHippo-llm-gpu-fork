#!/bin/bash
# §136: two nights, 12 facts, eta 0.5 in the simulation itself, 12%, true DG, GPU: p136_one.sh SEED [check]
# night 1: A1 + A2 (8 facts), 6 rounds = 48 events (arm D4); night 2: A1 + B, 20 rounds. Then the control: the same spikes learned at eta 0.1 (relearn.py).
cd ~/th-104 || exit 1
export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=280000
s=$1; F=12; G=42; K=416; R1=6; R2=20; D=D4; o=out/em/p136_s$s
[ "$2" = check ] && { R1=3; R2=2; D=D2; o=out/em/p136_check_s$s; }
U=$(( (R1+R2)*8 ))
A="--backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 12 --n-patterns $F --n-groups $G --schaffer-k $K --ec-memories llm/bench/mem_t6_$F.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p122_codes_f${F}_s$s.json --save-epoch-weights --seed $s --cortex-seed $s \
 --sleep-schedule $(python3 out/em/p136_sched.py $s $R1 $R2) --lii-lv-cov-eta 0.5"
python3 -u replay_scaled.py $A --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1 || { echo "p136 $s FAILED"; tail -3 $o.log; exit 1; }
[ $(grep -ac "maximum number of recorded spike times" $o.log) = 0 ] || { echo "p136 $s RUNAWAY (spike overflow)"; exit 1; }
python3 analysis/relearn.py $o.h5 ${o}_e0.1.h5 30 50 0.1 | tail -2 || { echo "p136 $s relearn FAILED (in-simulation weights differ)"; exit 1; }
export TINYHIPPO_GPU_GEN_POOL=0 TINYHIPPO_GPU_NEURON_POOL=100000
for e in "" _e0.1; do
  python3 -u cortex_probe.py $o$e.h5 $o${e}_q.h5 --repeats 4 $A --post-lesion-arms $D:4,M:4,N:4 --ec-cue-codes out/em/p122_probes_f${F}_s$s.json > $o${e}_q.log 2>&1 \
   || { echo "p136 $s questions$e FAILED"; tail -3 $o${e}_q.log; exit 1; }
done
rm -f ${o}_e0.1.h5; echo "p136 $s: $(grep -a 'Total wall' $o.log) $(date +%H:%M)"
