#!/bin/bash
# §110 (forget) / §111 (pairs), 12% (DG 1%), GPU box, one run at a time: p110_one.sh forget|pairs SEED
cd ~/th-104 || exit 1
export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=140000
t=$1; s=$2
if [ $t = forget ]; then   # night 1: A1 and A2, 5 rounds (30 events); night 2: A1 and B, 20 rounds (140 events)
  o=out/em/p110_s$s; U=170; M=out/nous/mem10.json; C=out/em/p91_codes_f10_s$s.json; Q=out/em/p91_probes_f10_s$s.json; D=D3:4,M:4,N:4; X="--sleep-schedule $(python3 out/em/p103_sched.py $s 5 20)"
else
  o=out/em/p111_s$s; U=80; M=llm/bench/mem_pairs10.json; C=out/em/p111_codes_s$s.json; Q=out/em/p111_probes_s$s.json; D=D1:4,D2:4,D4:4,M:4,N:4
fi
A="--backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 1 --n-patterns 10 --ec-memories $M --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes $C --save-epoch-weights --seed $s --cortex-seed $s $X"
python3 -u replay_scaled.py $A --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1 || { echo "$t $s FAILED"; tail -3 $o.log; exit 1; }
TINYHIPPO_GPU_GEN_POOL=0 TINYHIPPO_GPU_NEURON_POOL=100000 python3 -u cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $A --post-lesion-arms $D --ec-cue-codes $Q > ${o}_q.log 2>&1 \
 || { echo "$t $s questions FAILED"; tail -3 ${o}_q.log; exit 1; }
echo "$t $s: $(grep -a 'Total wall' $o.log) $(grep -a 'cortex_probe:' ${o}_q.log) $(date +%H:%M)"
