#!/bin/bash
# §119, §120: 12% with the true 12% DG, GPU box, one run at a time. p119_one.sh pairs SEED | forget SEED | importance SEED HI LO | gain SEED G
# pairs, forget = §111, §110 (p110_one.sh); importance = §114 (p114_one.sh); gain = §115 with another sleep gain. Only the DG (and the gain) differ.
cd ~/th-104 || exit 1
export TINYHIPPO_GPU_GEN_POOL=1000000 TINYHIPPO_GPU_CUE_SLOTS=0 TINYHIPPO_GPU_GEN_SHARE=1 TINYHIPPO_GPU_NEURON_POOL=280000
t=$1; s=$2; U=80; M=out/nous/mem10.json; C=out/em/p91_codes_f10_s$s.json; Q=out/em/p91_probes_f10_s$s.json; D=D1:4,D2:4,D4:4,M:4,N:4; G=1.3; X=""
case $t in
  pairs) o=p119_pairs_s$s; M=llm/bench/mem_pairs10.json; C=out/em/p111_codes_s$s.json; Q=out/em/p111_probes_s$s.json;;
  forget) o=p119_forget_s$s; U=170; D=D3:4,M:4,N:4; X="--sleep-schedule $(python3 out/em/p103_sched.py $s 5 20)";;
  importance) o=p119_imp$3$4_s$s; U=$((2*$3+8*$4)); D=M:4,N:4; X="--sleep-schedule $(python3 out/em/p114_sched.py $s $3 $4)";;
  gain) o=p120_g$3_s$s; G=$3;;
  *) echo "unknown test $t"; exit 1;;
esac
o=out/em/$o
A="--backend nestgpu $(cat hpc/flags/p67.flags) --scale 12 --dg-scale 12 --n-patterns 10 --ec-memories $M --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain $G --ec-codes $C --save-epoch-weights --seed $s --cortex-seed $s $X"
python3 -u replay_scaled.py $A --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1 || { echo "$* FAILED"; tail -3 $o.log; exit 1; }
over=$(grep -ac "maximum number of recorded spike times" $o.log)
[ $over = 0 ] || [ $t = gain ] || { echo "$* RUNAWAY (spike overflow)"; exit 1; }    # with another gain a runaway is a result, not a failure
TINYHIPPO_GPU_GEN_POOL=0 TINYHIPPO_GPU_NEURON_POOL=100000 python3 -u cortex_probe.py $o.h5 ${o}_q.h5 --repeats 4 $A --post-lesion-arms $D --ec-cue-codes $Q > ${o}_q.log 2>&1 \
 || { echo "$* questions FAILED"; tail -3 ${o}_q.log; exit 1; }
echo "$*: $(grep -a 'Total wall' $o.log) $(grep -a 'cortex_probe:' ${o}_q.log) overflow $over $(date +%H:%M)"
