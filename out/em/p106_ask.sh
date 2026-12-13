#!/bin/bash
# §106: questions on the cortex alone for a p106 run whose weights were learned again (analysis/relearn.py): p106_ask.sh LEARNED.h5 OUT_q.h5 F SEED G K ROUNDS ARMS
cd "$(dirname "$0")/../.."; F=$3; s=$4; G=$5; K=$6; U=$((F*$7))
.venv/bin/python cortex_probe.py $1 $2 --repeats 8 $(cat hpc/flags/p67.flags) --n-patterns $F --n-groups $G --schaffer-k $K --ec-memories llm/bench/mem_t6_$F.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p106_codes_f${F}_g${G}_s$s.json --save-epoch-weights --seed $s --cortex-seed $s --threads 4 \
 --post-lesion-arms $8 --ec-cue-codes out/em/p106_probes_f${F}_g${G}_s$s.json > ${2%.h5}.log 2>&1 || { echo FAILED; tail -2 ${2%.h5}.log; }
