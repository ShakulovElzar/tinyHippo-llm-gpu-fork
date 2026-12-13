#!/bin/bash
# §106 (plan 6), 1%, CPU: p106_one.sh F SEED G K ROUNDS [THREADS]: F facts, G CA3 groups, Schaffer in-degree K; questions 8 times on the cortex alone
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; F=$1; s=$2; G=$3; K=$4; U=$((F*$5)); o=out/em/p106_f${F}_g${G}_r$5_s$s
A="$(cat hpc/flags/p67.flags) --n-patterns $F --n-groups $G --schaffer-k $K --ec-memories llm/bench/mem_t6_$F.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p106_codes_f${F}_g${G}_s$s.json --save-epoch-weights --seed $s --cortex-seed $s --threads ${6:-3}"
$PY replay_scaled.py $A --post-lesion-arms M:4,N:4 --out-hdf5 $o.h5 > $o.log 2>&1
$PY cortex_probe.py $o.h5 ${o}_q.h5 --repeats 8 $A --post-lesion-arms D2:4,M:4,N:4 --ec-cue-codes out/em/p106_probes_f${F}_g${G}_s$s.json > ${o}_q.log 2>&1
echo "p106 F$F G$G s$s: $(grep -a 'Total wall\|Traceback\|rror:' $o.log ${o}_q.log | tr '\n' ' ') $(date +%H:%M)"
