#!/bin/bash
# §107: one §105 run with weights learned again at another rate, then the questions (arm M only): p107_one.sh SEED ETA [THREADS]
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; s=$1; e=$2; U=80; o=out/em/p107_e${e}_s$s
$PY analysis/relearn.py out/em/p105_s$s.h5 $o.h5 30 50 $e | tail -1 || exit 1
$PY cortex_probe.py $o.h5 ${o}_q.h5 --repeats 8 $(cat hpc/flags/p67.flags) --n-patterns 10 --n-groups 40 --schaffer-k 94 --ec-memories llm/bench/mem_pairs10.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --ec-codes out/em/p105_codes_s$s.json --save-epoch-weights --seed $s --cortex-seed $s --threads ${3:-4} \
 --post-lesion-arms D1:4,D2:4,D4:4,M:4,N:4 --ec-cue-codes out/em/p105_probes_s$s.json > ${o}_q.log 2>&1 || { echo FAILED; tail -2 ${o}_q.log; }
rm $o.h5
