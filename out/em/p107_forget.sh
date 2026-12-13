#!/bin/bash
# §107, cost of a higher rate: one §103 run (two nights) learned again at another rate, then the questions: p107_forget.sh SEED ETA [THREADS]
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; s=$1; e=$2; U=200; o=out/em/p107f_e${e}_s$s
$PY analysis/relearn.py out/em/p103_s$s.h5 $o.h5 30 50 $e | tail -1 || exit 1
$PY cortex_probe.py $o.h5 ${o}_q.h5 --repeats 8 $(cat hpc/flags/p67.flags) --n-patterns 10 --n-groups 40 --schaffer-k 94 --ec-memories out/nous/mem10.json --sleep-until $U --lii-lv-learn-until $U \
 --lesion-at $U --cue-from $U --n-swr $U --sleep-ca1-ec-gain 1.3 --sleep-schedule $($PY out/em/p103_sched.py $s) --ec-codes out/em/p85_codes_f10_s$s.json --save-epoch-weights --seed $s --cortex-seed $s --threads ${3:-4} \
 --post-lesion-arms D6:4,M:4,N:4 --ec-cue-codes out/em/p85_probes_f10_s$s.json > ${o}_q.log 2>&1 || { echo FAILED; tail -2 ${o}_q.log; }
rm $o.h5
